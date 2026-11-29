"""Pure-stdlib patch extraction (schema 1.4, RECORDER_PATCHES_DESIGN.md §2).

Conventions
- Pixel k covers [k, k+1); pixel centres are at k + 0.5 (``grid_sample(align_corners=False)``, as the model).
- Camera crop: square of ``cam_px`` original-image pixels centred on the projected sample (u, v) (pixels of the
  camera's ``image_size``, the same coordinates as ``q.layer.cam_uv``). Output pixel (i, j) is the bilinear sample at
  ``(x0 + (j + 0.5)·cam_px/R, y0 + (i + 0.5)·cam_px/R)``, zeros outside the image. If the input image tensor has a
  different size than ``image_size`` the coordinates are scaled by the ratio. ``p.cam.box`` = [x0, y0, x1, y1]
  (NaN when invalid); valid = the bundle projection rule (z > 0.5 and inside the image) and an image exists.
- Feature maps: the sample cell is where ``grid_sample`` reads: camera maps from the normalised grid
  (``geometry.normalize_for_grid_sample``), BEV maps (lidar / radar) from ``2·(p − min)/(max − min) − 1`` over the
  detection range with grid = (y_n, x_n), i.e. rows follow +x, cols follow +y (``SD/deformable_cross_attention.py:
  344-359``). Fractional cell (fx, fy) = ((g + 1)/2·W − 0.5, ...). The r×r patch is centred on the nearest cell
  (cells outside the map are 0 in ``p.fm.norm`` and excluded from the min/max); ``p.fm.center_val`` = bilinear of the
  channel-norm map at (fx, fy) with zero padding (note: not ‖bilinear vector‖, that is ``q.layer.sensor_norm``).
  ``p.fm.valid`` = the sample is inside the map (|g| ≤ 1 and, for cameras, z-valid).
- BEV windows: ``bev_m`` × ``bev_m`` metres centred on the sample point (x, y); r×r cells, row i covers
  x ∈ [x − bev_m/2 + i·c, + c), col j covers y ∈ [y − bev_m/2 + j·c, + c); lidar = point count per cell (all z,
  all lidar sensors), clipped to 255; radar = up to K points of the window nearest to the centre (all fields, NaN
  padding), ``p.bev.radar_n`` = number of stored rows.
"""
from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from typing import Any

from .. import geometry
from ..points import PointIndex

NAN = float("nan")


# ------------------------------------------------------------------------------------------------- camera crops
def crop_rect(u: float, v: float, cam_px: float) -> tuple[float, float, float, float]:
    h = cam_px / 2.0
    return (u - h, v - h, u + h, v + h)


def crop_sample_coords(rect: Sequence[float], R: int) -> tuple[list[float], list[float]]:
    """Source pixel-space coordinates (continuous, centre convention) of the R output columns / rows."""
    x0, y0, x1, y1 = rect
    sx, sy = (x1 - x0) / R, (y1 - y0) / R
    return [x0 + (j + 0.5) * sx for j in range(R)], [y0 + (i + 0.5) * sy for i in range(R)]


class ListImage:
    """RGB u8 image accessor over nested rows [H][W][3] (tests / small images). ``size`` = (W, H) of the tensor."""

    def __init__(self, rows: Sequence[Sequence[Sequence[int]]]) -> None:
        self.rows = rows
        self.height = len(rows)
        self.width = len(rows[0]) if rows else 0

    def _px(self, x: int, y: int, ch: int) -> float:
        if 0 <= x < self.width and 0 <= y < self.height:
            return float(self.rows[y][x][ch])
        return 0.0

    def bilinear(self, x: float, y: float) -> tuple[int, int, int]:
        """Value at continuous pixel coordinates (centre convention), zero padding."""
        fx, fy = x - 0.5, y - 0.5
        x0, y0 = math.floor(fx), math.floor(fy)
        ax, ay = fx - x0, fy - y0
        out = []
        for ch in range(3):
            v = ((1 - ax) * (1 - ay) * self._px(x0, y0, ch) + ax * (1 - ay) * self._px(x0 + 1, y0, ch)
                 + (1 - ax) * ay * self._px(x0, y0 + 1, ch) + ax * ay * self._px(x0 + 1, y0 + 1, ch))
            out.append(min(255, max(0, round(v))))
        return out[0], out[1], out[2]

    def crop(self, rect: Sequence[float], R: int, scale: tuple[float, float] = (1.0, 1.0)) -> bytes:
        """R×R×3 u8 (HWC bytes). ``rect`` in camera image_size pixels, ``scale`` = tensor size / image_size."""
        xs, ys = crop_sample_coords(rect, R)
        buf = bytearray()
        for y in ys:
            for x in xs:
                buf.extend(self.bilinear(x * scale[0], y * scale[1]))
        return bytes(buf)


def camera_crop(image: Any, u: float, v: float, valid: bool, camera: dict, cam_px: int, R: int
                ) -> tuple[bytes, int, list[float]]:
    """(crop bytes, valid flag, box) for one sample / camera."""
    if image is None or not valid or not (math.isfinite(u) and math.isfinite(v)):
        return bytes(R * R * 3), 0, [NAN] * 4
    W, H = camera["image_size"]
    scale = (image.width / float(W), image.height / float(H))
    rect = crop_rect(u, v, cam_px)
    return image.crop(rect, R, scale), 1, [float(c) for c in rect]


# ------------------------------------------------------------------------------------------------- feature maps
class ListMap:
    """Channel-norm map accessor over nested rows [H][W] floats."""

    def __init__(self, rows: Sequence[Sequence[float]]) -> None:
        self.rows = rows
        self.height = len(rows)
        self.width = len(rows[0]) if rows else 0

    def get(self, x: int, y: int) -> float | None:
        if 0 <= x < self.width and 0 <= y < self.height:
            return float(self.rows[y][x])
        return None

    def bilinear(self, fx: float, fy: float) -> float:
        """Index-space bilinear with zero padding (fx, fy already minus 0.5)."""
        x0, y0 = math.floor(fx), math.floor(fy)
        ax, ay = fx - x0, fy - y0
        tot = 0.0
        for dx, dy, w in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)), (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
            v = self.get(x0 + dx, y0 + dy)
            tot += w * (v if v is not None else 0.0)
        return tot


def grid_to_cell(gx: float, gy: float, W: int, H: int) -> tuple[float, float]:
    """Normalised grid coordinates -> fractional cell index (align_corners=False)."""
    return (gx + 1.0) / 2.0 * W - 0.5, (gy + 1.0) / 2.0 * H - 0.5


def bev_grid(p: Sequence[float], det_range: Sequence[float]) -> tuple[float, float]:
    """(gx, gy) = (y_n, x_n) of a vehicle point over a detection range (xmin, ymin, zmin, xmax, ymax, zmax)."""
    xn = 2.0 * (float(p[0]) - det_range[0]) / (det_range[3] - det_range[0]) - 1.0
    yn = 2.0 * (float(p[1]) - det_range[1]) / (det_range[4] - det_range[1]) - 1.0
    return yn, xn


def fm_patch(fmap: Any, gx: float, gy: float, inside: bool, r: int) -> tuple[list, list, float, int]:
    """(r×r u8 rows, [min, max], centre value, valid) of a channel-norm map around grid coordinates (gx, gy)."""
    if fmap is None or not inside or not (math.isfinite(gx) and math.isfinite(gy)):
        return [[0] * r for _ in range(r)], [NAN, NAN], NAN, 0
    fx, fy = grid_to_cell(gx, gy, fmap.width, fmap.height)
    cx, cy = math.floor(fx + 0.5), math.floor(fy + 0.5)
    h = r // 2
    vals = [[fmap.get(cx - h + j, cy - h + i) for j in range(r)] for i in range(r)]
    finite = [v for row in vals for v in row if v is not None and math.isfinite(v)]
    lo, hi = (min(finite), max(finite)) if finite else (NAN, NAN)
    span = (hi - lo) if finite and hi > lo else 0.0
    rows = [[(round((v - lo) / span * 255.0) if span > 0 else 0) if v is not None and math.isfinite(v) else 0
             for v in row] for row in vals]
    return rows, [lo, hi], fmap.bilinear(fx, fy), 1


# ------------------------------------------------------------------------------------------------- BEV windows
def bev_occupancy(indices: Sequence[PointIndex], x: float, y: float, bev_m: float, r: int) -> list[list[int]]:
    h, c = bev_m / 2.0, bev_m / r
    grid = [[0] * r for _ in range(r)]
    for ix in indices:
        for k in ix.in_rect(x - h, x + h, y - h, y + h):
            p = ix.rows[k]
            i, j = int((p[0] - (x - h)) // c), int((p[1] - (y - h)) // c)
            if 0 <= i < r and 0 <= j < r:
                grid[i][j] = min(255, grid[i][j] + 1)
    return grid


def radar_window(index: PointIndex | None, x: float, y: float, bev_m: float, K: int, F: int
                 ) -> tuple[list[list[float]], int]:
    rows = [[NAN] * F for _ in range(K)]
    if index is None or K == 0:
        return rows, 0
    h = bev_m / 2.0
    ids = index.in_rect(x - h, x + h, y - h, y + h)
    ids.sort(key=lambda k: (index.rows[k][0] - x) ** 2 + (index.rows[k][1] - y) ** 2)
    n = min(K, len(ids))
    for t in range(n):
        src = index.rows[ids[t]]
        rows[t] = [float(v) for v in src[:F]] + [NAN] * max(0, F - len(src))
    return rows, n


# ------------------------------------------------------------------------------------------------- per frame
def _point(sp_layer_slot: Sequence[Any]) -> list[float]:
    """Sampling point of one layer/slot: [3] (P = 1) or [P][3] -> point 0."""
    if sp_layer_slot and isinstance(sp_layer_slot[0], (list, tuple)):
        return [float(v) for v in sp_layer_slot[0]]
    return [float(v) for v in sp_layer_slot]


def _tl(x: Any) -> Any:
    return x.tolist() if hasattr(x, "tolist") else x


def build_patch_tensors(cfg: Any, *, slots: Sequence[int], sample_points: Any, cameras: Sequence[dict],
                        feature_maps: Sequence[dict], images: dict | None = None, fmaps: dict | None = None,
                        det_ranges: dict | None = None, lidar: Sequence[PointIndex] = (),
                        radar: PointIndex | None = None, radar_fields: Sequence[str] = ()) -> dict[str, tuple]:
    """All ``p.*`` tensors of one frame (name -> (dtype, value, shape)).

    ``sample_points`` [L][N][3] or [L][N][P][3]; ``images`` {camera_id: accessor with width/height/crop};
    ``fmaps`` {feature_map_id: accessor with width/height/get/bilinear}; ``det_ranges`` {"lidar": 6-tuple,
    "radar": 6-tuple} for the BEV maps.
    """
    images, fmaps, det_ranges = images or {}, fmaps or {}, det_ranges or {}
    L = len(sample_points)
    S, C, M, R, r, K, F = len(slots), len(cameras), len(feature_maps), cfg.R, cfg.r, cfg.radar_k, len(radar_fields)
    rgb = bytearray()
    cam_valid, cam_box, fm_norm, fm_scale, fm_center, fm_valid, bev_l, bev_r, bev_n = ([] for _ in range(9))
    cam_index = {c["id"]: i for i, c in enumerate(cameras)}
    for s in slots:
        cv_s, cb_s, fn_s, fs_s, fc_s, fv_s, bl_s, br_s, bn_s = ([] for _ in range(9))
        for layer in range(L):
            p = _point(sample_points[layer][s])
            proj = [geometry.project_vehicle_point(p, cam) for cam in cameras]
            cv_l, cb_l = [], []
            for c, cam in enumerate(cameras):
                pr = proj[c]
                crop, ok, box = camera_crop(images.get(cam["id"]), pr["u"], pr["v"], pr["valid"], cam, cfg.cam_px, R)
                rgb.extend(crop)
                cv_l.append(ok)
                cb_l.append(box)
            fn_l, fs_l, fc_l, fv_l = [], [], [], []
            for fm in feature_maps:
                if fm.get("kind") == "camera":
                    c = cam_index.get(fm.get("sensor"))
                    if c is None:
                        gx = gy = NAN
                        inside = False
                    else:
                        pr = proj[c]
                        gx, gy = pr["grid"]
                        inside = pr["model_valid"] and abs(gx) <= 1.0 and abs(gy) <= 1.0
                else:
                    rng = det_ranges.get("radar" if "radar" in str(fm.get("sensor", fm.get("id"))) else "lidar")
                    if rng is None:
                        gx = gy = NAN
                        inside = False
                    else:
                        gx, gy = bev_grid(p, rng)
                        inside = abs(gx) <= 1.0 and abs(gy) <= 1.0
                rows, sc, cen, ok = fm_patch(fmaps.get(fm["id"]), gx, gy, inside, r)
                fn_l.append(rows)
                fs_l.append(sc)
                fc_l.append(cen)
                fv_l.append(ok)
            bl_s.append(bev_occupancy(lidar, p[0], p[1], cfg.bev_m, r))
            rw, n = radar_window(radar, p[0], p[1], cfg.bev_m, K, F)
            br_s.append(rw)
            bn_s.append(n)
            cv_s.append(cv_l)
            cb_s.append(cb_l)
            fn_s.append(fn_l)
            fs_s.append(fs_l)
            fc_s.append(fc_l)
            fv_s.append(fv_l)
        for acc, v in ((cam_valid, cv_s), (cam_box, cb_s), (fm_norm, fn_s), (fm_scale, fs_s), (fm_center, fc_s),
                       (fm_valid, fv_s), (bev_l, bl_s), (bev_r, br_s), (bev_n, bn_s)):
            acc.append(v)
    return {
        "p.slots": ("i32", [int(s) for s in slots], [S]),
        "p.cam.rgb": ("u8", bytes(rgb), [S, L, C, R, R, 3]),
        "p.cam.valid": ("u8", cam_valid, [S, L, C]),
        "p.cam.box": ("f32", cam_box, [S, L, C, 4]),
        "p.fm.norm": ("u8", fm_norm, [S, L, M, r, r]),
        "p.fm.scale": ("f32", fm_scale, [S, L, M, 2]),
        "p.fm.center_val": ("f16", fm_center, [S, L, M]),
        "p.fm.valid": ("u8", fm_valid, [S, L, M]),
        "p.bev.lidar": ("u8", bev_l, [S, L, r, r]),
        "p.bev.radar": ("f32", bev_r, [S, L, K, F]),
        "p.bev.radar_n": ("i32", bev_n, [S, L]),
    }


def unpack_u8(data: bytes) -> list[int]:
    return list(struct.unpack(f"{len(data)}B", data))


__all__ = ["ListImage", "ListMap", "bev_grid", "bev_occupancy", "build_patch_tensors", "camera_crop", "crop_rect",
           "crop_sample_coords", "fm_patch", "grid_to_cell", "radar_window"]
