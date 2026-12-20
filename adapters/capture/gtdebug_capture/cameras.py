"""Camera images + calibration from a Loomy batch, for ``run_capture --no-model`` and the model capture.

What the batch carries (reference, read-only; paths relative to the reference checkout):

- Every camera input id maps to ``{ValueKey.DATA: MultiViewFrameData, VALID, IDENTIFIER}``
  (xtorch_common/src/xtorch_common/datasets/common/multiview_loader.py:68-78; ``ValueKey`` has only DATA / VALID /
  IDENTIFIER, xcontract/src/xcontract/data/definitions/usage.py:14-27). ``MultiViewFrameData``
  (xtorch/src/xtorch/data/definitions/bev.py:47-65) after the default collate:
  ``images [B, N, C, H, W]``, ``extrinsics [B, N, 1, 4, 4]`` (ISO vehicle <- CV camera: columns of R = camera x right,
  y down, z forward in the vehicle frame, t = camera position; alliance/loader/multiview.py:204-220),
  ``intrinsic_params [B, N, 1, 1, 5]`` = [fu, fv, u0, v0, cut_angle (rad)] (IntrinsicIndex,
  xcontract/src/xcontract/camera_models/definitions.py:28-34), ``camera_types [B, N, 1, 1, 1]`` = CameraModelType
  PINHOLE 0 / CYLINDER 1 / DEFORMED_CYLINDER 2 (definitions.py:19-25). Built in alliance/loader/multiview.py:363-369.
- The intrinsics are already adjusted by the loader for its own resize + crop (``scale_crop_intrinsics``,
  multiview_loader.py:201-243: u0' = (u0 + 0.5)·s − 0.5 − off_w, fu' = fu·s; cut_angle unchanged), so they match the
  image tensor as stored. The trifocal crops (CAMERA_FC1_TRIFOCAL_CNN_FAR / _MID / _WIDE,
  xcontract/.../inputs.py:127-131) are separate Loomy streams with their own rectified intrinsics
  (xtorch_common/.../loomy/multimodal_dataset.py:1420-1481; loaders loomy/config/input.py:121-183), each N = 1.
  CAMERA_TV carries N = 4 views FRONT, LEFT, RIGHT, REAR (loomy/config/input.py:67-89), deformed cylinder.
- Images: RGB uint8 for the loomy loaders (loomy/config/input.py:47-51); YUV444 float (10 bit) for the ``*_YUV444``
  ids (xcontract/.../image.py:469-477); single-channel YUV420 (I420 ``|Y|; |U|V|``, image_conversion.py:87-123, or
  NV12 MSB-aligned 10 bit in uint16 for ``*_QC``, image.py:429-438).
- Invalid samples and single missing views carry a dummy calibration (f = 2000, principal point at the centre,
  t = (0, 0, 1); bev.py:84-167, multiview.py:172-178): skipped here.

What is written (schemas/README.md "Camera images (capture)", same shape as adapters/loomy_direct/export.py):

- per frame and camera view: ``images/<seq>/<index:06d>/<camera_id>.<jpeg|png>`` (8-bit RGB, optionally downscaled
  so the long side is <= ``--image-max-px``; the intrinsics are scaled with the loader convention above so the
  written calibration matches the stored image) and a frame camera ``{id, image, image_size, model, intrinsics, R, t,
  input_id, view, native_size, image_scale, extrinsics_source}``. Calibration is constant per recording but written
  per frame (the backend reads calibration from the frame cameras; store.py validates id/image_size/intrinsics/R/t).
- ``manifest.model.camera_export``: options, encoder, per-view descriptors, bytes per frame, projection summary.

Camera ids: the input id without ``camera_``; N = 4 TV views -> ``tv_front|tv_left|tv_right|tv_rear`` (the ids of
loomy_direct); N > 1 otherwise -> ``<name>_<k>``. Trifocal: ``fc1_trifocal_cnn_far``, ``_mid``, ``_wide``; the L1
wide stream: ``fc1``.

Torch is imported lazily (model environment only). The same pipeline runs on nested Python lists (tests, fakes).
"""
from __future__ import annotations

import io
import math
import re
import struct
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

CAMERA_MODEL_TYPES = {0: "pinhole", 1: "cylindrical", 2: "deformed_cylinder"}  # CameraModelType, definitions.py:19-25
SUPPORTED_MODELS = ("cylindrical", "deformed_cylinder")  # backend/gtdebug_backend/store.py model.cameras check
#: Batch key of the display-only TV loader of ``--surround-cameras`` (surround.py). It is NOT an ``InputDataId``: the data
#: module's converter (``create_camera_models(sample, CameraOrder.camera_ordered_ids)``) and the model only look at the
#: ids they know, so the TV images never become camera models / GT camera fields of the task.
SURROUND_TV_KEY = "gtdebug_surround_tv"
TV_VIEW_NAMES = ("tv_front", "tv_left", "tv_right", "tv_rear")  # loomy/config/input.py:76-79
DEFAULT_MAX_PX = 1920
DEFAULT_JPEG_QUALITY = 90
IMAGE_FORMATS = ("auto", "jpeg", "png")
PENDING_KEY = "_camera_images"  # frame key carrying encoded images until the sink writes them (never in the JSON)
MIN_DEPTH = 0.5  # SD/deformable_cross_attention.py:273
DUMMY_FOCAL = 2000.0  # bev.py:124
SUSPECT_INSIDE_FRAC = 0.5
MIN_CHECK_BOXES = 3
MAX_CHECK_POINTS = 4000
_SAFE = re.compile(r"[^A-Za-z0-9_.\-]")


class CameraExportError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class CameraOptions:
    enabled: bool = True
    max_px: int = DEFAULT_MAX_PX  # long side; 0 = native
    fmt: str = "auto"
    jpeg_quality: int = DEFAULT_JPEG_QUALITY

    def manifest(self) -> dict:
        return {"enabled": self.enabled, "max_px": self.max_px, "format": self.fmt, "jpeg_quality": self.jpeg_quality}


def add_cli(p: Any) -> None:
    import argparse

    g = p.add_argument_group("camera images (schemas/README.md, camera images)")
    g.add_argument("--images", dest="images", action=argparse.BooleanOptionalAction, default=None,
                   help="write camera images + calibration (default: on for --no-model; model capture: on at "
                        "--level standard and above)")
    g.add_argument("--image-max-px", "--image_max_px", dest="image_max_px", type=int, default=DEFAULT_MAX_PX,
                   help=f"downscale so the long side is at most this many pixels (0 = native; default "
                        f"{DEFAULT_MAX_PX}); the intrinsics are scaled to match")
    g.add_argument("--image-format", "--image_format", dest="image_format", choices=IMAGE_FORMATS, default="auto",
                   help="auto = JPEG when torchvision or PIL can encode it, else PNG (stdlib)")
    g.add_argument("--image-jpeg-quality", "--image_jpeg_quality", dest="image_jpeg_quality", type=int,
                   default=DEFAULT_JPEG_QUALITY, help="JPEG quality 1..100")


def options_from_args(args: Any, *, default_on: bool) -> CameraOptions:
    images = getattr(args, "images", None)
    max_px = int(getattr(args, "image_max_px", DEFAULT_MAX_PX) or 0)
    fmt = getattr(args, "image_format", "auto") or "auto"
    q_raw = getattr(args, "image_jpeg_quality", None)
    q = DEFAULT_JPEG_QUALITY if q_raw is None else int(q_raw)
    if max_px < 0:
        raise CameraExportError("--image-max-px must be >= 0")
    if fmt not in IMAGE_FORMATS:
        raise CameraExportError(f"--image-format must be one of {IMAGE_FORMATS}")
    if not 1 <= q <= 100:
        raise CameraExportError("--image-jpeg-quality must be in 1..100")
    return CameraOptions(enabled=default_on if images is None else bool(images), max_px=max_px, fmt=fmt,
                         jpeg_quality=q)


# ---------------------------------------------------------------------------------------------------------------
# ids and calibration (pure)
# ---------------------------------------------------------------------------------------------------------------


def view_id(input_id: str, view: int, num_views: int) -> str:
    name = str(input_id)
    if name.startswith("camera_"):
        name = name[len("camera_"):]
    if name in ("tv", "tv_reduced_res", SURROUND_TV_KEY) and num_views == len(TV_VIEW_NAMES):
        return TV_VIEW_NAMES[view]
    name = _SAFE.sub("_", name) or "camera"
    return name if num_views == 1 else f"{name}_{view}"


def calibration(intr: Sequence[float], ext: Sequence[Sequence[float]], cam_type: float, size_wh: Sequence[int]) -> dict:
    """Frame-camera calibration from the batch values of one view (see the module docstring for the conventions)."""
    model = CAMERA_MODEL_TYPES.get(round(float(cam_type)))
    if model not in SUPPORTED_MODELS:
        raise CameraExportError(f"camera model {model or cam_type!r} is not supported by the workbench "
                                f"(cylindrical / deformed_cylinder only)")
    vals = [float(v) for v in intr]
    if len(vals) < 4:
        raise CameraExportError(f"intrinsics need [fu, fv, u0, v0(, cut_angle)], got {len(vals)} values")
    if len(ext) < 3 or any(len(r) < 4 for r in ext[:3]):
        raise CameraExportError("extrinsics must be a 3x4 or 4x4 matrix")
    intrinsics = {"fu": vals[0], "fv": vals[1], "u0": vals[2], "v0": vals[3]}
    if model == "deformed_cylinder":
        intrinsics["cut_angle"] = vals[4] if len(vals) > 4 else 0.0
    R = [[float(ext[i][j]) for j in range(3)] for i in range(3)]
    t = [float(ext[i][3]) for i in range(3)]
    if not all(math.isfinite(v) for v in [*vals[:4], *t, *(x for r in R for x in r)]):
        raise CameraExportError("non-finite calibration")
    return {"model": model, "image_size": [int(size_wh[0]), int(size_wh[1])], "intrinsics": intrinsics, "R": R, "t": t}


def is_dummy_calibration(cal: Mapping[str, Any]) -> bool:
    """The loader's placeholder for an invalid sample / missing view (bev.py:118-152)."""
    k = cal["intrinsics"]
    W, H = cal["image_size"]
    return (abs(k["fu"] - DUMMY_FOCAL) < 1e-3 and abs(k["fv"] - DUMMY_FOCAL) < 1e-3
            and abs(k["u0"] - W / 2.0) < 1e-3 and abs(k["v0"] - H / 2.0) < 1e-3
            and all(abs(a - b) < 1e-6 for a, b in zip(cal["t"], (0.0, 0.0, 1.0), strict=True)))


def stored_size(w: int, h: int, max_px: int) -> tuple[int, int]:
    if max_px <= 0 or max(w, h) <= max_px:
        return w, h
    s = max_px / float(max(w, h))
    return max(1, round(w * s)), max(1, round(h * s))


def scale_calibration(cal: Mapping[str, Any], new_wh: Sequence[int]) -> dict:
    """Calibration for the image resized to ``new_wh`` (loader convention, multiview_loader.py:226-241: pixel centres
    at integer coordinates; per-axis scale because of rounding)."""
    W, H = cal["image_size"]
    nw, nh = int(new_wh[0]), int(new_wh[1])
    sx, sy = nw / float(W), nh / float(H)
    k = dict(cal["intrinsics"])
    k["fu"], k["fv"] = k["fu"] * sx, k["fv"] * sy
    k["u0"], k["v0"] = (k["u0"] + 0.5) * sx - 0.5, (k["v0"] + 0.5) * sy - 0.5
    out = dict(cal)
    out["intrinsics"], out["image_size"] = k, [nw, nh]
    return out


def calibration_consistent(a: Mapping[str, Any], b: Mapping[str, Any], *, px: float = 2.0, rel_f: float = 0.01,
                           rot: float = 1e-3, trans: float = 0.02) -> bool:
    """Same camera (model, pose, intrinsics after scaling b to a's image size, within tolerances)?"""
    if a.get("model", "cylindrical") != b.get("model", "cylindrical"):
        return False
    W, H = a["image_size"]
    bw, bh = b["image_size"]
    if abs(W / float(H) - bw / float(bh)) > 0.01 * (W / float(H)):
        return False
    bs = scale_calibration(b, a["image_size"])
    ka, kb = a["intrinsics"], bs["intrinsics"]
    if any(abs(ka[k] - kb[k]) > rel_f * abs(ka[k]) for k in ("fu", "fv")):
        return False
    if any(abs(ka[k] - kb[k]) > px for k in ("u0", "v0")):
        return False
    if abs(float(ka.get("cut_angle") or 0.0) - float(kb.get("cut_angle") or 0.0)) > 1e-3:
        return False
    if any(abs(a["R"][i][j] - b["R"][i][j]) > rot for i in range(3) for j in range(3)):
        return False
    return all(abs(x - y) <= trans for x, y in zip(a["t"], b["t"], strict=True))


# ---------------------------------------------------------------------------------------------------------------
# projection + sanity check (stdlib; mirrors backend/gtdebug_backend/geometry.py make_projector)
# ---------------------------------------------------------------------------------------------------------------


def _deformed_uv(x: float, y: float, z: float, fu: float, fv: float, u0: float, v0: float,
                 cut: float) -> tuple[float, float]:
    """Deformed cylinder (xtorch/src/xtorch/camera_models/deformed_cylinder.py:89-181,184-281; identical to
    backend geometry.deformed_uv)."""
    r = max(math.hypot(x, z), 1e-6)
    alpha = math.atan2(y, r)
    if abs(alpha) <= cut:
        return u0 + fu * math.atan2(x, z), v0 + fv * y / r
    ch = math.tan(cut)
    delta = math.asin(max(-1.0, min(1.0, ch * math.cos(alpha))))
    beta, shift = (alpha + delta, -ch) if alpha < -cut else (alpha - delta, ch)
    sin_phi, cos_phi = -x / r, z / r
    sx, sy, sz = -math.cos(beta) * sin_phi, math.sin(beta), math.cos(beta) * cos_phi
    rd = max(math.hypot(sx, sy), 1e-6)
    f = math.atan2(rd, sz) / rd
    u = u0 + sx * f * fu
    w = ((u - u0) / fu) * 0.6366197723675814
    return u, (v0 + shift * fv) + sy * f * (1.0 - 0.329594 * w * w) * fv


def make_projector(cam: Mapping[str, Any]) -> Callable[[float, float, float], tuple[float, float, float]]:
    """f(x, y, z) vehicle -> (u, v, z_cam) with pc = R^T (p - t) (schemas/README.md camera model)."""
    R, t, k = cam["R"], cam["t"], cam["intrinsics"]
    fu, fv, u0, v0 = float(k["fu"]), float(k["fv"]), float(k["u0"]), float(k["v0"])
    cut = float(k.get("cut_angle") or 0.0)

    def proj(x: float, y: float, z: float) -> tuple[float, float, float]:
        dx, dy, dz = x - t[0], y - t[1], z - t[2]
        cx = R[0][0] * dx + R[1][0] * dy + R[2][0] * dz
        cy = R[0][1] * dx + R[1][1] * dy + R[2][1] * dz
        cz = R[0][2] * dx + R[1][2] * dy + R[2][2] * dz
        if cut > 0.0:
            u, v = _deformed_uv(cx, cy, cz, fu, fv, u0, v0, cut)
        else:
            r = max(math.hypot(cx, cz), 1e-6)
            u, v = u0 + fu * math.atan2(cx, cz), v0 + fv * cy / r
        return u, v, cz

    return proj


def _in_azimuth(cam: Mapping[str, Any], p: Sequence[float]) -> bool:
    """z_cam > 0.5 and the azimuth inside the horizontal field the intrinsics describe (u in [0, W) for the
    cylinder: u is linear in the azimuth atan2(x, z))."""
    R, t, k = cam["R"], cam["t"], cam["intrinsics"]
    dx, dy, dz = p[0] - t[0], p[1] - t[1], p[2] - t[2]
    cx = R[0][0] * dx + R[1][0] * dy + R[2][0] * dz
    cz = R[0][2] * dx + R[1][2] * dy + R[2][2] * dz
    if cz <= MIN_DEPTH:
        return False
    u = k["u0"] + k["fu"] * math.atan2(cx, cz)
    return 0.0 <= u < cam["image_size"][0]


def projection_check(cam: Mapping[str, Any], gt: Iterable[Mapping[str, Any]],
                     points: Sequence[Sequence[float]] | None = None) -> dict:
    """GT boxes (and radar points) projected with the written calibration.

    ``front`` = boxes in front of the camera inside its horizontal field (z_cam > 0.5, azimuth within the intrinsics'
    u range); ``inside`` = of those, the box's vertical extent (centre column, bottom..top) overlaps the image rows.
    A wrong pitch / height / v0 / axis convention puts boxes above or below the image. ``flag``: ``suspect`` when
    ``inside / front < 0.5`` with at least 3 boxes in front, ``few`` below 3, else ``ok``. Points: same with the
    point itself (reported, not flagged: radar clutter).
    """
    f = make_projector(cam)
    W, H = cam["image_size"]
    front = inside = 0
    for g in gt:
        if g.get("ignore"):
            continue
        c = g.get("center")
        if not c or len(c) < 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in c[:3]):
            continue
        if not _in_azimuth(cam, c):
            continue
        front += 1
        h = float((g.get("size") or [0.0, 0.0, 0.0])[2] or 0.0)
        u, v_bot, _ = f(c[0], c[1], c[2] - h / 2.0)
        _, v_top, _ = f(c[0], c[1], c[2] + h / 2.0)
        lo, hi = min(v_bot, v_top), max(v_bot, v_top)
        if 0.0 <= u < W and hi >= 0.0 and lo < H:
            inside += 1
    out: dict[str, Any] = {"gt_front": front, "gt_inside": inside,
                           "gt_inside_frac": round(inside / front, 3) if front else None}
    if points:
        stride = max(1, math.ceil(len(points) / MAX_CHECK_POINTS))
        pf = pi = 0
        for p in points[::stride]:
            if len(p) < 3 or not all(math.isfinite(float(v)) for v in p[:3]) or not _in_azimuth(cam, p):
                continue
            pf += 1
            u, v, _ = f(float(p[0]), float(p[1]), float(p[2]))
            if 0.0 <= u < W and 0.0 <= v < H:
                pi += 1
        out.update({"points_front": pf, "points_inside": pi,
                    "points_inside_frac": round(pi / pf, 3) if pf else None, "points_stride": stride})
    out["flag"] = ("few" if front < MIN_CHECK_BOXES else
                   "suspect" if inside / front < SUSPECT_INSIDE_FRAC else "ok")
    return out


# ---------------------------------------------------------------------------------------------------------------
# pixels: layout / colour detection (pure), conversion (torch or nested lists)
# ---------------------------------------------------------------------------------------------------------------


def _is_torch(x: Any) -> bool:
    return hasattr(x, "permute") and hasattr(x, "dim") and hasattr(x, "dtype")


def _shape(x: Any) -> tuple[int, ...]:
    if hasattr(x, "shape"):
        return tuple(int(s) for s in x.shape)
    s: list[int] = []
    while isinstance(x, (list, tuple)):
        s.append(len(x))
        x = x[0] if x else None
    return tuple(s)


def image_layout(shape: Sequence[int], planar: str = "i420") -> dict:
    """{"layout": CHW | HWC | I420 | NV12 | GRAY, "width", "height"} of one image (no B / N axes).

    3 channels: CHW when the first axis is 3 (torch convention, also when ambiguous), HWC when only the last is.
    1 channel ([1, R, W], [R, W, 1] or [R, W]): YUV420 single channel (``planar`` = i420 | nv12) when R is divisible
    by 3 and even after 2/3, else grayscale.
    """
    shape = tuple(int(s) for s in shape)
    if len(shape) == 3 and shape[0] == 3:
        return {"layout": "CHW", "height": shape[1], "width": shape[2]}
    if len(shape) == 3 and shape[2] == 3:
        return {"layout": "HWC", "height": shape[0], "width": shape[1]}
    if len(shape) == 3 and shape[0] == 1:
        rows, w = shape[1], shape[2]
    elif len(shape) == 3 and shape[2] == 1:
        rows, w = shape[0], shape[1]
    elif len(shape) == 2:
        rows, w = shape
    else:
        raise CameraExportError(f"unsupported image shape {list(shape)} (expected CHW / HWC with 3 channels or a "
                                f"single-channel YUV420 plane)")
    if rows % 3 == 0 and (2 * rows // 3) % 2 == 0 and w % 2 == 0:
        return {"layout": planar.upper(), "height": 2 * rows // 3, "width": w, "channels_last": len(shape) == 3
                and shape[2] == 1 and shape[0] != 1}
    return {"layout": "GRAY", "height": rows, "width": w, "channels_last": len(shape) == 3 and shape[2] == 1}


def color_info(input_id: str, layout: str, is_float: bool, max_value: float,
               hint: Mapping[str, Any] | None = None) -> dict:
    """{"color": rgb | yuv444 | gray, "bit_depth", "msb_shift"} of a camera tensor.

    - ``*_qc`` / NV12: YUV420 P010, 10 bit MSB-aligned in uint16 (image.py:429-438) -> shift right by 6.
    - other single-channel YUV420 (I420): 10 bit when values exceed 255 (YUV420Image10BitI420Template) else 8.
    - 3 channels: ``*yuv444*`` ids YUV444 10 bit (image.py:469-477; 8 bit for an integer tensor <= 255); a float
      tensor takes the model's adapter type (``torch_glue.detect_image_type``) when known; else RGB 8 bit (uint8
      RGB of the loomy loaders, loomy/config/input.py:47-51).
    """
    iid = str(input_id).lower()
    if layout == "NV12":
        return {"color": "yuv444", "bit_depth": 10, "msb_shift": 6 if max_value > 1023 else 0}
    if layout == "I420":
        return {"color": "yuv444", "bit_depth": 10 if max_value > 255 else 8, "msb_shift": 0}
    if layout == "GRAY":
        return {"color": "gray", "bit_depth": 10 if max_value > 255 else 8, "msb_shift": 0}
    if "yuv444" in iid:
        return {"color": "yuv444", "bit_depth": 10 if (is_float or max_value > 255) else 8, "msb_shift": 0}
    if is_float and hint and hint.get("color") in ("rgb", "yuv444"):
        return {"color": hint["color"], "bit_depth": int(hint.get("bit_depth") or 8), "msb_shift": 0}
    return {"color": "rgb", "bit_depth": 8, "msb_shift": 0}


@dataclass
class Rgb8:
    """8-bit RGB image: ``chw`` uint8 torch tensor (cpu) or ``hwc`` bytes."""

    width: int
    height: int
    hwc: bytes | None = None
    chw: Any = None
    conversion: str = ""

    def hwc_bytes(self) -> bytes:
        if self.hwc is None:
            self.hwc = self.chw.permute(1, 2, 0).contiguous().numpy().tobytes()
        return self.hwc


# ---- nested-list path (tests / no torch) --------------------------------------------------------------------------

def _bt601(y: float, u: float, v: float) -> tuple[float, float, float]:
    """BT.601 full range, as the torch_glue.to_rgb8 fallback."""
    return (y + 1.402 * (v - 128.0), y - 0.344136 * (u - 128.0) - 0.714136 * (v - 128.0), y + 1.772 * (u - 128.0))


def _list_planes(img: Any, lay: dict, col: dict) -> tuple[list, list, list]:
    """Three float planes [H][W] in the colour space ``col`` (8-bit range)."""
    L, H, W = lay["layout"], lay["height"], lay["width"]
    if L == "CHW":
        planes = [[[float(v) for v in row] for row in img[c]] for c in range(3)]
    elif L == "HWC":
        planes = [[[float(img[y][x][c]) for x in range(W)] for y in range(H)] for c in range(3)]
    else:
        rows = img[0] if (len(_shape(img)) == 3 and not lay.get("channels_last")) else img
        rows = [[float(v[0] if isinstance(v, (list, tuple)) else v) for v in r] for r in rows]
        if col["msb_shift"]:
            rows = [[v / 2 ** col["msb_shift"] for v in r] for r in rows]
        if L == "GRAY":
            planes = [rows, rows, rows]
        else:
            ys = rows[:H]
            uv = rows[H:H + H // 2]
            if L == "I420":   # |U|V| side by side (image_conversion.py:87-123)
                us = [r[:W // 2] for r in uv]
                vs = [r[W // 2:] for r in uv]
            else:             # NV12: U V interleaved
                us = [r[0::2] for r in uv]
                vs = [r[1::2] for r in uv]
            up = [[us[y // 2][x // 2] for x in range(W)] for y in range(H)]
            vp = [[vs[y // 2][x // 2] for x in range(W)] for y in range(H)]
            planes = [ys, up, vp]
    scale = 2 ** (col["bit_depth"] - 8)
    if scale != 1:
        planes = [[[v / scale for v in r] for r in p] for p in planes]
    return planes[0], planes[1], planes[2]


def _list_resize(plane: list, nw: int, nh: int) -> list:
    """Box (area) downscale of one plane (torch path: F.interpolate(mode="area"))."""
    h0, w0 = len(plane), len(plane[0])
    if (nw, nh) == (w0, h0):
        return plane
    out = []
    for j in range(nh):
        y0, y1 = j * h0 / nh, (j + 1) * h0 / nh
        row = []
        for i in range(nw):
            x0, x1 = i * w0 / nw, (i + 1) * w0 / nw
            acc = area = 0.0
            for y in range(int(y0), min(h0, math.ceil(y1))):
                wy = min(y + 1, y1) - max(y, y0)
                for x in range(int(x0), min(w0, math.ceil(x1))):
                    wx = min(x + 1, x1) - max(x, x0)
                    acc += plane[y][x] * wx * wy
                    area += wx * wy
            row.append(acc / area if area else 0.0)
        out.append(row)
    return out


def to_rgb8_lists(img: Any, lay: dict, col: dict, out_wh: tuple[int, int]) -> Rgb8:
    a, b, c = _list_planes(img, lay, col)
    if col["color"] == "yuv444":
        H, W = len(a), len(a[0])
        rgb = [[[0.0] * W for _ in range(H)] for _ in range(3)]
        for y in range(H):
            for x in range(W):
                r, g, bl = _bt601(a[y][x], b[y][x], c[y][x])
                rgb[0][y][x], rgb[1][y][x], rgb[2][y][x] = r, g, bl
        conv = f"BT.601 full range ({col['bit_depth']} bit, list path)"
    else:
        rgb = [a, b, c]
        conv = "rgb8 passthrough" if col["color"] == "rgb" else "gray -> rgb"
    nw, nh = out_wh
    rgb = [_list_resize(p, nw, nh) for p in rgb]
    out = bytearray()
    for y in range(nh):
        for x in range(nw):
            for ch in range(3):
                out.append(max(0, min(255, round(rgb[ch][y][x]))))
    return Rgb8(nw, nh, hwc=bytes(out), conversion=conv)


# ---- torch path (model environment) ------------------------------------------------------------------------------

def to_rgb8_torch(img: Any, lay: dict, col: dict, out_wh: tuple[int, int]) -> Rgb8:
    import torch
    import torch.nn.functional as F

    from .patches.torch_glue import to_rgb8

    L, H, W = lay["layout"], lay["height"], lay["width"]
    x = img.detach()
    if L == "CHW":
        x3 = x.float()
    elif L == "HWC":
        x3 = x.permute(2, 0, 1).float()
    else:
        rows = (x[..., 0] if lay.get("channels_last") else x[0]) if x.dim() == 3 else x
        rows = rows.float()
        if col["msb_shift"]:
            rows = rows / float(2 ** col["msb_shift"])
        if L == "GRAY":
            x3 = rows[None].expand(3, -1, -1)
        else:
            y, uv = rows[:H], rows[H:H + H // 2]
            if L == "I420":
                u, v = uv[:, :W // 2], uv[:, W // 2:]
            else:
                u, v = uv[:, 0::2], uv[:, 1::2]
            u = u.repeat_interleave(2, 0).repeat_interleave(2, 1)[:H, :W]
            v = v.repeat_interleave(2, 0).repeat_interleave(2, 1)[:H, :W]
            x3 = torch.stack([y, u, v])
    if col["color"] == "gray":
        rgb, conv = (x3 / float(2 ** (col["bit_depth"] - 8))).clamp(0, 255), "gray -> rgb"
    else:
        rgb, conv = to_rgb8(x3, {"color": col["color"], "bit_depth": col["bit_depth"]})
    nw, nh = out_wh
    if (nw, nh) != (W, H):
        rgb = F.interpolate(rgb[None].float(), size=(nh, nw), mode="area")[0]
    chw = rgb.round().clamp(0, 255).to(torch.uint8).cpu().contiguous()
    return Rgb8(nw, nh, chw=chw, conversion=conv)


def to_rgb8(img: Any, input_id: str, out_max_px: int, hint: Mapping[str, Any] | None = None) -> tuple[Rgb8, dict, dict]:
    """(RGB8 image, layout, colour) of one camera view tensor / nested list."""
    planar = "nv12" if str(input_id).lower().endswith("_qc") else "i420"
    lay = image_layout(_shape(img), planar)
    if _is_torch(img):
        is_float = bool(img.dtype.is_floating_point)
        mx = float(img.max()) if img.numel() else 0.0
    else:
        flat = _flat(img)
        is_float = any(isinstance(v, float) for v in flat[:64])
        mx = max(flat) if flat else 0.0
    col = color_info(input_id, lay["layout"], is_float, mx, hint)
    out_wh = stored_size(lay["width"], lay["height"], out_max_px)
    rgb = to_rgb8_torch(img, lay, col, out_wh) if _is_torch(img) else to_rgb8_lists(img, lay, col, out_wh)
    return rgb, lay, col


def _flat(x: Any) -> list[float]:
    if isinstance(x, (list, tuple)):
        out: list[float] = []
        for v in x:
            out.extend(_flat(v))
        return out
    return [float(x)]


# ---------------------------------------------------------------------------------------------------------------
# encoders
# ---------------------------------------------------------------------------------------------------------------

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png(img: Rgb8, level: int = 6) -> bytes:
    """Stdlib PNG (8-bit RGB, filter 0), as backend/gtdebug_backend/writer.py encode_png_rgb."""
    hwc = img.hwc_bytes()
    stride = img.width * 3
    raw = b"".join(b"\x00" + hwc[y * stride:(y + 1) * stride] for y in range(img.height))
    ihdr = struct.pack(">IIBBBBB", img.width, img.height, 8, 2, 0, 0, 0)
    return _PNG_SIG + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", zlib.compress(raw, level)) + \
        _png_chunk(b"IEND", b"")


def _torchvision_jpeg(quality: int) -> Callable[[Rgb8], bytes] | None:
    try:
        from torchvision.io import encode_jpeg  # pyrefly: ignore[missing-import]  (model environment)
    except Exception:
        return None

    def enc(img: Rgb8) -> bytes:
        import torch

        chw = img.chw
        if chw is None:
            chw = torch.frombuffer(bytearray(img.hwc_bytes()), dtype=torch.uint8).reshape(
                img.height, img.width, 3).permute(2, 0, 1).contiguous()
        return bytes(encode_jpeg(chw, quality=quality).numpy().tobytes())

    return enc


def _pil_jpeg(quality: int) -> Callable[[Rgb8], bytes] | None:
    try:
        from PIL import Image  # pyrefly: ignore[missing-import]  (optional)
    except Exception:
        return None

    def enc(img: Rgb8) -> bytes:
        buf = io.BytesIO()
        Image.frombytes("RGB", (img.width, img.height), img.hwc_bytes()).save(buf, "JPEG", quality=quality)
        return buf.getvalue()

    return enc


def pick_encoder(fmt: str, quality: int = DEFAULT_JPEG_QUALITY,
                 jpeg_factories: Sequence[tuple[str, Callable[[int], Any]]] | None = None
                 ) -> tuple[str, str, Callable[[Rgb8], bytes], str | None]:
    """(extension, encoder name, encode fn, note). ``auto`` / ``jpeg``: torchvision.io.encode_jpeg, then PIL, then
    PNG (with a note when JPEG was requested explicitly)."""
    if fmt not in IMAGE_FORMATS:
        raise CameraExportError(f"unknown image format {fmt!r}")
    if fmt in ("auto", "jpeg"):
        factories = jpeg_factories if jpeg_factories is not None else (
            ("torchvision.io.encode_jpeg", _torchvision_jpeg), ("PIL", _pil_jpeg))
        for name, fac in factories:
            enc = fac(quality)
            if enc is not None:
                return "jpeg", name, enc, None
        note = "--image-format jpeg: no JPEG encoder (torchvision / PIL) importable; wrote PNG" if fmt == "jpeg" \
            else None
        return "png", "stdlib png", encode_png, note
    return "png", "stdlib png", encode_png, None


# ---------------------------------------------------------------------------------------------------------------
# batch -> camera views
# ---------------------------------------------------------------------------------------------------------------


def _entry_value(entry: Any, name: str) -> Any:
    if not hasattr(entry, "items"):
        return None
    return next((v for k, v in entry.items() if str(getattr(k, "name", k)).upper() == name), None)


def _is_multiview(data: Any) -> bool:
    return all(hasattr(data, f) for f in ("images", "intrinsic_params", "extrinsics", "camera_types"))


def _tolist(x: Any) -> Any:
    if _is_torch(x):
        return x.detach().float().cpu().tolist()
    return x


def _index(x: Any, *idx: int) -> Any:
    for i in idx:
        x = x[i]
    return x


def _flat_floats(x: Any) -> list[float]:
    return _flat(_tolist(x))


def _valid0(entry: Any, b: int = 0) -> bool:
    """VALID of batch element ``b`` (element 0 of any inner lists)."""
    v = _entry_value(entry, "VALID")
    if v is None:
        return True
    v = _tolist(v)
    first = True
    while isinstance(v, (list, tuple)):
        if not v:
            return True
        v = v[b] if first and b < len(v) else v[0]
        first = False
    return bool(v)


@dataclass
class CameraView:
    """One camera view of one frame: calibration for the stored image + the encoded image."""

    id: str
    input_id: str
    view: int
    camera: dict           # frame camera record without "image"
    data: bytes | None     # encoded image
    ext: str
    conversion: str = ""
    layout: str = ""
    color: dict = field(default_factory=dict)


def batch_camera_views(batch: Mapping[Any, Any], opts: CameraOptions, encode: Callable[[Rgb8], bytes], ext: str,
                       add_note: Callable[[str], Any], noted: set[str], hint: Mapping[str, Any] | None = None,
                       b: int = 0) -> list[CameraView]:
    """Every camera view of batch element ``b`` (keys whose DATA is a MultiViewFrameData-like object)."""
    out: list[CameraView] = []
    for key, entry in batch.items():
        data = _entry_value(entry, "DATA")
        if data is None or not _is_multiview(data):
            continue
        input_id = str(getattr(key, "value", key))
        if not _valid0(entry, b):
            if f"invalid:{input_id}" not in noted:
                noted.add(f"invalid:{input_id}")
                add_note(f"cameras: {input_id}: sample marked invalid (dummy calibration) in at least one frame; "
                         f"not exported for those frames")
            continue
        images = data.images
        n_views = _shape(images)[1] if len(_shape(images)) >= 5 else 1
        for n in range(n_views):
            img = _index(images, b, n) if len(_shape(images)) >= 5 else _index(images, b)
            shp = _shape(img)
            cid = view_id(input_id, n, n_views)
            try:
                lay0 = image_layout(shp, "nv12" if input_id.lower().endswith("_qc") else "i420")
                native = (lay0["width"], lay0["height"])
                cal = calibration(_flat_floats(_index(data.intrinsic_params, b, n)),
                                  _rows4(_flat_floats(_index(data.extrinsics, b, n))),
                                  _flat_floats(_index(data.camera_types, b, n))[0], native)
            except CameraExportError as e:
                if f"err:{cid}" not in noted:
                    noted.add(f"err:{cid}")
                    add_note(f"cameras: {cid} ({input_id}[{n}]): {e}; not exported")
                continue
            if is_dummy_calibration(cal):
                if f"dummy:{cid}" not in noted:
                    noted.add(f"dummy:{cid}")
                    add_note(f"cameras: {cid}: dummy calibration (missing view) in at least one frame; skipped there")
                continue
            if lay0["layout"] == "NV12" and f"nv12:{cid}" not in noted:
                noted.add(f"nv12:{cid}")
                add_note(f"cameras: {cid}: YUV420 QC (NV12) input; the loader scales the intrinsics with the NV12 "
                         f"tensor height (1.5 H, multiview_loader.py:332) - check the projection (EXPLAIN_VALIDATION C4)")
            rgb, lay, col = to_rgb8(img, input_id, opts.max_px, hint)
            stored = (rgb.width, rgb.height)
            cam = scale_calibration(cal, stored) if stored != native else dict(cal)
            cam.update({"id": cid, "input_id": input_id, "view": n, "native_size": list(native),
                        "image_scale": [round(stored[0] / native[0], 6), round(stored[1] / native[1], 6)],
                        "extrinsics_source": "batch MultiViewFrameData (loader-adjusted intrinsics)"})
            out.append(CameraView(cid, input_id, n, cam, encode(rgb), ext, rgb.conversion, lay["layout"], col))
    return out


def _rows4(flat: list[float]) -> list[list[float]]:
    if len(flat) not in (12, 16):
        raise CameraExportError(f"extrinsics: expected 12 or 16 values, got {len(flat)}")
    return [flat[i * 4:(i + 1) * 4] for i in range(len(flat) // 4)]


# ---------------------------------------------------------------------------------------------------------------
# merge into frame cameras, write, account
# ---------------------------------------------------------------------------------------------------------------


def merge_cameras(views: Sequence[CameraView], model_cameras: Sequence[Mapping[str, Any]] | None = None
                  ) -> tuple[list[dict], dict[str, tuple[bytes, str]], dict[str, dict]]:
    """(frame cameras, pending images {camera id: (bytes, ext)}, links {model camera id: info}).

    Model cameras (model capture; ids ``<input id>_<view>``, the C axis of the camera tensors) come first, unchanged
    except for ``image`` (filled by :func:`attach_images`) and ``image_view`` (the batch view whose image it is: same
    input id and view index, same aspect ratio; the model's calibration is in its own image_size pixels, the frontend
    scales the image to it). The batch view is listed as its own camera after the model cameras unless its
    calibration is consistent with the model camera (then it would only duplicate it).
    """
    by_key = {f"{v.input_id}_{v.view}": v for v in views}
    cams: list[dict] = []
    links: dict[str, dict] = {}
    covered: set[str] = set()
    for mc in model_cameras or []:
        c = dict(mc)
        c["image"] = None
        v = by_key.get(str(mc.get("id")))
        if v is not None and v.data is not None and mc.get("image_size"):
            W, H = mc["image_size"]
            w, h = v.camera["image_size"]
            if abs(W / float(H) - w / float(h)) <= 0.01 * (W / float(H)):
                c["image_view"] = v.id
                same = all(k in mc for k in ("R", "t", "intrinsics")) and calibration_consistent(mc, v.camera)
                links[str(mc["id"])] = {"view": v.id, "calibration_consistent": same}
                if same:
                    covered.add(v.id)
            else:
                links[str(mc["id"])] = {"view": v.id, "calibration_consistent": False,
                                        "skipped": f"aspect {w}x{h} vs model {W}x{H}"}
        cams.append(c)
    pending: dict[str, tuple[bytes, str]] = {}
    for v in views:
        if v.data is not None:
            pending[v.id] = (v.data, v.ext)
        if v.id in covered:
            continue
        c = dict(v.camera)
        c["image"] = None
        cams.append(c)
    return cams, pending, links


def attach_images(writer: Any, seq_id: str, index: int, cameras: Sequence[Mapping[str, Any]],
                  pending: Mapping[str, tuple[bytes, str]]) -> tuple[list[dict], int]:
    """Write the pending images and fill ``image`` (own id or ``image_view``). Returns (cameras, bytes written)."""
    rel: dict[str, str] = {}
    nbytes = 0
    for cid, (data, ext) in pending.items():
        rel[cid] = writer.write_image_bytes(seq_id, index, cid, data, ext)
        nbytes += len(data)
    out = []
    for c in cameras:
        c = dict(c)
        c["image"] = rel.get(str(c.get("id"))) or rel.get(str(c.get("image_view") or "")) or None
        out.append(c)
    return out, nbytes


def image_sink(writer: Any, exporter: CameraExporter | None) -> Callable[..., Any]:
    """``writer.write_frame`` that first writes the frame's pending camera images (``PENDING_KEY``); background
    frames of the flight recorder get no images (``image`` null)."""

    def sink(seq_id: str, index: int, *, timestamp_ns: int, frame: Mapping[str, Any], tensors: Any = None) -> dict:
        fr = dict(frame)
        pending = fr.pop(PENDING_KEY, None) or {}
        if (fr.get("recorder") or {}).get("level") == "background":
            pending = {}
        if pending or fr.get("cameras"):
            fr["cameras"], nbytes = attach_images(writer, seq_id, index, fr.get("cameras") or [], pending)
            if exporter is not None and pending:
                exporter.account(nbytes, len(pending))
        return writer.write_frame(seq_id, index, timestamp_ns=timestamp_ns, frame=fr, tensors=tensors)

    return sink


class CameraExporter:
    """Per-run state: encoder choice, notes, manifest descriptors, bytes and projection statistics."""

    def __init__(self, opts: CameraOptions, add_note: Callable[[str], Any], hint: Mapping[str, Any] | None = None,
                 jpeg_factories: Sequence[tuple[str, Callable[[int], Any]]] | None = None) -> None:
        self.opts = opts
        self.add_note = add_note
        self.hint = dict(hint) if hint else None
        self.ext, self.encoder_name, self.encode, note = pick_encoder(opts.fmt, opts.jpeg_quality, jpeg_factories)
        if note:
            add_note(note)
        self.noted: set[str] = set()
        self.views: dict[str, dict] = {}
        self.conversions: dict[str, str] = {}
        self.frames = 0
        self.images = 0
        self.bytes = 0
        self.max_frame_bytes = 0
        self.check: dict[str, dict] = {}
        self.links: dict[str, dict] = {}

    def extract(self, batch: Mapping[Any, Any], b: int = 0) -> list[CameraView]:
        if not self.opts.enabled:
            return []
        views = batch_camera_views(batch, self.opts, self.encode, self.ext, self.add_note, self.noted, self.hint, b=b)
        self.adopt(views)
        return views

    def adopt(self, views: Sequence[CameraView]) -> None:
        """Register views extracted by another exporter (model capture: one decode per frame for all tasks)."""
        for v in views:
            c = v.camera
            self.views.setdefault(v.id, {"id": v.id, "model": c["model"], "image_size": c["image_size"],
                                         "native_size": c["native_size"], "input_id": v.input_id, "view": v.view,
                                         "layout": v.layout, "color": v.color})
            self.conversions[v.id] = v.conversion

    def frame(self, views: Sequence[CameraView], gt: Sequence[Mapping[str, Any]],
              points: Mapping[str, Sequence[Sequence[float]]] | None = None,
              model_cameras: Sequence[Mapping[str, Any]] | None = None) -> tuple[list[dict], dict, dict]:
        """(frame cameras, pending images, capture_checks.cameras) for one frame (and task)."""
        cams, pending, links = merge_cameras(views, model_cameras)
        for k, v in links.items():
            self.links.setdefault(k, v)
        radar = None
        for rows in (points or {}).values():
            radar = (radar or []) + [r[:3] for r in rows]
        checks: dict[str, dict] = {}
        for c in cams:
            if not c.get("intrinsics") or c.get("model", "cylindrical") not in SUPPORTED_MODELS:
                continue
            if c.get("image") is None and c.get("image_view") is None and str(c.get("id")) not in pending:
                continue
            res = projection_check(c, gt, radar)
            checks[str(c["id"])] = res
            agg = self.check.setdefault(str(c["id"]), {"frames": 0, "gt_front": 0, "gt_inside": 0,
                                                        "suspect_frames": 0, "points_front": 0, "points_inside": 0})
            agg["frames"] += 1
            agg["gt_front"] += res["gt_front"]
            agg["gt_inside"] += res["gt_inside"]
            agg["suspect_frames"] += res["flag"] == "suspect"
            agg["points_front"] += res.get("points_front", 0)
            agg["points_inside"] += res.get("points_inside", 0)
        return cams, pending, checks

    def account(self, nbytes: int, nimages: int) -> None:
        self.frames += 1
        self.images += nimages
        self.bytes += nbytes
        self.max_frame_bytes = max(self.max_frame_bytes, nbytes)

    def summary(self) -> dict:
        out = {}
        for cid, a in self.check.items():
            frac = a["gt_inside"] / a["gt_front"] if a["gt_front"] else None
            flag = ("few" if a["gt_front"] < MIN_CHECK_BOXES else
                    "suspect" if frac is not None and frac < SUSPECT_INSIDE_FRAC else "ok")
            out[cid] = {**a, "gt_inside_frac": round(frac, 3) if frac is not None else None,
                        "points_inside_frac": (round(a["points_inside"] / a["points_front"], 3)
                                               if a["points_front"] else None), "flag": flag}
        return out

    def manifest(self) -> dict:
        return {"options": self.opts.manifest(), "format": self.ext, "encoder": self.encoder_name,
                "views": list(self.views.values()), "rgb_conversion": dict(self.conversions),
                "frames_with_images": self.frames, "images": self.images, "bytes": self.bytes,
                "bytes_per_frame_mean": round(self.bytes / self.frames) if self.frames else 0,
                "bytes_per_frame_max": self.max_frame_bytes, "model_camera_links": dict(self.links),
                "projection_check": self.summary()}

    def finish_notes(self) -> None:
        if not self.opts.enabled:
            self.add_note("camera images: off (--no-images)")
            return
        mb = self.bytes / self.frames / 1e6 if self.frames else 0.0
        self.add_note(f"camera images: {self.images} images in {self.frames} frames ({self.ext} via "
                      f"{self.encoder_name}, max {self.opts.max_px or 'native'} px, {mb:.2f} MB/frame mean, "
                      f"{self.max_frame_bytes / 1e6:.2f} MB max); views {sorted(self.views)}")
        for cid, s in self.summary().items():
            pct = f"{100.0 * s['gt_inside_frac']:.0f}%" if s["gt_inside_frac"] is not None else "n/a"
            msg = (f"camera projection check {cid}: {pct} of {s['gt_front']} GT boxes in its field land in the "
                   f"image ({s['frames']} frames)")
            if s["flag"] == "suspect":
                msg = "WARNING " + msg + " - calibration looks wrong (EXPLAIN_VALIDATION.md C3)"
            self.add_note(msg)


def sensor_specs(views: Iterable[Mapping[str, Any]]) -> list[dict]:
    """``manifest.model.sensors`` camera entries (they reference ``model.cameras``)."""
    return [{"id": v["id"], "kind": "camera", "frame": "vehicle", "camera_id": v["id"], "fields": [],
             "source": f"InputDataId {v.get('input_id')}[{v.get('view')}]"} for v in views]


def manifest_cameras(views: Iterable[Mapping[str, Any]]) -> list[dict]:
    """``manifest.model.cameras`` for a bundle without a model (as adapters/loomy_direct/export.py)."""
    return [{"id": v["id"], "model": v["model"], "image_size": v["image_size"], "native_size": v.get("native_size"),
             "input_id": v.get("input_id"), "view": v.get("view")} for v in views]


__all__ = ["PENDING_KEY", "CameraExportError", "CameraExporter", "CameraOptions", "CameraView", "Rgb8", "add_cli",
           "attach_images", "batch_camera_views", "calibration", "calibration_consistent", "color_info", "encode_png",
           "image_layout", "image_sink", "is_dummy_calibration", "make_projector", "manifest_cameras",
           "merge_cameras", "options_from_args", "pick_encoder", "projection_check", "scale_calibration",
           "sensor_specs", "stored_size", "to_rgb8", "view_id"]
