"""State extraction: dataset-derived scene/frame/object/track state and structured predictions (brief §3-§5).

Raw measurable quantities only (continuous, units in names); buckets/cohorts are derived at query time.
Geometry reuses the core backend (`geometry.make_projector` = the model's cylindrical camera model,
`box_corners_3d`, `point_in_box_bev`, `wrap_angle`).
"""
from __future__ import annotations

import json
import math
from array import array
from collections import Counter
from typing import Sequence

from ..geometry import box_corners_3d, make_projector, point_in_box_bev, wrap_angle
from ..sensors import vec
from . import EXTRACTOR_VERSION
from .domain import ExtractionParams, SensorPoints, SourceBundle
from .schema import camera_groups, sanitize

DEG = 180.0 / math.pi
RCS_FIELDS = ("rcs", "rcs_dbsm")
VR_GROUND_FIELDS = ("radial_velocity_over_ground", "vr_over_ground", "vr_ground", "radial_velocity_ground")


def _r(x, nd=4):
    return None if x is None else round(float(x), nd)


# ---------------------------------------------------------------- ego motion


def _pose_parts(T):
    """(x, y, z, yaw, pitch, roll) of a 4x4 world_from_ego pose (ZYX Euler), or None."""
    if not T or len(T) < 3:
        return None
    try:
        x, y, z = float(T[0][3]), float(T[1][3]), float(T[2][3])
        yaw = math.atan2(T[1][0], T[0][0])
        pitch = math.asin(max(-1.0, min(1.0, -T[2][0])))
        roll = math.atan2(T[2][1], T[2][2])
    except (TypeError, IndexError, ValueError):
        return None
    return x, y, z, yaw, pitch, roll


def _deriv(v: Sequence, t: Sequence[float], i: int, wrap: bool = False):
    n = len(v)
    if v[i] is None:
        return None
    lo = i - 1 if i > 0 and v[i - 1] is not None else i
    hi = i + 1 if i < n - 1 and v[i + 1] is not None else i
    if lo == hi:
        return None
    dt = t[hi] - t[lo]
    if dt <= 0:
        return None
    d = v[hi] - v[lo]
    if wrap:
        d = wrap_angle(d)
    return d / dt


def ego_kinematics(times_s: list[float], poses: list) -> list[dict]:
    parts = [_pose_parts(T) for T in poses]
    n = len(times_s)
    col = lambda k: [p[k] if p else None for p in parts]  # noqa: E731
    xs, ys, yaws, pitches, rolls = col(0), col(1), col(3), col(4), col(5)
    vx = [_deriv(xs, times_s, i) for i in range(n)]
    vy = [_deriv(ys, times_s, i) for i in range(n)]
    speed = [math.hypot(a, b) if a is not None and b is not None else None for a, b in zip(vx, vy)]
    accel = [_deriv(speed, times_s, i) for i in range(n)]
    jerk = [_deriv(accel, times_s, i) for i in range(n)]
    out = []
    for i in range(n):
        yr = _deriv(yaws, times_s, i, wrap=True)
        p = parts[i]
        out.append({
            "ego_x_m": _r(p[0]) if p else None, "ego_y_m": _r(p[1]) if p else None, "ego_z_m": _r(p[2]) if p else None,
            "ego_yaw_deg": _r(p[3] * DEG) if p else None,
            "ego_speed_m_s": _r(speed[i]), "ego_accel_m_s2": _r(accel[i]), "ego_jerk_m_s3": _r(jerk[i]),
            "ego_yaw_rate_deg_s": _r(yr * DEG) if yr is not None else None,
            "ego_pitch_rate_deg_s": _r(_d(_deriv(pitches, times_s, i, True))),
            "ego_roll_rate_deg_s": _r(_d(_deriv(rolls, times_s, i, True))),
            "ego_lat_accel_m_s2": _r(speed[i] * yr) if speed[i] is not None and yr is not None else None,
        })
    return out


def _d(rad):
    return None if rad is None else rad * DEG


# ---------------------------------------------------------------- sensor points


def _columns(s: SensorPoints) -> tuple:
    """(ix, iy, iz, i_rcs, i_vr, i_device_role) of one sensor's point layout."""
    ix, iy, iz = s.column("x"), s.column("y"), s.column("z")
    if ix is None or iy is None:
        ix, iy, iz = 0, 1, 2 if len(s.fields) > 2 else None
    ir, iv = s.column(*RCS_FIELDS), s.column(*VR_GROUND_FIELDS)
    idev = s.column("device_role") if s.mounts else None
    return ix, iy, iz, ir, iv, idev


class PointIndex:
    """Spatial hash of one sensor kind's points of a frame (BEV cells) for fast point-in-box counts.

    Two equivalent implementations: numpy columns sorted by BEV cell (when numpy is enabled, sensors/vec.py) or the
    stdlib grid dict. Both keep the finite-x/y points in the same order and return the same indices in the same order
    from ``in_box`` (cells in (gx, gy) order, points in input order within a cell); tests/backend/test_study_kernels.py
    compares them. Point attributes are read with ``point(j)``."""

    def __init__(self, sensors: list[SensorPoints], cell: float):
        self.cell = cell
        self.grid: dict[tuple[int, int], list[int]] = {}
        self.xyz: list[tuple[float, float, float]] = []
        self.rcs: list[float | None] = []
        self.vr: list[float | None] = []
        self.origin: list[tuple[float, float]] = []   # sensor position for the line of sight (ego origin if unknown)
        self.has_rcs = False
        self.has_vr = False
        self._np: dict | None = None
        for s in sensors:
            _ix, _iy, _iz, ir, iv, _idev = _columns(s)
            self.has_rcs |= ir is not None
            self.has_vr |= iv is not None
        if vec.enabled():
            self._np = self._build_np(sensors, cell)
        if self._np is not None:
            return
        for s in sensors:
            ix, iy, iz, ir, iv, idev = _columns(s)
            F = len(s.fields)
            data = s.data
            for k in range(s.count):
                o = k * F
                x, y = float(data[o + ix]), float(data[o + iy])
                z = float(data[o + iz]) if iz is not None else 0.0
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                j = len(self.xyz)
                self.xyz.append((x, y, z))
                self.rcs.append(float(data[o + ir]) if ir is not None else None)
                self.vr.append(float(data[o + iv]) if iv is not None else None)
                self.origin.append(s.mounts.get(int(data[o + idev]), (0.0, 0.0)) if idev is not None else (0.0, 0.0))
                self.grid.setdefault((math.floor(x / cell), math.floor(y / cell)), []).append(j)

    @staticmethod
    def _build_np(sensors: list[SensorPoints], cell: float) -> dict | None:
        """numpy columns of the finite-x/y points, sorted by BEV cell column; None when the stdlib loop has to run
        (a layout it reads differently or an input it rejects, so that it raises exactly as before)."""
        np = vec.np
        if cell == 0:
            return None
        cols: dict = {k: [] for k in ("x", "y", "z", "rcs", "rcs_ok", "vr", "vr_ok", "dev", "sid")}
        for k, s in enumerate(sensors):
            ix, iy, iz, ir, iv, idev = _columns(s)
            F = len(s.fields)
            n = int(s.count)
            if F == 0 or any(c is not None and c >= F for c in (ix, iy, iz, ir, iv, idev)):
                return None
            try:
                d = s.data
                flat = (np.frombuffer(d, dtype=np.dtype(d.typecode)) if isinstance(d, array) and len(d)
                        else np.asarray(d, dtype=np.float64).reshape(-1))
            except (TypeError, ValueError):
                return None
            if flat.size < n * F:
                return None
            a = flat[:n * F].reshape(n, F).astype(np.float64)
            keep = np.isfinite(a[:, ix]) & np.isfinite(a[:, iy])
            a = a[keep]
            m = len(a)
            nan = np.full(m, np.nan)
            cols["x"].append(a[:, ix])
            cols["y"].append(a[:, iy])
            cols["z"].append(a[:, iz] if iz is not None else np.zeros(m))
            cols["rcs"].append(a[:, ir] if ir is not None else nan)
            cols["rcs_ok"].append(np.full(m, ir is not None))
            cols["vr"].append(a[:, iv] if iv is not None else nan)
            cols["vr_ok"].append(np.full(m, iv is not None))
            if idev is not None:
                dev = a[:, idev]
                if not bool(np.isfinite(dev).all()):
                    return None     # int(nan) raises in the stdlib loop
            else:
                dev = nan
            cols["dev"].append(dev)
            cols["sid"].append(np.full(m, k, dtype=np.int64))
        P = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            gx = np.floor(P["x"] / cell)
            gy = np.floor(P["y"] / cell)
        if not (bool(np.isfinite(gx).all()) and bool(np.isfinite(gy).all())):
            return None     # math.floor of an overflowing x / cell raises in the stdlib loop
        order = np.argsort(gx, kind="stable")
        P.update(gx=gx[order], gy=gy[order], j=order.astype(np.int64), xs=P["x"][order], ys=P["y"][order],
                 zs=P["z"][order], mounts=[s.mounts for s in sensors], has_dev=[_columns(s)[5] is not None
                                                                         for s in sensors])
        return P

    def point(self, j: int) -> tuple:
        """(x, y, rcs or None, vr or None, (origin x, origin y)) of indexed point j."""
        P = self._np
        if P is None:
            x, y, _ = self.xyz[j]
            return x, y, self.rcs[j], self.vr[j], self.origin[j]
        k = int(P["sid"][j])
        origin = (P["mounts"][k].get(int(float(P["dev"][j])), (0.0, 0.0)) if P["has_dev"][k] else (0.0, 0.0))
        return (float(P["x"][j]), float(P["y"][j]), float(P["rcs"][j]) if P["rcs_ok"][j] else None,
                float(P["vr"][j]) if P["vr_ok"][j] else None, origin)

    def in_box(self, center, size, yaw, use_z: bool) -> list[int]:
        r = 0.5 * math.hypot(size[0], size[1])
        c = self.cell
        x0, x1 = math.floor((center[0] - r) / c), math.floor((center[0] + r) / c)
        y0, y1 = math.floor((center[1] - r) / c), math.floor((center[1] + r) / c)
        z0, z1 = center[2] - size[2] / 2.0, center[2] + size[2] / 2.0
        if self._np is not None:
            return self._in_box_np(center, size, yaw, use_z, (x0, x1, y0, y1, z0, z1))
        out = []
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for j in self.grid.get((gx, gy), ()):
                    x, y, z = self.xyz[j]
                    if use_z and not z0 <= z <= z1:
                        continue
                    if point_in_box_bev(x, y, center, size, yaw):
                        out.append(j)
        return out

    def _in_box_np(self, center, size, yaw, use_z: bool, bounds: tuple) -> list[int]:
        """numpy in_box: same cells, same z and point_in_box_bev tests (float64, same operation order), same order."""
        np = vec.np
        P = self._np
        assert P is not None
        x0, x1, y0, y1, z0, z1 = bounds
        lo = int(np.searchsorted(P["gx"], x0, side="left"))
        hi = int(np.searchsorted(P["gx"], x1, side="right"))
        if hi <= lo:
            return []
        gx, gy = P["gx"][lo:hi], P["gy"][lo:hi]
        m = (gy >= y0) & (gy <= y1)
        if use_z:
            z = P["zs"][lo:hi]
            m &= (z >= z0) & (z <= z1)
        sel = np.flatnonzero(m)
        c, s = math.cos(yaw), math.sin(yaw)
        with np.errstate(invalid="ignore", over="ignore"):
            dx = P["xs"][lo:hi][sel] - center[0]
            dy = P["ys"][lo:hi][sel] - center[1]
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            inside = (np.abs(lx) <= size[0] / 2.0) & (np.abs(ly) <= size[1] / 2.0)
        sel = sel[inside]
        j = P["j"][lo:hi][sel]
        return j[np.lexsort((j, gy[sel], gx[sel]))].tolist()


class FrameSensors:
    def __init__(self, sensors: list[SensorPoints], cell: float):
        self.available = bool(sensors)
        lid = [s for s in sensors if s.kind == "lidar"]
        rad = [s for s in sensors if s.kind == "radar"]
        self.lidar = PointIndex(lid, cell) if lid else None
        self.radar = PointIndex(rad, cell) if rad else None
        self.counts = {s.sensor_id: s.count for s in sensors}
        self.lidar_total = sum(s.count for s in lid) if lid else None
        self.radar_total = sum(s.count for s in rad) if rad else None

    def lidar_in(self, box) -> int | None:
        return len(self.lidar.in_box(box["center"], box["size"], box["yaw"], True)) if self.lidar else None

    def radar_in(self, box) -> int | None:
        # radar elevation is unreliable: BEV footprint only
        return len(self.radar.in_box(box["center"], box["size"], box["yaw"], False)) if self.radar else None

    def radar_details(self, box) -> tuple[int | None, float | None, float | None]:
        if not self.radar:
            return None, None, None
        idx = self.radar.in_box(box["center"], box["size"], box["yaw"], False)
        pts = [self.radar.point(j) for j in idx]
        rcs = [p[2] for p in pts if p[2] is not None]
        res = []
        vx, vy = (box.get("velocity") or [0.0, 0.0])[:2]
        if box.get("velocity_known", True) is False:  # GT without motion labels: no Doppler residual
            pts_res: list[tuple] = []
        else:
            pts_res = pts
        for x, y, _rcs, vr, (ox, oy) in pts_res:
            if vr is None:
                continue
            dx, dy = x - ox, y - oy
            d = math.hypot(dx, dy)
            if d < 1e-6:
                continue
            res.append(abs(vr - (vx * dx + vy * dy) / d))
        return (len(idx), _r(sum(rcs) / len(rcs)) if rcs else None, _r(sum(res) / len(res)) if res else None)


# ---------------------------------------------------------------- geometry helpers


def _geom(box: dict) -> dict:
    c, s = box["center"], box["size"]
    v = box.get("velocity") or [0.0, 0.0]
    known = box.get("velocity_known", True) is not False  # real manual labels carry no velocity: NULL, not 0
    x, y = float(c[0]), float(c[1])
    return {"x_m": _r(x), "y_m": _r(y), "z_m": _r(c[2]), "length_m": _r(s[0]), "width_m": _r(s[1]),
            "height_m": _r(s[2]), "yaw_deg": _r(wrap_angle(float(box["yaw"])) * DEG),
            "distance_m": _r(math.hypot(x, y)), "azimuth_deg": _r(math.atan2(y, x) * DEG),
            "side": "left" if y >= 0 else "right", "lateral_m": _r(y), "longitudinal_m": _r(x),
            "vx_m_s": _r(v[0]) if known else None, "vy_m_s": _r(v[1]) if known else None,
            "speed_m_s": _r(math.hypot(v[0], v[1])) if known else None}


class CameraModel:
    """Per-frame cylindrical projectors (geometry.make_projector) and FoV flag columns."""

    def __init__(self, frame: dict, camera_ids: list[str]):
        self.camera_ids = camera_ids
        self.groups = camera_groups(camera_ids)
        by_id = {c.get("id"): c for c in frame.get("cameras") or []}
        self.proj = {}
        self.size = {}
        for cid in camera_ids:
            c = by_id.get(cid)
            if c and all(k in c for k in ("R", "t", "intrinsics", "image_size")):
                try:
                    self.proj[cid] = make_projector(c)
                    self.size[cid] = c["image_size"]
                except (KeyError, TypeError, ValueError):
                    pass
        self.available = bool(self.proj)

    def flags(self, center) -> dict:
        out = {}
        n = 0
        for cid in self.camera_ids:
            p = self.proj.get(cid)
            if p is None:
                out[f"in_{sanitize(cid)}_fov"] = None
                continue
            ok = p(center[0], center[1], center[2])[2]
            out[f"in_{sanitize(cid)}_fov"] = int(ok)
            n += ok
        for g, members in self.groups.items():
            vals = [out.get(f"in_{sanitize(m)}_fov") for m in members]
            out[f"in_{sanitize(g)}_fov"] = None if all(v is None for v in vals) else int(any(v for v in vals))
        out["cams_visible"] = n if self.available else None
        return out

    def box_visibility(self, box: dict) -> dict:
        if not self.available:
            return {"best_cam": None, "best_cam_u_px": None, "best_cam_v_px": None, "truncation_fraction": None}
        pts = [tuple(box["center"])] + box_corners_3d(box["center"], box["size"], box["yaw"])
        best = (-1, None, None, None)
        for cid in self.camera_ids:
            p = self.proj.get(cid)
            if p is None:
                continue
            res = [p(*q) for q in pts]
            k = sum(1 for r in res if r[2])
            if k > best[0]:
                best = (k, cid, res[0][0], res[0][1])
        k, cid, u, v = best
        if k <= 0:
            return {"best_cam": None, "best_cam_u_px": None, "best_cam_v_px": None, "truncation_fraction": 1.0}
        return {"best_cam": cid, "best_cam_u_px": _r(u, 2), "best_cam_v_px": _r(v, 2),
                "truncation_fraction": _r(1.0 - k / len(pts))}


def occlusion_fractions(boxes: list[dict]) -> list[float]:
    """Geometric BEV proxy: share of each box's azimuth interval (seen from the ego origin) covered by the
    intervals of boxes whose centre is closer. Boxes containing the origin get 0."""
    info = []
    for b in boxes:
        cx, cy = b["center"][0], b["center"][1]
        az0 = math.atan2(cy, cx)
        rel = []
        for (x, y) in [(p[0], p[1]) for p in box_corners_3d(b["center"], b["size"], b["yaw"])[:4]]:
            rel.append(wrap_angle(math.atan2(y, x) - az0))
        lo, hi = min(rel), max(rel)
        if point_in_box_bev(0.0, 0.0, b["center"], b["size"], b["yaw"]) or hi - lo >= math.pi:
            info.append((math.hypot(cx, cy), az0, None, None))
        else:
            info.append((math.hypot(cx, cy), az0, lo, hi))
    out = []
    for i, (d, az0, lo, hi) in enumerate(info):
        if lo is None or hi - lo <= 1e-9:
            out.append(0.0)
            continue
        segs = []
        for j, (dj, azj, loj, hij) in enumerate(info):
            if j == i or loj is None or dj >= d:
                continue
            shift = wrap_angle(azj - az0)
            a, b = max(lo, loj + shift), min(hi, hij + shift)
            if b > a:
                segs.append((a, b))
        segs.sort()
        cov, cur_a, cur_b = 0.0, None, None
        for a, b in segs:
            if cur_b is None or a > cur_b:
                if cur_b is not None:
                    cov += cur_b - cur_a
                cur_a, cur_b = a, b
            else:
                cur_b = max(cur_b, b)
        if cur_b is not None:
            cov += cur_b - cur_a
        out.append(round(min(1.0, cov / (hi - lo)), 4))
    return out


# ---------------------------------------------------------------- extractor


class BundleStateExtractor:
    version = EXTRACTOR_VERSION

    def __init__(self, params: ExtractionParams | None = None):
        self.p = params or ExtractionParams()

    def params(self) -> dict:
        return {"density_radius_m": self.p.density_radius_m,
                "pred_evidence_min_score": self.p.pred_evidence_min_score,
                "point_grid_cell_m": self.p.point_grid_cell_m}

    # ---- dataset state
    def extract_dataset(self, src: SourceBundle, scene_hashes: dict | None = None,
                        workers: int = 1) -> dict[str, list[dict]]:
        """Scene / frame / object / track state. The per-frame part (sensor point indexes, per-object geometry and
        point counts) runs on a process pool when ``workers > 1`` (W31); keys and temporal context are assigned in
        frame order afterwards, so the result equals the serial one. ``scene_hashes``: {(seq, index): hash} already
        computed by the materialiser (else hashed here)."""
        from ..stages import stage
        classes = src.classes()
        cams = src.camera_ids()
        frames_out, objs_out, scenes_out = [], [], []
        obj_key = 0
        seq_meta = {s["id"]: s for s in src.manifest().get("sequences", [])}
        items: list[tuple] = []
        per_seq: list[tuple] = []
        with stage("derive", "ego kinematics"):
            for seq in src.sequences():
                idxs = src.frame_indices(seq)
                frs = [src.frame(seq, i) for i in idxs]
                ts = [(_ts_ns(f, i) or 0) / 1e9 for i, f in zip(idxs, frs)]
                kin = ego_kinematics(ts, [f.get("ego_pose") for f in frs])
                per_seq.append((seq, idxs, ts, len(items)))
                for pos, index in enumerate(idxs):
                    items.append((seq, index, pos, ts[pos], ts[pos - 1] if pos > 0 else None, ts[0], kin[pos],
                                  (scene_hashes or {}).get((seq, index))))
        with stage("derive", f"dataset state {len(items)} frames"):
            res = _map_frames(src, "dataset", items, workers, (self.p, cams, classes))
        for k, (seq, idxs, ts, first) in enumerate(per_seq):
            seq_objs: list[dict] = []
            last = per_seq[k + 1][3] if k + 1 < len(per_seq) else len(items)
            for frow, objs in res[first:last]:
                frames_out.append(frow)
                for o in objs:
                    obj_key += 1
                    seq_objs.append({"obj_key": obj_key, **o})
            _temporal_context(seq_objs)
            objs_out.extend(seq_objs)
            scenes_out.append((seq, idxs, ts, seq_meta.get(seq, {})))
        tracks = build_track_state(objs_out, {s: (i, t) for s, i, t, _ in scenes_out})
        scenes = [scene_row(seq, idxs, ts, meta, frames_out, objs_out, tracks) for seq, idxs, ts, meta in scenes_out]
        return {"scene_state": scenes, "frame_state": frames_out, "object_state": objs_out, "track_state": tracks}

    # ---- predictions
    def extract_predictions(self, src: SourceBundle, gt_classes: list[str], start_key: int = 1,
                            frames: list[tuple[str, int]] | None = None, workers: int = 1) -> tuple[list[dict], list[dict]]:
        """(prediction rows, model_frame rows). Class ids are mapped to the dataset class list by name. Per-frame
        work on a process pool when ``workers > 1`` (W31); keys assigned in frame order afterwards."""
        from ..stages import stage
        items = [(seq, index) for seq in src.sequences() for index in src.frame_indices(seq)
                 if frames is None or (seq, index) in frames]
        with stage("derive", f"prediction state {len(items)} frames"):
            res = _map_frames(src, "pred", items, workers, (self.p, gt_classes))
        key = start_key - 1
        rows, mframes = [], []
        for prow, mframe in res:
            for r in prow:
                key += 1
                rows.append({"pred_key": key, **r})
            mframes.append(mframe)
        return rows, mframes


# ---------------------------------------------------------------- per-frame work units (W31 process pool)


def _map_frames(src: SourceBundle, kind: str, items: list[tuple], workers: int, args: tuple) -> list:
    from .. import parallel
    if workers > 1 and len(items) > 1 and hasattr(src, "run"):
        spec = (src.run.path, src.run.key, src.model_id, getattr(src, "hash_mode", "full"))
        units = [(kind, spec, args, ch) for ch in parallel.chunks(items, workers)]
        return [x for ch in parallel.map_units(frames_unit, units, workers=workers, label=f"evidence {kind}",
                                               est_mb=1024) for x in ch]
    return _frames(src, kind, args, items)


_bundles: dict = {}


def frames_unit(kind: str, spec: tuple, args: tuple, items: list[tuple]) -> list:
    """Process-pool unit: one chunk of frames of a bundle (the RunBundle is opened once per worker)."""
    from ..parallel import worker_run
    from .dataset import RunBundle
    src = _bundles.get(spec)
    if src is None:
        _bundles.clear()
        src = _bundles[spec] = RunBundle(worker_run(spec[0], spec[1]), spec[2], spec[3])
    return _frames(src, kind, args, items)


def _frames(src: SourceBundle, kind: str, args: tuple, items: list[tuple]) -> list:
    from ..guard import pace
    out = []
    for n, it in enumerate(items):
        pace(frames=n)
        out.append(_dataset_frame(src, args, it) if kind == "dataset" else _pred_frame(src, args, it))
    return out


def _dataset_frame(src: SourceBundle, args: tuple, item: tuple) -> tuple[dict, list]:
    p, cams, classes = args
    seq, index, pos, t_cur, t_prev, t_first, kin, scene_hash = item
    fr = src.frame(seq, index)
    sens = FrameSensors(src.sensor_points(seq, index), p.point_grid_cell_m)
    cam = CameraModel(fr, cams)
    gts = sorted(fr["gt"], key=lambda g: g["id"])
    real = [g for g in gts if not g.get("ignore")]
    occ = dict(zip([id(g) for g in real], occlusion_fractions(real)))
    interval = t_cur - t_prev if t_prev is not None else None
    frow = {"seq_id": seq, "frame_index": index, "frame_pos": pos, "timestamp_ns": _ts_ns(fr, index),
            "timestamp_s": _r(t_cur, 6), "frame_interval_s": _r(interval, 6),
            "sampling_frequency_hz": _r(1.0 / interval, 4) if interval else None,
            "temporal_window_frames": pos + 1, "temporal_window_seconds": _r(t_cur - t_first, 6),
            **kin,
            "num_gt": len(real), "num_gt_ignored": len(gts) - len(real),
            "num_gt_manual": sum(1 for g in gts if g.get("manual")),
            "num_cameras": len(fr.get("cameras") or []),
            "num_camera_images": sum(1 for c in fr.get("cameras") or [] if c.get("image")),
            "lidar_points_total": sens.lidar_total, "radar_points_total": sens.radar_total,
            "sensor_points_json": json.dumps(sens.counts, sort_keys=True) if sens.available else None,
            "scene_hash": scene_hash if scene_hash is not None else src.scene_hash(seq, index)}
    objs = []
    for g in gts:
        cx, cy = g["center"][0], g["center"][1]
        others = [math.hypot(o["center"][0] - cx, o["center"][1] - cy) for o in real if o is not g]
        n_rad, rcs, dop = sens.radar_details(g)
        lid = sens.lidar_in(g)
        row = {"seq_id": seq, "frame_index": index, "timestamp_s": _r(t_cur, 6),
               "gt_id": g["id"], "track_id": g.get("track_id", -1),
               "class": classes[g["cls"]] if 0 <= g["cls"] < len(classes) else str(g["cls"]),
               "class_id": g["cls"], **_geom(g), **cam.flags(g["center"]), **cam.box_visibility(g),
               "occlusion_fraction": occ.get(id(g)) if not g.get("ignore") else None,
               "lidar_points_in_gt_box": lid, "radar_points_in_gt_box": n_rad,
               "radar_rcs_mean_dbsm": rcs, "radar_doppler_residual_m_s": dop,
               "nearby_gt_count": sum(1 for d in others if d <= p.density_radius_m),
               "nearest_gt_dist_m": _r(min(others)) if others else None,
               "ego_speed_m_s": kin["ego_speed_m_s"], "ego_accel_m_s2": kin["ego_accel_m_s2"],
               "ego_yaw_rate_deg_s": kin["ego_yaw_rate_deg_s"],
               "manual": int(bool(g.get("manual"))), "ignore": int(bool(g.get("ignore")))}
        cv = row["cams_visible"]
        row["visible"] = (None if cv is None and lid is None else int(bool(cv) or bool(lid)))
        objs.append(row)
    return frow, objs


def _pred_frame(src: SourceBundle, args: tuple, item: tuple) -> tuple[list, dict]:
    p, gt_classes = args
    seq, index = item
    mcls = src.classes()
    name_to_gt = {n: i for i, n in enumerate(gt_classes)}
    fr = src.frame(seq, index)
    ts = (_ts_ns(fr, index) or 0) / 1e9
    cam = CameraModel(fr, src.camera_ids())
    ign = [g for g in fr["gt"] if g.get("ignore")]
    dets = sorted(fr["detections"], key=lambda d: d["id"])
    sens = None
    if any(d["score"] >= p.pred_evidence_min_score for d in dets):
        pts = src.sensor_points(seq, index)
        sens = FrameSensors(pts, p.point_grid_cell_m) if pts else None
    rows = []
    for d in dets:
        name = mcls[d["cls"]] if 0 <= d["cls"] < len(mcls) else str(d["cls"])
        ev = d["score"] >= p.pred_evidence_min_score
        rows.append({"model_id": src.model_id, "seq_id": seq, "frame_index": index,
                     "timestamp_s": _r(ts, 6), "det_id": d["id"], "query_slot": d.get("query"),
                     "slot_kind": src.slot_kind(d.get("query", -1)), "class": name,
                     "class_id": name_to_gt.get(name, -1), "score": _r(d["score"], 6), **_geom(d),
                     "track_id": d.get("track_id", -1), **cam.flags(d["center"]),
                     "lidar_points_in_pred_box": sens.lidar_in(d) if ev and sens is not None else None,
                     "radar_points_in_pred_box": sens.radar_in(d) if ev and sens is not None else None,
                     "in_ignore_region": int(any(point_in_box_bev(d["center"][0], d["center"][1], g["center"],
                                                                  g["size"], g["yaw"]) for g in ign))})
    return rows, {"model_id": src.model_id, "seq_id": seq, "frame_index": index, "num_predictions": len(dets)}


def _ts_ns(fr: dict, index: int):
    t = fr.get("timestamp_ns")
    return int(t) if isinstance(t, (int, float)) else None


def _temporal_context(rows: list[dict]) -> None:
    """track_age_s, track_age_frames, observation_gap_s, post_occlusion per observation (rows in frame order)."""
    last: dict[int, dict] = {}
    for r in rows:
        tid = r["track_id"]
        if tid is None or tid < 0 or r["ignore"]:
            r.update(track_age_s=None, track_age_frames=None, observation_gap_s=None, post_occlusion=None)
            continue
        st = last.get(tid)
        if st is None:
            st = last[tid] = {"first": r["timestamp_s"], "n": 0, "prev_ts": None, "prev_vis": None}
        st["n"] += 1
        r["track_age_s"] = _r(r["timestamp_s"] - st["first"], 6)
        r["track_age_frames"] = st["n"]
        r["observation_gap_s"] = _r(r["timestamp_s"] - st["prev_ts"], 6) if st["prev_ts"] is not None else None
        vis, pv = r["visible"], st["prev_vis"]
        r["post_occlusion"] = None if vis is None or pv is None else int(vis == 1 and pv == 0)
        st["prev_ts"], st["prev_vis"] = r["timestamp_s"], vis


def build_track_state(objs: list[dict], seq_frames: dict[str, tuple[list[int], list[float]]]) -> list[dict]:
    by: dict[tuple[str, int], list[dict]] = {}
    for o in objs:
        if o["ignore"] or o["track_id"] is None or o["track_id"] < 0:
            continue
        by.setdefault((o["seq_id"], o["track_id"]), []).append(o)
    out = []
    for (seq, tid), rows in sorted(by.items()):
        idxs, ts = seq_frames[seq]
        pos = {ix: i for i, ix in enumerate(idxs)}
        rows.sort(key=lambda r: pos[r["frame_index"]])
        p = [pos[r["frame_index"]] for r in rows]
        gaps = [b - a - 1 for a, b in zip(p, p[1:]) if b - a > 1]
        tgap = [rows[i + 1]["timestamp_s"] - rows[i]["timestamp_s"] for i in range(len(rows) - 1)]
        vis = [r["visible"] for r in rows]
        episodes, longest, recovered, cur_start = 0, 0.0, 0, None
        if all(v is not None for v in vis):
            for i, v in enumerate(vis):
                if v == 0 and cur_start is None:
                    cur_start = i
                    episodes += 1
                if v == 1 and cur_start is not None:
                    longest = max(longest, rows[i - 1]["timestamp_s"] - rows[cur_start]["timestamp_s"])
                    recovered = 1
                    cur_start = None
            if cur_start is not None:
                longest = max(longest, rows[-1]["timestamp_s"] - rows[cur_start]["timestamp_s"])
        dist = [r["distance_m"] for r in rows]
        spd = [r["speed_m_s"] for r in rows if r["speed_m_s"] is not None]  # None: no motion labels
        out.append({
            "seq_id": seq, "track_id": tid, "class": Counter(r["class"] for r in rows).most_common(1)[0][0],
            "first_frame": rows[0]["frame_index"], "last_frame": rows[-1]["frame_index"],
            "first_timestamp_s": rows[0]["timestamp_s"], "last_timestamp_s": rows[-1]["timestamp_s"],
            "num_frames": len(rows), "lifetime_frames": p[-1] - p[0] + 1,
            "age_s": _r(rows[-1]["timestamp_s"] - rows[0]["timestamp_s"], 6),
            "coverage_fraction": _r(len(rows) / (p[-1] - p[0] + 1)),
            "num_gaps": len(gaps), "max_gap_frames": max(gaps) if gaps else 0,
            "observation_gap_s": _r(max(tgap), 6) if tgap else None,
            "invisible_frames": None if any(v is None for v in vis) else sum(1 for v in vis if v == 0),
            "occlusion_episodes": None if any(v is None for v in vis) else episodes,
            "longest_occlusion_s": None if any(v is None for v in vis) else _r(longest, 6),
            "recovered_after_occlusion": None if any(v is None for v in vis) else recovered,
            "enters_late": int(p[0] > 0), "leaves_early": int(p[-1] < len(idxs) - 1),
            "min_distance_m": _r(min(dist)), "mean_distance_m": _r(sum(dist) / len(dist)), "max_distance_m": _r(max(dist)),
            "mean_speed_m_s": _r(sum(spd) / len(spd)) if spd else None, "max_speed_m_s": _r(max(spd)) if spd else None,
            "manual_fraction": _r(sum(r["manual"] for r in rows) / len(rows)),
        })
    return out


def scene_row(seq, idxs, ts, meta, frames, objs, tracks) -> dict:
    fr = [f for f in frames if f["seq_id"] == seq]
    ob = [o for o in objs if o["seq_id"] == seq]
    tr = [t for t in tracks if t["seq_id"] == seq]
    iv = [f["frame_interval_s"] for f in fr if f["frame_interval_s"] is not None]
    sp = [f["ego_speed_m_s"] for f in fr if f["ego_speed_m_s"] is not None]
    ac = [abs(f["ego_accel_m_s2"]) for f in fr if f["ego_accel_m_s2"] is not None]
    yr = [abs(f["ego_yaw_rate_deg_s"]) for f in fr if f["ego_yaw_rate_deg_s"] is not None]
    pos = [(f["ego_x_m"], f["ego_y_m"]) for f in fr if f["ego_x_m"] is not None]
    path = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pos, pos[1:])) if len(pos) > 1 else None
    dur = ts[-1] - ts[0] if len(ts) > 1 else 0.0
    ngt = [f["num_gt"] for f in fr]
    real = [o for o in ob if not o["ignore"]]
    extra = {k: v for k, v in meta.items() if k not in ("id", "name", "frames")}
    return {"seq_id": seq, "seq_name": meta.get("name"), "num_frames": len(idxs), "duration_s": _r(dur, 6),
            "mean_sampling_frequency_hz": _r((len(idxs) - 1) / dur) if dur > 0 else None,
            "min_frame_interval_s": _r(min(iv), 6) if iv else None, "max_frame_interval_s": _r(max(iv), 6) if iv else None,
            "ego_speed_mean_m_s": _r(sum(sp) / len(sp)) if sp else None, "ego_speed_max_m_s": _r(max(sp)) if sp else None,
            "ego_abs_accel_max_m_s2": _r(max(ac)) if ac else None, "ego_abs_yaw_rate_max_deg_s": _r(max(yr)) if yr else None,
            "ego_path_length_m": _r(path), "gt_per_frame_mean": _r(sum(ngt) / len(ngt)) if ngt else None,
            "gt_per_frame_max": max(ngt) if ngt else None, "num_gt_tracks": len(tr),
            "static_track_fraction": (_r(sum(1 for t in trv if t["mean_speed_m_s"] < 0.5) / len(trv))
                                      if (trv := [t for t in tr if t["mean_speed_m_s"] is not None]) else None),
            "ignore_boxes_per_frame_mean": _r(sum(f["num_gt_ignored"] for f in fr) / len(fr)) if fr else None,
            "manual_fraction": _r(sum(o["manual"] for o in real) / len(real)) if real else None,
            "metadata_json": json.dumps(extra, sort_keys=True) if extra else None}
