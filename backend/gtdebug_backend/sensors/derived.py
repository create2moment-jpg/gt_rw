"""Derived per-point quantities: ego motion, line of sight, expected static Doppler, ground height, box membership.

Conventions (schemas/README.md): vehicle frame x forward, y left, z up; GT ``velocity`` is the over-ground velocity
expressed in the current ego axes.

Doppler (docs/sensors/radar.md section 3.6), with u the **horizontal** unit line of sight from the sensor mount p_s:
    v_s           = v_ego + w x p_s = (vx - w * p_s.y, vy + w * p_s.x)
    v_r  (raw)    = (v_obj - v_s) . u
    v_r_og        = v_r + v_s . u = v_obj . u               (static world: 0)
    static raw    = -v_s . u                                (the "static-world curve")
When the manifest gives no radar mounts, the vehicle origin is used as p_s (marked ``los_origin: vehicle``); this
is an approximation that is poor for corner radars at short range (radar.md 3.6, the 37 deg example).
"""
from __future__ import annotations

import array
import contextlib
import math
import os
import threading
from typing import TYPE_CHECKING, Any, Iterable

from ..geometry import point_in_box_bev
from ..radar_scans import kernel as scan_kernel
from ..radar_scans import params as scan_prm
from ..radar_scans import settings as scan_settings
from ..resources import persist as PS
from ..store import SHARED_RUN_CACHES, CostLRU, Run
from . import vec
from .points import PointCloud, cloud_nbytes, frame_clouds, sensor_specs

if TYPE_CHECKING:
    from .npkernels import NpPointGrid

NAN = float("nan")
STATIC_VR_OG = 0.5          # m/s, |v_r_og| below this is "static" (radar.md 3.7 uses 0.5 m/s for static objects)
RADAR_GATE_MARGIN = 0.5     # m, BEV margin of the radar box gate
LIDAR_GATE_MARGIN = 0.2     # m
GROUND_CELL = 4.0           # m
DOPPLER_CONSISTENT = 1.0    # m/s, |v_r_og - v_box . u| below this counts as consistent
EGO_FOOTPRINT = (-2.0, 4.0, -1.2, 1.2)  # x0, x1, y0, y1 (approximate passenger car around the rear-axle origin)


def _f(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return NAN
    return x


def finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


# ---------------------------------------------------------------- mounts


def radar_mounts(spec: dict) -> dict[int, dict]:
    """device_role -> {x, y, z, yaw (rad), fov_deg, max_range_m, id}."""
    out = {}
    for d in spec.get("devices") or []:
        if not isinstance(d, dict) or "role" not in d:
            continue
        m = d.get("mount") or [0.0, 0.0, 0.0]
        try:
            out[int(d["role"])] = {"x": float(m[0]), "y": float(m[1]), "z": float(m[2]) if len(m) > 2 else 0.0,
                                   "yaw": math.radians(float(d.get("yaw_deg", 0.0))),
                                   "fov_deg": d.get("fov_deg"), "max_range_m": d.get("max_range_m"),
                                   "id": d.get("id", str(d["role"]))}
        except (TypeError, ValueError, IndexError):
            continue
    return out


def lidar_mount(spec: dict) -> dict | None:
    m = spec.get("mount")
    if isinstance(m, (list, tuple)) and len(m) >= 3:
        return {"x": float(m[0]), "y": float(m[1]), "z": float(m[2]), "yaw": 0.0}
    return None


ORIGIN = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0, "id": "vehicle origin"}


def los(px: float, py: float, mount: dict) -> tuple[float, float, float]:
    """(ux, uy, horizontal distance) from the mount to the point."""
    dx, dy = px - mount["x"], py - mount["y"]
    r = math.hypot(dx, dy)
    if r < 1e-9:
        return 1.0, 0.0, 0.0
    return dx / r, dy / r, r


def sensor_velocity(ego: dict | None, mount: dict) -> tuple[float, float] | None:
    if not ego:
        return None
    w = ego.get("yaw_rate") or 0.0
    return ego["vx"] - w * mount["y"], ego["vy"] + w * mount["x"]


def static_doppler(px: float, py: float, ego: dict | None, mount: dict) -> float:
    """Raw radial velocity a static point at (px, py) would show (static-world curve)."""
    vs = sensor_velocity(ego, mount)
    if vs is None:
        return NAN
    ux, uy, _ = los(px, py, mount)
    return -(vs[0] * ux + vs[1] * uy)


def static_curve(ego: dict | None, mount: dict, ref_range: float = 50.0, step_deg: float = 2.0,
                 fov_deg: float | None = None) -> list[list[float]]:
    """[[vehicle azimuth deg, expected raw v_r], ...] for static points at ref_range from the mount."""
    if not ego:
        return []
    out = []
    half = (fov_deg or 360.0) / 2.0
    a = -180.0
    while a <= 180.0 + 1e-9:
        rel = math.radians(a) - mount.get("yaw", 0.0)
        rel = math.atan2(math.sin(rel), math.cos(rel))
        if abs(math.degrees(rel)) <= half:
            px = mount["x"] + ref_range * math.cos(math.radians(a))
            py = mount["y"] + ref_range * math.sin(math.radians(a))
            out.append([round(math.degrees(math.atan2(py, px)), 3), round(static_doppler(px, py, ego, mount), 4)])
        a += step_deg
    out.sort()
    return out


# ---------------------------------------------------------------- ego motion


def _valid_pose(T) -> bool:
    return isinstance(T, list) and len(T) >= 3 and all(isinstance(r, list) and len(r) >= 4 for r in T[:3])


def _pose_motion(run: Run, seq: str, index: int) -> dict | None:
    fr = run.frame(seq, index)
    T = fr.get("ego_pose")
    other = run.prev_index(seq, index)
    sign = 1.0
    if other is None:
        other = run.next_index(seq, index)
        sign = -1.0
    if other is None or not _valid_pose(T):
        return None
    fo = run.frame(seq, other)
    To = fo.get("ego_pose")
    if not _valid_pose(To):
        return None
    dt = (int(fr.get("timestamp_ns") or 0) - int(fo.get("timestamp_ns") or 0)) * 1e-9
    if abs(dt) < 1e-6:
        return None
    # displacement of the ego between the frames, in current ego axes: R_cur^T (p_cur - p_other)
    dx = T[0][3] - To[0][3]
    dy = T[1][3] - To[1][3]
    vx = (T[0][0] * dx + T[1][0] * dy) / dt
    vy = (T[0][1] * dx + T[1][1] * dy) / dt
    yaw = math.atan2(T[1][0], T[0][0])
    yaw_o = math.atan2(To[1][0], To[0][0])
    dyaw = math.atan2(math.sin(yaw - yaw_o), math.cos(yaw - yaw_o))
    if abs(dx) + abs(dy) < 1e-9 and abs(dyaw) < 1e-12:
        return None  # identity poses (e.g. no ego-pose chain captured): unknown, not "standing still"
    _ = sign
    return {"vx": vx, "vy": vy, "yaw_rate": dyaw / dt, "source": "ego_pose finite difference"}


def radar_doppler_fit(cloud: PointCloud, mounts: dict[int, dict]) -> dict | None:
    """Least-squares ego velocity from the measured ego component (v_r_og - v_r) = v_s . u (I-03).

    Ignores the yaw rate (small for the w x p_s term). Needs the raw radial_velocity field.
    """
    og, raw = cloud.col("radial_velocity_over_ground"), cloud.col("radial_velocity")
    xs, ys, roles = cloud.col("x"), cloud.col("y"), cloud.col("device_role")
    if og is None or raw is None or xs is None or ys is None:
        return None
    if vec.enabled():
        from . import npkernels as K
        got = K.radar_doppler_fit(cloud, mounts, ORIGIN)
        if got is None:
            return None
        n, sxx, sxy, syy, bx, by, uxa, uya, ea = got
        det = sxx * syy - sxy * sxy
        if n < 10 or abs(det) < 1e-6:
            return None
        vx = (syy * bx - sxy * by) / det
        vy = (sxx * by - sxy * bx) / det
        rms = math.sqrt(float(((ea - (vx * uxa + vy * uya)) ** 2).sum()) / n)
        return {"vx": vx, "vy": vy, "yaw_rate": 0.0, "source": "radar Doppler fit (v_r_og - v_r)", "n": n,
                "rms_mps": rms}
    sxx = sxy = syy = bx = by = 0.0
    n = 0
    samples = []
    for i in range(cloud.k):
        a, b = float(og[i]), float(raw[i])
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        m = mounts.get(int(roles[i])) if roles is not None and math.isfinite(float(roles[i])) else None
        ux, uy, r = los(float(xs[i]), float(ys[i]), m or ORIGIN)
        if not r >= 1.0:   # also skips NaN positions
            continue
        e = a - b
        sxx += ux * ux
        sxy += ux * uy
        syy += uy * uy
        bx += ux * e
        by += uy * e
        samples.append((ux, uy, e))
        n += 1
    det = sxx * syy - sxy * sxy
    if n < 10 or abs(det) < 1e-6:
        return None
    vx = (syy * bx - sxy * by) / det
    vy = (sxx * by - sxy * bx) / det
    rms = math.sqrt(sum((e - (vx * ux + vy * uy)) ** 2 for ux, uy, e in samples) / n)
    return {"vx": vx, "vy": vy, "yaw_rate": 0.0, "source": "radar Doppler fit (v_r_og - v_r)", "n": n,
            "rms_mps": rms}


def ego_motion(run: Run, seq: str, index: int, clouds: dict[str, PointCloud] | None = None) -> dict | None:
    """Ego velocity in current ego axes: frame.ego_motion, else ego-pose finite difference, else radar fit."""
    fr = run.frame(seq, index)
    em = fr.get("ego_motion")
    if isinstance(em, dict):
        v = em.get("velocity")
        if isinstance(v, (list, tuple)) and len(v) >= 2 and all(finite(x) for x in v[:2]):
            return {"vx": float(v[0]), "vy": float(v[1]), "yaw_rate": float(em.get("yaw_rate") or 0.0),
                    "source": em.get("source") or "frame.ego_motion"}
    pm = _pose_motion(run, seq, index)
    if pm is not None:
        return pm
    for c in (clouds or {}).values():
        if c.kind == "radar":
            fit = radar_doppler_fit(c, radar_mounts(c.spec))
            if fit is not None:
                return fit
    return None


# ---------------------------------------------------------------- ground


class GroundModel:
    """Local ground height from lidar (lowest points per 4 m cell), else flat z = 0 (assumed)."""

    def __init__(self, cells: dict | None = None, default: float = 0.0, source: str = "assumed flat z = 0"):
        self.cells = cells or {}
        self.default = default
        self.source = source

    @classmethod
    def from_lidar(cls, cloud: PointCloud | None) -> GroundModel:
        if cloud is None or cloud.col("z") is None:
            return cls()
        xs, ys, zs = cloud.col("x"), cloud.col("y"), cloud.col("z")
        if vec.enabled():
            from . import npkernels as K
            cells = K.ground_cells(xs, ys, zs, cloud.k, GROUND_CELL)
            if not cells:
                return cls()
            lows = sorted(cells.values())
            return cls(cells, lows[len(lows) // 2],
                       f"lidar ({cloud.spec['id']}) lowest-20% per {GROUND_CELL:g} m cell")
        assert xs is not None and ys is not None
        buckets: dict = {}
        for i in range(cloud.k):
            z = float(zs[i])
            if not math.isfinite(z) or z > 1.5 or z < -4.0:
                continue
            if not (math.isfinite(float(xs[i])) and math.isfinite(float(ys[i]))):
                continue
            key = (math.floor(float(xs[i]) / GROUND_CELL), math.floor(float(ys[i]) / GROUND_CELL))
            buckets.setdefault(key, []).append(z)
        cells = {}
        lows = []
        for key, zz in buckets.items():
            if len(zz) < 3:
                continue
            zz.sort()
            q = zz[: max(1, len(zz) // 5)]
            cells[key] = sum(q) / len(q)
            lows.append(cells[key])
        if not cells:
            return cls()
        lows.sort()
        return cls(cells, lows[len(lows) // 2], f"lidar ({cloud.spec['id']}) lowest-20% per {GROUND_CELL:g} m cell")

    def height(self, x: float, y: float) -> float:
        if not self.cells:
            return self.default
        kx, ky = math.floor(x / GROUND_CELL), math.floor(y / GROUND_CELL)
        v = self.cells.get((kx, ky))
        if v is not None:
            return v
        acc = [self.cells[(kx + a, ky + b)] for a in (-1, 0, 1) for b in (-1, 0, 1) if (kx + a, ky + b) in self.cells]
        return sum(acc) / len(acc) if acc else self.default

    def heights(self, xs, ys):
        """Vectorised height() (numpy arrays in, float64 array out); numpy path only."""
        from . import npkernels as K
        return K.ground_heights(self.cells, self.default, GROUND_CELL, xs, ys)


# ---------------------------------------------------------------- grids and boxes


class PointGrid:
    """BEV hash grid over a cloud's points (indices)."""

    def __init__(self, xs, ys, k: int, cell: float = 2.0):
        self.cell = cell
        self.d: dict = {}
        for i in range(k):
            x, y = float(xs[i]), float(ys[i])
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            self.d.setdefault((math.floor(x / cell), math.floor(y / cell)), []).append(i)

    def in_rect(self, x0: float, x1: float, y0: float, y1: float) -> Iterable[int]:
        c = self.cell
        for a in range(math.floor(x0 / c), math.floor(x1 / c) + 1):
            for b in range(math.floor(y0 / c), math.floor(y1 / c) + 1):
                yield from self.d.get((a, b), ())

    def near(self, x: float, y: float, r: float) -> Iterable[int]:
        return self.in_rect(x - r, x + r, y - r, y + r)


def box_points(cloud: PointCloud, box: dict, grid: PointGrid | NpPointGrid | None = None,
               compensate: bool = True) -> list[int]:
    """Indices of points inside the (slightly enlarged) box.

    Radar: BEV only (radar z is unreliable, radar.md 3.8), margin 0.5 m, and with ``compensate`` each point is first
    moved by -v_box * delta_t (undoing the object motion since its scan, radar.md 3.10). Lidar: BEV + z, margin 0.2 m.
    """
    if vec.enabled() and vec.is_array(cloud.col("x")):
        from . import npkernels as K
        return K.box_points(cloud, box, grid, compensate, RADAR_GATE_MARGIN, LIDAR_GATE_MARGIN)
    xs, ys, zs = cloud.col("x"), cloud.col("y"), cloud.col("z")
    if xs is None or ys is None:
        return []
    radar = cloud.kind == "radar"
    dts = cloud.col("delta_t") if radar and compensate else None
    cx, cy = box["center"][0], box["center"][1]
    l, w = box["size"][0], box["size"][1]
    vx, vy = (box.get("velocity") or [0.0, 0.0])[:2]
    m = RADAR_GATE_MARGIN if radar else LIDAR_GATE_MARGIN
    size = (l + 2 * m, w + 2 * m)
    reach = math.hypot(l, w) / 2 + m
    trail = math.hypot(vx, vy) * 0.7 if dts is not None else 0.0
    cand = grid.in_rect(cx - reach - trail, cx + reach + trail, cy - reach - trail, cy + reach + trail) if grid else range(cloud.k)
    z0 = box["center"][2] - box["size"][2] / 2 - m
    z1 = box["center"][2] + box["size"][2] / 2 + m
    out = []
    for i in cand:
        x, y = float(xs[i]), float(ys[i])
        if dts is not None:
            dt = float(dts[i])
            if math.isfinite(dt):
                x -= vx * dt
                y -= vy * dt
        if not point_in_box_bev(x, y, box["center"], size, box["yaw"]):
            continue
        if not radar and zs is not None:
            z = float(zs[i])
            if math.isfinite(z) and not z0 <= z <= z1:
                continue
        out.append(i)
    return out


# ---------------------------------------------------------------- persistent tier (W30)

_CODE = ("gtdebug_backend.sensors.derived", "gtdebug_backend.sensors.npkernels", "gtdebug_backend.sensors.points",
         "gtdebug_backend.sensors.vec", "gtdebug_backend.geometry", "gtdebug_backend.radar_scans.*")
P_COLS = PS.producer("sensors.derived_columns", "1", _CODE, ram_caches=("player.frame_contexts",), kind="arrays",
                     description="derived point columns per frame / sensor / field group (+ point -> GT box owner)")
P_MEMBERS = PS.producer("sensors.box_members", "1", _CODE, ram_caches=("player.frame_contexts",), kind="arrays",
                        description="point indices per GT / detection box (CSR)")
P_FRAME = PS.producer("sensors.frame_scalars", "1", _CODE, ram_caches=("player.frame_contexts",), kind="json",
                      description="ground model and static boundary of a frame")


def frame_inputs(run: Run, seq: str, index: int) -> list:
    """Input identity of everything a frame context reads: manifest (sensor specs, mounts), the frame JSON and its
    neighbours (ego-pose finite difference), the tensor blob + index (points)."""
    if run.virtual:
        return [run.key, seq, int(index), run.identity]
    paths = [os.path.join(run.path, "manifest.json"), run.frame_path(seq, index)]
    for j in (run.prev_index(seq, index), run.next_index(seq, index)):
        if j is not None:
            paths.append(run.frame_path(seq, j))
    with contextlib.suppress(Exception):     # no tensors / bad path: the frame JSON identity is enough
        paths.extend(run.tensor_paths(seq, index))
    return [run.key, seq, int(index), PS.file_identity(paths)]


def _csr(m: dict) -> dict:
    """{box id: [point indices]} -> CSR columns (ids int64, offsets int64, idx int32)."""
    ids = array.array("q", [int(k) for k in m])
    offs = array.array("q", [0])
    idx = array.array("i")
    for v in m.values():
        idx.extend(v)
        offs.append(len(idx))
    return {"ids": ids, "offsets": offs, "idx": idx}


def _uncsr(cols: dict) -> dict[int, list[int]]:
    ids, offs, idx = cols["ids"], cols["offsets"], cols["idx"]
    out = {}
    for j in range(len(ids)):
        a, b = int(offs[j]), int(offs[j + 1])
        part = idx[a:b]
        out[int(ids[j])] = part.tolist() if hasattr(part, "tolist") else list(part)
    return out


# ---------------------------------------------------------------- frame context


RADAR_DERIVED = ("sensor_azimuth_deg", "abs_vr_og", "is_static", "static_doppler_expected_mps", "ego_doppler_mps",
                 "ego_comp_residual_mps", "box_doppler_residual_mps")
RADAR_SCAN_DERIVED = ("scan_age", "model_used")      # package radar_scans; absent when radar_scans.enabled is off
COMMON_DERIVED = ("range_m", "azimuth_deg", "elevation_deg", "sensor_range_m", "height_above_ground_m", "gt_id",
                  "box_class")
# numpy path: derived columns are computed per group, only when one of the group's fields is asked for
_GROUP_OF = {"range_m": "geo", "azimuth_deg": "geo", "elevation_deg": "geo", "sensor_range_m": "geo",
             "sensor_azimuth_deg": "geo", "static_doppler_expected_mps": "geo", "height_above_ground_m": "ground",
             "gt_id": "box", "box_class": "box", "abs_vr_og": "doppler", "is_static": "doppler",
             "ego_doppler_mps": "doppler", "ego_comp_residual_mps": "doppler", "box_doppler_residual_mps": "doppler",
             "scan_age": "scans", "model_used": "scans"}


def scan_config() -> dict:
    """``radar_scans.*`` settings by short name (the declared defaults when the registry cannot resolve them)."""
    out = dict(scan_settings.DEFAULTS)
    try:
        from ..settings.registry import get as sget
    except ImportError:
        return out
    for k, d in scan_settings.DEFAULTS.items():
        v = sget(f"radar_scans.{k}", d)
        out[k] = v if type(v) is type(d) else d
    return out


def scans_enabled() -> bool:
    return bool(scan_config()["enabled"])


def derived_names(kind: str) -> list[str]:
    """Derived column names of a sensor kind, in the order the points route lists them."""
    radar = kind == "radar"
    return list(COMMON_DERIVED) + (list(RADAR_DERIVED) if radar else []) + (list(RADAR_SCAN_DERIVED) if radar and scans_enabled() else [])


class FrameContext:
    """Everything derived for one frame, computed lazily and cached (process-wide registered cache, see
    frame_context). Thread-safe: one lock per frame serialises the lazy computations, so concurrent requests of one
    frame switch (points, boxes, histogram, scatter) compute each quantity once."""

    def __init__(self, run: Run, seq: str, index: int):
        self.run, self.seq, self.index = run, seq, index
        self.frame = run.frame(seq, index)
        self.clouds = frame_clouds(run, seq, index)
        self.specs = {s["id"]: s for s in sensor_specs(run)}
        self.gts = [g for g in self.frame.get("gt", []) if not g.get("ignore")]
        self.dets = list(self.frame.get("detections", []))
        self._lock = threading.RLock()
        self._ego: dict | None = None
        self._ego_done = False
        self._ground: GroundModel | None = None
        self._grids: dict = {}
        self._members: dict = {}
        self._derived: dict = {}
        self._boundary: dict | None = None
        self._geo: dict = {}
        self._scan: dict[str, scan_kernel.ScanResult] = {}
        self._scan_params: scan_prm.ScanParams | None = None
        self.cache_key: tuple | None = None
        self._inputs: list | None = None
        self.loaded: dict[str, int] = {"disk": 0, "computed": 0}    # persistent-tier loads vs computations

    # ---- persistent tier (W30): content keys over this frame's input files
    def _pkey(self, prod: PS.Producer, *params: Any) -> str:
        if self._inputs is None:
            self._inputs = frame_inputs(self.run, self.seq, self.index)
        return PS.content_key(prod, self._inputs, list(params))

    def _persist(self, prod: PS.Producer, key: str, cols: dict | None = None, value: Any = None) -> None:
        t = PS.tier_for(self.run)
        if t is None:
            return
        if cols is not None:
            t.put_arrays(prod, key, cols, runs=[self.run.key])
        else:
            t.put_json(prod, key, value, runs=[self.run.key])

    def _cols_key(self, sid: str, group: str, numpy: bool) -> str:
        """Persistent key of a derived-column group; the scan columns also depend on k, window, latency table and kernel version."""
        if group == "scans":
            return self._pkey(P_COLS, sid, group, numpy, self.scan_params.key())
        if group == "cols":      # stdlib path: all columns in one entry, with or without the scan columns
            return self._pkey(P_COLS, sid, group, numpy, scans_enabled(), self.scan_params.key())
        return self._pkey(P_COLS, sid, group, numpy)

    @property
    def scan_params(self) -> scan_prm.ScanParams:
        """Radar accumulation parameters of the run (manifest, else the model default; radar_scans/params.py)."""
        if self._scan_params is None:
            self._scan_params = scan_prm.params_for(self.run.manifest)
        return self._scan_params

    def scan_result(self, sid: str) -> scan_kernel.ScanResult:
        """scan_age / model_used of a radar sensor plus the facts of the cloud. A kernel failure gives NaN columns and a status
        (``failed`` set), never an exception: the rest of the frame keeps working."""
        with self._lock:
            res = self._scan.get(sid)
            if res is None:
                c = self.clouds[sid]
                try:
                    res = scan_kernel.compute(scan_kernel.model_columns(c), self.scan_params)
                except Exception as e:      # the scan analysis must never break the player: NaN columns and a status instead
                    res = scan_kernel.failed(c.k, self._np(sid), f"kernel_error: {type(e).__name__}: {e}"[:200])
                self._scan[sid] = res
            return res

    def _load_cols(self, sid: str, group: str, numpy: bool) -> dict | None:
        t = PS.tier_for(self.run)
        if t is None:
            return None
        got = t.get_arrays(P_COLS, self._cols_key(sid, group, numpy), numpy=numpy)
        if got is None:
            return None
        cols = got[0]
        k = self.clouds[sid].k
        if any(len(v) != k for v in cols.values()):
            return None          # cannot happen for one content key; never serve a mismatching column
        self.loaded["disk"] += 1
        return cols

    def _load_group(self, sid: str, group: str) -> bool:
        """numpy path: the field group's columns (+ the point -> box owner for group "box") from the disk tier."""
        cols = self._load_cols(sid, group, True)
        if cols is None:
            return False
        pb = cols.pop("__pb", None)
        with self._lock:
            if pb is not None and ("pb", sid) not in self._derived:
                self._derived[("pb", sid)] = pb
            self._derived.setdefault(("np", sid, group), cols)
        self._grew()
        return True

    # ---- lazily computed frame-level quantities
    @property
    def ego(self) -> dict | None:
        if not self._ego_done:
            with self._lock:
                if not self._ego_done:
                    self._ego = ego_motion(self.run, self.seq, self.index, self.clouds)
                    self._ego_done = True
        return self._ego

    @property
    def ground(self) -> GroundModel:
        g = self._ground
        if g is None:
            with self._lock:
                g = self._ground
                if g is None:
                    key = self._pkey(P_FRAME, "ground", vec.enabled())
                    t = PS.tier_for(self.run)
                    v = t.get_json(P_FRAME, key) if t is not None else PS.MISS
                    if isinstance(v, dict) and "cells" in v:
                        g = GroundModel(v["cells"], v["default"], v["source"])
                        self.loaded["disk"] += 1
                    else:
                        lidar = next((c for c in self.clouds.values() if c.kind == "lidar"), None)
                        with PS.derive_stage("ground model"):
                            g = GroundModel.from_lidar(lidar)
                        self.loaded["computed"] += 1
                        self._persist(P_FRAME, key, value={"cells": g.cells, "default": g.default,
                                                           "source": g.source})
                    self._ground = g
        return g

    @property
    def has_gt(self) -> bool:
        return bool(self.frame.get("gt"))

    def _np(self, sid: str) -> bool:
        return vec.enabled() and vec.is_array(self.clouds[sid].col("x"))

    def _grew(self) -> None:
        if self.cache_key is not None:
            FRAME_CTX_CACHE.recost(self.cache_key)

    def nbytes(self) -> int:
        n = sum(cloud_nbytes(c) for c in self.clouds.values())
        for g in self._grids.values():
            n += int(getattr(g, "nbytes", 0)) or 64 * sum(len(v) for v in g.d.values())
        for d in list(self._derived.values()):
            if isinstance(d, dict):
                n += sum(int(getattr(v, "nbytes", 0) or len(v) * 4) for v in d.values())
            else:
                n += int(getattr(d, "nbytes", 0) or len(d) * 8)
        for m in list(self._members.values()):
            n += 8 * sum(len(v) for v in m.values()) + 64 * len(m)
        for g in list(self._geo.values()):
            n += sum(int(getattr(v, "nbytes", 0)) for v in g.values())
        if self._ground is not None:
            n += 96 * len(self._ground.cells)
        return n + 4096

    def grid(self, sid: str):
        g = self._grids.get(sid)
        if g is None:
            with self._lock:
                g = self._grids.get(sid)
                if g is None:
                    c = self.clouds[sid]
                    if self._np(sid):
                        from . import npkernels as K
                        g = K.NpPointGrid(c.col("x"), c.col("y"), c.k)
                    else:
                        g = PointGrid(c.col("x"), c.col("y"), c.k)
                    self._grids[sid] = g
            self._grew()
        return g

    def mounts(self, sid: str) -> dict[int, dict]:
        return radar_mounts(self.clouds[sid].spec)

    def mount_of(self, sid: str, i: int) -> tuple[dict, str]:
        c = self.clouds[sid]
        if c.kind == "radar":
            roles = c.col("device_role")
            ms = self.mounts(sid)
            if roles is not None:
                r = float(roles[i])
                if math.isfinite(r) and int(r) in ms:
                    return ms[int(r)], "sensor mount"
            return ORIGIN, "vehicle origin (no mount in manifest)"
        lm = lidar_mount(c.spec)
        return (lm, "sensor mount") if lm else (ORIGIN, "vehicle origin (no mount in manifest)")

    def members(self, sid: str, kind: str = "gt") -> dict[int, list[int]]:
        """box id -> point indices (GT without ignore boxes, or detections)."""
        key = (sid, kind)
        if key not in self._members:
            pkey = self._pkey(P_MEMBERS, sid, kind, vec.enabled())
            t = PS.tier_for(self.run)
            got = t.get_arrays(P_MEMBERS, pkey, numpy=vec.enabled()) if t is not None else None
            if got is not None:
                with self._lock:
                    self._members.setdefault(key, _uncsr(got[0]))
                self.loaded["disk"] += 1
                self._grew()
                return self._members[key]
            grid = self.grid(sid)
            with self._lock:
                if key not in self._members:
                    boxes = self.gts if kind == "gt" else self.dets
                    with PS.derive_stage(f"box members {sid}/{kind}"):
                        self._members[key] = {b["id"]: box_points(self.clouds[sid], b, grid) for b in boxes}
                    self.loaded["computed"] += 1
                    self._persist(P_MEMBERS, pkey, cols=_csr(self._members[key]))
            self._grew()
        return self._members[key]

    def point_box(self, sid: str):
        """Per point: GT id of the containing box (-1 none; the nearest box centre wins on overlap).
        A list (stdlib) or an int64 numpy array (numpy path)."""
        key = ("pb", sid)
        if key not in self._derived:
            if self._np(sid):
                if self._load_group(sid, "box") and key in self._derived:
                    return self._derived[key]
            elif self._load_stdlib_cols(sid, scans_enabled()) and key in self._derived:
                return self._derived[key]
            mem = self.members(sid, "gt")
            with self._lock:
                if key not in self._derived:
                    c = self.clouds[sid]
                    if self._np(sid):
                        from . import npkernels as K
                        self._derived[key] = K.point_box(c, self.gts, mem)
                    else:
                        self._derived[key] = self._point_box_stdlib(sid, mem)
            self._grew()
        return self._derived[key]

    def _point_box_stdlib(self, sid: str, mem: dict) -> list[int]:
        c = self.clouds[sid]
        owner = [-1] * c.k
        best = [math.inf] * c.k
        gts = {g["id"]: g for g in self.gts}
        xs, ys = c.col("x"), c.col("y")
        assert xs is not None and ys is not None
        for gid, idxs in mem.items():
            g = gts[gid]
            for i in idxs:
                d = math.hypot(float(xs[i]) - g["center"][0], float(ys[i]) - g["center"][1])
                if d < best[i]:
                    best[i], owner[i] = d, gid
        return owner

    # ---- derived columns
    def derived_names(self, sid: str) -> list[str]:
        return derived_names(self.clouds[sid].kind)

    def derived(self, sid: str, name: str):
        """One derived column (float32: numpy array or array.array), None when not a derived field of this sensor."""
        if name not in self.derived_names(sid):
            return None
        if not self._np(sid):
            return self.derived_columns(sid)[name]
        key = ("np", sid, _GROUP_OF[name])
        if key not in self._derived:
            self._compute_group(sid, _GROUP_OF[name])
        return self._derived[key][name]

    def _geometry(self, sid: str) -> dict:
        g = self._geo.get(sid)
        if g is None:
            from . import npkernels as K
            c = self.clouds[sid]
            g = K.geometry(c, self.mounts(sid) if c.kind == "radar" else {}, lidar_mount(c.spec), ORIGIN,
                           self.ego if c.kind == "radar" else None)
            self._geo[sid] = g      # float64 temporaries, dropped once every group of this sensor exists
        return g

    def _compute_group(self, sid: str, group: str) -> None:
        from . import npkernels as K
        if ("np", sid, group) in self._derived or self._load_group(sid, group):
            return
        if group == "scans":
            self._compute_scans(sid)
            return
        c = self.clouds[sid]
        radar = c.kind == "radar"
        owner = self.point_box(sid) if group in ("box", "doppler") else None
        ground = self.ground if group == "ground" else None
        if radar:
            _ = self.ego
        with self._lock:
            key = ("np", sid, group)
            if key in self._derived:
                return
            with PS.derive_stage(f"derived {sid}/{group}"):
                g = self._geometry(sid)
                if group == "geo":
                    cols = K.geometry_columns(g, radar)
                elif group == "ground":
                    assert ground is not None
                    cols = K.height_column(g, ground.heights(g["x"], g["y"]))
                elif group == "box":
                    cols = K.box_columns(g, owner, self.gts)
                else:
                    cols = K.doppler_columns(g, c, owner, self.gts)
            self._derived[key] = cols
            self.loaded["computed"] += 1
            out = dict(cols)
            if group == "box" and owner is not None:
                out["__pb"] = owner
            self._persist(P_COLS, self._cols_key(sid, group, True), cols=out)
            groups = {"geo", "ground", "box"} | ({"doppler"} if radar else set())
            if all(("np", sid, gr) in self._derived for gr in groups):
                self._geo.pop(sid, None)
        self._grew()

    def _compute_scans(self, sid: str) -> None:
        with self._lock:
            key = ("np", sid, "scans")
            if key in self._derived:
                return
            with PS.derive_stage(f"derived {sid}/scans"):
                res = self.scan_result(sid)
                cols = {"scan_age": res.scan_age, "model_used": res.model_used}
            self._derived[key] = cols
            self.loaded["computed"] += 1
            if not res.failed:
                self._persist(P_COLS, self._cols_key(sid, "scans", True), cols=cols)
        self._grew()

    def derived_columns(self, sid: str) -> dict:
        """All derived columns of a sensor, {name: float32 column} in derived_names order."""
        if self._np(sid):
            return {n: self.derived(sid, n) for n in self.derived_names(sid)}
        on = scans_enabled()
        key = ("cols", sid, on)             # the scan switch is part of the RAM key: a toggle never meets a stale column set
        if key not in self._derived and not self._load_stdlib_cols(sid, on):
            self.point_box(sid)
            _ = self.ground, self.ego
            with self._lock:
                if key not in self._derived:
                    with PS.derive_stage(f"derived {sid} (stdlib)"):
                        self._derived[key] = self._derived_stdlib(sid)
                    self.loaded["computed"] += 1
                    pb = self._derived[("pb", sid)]
                    if not (on and self.clouds[sid].kind == "radar" and self.scan_result(sid).failed):      # a failed scan kernel is never persisted
                        self._persist(P_COLS, self._cols_key(sid, "cols", False),
                                      cols={**self._derived[key], "__pb": array.array("q", pb)})
            self._grew()
        return self._derived[key]

    def _load_stdlib_cols(self, sid: str, on: bool) -> bool:
        """stdlib path: all derived columns (+ owner) of a sensor from the disk tier."""
        if ("cols", sid, on) in self._derived:
            return True
        cols = self._load_cols(sid, "cols", False)
        if cols is None:
            return False
        pb = cols.pop("__pb", None)
        with self._lock:
            if pb is not None and ("pb", sid) not in self._derived:
                self._derived[("pb", sid)] = list(pb)
            self._derived.setdefault(("cols", sid, on), cols)
        self._grew()
        return True

    # ---- derived columns for a whole cloud
    def _derived_stdlib(self, sid: str) -> dict:
        c = self.clouds[sid]
        xs, ys, zs = c.col("x"), c.col("y"), c.col("z")
        k = c.k
        radar = c.kind == "radar"
        out: dict[str, list[float]] = {n: [NAN] * k for n in (
            "range_m", "azimuth_deg", "elevation_deg", "sensor_range_m", "height_above_ground_m", "gt_id", "box_class")}
        if radar:
            for n in ("sensor_azimuth_deg", "abs_vr_og", "is_static", "static_doppler_expected_mps", "ego_doppler_mps",
                      "ego_comp_residual_mps", "box_doppler_residual_mps"):
                out[n] = [NAN] * k
            if scans_enabled():
                res = self.scan_result(sid)
                out["scan_age"], out["model_used"] = list(res.scan_age), list(res.model_used)
        og = c.col("radial_velocity_over_ground") if radar else None
        raw = c.col("radial_velocity") if radar else None
        owner = self._derived[("pb", sid)]
        gts = {g["id"]: g for g in self.gts}
        ground = self.ground
        mount_cache: dict = {}
        roles = c.col("device_role") if radar else None
        lm = lidar_mount(c.spec) or ORIGIN
        for i in range(k):
            x, y = float(xs[i]), float(ys[i])
            z = float(zs[i]) if zs is not None else NAN
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            out["range_m"][i] = math.hypot(x, y)
            out["azimuth_deg"][i] = math.degrees(math.atan2(y, x))
            if radar:
                r = float(roles[i]) if roles is not None else NAN
                m = mount_cache.get(r)
                if m is None:
                    m, _ = self.mount_of(sid, i)
                    mount_cache[r] = m
            else:
                m = lm
            ux, uy, hr = los(x, y, m)
            dz = (z - m["z"]) if math.isfinite(z) else 0.0
            out["sensor_range_m"][i] = math.hypot(hr, dz)
            out["elevation_deg"][i] = math.degrees(math.atan2(dz, hr)) if math.isfinite(z) else NAN
            if math.isfinite(z):
                out["height_above_ground_m"][i] = z - ground.height(x, y)
            gid = owner[i]
            out["gt_id"][i] = float(gid)
            out["box_class"][i] = float(gts[gid]["cls"]) if gid >= 0 else -1.0
            if not radar:
                continue
            rel = math.atan2(uy, ux) - m.get("yaw", 0.0)
            out["sensor_azimuth_deg"][i] = math.degrees(math.atan2(math.sin(rel), math.cos(rel)))
            vs = sensor_velocity(self.ego, m)
            if vs is not None:
                out["static_doppler_expected_mps"][i] = -(vs[0] * ux + vs[1] * uy)
            a = float(og[i]) if og is not None else NAN
            if math.isfinite(a):
                out["abs_vr_og"][i] = abs(a)
                out["is_static"][i] = 1.0 if abs(a) < STATIC_VR_OG else 0.0
                b = float(raw[i]) if raw is not None else NAN
                if math.isfinite(b):
                    out["ego_doppler_mps"][i] = a - b
                    if vs is not None:
                        out["ego_comp_residual_mps"][i] = (a - b) - (vs[0] * ux + vs[1] * uy)
                if gid >= 0 and gts[gid].get("velocity_known", True) is not False:
                    gv = gts[gid].get("velocity") or [0.0, 0.0]
                    out["box_doppler_residual_mps"][i] = a - (gv[0] * ux + gv[1] * uy)
        # float32 arrays, as the points route sends them: 4 B instead of ~32 B per value (a real 380k-point lidar
        # frame: ~11 MB instead of ~75 MB per cached frame context)
        return {n: array.array("f", v) for n, v in out.items()}

    def column(self, sid: str, name: str):
        """Raw (alias-aware), derived or synthetic column; None when unknown."""
        c = self.clouds[sid]
        col = c.col(name)
        if col is not None:
            return col
        if name == "synthetic_tag":
            return c.extra.get("synthetic_tag")
        return self.derived(sid, name)

    @staticmethod
    def _static_bins_stdlib(c: PointCloud, owner) -> dict:
        og, xs, ys = c.col("radial_velocity_over_ground"), c.col("x"), c.col("y")
        assert og is not None and xs is not None and ys is not None
        bins: dict = {"left": {}, "right": {}}
        for i in range(c.k):
            a, x, y = float(og[i]), float(xs[i]), float(ys[i])
            if not (math.isfinite(a) and abs(a) < STATIC_VR_OG and abs(x) < 100 and 5.0 < abs(y) < 45.0):
                continue
            if owner[i] >= 0:
                continue
            side = "left" if y > 0 else "right"
            b = math.floor(abs(y))
            e = bins[side].setdefault(b, {"n": 0, "cells": set(), "x0": x, "x1": x, "sy": 0.0})
            e["n"] += 1
            e["cells"].add(math.floor(x / 5.0))
            e["x0"], e["x1"] = min(e["x0"], x), max(e["x1"], x)
            e["sy"] += abs(y)
        return bins

    # ---- static boundary (guard rail / wall line) from static radar points
    def static_boundary(self) -> dict:
        if self._boundary is not None:
            return self._boundary
        key = self._pkey(P_FRAME, "boundary", vec.enabled())
        t = PS.tier_for(self.run)
        v = t.get_json(P_FRAME, key) if t is not None else PS.MISS
        if isinstance(v, dict) and "left" in v:
            self._boundary = v
            self.loaded["disk"] += 1
            return v
        with PS.derive_stage("static boundary"):
            res = self._static_boundary()
        self.loaded["computed"] += 1
        self._persist(P_FRAME, key, value=res)
        self._boundary = res
        return res

    def _static_boundary(self) -> dict:
        res: dict = {"left": None, "right": None}
        for sid, c in self.clouds.items():
            if c.kind != "radar":
                continue
            og = c.col("radial_velocity_over_ground")
            if og is None:
                continue
            # 1 m lateral bins of static points; a boundary is a LINE: many points spread along x (>= 6 distinct 5 m
            # cells over >= 40 m), so compact static clusters (parked cars) do not qualify. The innermost line wins.
            # Points inside GT boxes (parked cars) are skipped when GT exists; without GT a parked row can form a line.
            owner = self.point_box(sid)
            if vec.enabled() and vec.is_array(og):
                from . import npkernels as K
                bins = K.static_bins(c, owner, STATIC_VR_OG)
            else:
                bins = self._static_bins_stdlib(c, owner)
            for side, h in bins.items():
                for b in sorted(h):
                    e = dict(h[b])
                    nb = h.get(b + 1)
                    if nb:  # a line straddling two bins
                        e = {"n": e["n"] + nb["n"], "cells": e["cells"] | nb["cells"], "x0": min(e["x0"], nb["x0"]),
                             "x1": max(e["x1"], nb["x1"]), "sy": e["sy"] + nb["sy"]}
                    if e["n"] >= 10 and len(e["cells"]) >= 6 and e["x1"] - e["x0"] >= 40.0:
                        if res[side] is None or e["sy"] / e["n"] < res[side]["abs_y_m"] - 2.0:
                            res[side] = {"abs_y_m": e["sy"] / e["n"], "points": e["n"], "sensor": sid,
                                         "x_extent_m": [e["x0"], e["x1"]]}
                        break
        return res


# Process-wide, registered with the RAM ResourceRegistry ("player.frame_contexts"). A real frame (lidar 380k + radar
# 100k points) costs ~40 MB once grids and derived columns exist (numpy path); the bound is bytes, measured as the
# context grows (FrameContext.nbytes, recost after each lazy computation).
CTX_MAX_BYTES = 512 * 2**20
FRAME_CTX_CACHE = CostLRU(32, CTX_MAX_BYTES, lambda fc: fc.nbytes(), min_entries=2, name="player.frame_contexts")
FRAME_CTX_CACHE.shared_by_run = True
SHARED_RUN_CACHES.append(FRAME_CTX_CACHE)


def frame_context(run: Run, seq: str, index: int) -> FrameContext:
    """RAM LRU (``player.frame_contexts``) -> new context, whose derived parts read through the disk tier (W30)."""
    key = (*run.cache_key, seq, index, vec.enabled())
    if key in FRAME_CTX_CACHE:
        PS.ram_hit(f"frame context {seq}#{index}")

    def build() -> FrameContext:
        fc = FrameContext(run, seq, index)
        fc.cache_key = key
        return fc

    return FRAME_CTX_CACHE.get(key, build)


# ---------------------------------------------------------------- one-point context (inspector, hints)


def point_context(fc: FrameContext, sid: str, i: int) -> dict:
    """Flat dict of raw fields, derived quantities and point-only context for hint evaluation."""
    c = fc.clouds[sid]
    if not 0 <= i < c.k:
        raise IndexError(f"point {i} out of range [0, {c.k})")
    ctx: dict = {"sensor": sid, "sensor_kind": c.kind, "has_gt": fc.has_gt}
    for n in c.names:
        ctx[n] = c.value(n, i)
    from .fields import ALIASES
    for a, n in ALIASES.items():
        if n in ctx:
            ctx[a] = ctx[n]
    d = fc.derived_columns(sid)
    for n, col in d.items():
        v = float(col[i])
        ctx[n] = v if math.isfinite(v) else None
    tag = c.extra.get("synthetic_tag")
    if tag is not None:
        ctx["synthetic_tag"] = int(tag[i])
    x, y = ctx.get("x"), ctx.get("y")
    gid = int(ctx["gt_id"]) if ctx.get("gt_id") is not None else -1
    ctx["in_gt_box"] = gid >= 0
    g = next((b for b in fc.gts if b["id"] == gid), None)
    classes = fc.run.classes
    ctx["box_class_name"] = classes[g["cls"]] if g is not None and 0 <= g["cls"] < len(classes) else None
    ctx["box_speed_mps"] = (math.hypot(*(g.get("velocity") or [0, 0])[:2])
                            if g is not None and g.get("velocity_known", True) is not False else None)
    det = None
    if x is not None and y is not None:
        for dd in fc.dets:
            if point_in_box_bev(x, y, dd["center"], (dd["size"][0] + 1.0, dd["size"][1] + 1.0), dd["yaw"]):
                if det is None or dd.get("score", 0) > det.get("score", 0):
                    det = dd
    ctx["in_det_box"] = det is not None
    ctx["det_score"] = det.get("score") if det else None
    ctx["in_ego_footprint"] = bool(x is not None and y is not None and EGO_FOOTPRINT[0] <= x <= EGO_FOOTPRINT[1]
                                   and EGO_FOOTPRINT[2] <= y <= EGO_FOOTPRINT[3])
    dtv = c.col("delta_t")
    ctx["delta_t_is_nan"] = bool(dtv is not None and not math.isfinite(float(dtv[i])))
    if x is None or y is None:
        return ctx
    lid = next((s for s, cc in fc.clouds.items() if cc.kind == "lidar"), None)
    if c.kind == "radar":
        if lid is not None:
            lc = fc.clouds[lid]
            lx, ly = lc.col("x"), lc.col("y")
            ctx["lidar_support_1m"] = sum(1 for j in fc.grid(lid).near(x, y, 1.0)
                                          if math.hypot(float(lx[j]) - x, float(ly[j]) - y) <= 1.0)
        else:
            ctx["lidar_support_1m"] = None
        xs, ys = c.col("x"), c.col("y")
        ctx["radar_neighbours_2m"] = sum(1 for j in fc.grid(sid).near(x, y, 2.0)
                                         if j != i and math.hypot(float(xs[j]) - x, float(ys[j]) - y) <= 2.0)
        sb = fc.static_boundary()
        side = sb["left"] if y > 0 else sb["right"]
        if side is not None:
            dist = abs(y) - side["abs_y_m"]
            ctx["static_boundary_dist_m"] = dist
            ctx["behind_static_boundary"] = dist > 1.0
        else:
            ctx["static_boundary_dist_m"] = None
            ctx["behind_static_boundary"] = None
        ctx["multipath_double_candidate"] = _multipath_candidate(fc, sid, i)
    else:
        rng = d["sensor_range_m"]
        az = d["azimuth_deg"]
        r0, a0 = float(rng[i]), float(az[i])
        inten = c.col("intensity")
        n_same = 0
        imax = None
        if vec.is_array(rng):
            from . import npkernels as K
            n_same, imax = K.same_range(rng, az, inten, i, r0, a0)
        for j in range(c.k) if not vec.is_array(rng) else ():
            if j == i:
                continue
            da = abs(az[j] - a0)
            if da > 180:
                da = 360 - da
            if da <= 2.0 and abs(rng[j] - r0) <= 0.3:
                n_same += 1
                if inten is not None:
                    v = float(inten[j])
                    if math.isfinite(v) and (imax is None or v > imax):
                        imax = v
        ctx["same_range_neighbours"] = n_same
        ctx["max_intensity_same_range"] = imax
        xs, ys, zs = c.col("x"), c.col("y"), c.col("z")
        z = ctx.get("z") or 0.0
        ctx["isolated"] = not any(j != i and math.dist((float(xs[j]), float(ys[j]), float(zs[j])), (x, y, z)) <= 0.5
                                  for j in fc.grid(sid).near(x, y, 0.5))
    return ctx


def _multipath_candidate(fc: FrameContext, sid: str, i: int) -> bool | None:
    c = fc.clouds[sid]
    d = fc.derived_columns(sid)
    rng, az = d["sensor_range_m"], d["azimuth_deg"]
    rcs, roles = c.col("rcs"), c.col("device_role")
    if rcs is None:
        return None
    r0, a0, s0 = float(rng[i]), float(az[i]), float(rcs[i])
    if not (math.isfinite(r0) and r0 > 6.0):
        return False
    if vec.is_array(rng):
        from . import npkernels as K
        return K.multipath(rng, az, rcs, roles, i, r0, a0, s0)
    role = float(roles[i]) if roles is not None else None
    for j in range(c.k):
        if j == i or (role is not None and float(roles[j]) != role):
            continue
        if abs(rng[j] - r0 / 2) <= 1.0 and abs(az[j] - a0) <= 2.0 and float(rcs[j]) >= s0 + 3.0:
            return True
    return False
