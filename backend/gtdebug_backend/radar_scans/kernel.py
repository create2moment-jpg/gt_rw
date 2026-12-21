"""The two per-point columns (``scan_age``, ``model_used``) of one radar cloud, in numpy and in pure Python.

Both implementations follow ``RadarPypillarsVoxelizer._create_valid_points_mask`` and give identical results (tests run both on
seeded random clouds): every comparison is done on float32 values, as the model does on its float32 point tensor.

Input: ``cols`` = {field name: indexable column}, ``model_names`` = the fields of the points tensor (the model input; merged
debug columns are not part of it). A NaN in any of them makes the point invalid, exactly like ``torch.isnan(points).any``.
The needed fields are ``delta_t``, ``device_role``, ``device_model`` and ``radial_velocity_over_ground``.

Output ``ScanResult``: float32 columns (numpy arrays or ``array('f')``, the type of the input) and the cloud facts the box card
shows. Whenever the filter cannot be evaluated (a needed field is missing, the model would assert on the generations, the
generation has no latency entry) ``model_used`` is NaN and ``status`` says why; ``scan_age`` only needs ``delta_t`` and
``device_role``. A role or generation value that is not a finite number below 2**62 cannot be converted to an integer (undefined in
the reference); such points take no part in the generation / sensor sets.
"""
from __future__ import annotations

import math
from array import array
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..sensors import vec
from . import point_filter as PF
from .params import FALLBACK_GEN, FIELD_ALIASES, MODEL_POINT_FIELDS, ScanParams

NAN = float("nan")
NEEDED = MODEL_POINT_FIELDS
_ID_LIMIT = 2.0 ** 62
STATUS_MIXED = "model_asserts_mixed_gen"
STATUS_UNKNOWN_GEN = "unknown_gen"
STATUS_MISSING = "missing_fields"
STATUS_NO_VALID = "no_valid_points"
STATUS_DELTA_T_UNITS = "model_asserts_delta_t_units"
STATUS_FILTER = "radar_point_filter"
_BIG_CLOUD = 1000                       # the voxelizer's delta_t sanity checks only run above this many used points
_MAX_SCANS_OK = 12


@dataclass
class ScanResult:
    """``scan_age`` / ``model_used`` columns plus what the box card needs. ``status`` None = the filter was evaluated."""

    scan_age: Any
    model_used: Any
    status: str | None = None
    gen: int | None = None
    latency_s: float | None = None
    scans_per_role: dict[int, int] = field(default_factory=dict)        # distinct delta_t of the sensor (all finite points)
    eligible_per_role: dict[int, int] = field(default_factory=dict)     # of those: valid points, not newer than the latency
    failed: bool = False                                                # the kernel raised: columns are NaN, nothing is persisted


def f32(x: float) -> float:
    """``x`` rounded to float32 (the value the model compares)."""
    return array("f", [x])[0]


def _numpy() -> Any:
    """The numpy module (loaded on first use)."""
    if not vec.available():
        raise RuntimeError("numpy is not installed")
    return vec.np


def _usable_id(v: float) -> bool:
    return math.isfinite(v) and abs(v) < _ID_LIMIT


def _nan_columns(k: int, np_mode: bool) -> tuple[Any, Any]:
    if np_mode:
        a = _numpy().full(k, NAN, dtype=_numpy().float32)
        return a, a.copy()
    return array("f", [NAN]) * k, array("f", [NAN]) * k


def model_columns(cloud: Any) -> dict[str, Any]:
    """The model-input columns of a point cloud, by canonical name (aliases such as ``vr_og`` / ``sensor_id`` resolved).

    ``cloud`` is a ``PointCloud`` (``names`` = the fields of the points tensor, ``cols``); merged debug columns and any other
    manifest field are left out, so a NaN in them never invalidates a point (the model never sees them).
    """
    out: dict[str, Any] = {}
    for n in cloud.names:
        key = FIELD_ALIASES.get(n, n)
        if (key in NEEDED or key in PF.EXTRA_FIELDS) and key not in out and n in cloud.cols:
            out[key] = cloud.cols[n]
    return out


def _missing(cols: Mapping[str, Any]) -> list[str]:
    return [n for n in NEEDED if n not in cols]


def compute(cols: Mapping[str, Any], p: ScanParams) -> ScanResult:
    """numpy when the columns are numpy arrays and numpy is enabled, else pure Python. ``cols`` = ``model_columns(cloud)``."""
    first = cols.get("delta_t")
    if vec.enabled() and first is not None and vec.is_array(first):
        return compute_np(cols, p)
    return compute_py(cols, p)


def _nan_result(age: Any, k: int, np_mode: bool, status: str, **kw: Any) -> ScanResult:
    return ScanResult(age, _nan_columns(k, np_mode)[0], status, **kw)


# ------------------------------------------------------------------------------------------------ numpy


def _scan_age_np(role: Any, dt: Any) -> Any:
    """Rank of each point's delta_t among the distinct delta_t of its role, newest (largest) first; NaN when either is not finite."""
    np = _numpy()
    out = np.full(role.shape[0], np.nan, dtype=np.float32)
    idx = np.flatnonzero(np.isfinite(role) & np.isfinite(dt))
    if idx.size == 0:
        return out
    r, d = role[idx], dt[idx]
    order = np.lexsort((-d, r))
    rs, ds = r[order], d[order]
    step = np.zeros(rs.size, dtype=np.int64)
    start = np.ones(rs.size, dtype=bool)
    if rs.size > 1:
        same = rs[1:] == rs[:-1]
        step[1:] = same & (ds[1:] != ds[:-1])
        start[1:] = ~same
    base = np.cumsum(step)
    age = base - np.maximum.accumulate(np.where(start, base, 0))
    ranked = np.empty(rs.size, dtype=np.float32)
    ranked[order] = age
    out[idx] = ranked
    return out


def compute_np(cols: Mapping[str, Any], p: ScanParams) -> ScanResult:
    np = _numpy()
    gone = _missing(cols)
    if "delta_t" not in cols or "device_role" not in cols:
        k = len(next(iter(cols.values()))) if cols else 0
        a, b = _nan_columns(k, True)
        return ScanResult(a, b, f"{STATUS_MISSING}: {', '.join(gone)}")
    dt = np.asarray(cols["delta_t"], dtype=np.float32)
    role = np.asarray(cols["device_role"], dtype=np.float32)
    k = int(dt.shape[0])
    age = _scan_age_np(role, dt)
    per_role: dict[int, int] = {}
    fin = np.isfinite(role) & np.isfinite(dt)
    for rv in np.unique(role[fin]):
        if _usable_id(float(rv)):                 # roles that truncate to the same integer add up
            per_role[int(rv)] = per_role.get(int(rv), 0) + int(np.unique(dt[fin & (role == rv)]).size)
    if gone:
        return _nan_result(age, k, True, f"{STATUS_MISSING}: {', '.join(gone)}", scans_per_role=per_role)
    model = np.asarray(cols["device_model"], dtype=np.float32)
    vr = np.asarray(cols["radial_velocity_over_ground"], dtype=np.float32)
    valid = np.ones(k, dtype=bool)
    for n in NEEDED:
        valid &= ~np.isnan(np.asarray(cols[n], dtype=np.float32))
    role_ok = valid & np.isfinite(role) & (np.abs(role) < _ID_LIMIT)
    if k and not role_ok.any():
        return ScanResult(age, np.zeros(k, dtype=np.float32), STATUS_NO_VALID, scans_per_role=per_role)
    gen_ok = valid & np.isfinite(model) & (np.abs(model) < _ID_LIMIT)
    gens = np.unique(np.trunc(model[gen_ok]).astype(np.int64)).tolist()
    if 5 in gens and 7 in gens:
        return _nan_result(age, k, True, STATUS_MIXED, scans_per_role=per_role)
    gen = int(gens[0]) if len(gens) == 1 else FALLBACK_GEN
    lut = p.latency_lut()
    if gen not in lut:
        return _nan_result(age, k, True, f"{STATUS_UNKNOWN_GEN}: {gen}", gen=gen, scans_per_role=per_role)
    lat = np.float32(lut[gen])
    temporal = np.zeros(k, dtype=bool)
    eligible: dict[int, int] = {}
    for r in np.unique(np.trunc(role[role_ok]).astype(np.int64)).tolist():
        smask = (role == np.float32(r)) & valid
        cand = np.unique(dt[smask & (dt <= lat)])
        kk = min(p.frames_per_sensor, int(cand.size))
        eligible[int(r)] = int(cand.size)
        if kk:
            temporal |= np.isin(dt, cand[-kk:]) & smask
    vel = np.abs(vr) <= np.float32(p.max_abs_vr)
    win = (dt >= np.float32(p.window_min)) & (dt <= np.float32(p.window_max))
    used = valid & vel & win & temporal
    bad = _delta_t_assertion(np, dt[used], bool(win.any()), p)
    if bad:
        return _nan_result(age, k, True, bad, gen=gen, latency_s=float(lat), scans_per_role=per_role, eligible_per_role=eligible)
    if p.point_filter:   # the capture ANDed the rules into the model's mask after its asserts: same order here
        try:
            used &= ~PF.drop_np(np, cols, p.point_filter)[0]
        except PF.FilterError as e:
            return _nan_result(age, k, True, f"{STATUS_FILTER}: {e}", gen=gen, latency_s=float(lat), scans_per_role=per_role,
                               eligible_per_role=eligible)
    return ScanResult(age, used.astype(np.float32), None, gen=gen, latency_s=float(lat), scans_per_role=per_role,
                      eligible_per_role=eligible)


def _delta_t_assertion(np: Any, dtv: Any, any_in_window: bool, p: ScanParams) -> str | None:
    """The voxelizer's own sanity asserts on the used points' delta_t (seconds, not milliseconds): status when one would fire."""
    if dtv.size and not bool(np.all(dtv > np.float32(-1.0))):
        return STATUS_DELTA_T_UNITS
    if dtv.size > _BIG_CLOUD and np.unique(dtv).size > _MAX_SCANS_OK and (not any_in_window or not float(dtv.max() - dtv.min()) < 1.0):
        return STATUS_DELTA_T_UNITS
    return None


# ------------------------------------------------------------------------------------------------ pure Python


def compute_py(cols: Mapping[str, Any], p: ScanParams) -> ScanResult:
    gone = _missing(cols)
    if "delta_t" not in cols or "device_role" not in cols:
        k = len(next(iter(cols.values()))) if cols else 0
        a, b = _nan_columns(k, False)
        return ScanResult(a, b, f"{STATUS_MISSING}: {', '.join(gone)}")
    dt = array("f", [float(x) for x in cols["delta_t"]])
    role = array("f", [float(x) for x in cols["device_role"]])
    k = len(dt)
    by_role: dict[float, set[float]] = {}
    for i in range(k):
        if math.isfinite(role[i]) and math.isfinite(dt[i]):
            by_role.setdefault(role[i], set()).add(dt[i])
    rank = {r: {d: j for j, d in enumerate(sorted(ds, reverse=True))} for r, ds in by_role.items()}
    age = array("f", [NAN]) * k
    for i in range(k):
        if math.isfinite(role[i]) and math.isfinite(dt[i]):
            age[i] = rank[role[i]][dt[i]]
    per_role: dict[int, int] = {}
    for r in sorted(by_role):
        if _usable_id(r):
            per_role[int(r)] = per_role.get(int(r), 0) + len(by_role[r])
    if gone:
        return _nan_result(age, k, False, f"{STATUS_MISSING}: {', '.join(gone)}", scans_per_role=per_role)
    model = array("f", [float(x) for x in cols["device_model"]])
    vr = array("f", [float(x) for x in cols["radial_velocity_over_ground"]])
    others = [cols[n] for n in NEEDED]
    valid = [not any(math.isnan(float(c[i])) for c in others) for i in range(k)]
    roles = sorted({int(role[i]) for i in range(k) if valid[i] and _usable_id(role[i])})
    if k and not roles:
        return ScanResult(age, array("f", [0.0]) * k, STATUS_NO_VALID, scans_per_role=per_role)
    gens = sorted({int(model[i]) for i in range(k) if valid[i] and _usable_id(model[i])})
    if 5 in gens and 7 in gens:
        return _nan_result(age, k, False, STATUS_MIXED, scans_per_role=per_role)
    gen = gens[0] if len(gens) == 1 else FALLBACK_GEN
    lut = p.latency_lut()
    if gen not in lut:
        return _nan_result(age, k, False, f"{STATUS_UNKNOWN_GEN}: {gen}", gen=gen, scans_per_role=per_role)
    lat = f32(lut[gen])
    temporal = [False] * k
    eligible: dict[int, int] = {}
    for r in roles:
        rf = f32(float(r))
        sidx = [i for i in range(k) if valid[i] and role[i] == rf]
        cand = sorted({dt[i] for i in sidx if dt[i] <= lat})
        kk = min(p.frames_per_sensor, len(cand))
        eligible[r] = len(cand)
        if kk:
            keep = set(cand[-kk:])
            for i in sidx:
                if dt[i] in keep:
                    temporal[i] = True
    vmax, wmin, wmax = f32(p.max_abs_vr), f32(p.window_min), f32(p.window_max)
    flags = [valid[i] and temporal[i] and abs(vr[i]) <= vmax and wmin <= dt[i] <= wmax for i in range(k)]
    dtv = [dt[i] for i in range(k) if flags[i]]
    big = len(dtv) > _BIG_CLOUD and len(set(dtv)) > _MAX_SCANS_OK
    if (dtv and not all(d > f32(-1.0) for d in dtv)) or (
            big and (not any(wmin <= d <= wmax for d in dt) or not f32(max(dtv) - min(dtv)) < 1.0)):
        return _nan_result(age, k, False, STATUS_DELTA_T_UNITS, gen=gen, latency_s=lat, scans_per_role=per_role, eligible_per_role=eligible)
    if p.point_filter:
        try:
            gone = PF.drop_py({n: [float(x) for x in cols[n]] for n in cols}, p.point_filter)[0]
        except PF.FilterError as e:
            return _nan_result(age, k, False, f"{STATUS_FILTER}: {e}", gen=gen, latency_s=lat, scans_per_role=per_role,
                               eligible_per_role=eligible)
        flags = [f and not g for f, g in zip(flags, gone, strict=True)]
    used = array("f", [1.0 if f else 0.0 for f in flags])
    return ScanResult(age, used, None, gen=gen, latency_s=lat, scans_per_role=per_role, eligible_per_role=eligible)


def failed(k: int, np_mode: bool, status: str) -> ScanResult:
    """Result of a cloud the kernel could not process: NaN columns and the reason."""
    a, b = _nan_columns(k, np_mode)
    return ScanResult(a, b, status, failed=True)
