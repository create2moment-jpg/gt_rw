"""Sensor health (owner request 2026-11-30: "helps debugging real data quickly"): is every sensor of the run spec
present and plausible in a frame, and across the sequence? Guide: features/sensor_health.md.

Rows (one per thing that can be missing): every point sensor (lidar / radar), every radar device (``device_role``)
of a radar, every camera view (``model.cameras`` + camera sensors), ``ego`` and ``gt``. Each row holds items
``{id, title, status ok|warn|fail, value, expected, hint}``; a row's status is its worst item.

Layers:
  measure_frame(run, seq, i)   raw per-frame measurements (counts, NaN / inf / constant fields, out-of-range counts,
                               radar roles, stream offsets, camera image files, calibration projection, ego, GT);
                               RAM LRU ``player.health`` + the derived disk tier (producer ``player.health``), keyed by
                               the frame's input files (frame JSON + neighbours, tensors, manifest) and its images
  baseline(run, seq)           sequence medians: point totals from the tensor index of every frame (no decode), radar
                               device counts over <= BASELINE_FRAMES sampled frames, the median frame interval
  evaluate(...)                statuses with the thresholds of the settings registry (player.health.*)
  frame_health / sequence_health / run_summary   the routes (ext/player.py) and the Diagnostics tab summary

Everything is an observation about the bundle (what the data holds), never about what the UI draws; the frontend's
"Display health" accounts for the drawing side.
"""
from __future__ import annotations

import itertools
import math
import os
import statistics
import struct
from typing import Any

from ..plugins.source_props import source_props
from ..resources import persist as PS
from ..store import LRU, SHARED_RUN_CACHES, NotFound, Run, SchemaError, safe_join
from ..store_virtual import VirtualRun
from . import vec
from .calibration import calibration_problems as basic_calibration_problems
from .calibration import principal_ray
from .points import load_cloud, sensor_specs

OK, WARN, FAIL = "ok", "warn", "fail"
BACKGROUND_HINT = "flight-recorder background frame: sensor data is captured only inside event windows (by design)"
SKIP = 3                      # strip code: not captured by design (recorder background frame)
_RANK = {OK: 0, WARN: 1, FAIL: 2}
CODE = {OK: 0, WARN: 1, FAIL: 2}

BASELINE_FRAMES = 15          # frames sampled for the radar-device medians
CALIB_SAMPLE = 1500           # reference points projected per camera
CALIB_MAX_RANGE_M = 80.0
# plausible value windows (out-of-range = outside; docs/sensors/radar.md, lidar.md; loader cut |x|,|y| < 304 m)
LIDAR_MAX_RANGE_M = 320.0
LIDAR_Z = (-8.0, 40.0)
RADAR_RCS_DBSM = (-60.0, 60.0)
RADAR_MAX_ABS_V = 70.0        # m/s (the GT radar voxelizer drops |v_og| > 50, radar_pypillars_voxelizer.py:163-226)
RADAR_MIN_RANGE_LIMIT_M = 320.0   # declared max ranges are often nominal (an export may infer them); real gen7 reaches 310 m
RADAR_LOADER_CAP = 100000     # the alliance radar loader keeps the first 100 000 points (alliance/loader/radar.py:136-171)
OOR_WARN, OOR_FAIL = 0.005, 0.05      # fraction of points out of range
EGO_MAX_SPEED = 70.0          # m/s
EGO_MAX_YAW_RATE = 1.0        # rad/s
EGO_MAX_ACCEL = 12.0          # m/s^2 between frames
# point-cloud fields the model consumes: all-NaN is a warning (F-58 for lidar delta_t); other fields all-NaN are a note
MODEL_FIELDS = {"x", "y", "z", "intensity", "delta_t", "rcs", "radial_velocity_over_ground", "radial_velocity"}
# fields that may legitimately be constant in a frame (per-scan time, device model, quality flags)
CONST_OK = ("point_time_offset", "device_model", "device_role", "quality", "range_min", "range_max", "delta_t")

OWNER = "backend/gtdebug_backend/sensors/health.py"
SETTINGS: list[dict] = [
    {"key": "player.health.seq_max_frames", "type": "int", "default": 400, "min": 10, "max": 5000, "unit": "frames",
     "group": "plot", "label": "Sensor health: frames per sequence strip",
     "description": "The sequence strip evaluates at most this many frames (evenly sampled above).", "owner": OWNER},
    {"key": "player.health.dropout_ratio", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0,
     "group": "plot", "label": "Sensor health: dropout ratio",
     "description": "A sensor / radar device with fewer points than this share of its sequence median is a dropout "
     "(warn; below a tenth of it or 0 points: fail).", "owner": OWNER},
    {"key": "player.health.spike_ratio", "type": "float", "default": 2.0, "min": 1.0, "max": 100.0,
     "group": "plot", "label": "Sensor health: spike ratio",
     "description": "More points than this multiple of the sequence median is a spike (warn).", "owner": OWNER},
    {"key": "player.health.time_offset_warn_ms", "type": "float", "default": 30.0, "min": 0.0, "max": 10000.0,
     "unit": "ms", "group": "plot", "label": "Sensor health: time offset warn",
     "description": "|sensor timestamp - frame timestamp| above this is a warning.", "owner": OWNER},
    {"key": "player.health.time_offset_fail_ms", "type": "float", "default": 50.0, "min": 0.0, "max": 10000.0,
     "unit": "ms", "group": "plot", "label": "Sensor health: time offset fail",
     "description": "|sensor timestamp - frame timestamp| above this fails (the dataset synchronisation keeps samples "
     "within +-50 ms of the target stream).", "owner": OWNER},
]
DEFAULTS = {s["key"].rsplit(".", 1)[1]: s["default"] for s in SETTINGS}

_MODS = ("gtdebug_backend.sensors.health", "gtdebug_backend.sensors.points", "gtdebug_backend.sensors.calibration",
         "gtdebug_backend.geometry")
P_HEALTH = PS.producer("player.health", "1", _MODS, ram_caches=("player.health",), kind="json",
                       description="sensor health raw measurements per frame (counts, NaN fields, ranges, images, "
                       "calibration, ego)")
RAW_CACHE = LRU(4096, name="player.health", max_bytes=24 * 2**20)
RAW_CACHE.shared_by_run = True
SEQ_CACHE = LRU(64, name="player.health_seq", max_bytes=16 * 2**20)
SEQ_CACHE.shared_by_run = True
SHARED_RUN_CACHES.extend([RAW_CACHE, SEQ_CACHE])


def config(run: str | None = None) -> dict:
    """Thresholds from the settings registry (defaults when it cannot resolve)."""
    try:
        from ..settings.registry import get as sget
    except Exception:
        return dict(DEFAULTS)
    out = {}
    for s in SETTINGS:
        k = s["key"].rsplit(".", 1)[1]
        v = sget(s["key"], s["default"], run)
        out[k] = v if isinstance(v, (int, float)) and not isinstance(v, bool) else s["default"]
    return out


def worst(statuses) -> str:
    w = OK
    for s in statuses:
        if _RANK.get(s, 0) > _RANK[w]:
            w = s
    return w


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _r(x: float | None, nd: int = 3) -> float | None:
    return None if x is None or not math.isfinite(x) else round(x, nd)


def item(iid: str, title: str, status: str, value: Any, expected: Any = None, hint: str | None = None,
         known: str | None = None) -> dict:
    """``known`` = id of a documented finding (docs/ground_truth/11_findings.md) this item reports on its own: it stays
    listed but does not count in row status, summaries or the sequence strip (a structural flag, never matched on text)."""
    out = {"id": iid, "title": title, "status": status, "value": value, "expected": expected, "hint": hint}
    if known:
        out["known"] = known
    return out


def _live(items: list[dict]) -> list[dict]:
    return [i for i in items if not i.get("known")]


# ================================================================================================ images


def image_info(path: str) -> dict:
    """{exists, bytes, format, width, height, complete, error}: header + trailer parse (no decoder needed). A JPEG
    must start with SOI, have a SOF with the size and end with EOI; a PNG needs the signature, IHDR and IEND."""
    out: dict = {"exists": False, "bytes": 0, "format": None, "width": None, "height": None, "complete": False,
                 "error": None}
    try:
        size = os.path.getsize(path)
    except OSError:
        out["error"] = "file not found"
        return out
    out["exists"], out["bytes"] = True, size
    try:
        with open(path, "rb") as fh:
            head = fh.read(min(size, 1 << 16))
            fh.seek(max(0, size - 64))
            tail = fh.read()
    except OSError as e:
        out["error"] = f"unreadable: {e}"
        return out
    return _image_header(out, head, tail)


def image_info_bytes(data: bytes) -> dict:
    """:func:`image_info` for an image that is no file (a run read from the original data)."""
    out = {"exists": True, "bytes": len(data), "format": None, "width": None, "height": None, "complete": False, "error": None}
    return _image_header(out, data[:1 << 16], data[-64:])


def _image_header(out: dict, head: bytes, tail: bytes) -> dict:
    if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24 and head[12:16] == b"IHDR":
        out["format"] = "png"
        out["width"], out["height"] = struct.unpack(">II", head[16:24])
        out["complete"] = b"IEND" in tail
    elif head.startswith(b"\xff\xd8"):
        out["format"] = "jpeg"
        i = 2
        while i + 9 < len(head):
            if head[i] != 0xFF:
                i += 1
                continue
            m = head[i + 1]
            if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7 or m == 0xFF:
                i += 1 if m == 0xFF else 2
                continue
            seg = struct.unpack(">H", head[i + 2:i + 4])[0]
            if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
                out["height"], out["width"] = struct.unpack(">HH", head[i + 5:i + 9])
                break
            i += 2 + seg
        out["complete"] = b"\xff\xd9" in tail
    else:
        out["error"] = "not a PNG or JPEG"
        return out
    if out["width"] is None:
        out["error"] = "no image size in the header"
    elif not out["complete"]:
        out["error"] = "truncated (no end marker)"
    return out


# ================================================================================================ calibration


def calibration_problems(cam: dict) -> list[str]:
    """Hard problems: matrix / intrinsics validity (sensors.calibration), principal ray, camera y axis down, optical axis
    near horizontal, mount position on the vehicle."""
    p = basic_calibration_problems(cam)
    if p:
        return p
    R, t, intr = cam["R"], cam["t"], cam["intrinsics"]
    u, v, valid = principal_ray(cam)
    if not valid or abs(u - intr["u0"]) > 2 or abs(v - intr["v0"]) > 2:
        p.append(f"optical axis projects to ({u:.0f}, {v:.0f}), expected (u0, v0)")
    if R[2][1] > -math.cos(math.radians(45)):
        p.append(f"camera y axis does not point down (vehicle z component {R[2][1]:+.2f}; rolled / flipped R?)")
    if abs(R[2][2]) > math.sin(math.radians(35)):
        p.append(f"optical axis pitched {math.degrees(math.asin(max(-1.0, min(1.0, R[2][2])))):+.0f} deg "
                 "(expected near horizontal)")
    if abs(t[0]) > 8 or abs(t[1]) > 3 or not 0.0 <= t[2] <= 4.5:
        p.append(f"mount t = ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) m is not on the vehicle")
    return p


def hfov_deg(cam: dict) -> float | None:
    intr, size = cam.get("intrinsics") or {}, cam.get("image_size")
    fu = _f(intr.get("fu"))
    if not fu or not (isinstance(size, list) and len(size) == 2):
        return None
    return min(360.0, math.degrees(float(size[0]) / fu))


def _ref_points(clouds: dict, gts: list) -> tuple[list[tuple[float, float, float]], str]:
    """Reference points for the projection check: sampled lidar (else radar) within CALIB_MAX_RANGE_M, else GT
    centres."""
    for kind in ("lidar", "radar"):
        for c in clouds.values():
            if c.kind != kind or not c.k:
                continue
            xs, ys, zs = c.col("x"), c.col("y"), c.col("z")
            if xs is None or ys is None or zs is None:
                continue
            if vec.enabled() and vec.is_array(xs):
                np = vec.np
                x, y, z = np.asarray(xs, np.float64), np.asarray(ys, np.float64), np.asarray(zs, np.float64)
                keep = np.flatnonzero(np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (np.hypot(x, y) < CALIB_MAX_RANGE_M))
                if keep.size > CALIB_SAMPLE:
                    keep = keep[:: math.ceil(keep.size / CALIB_SAMPLE)]
                pts = list(zip(x[keep].tolist(), y[keep].tolist(), z[keep].tolist(), strict=True))
            else:
                step = max(1, c.k // (CALIB_SAMPLE * 4))
                pts = []
                for i in range(0, c.k, step):
                    p = (float(xs[i]), float(ys[i]), float(zs[i]))
                    if all(math.isfinite(v) for v in p) and math.hypot(p[0], p[1]) < CALIB_MAX_RANGE_M:
                        pts.append(p)
                pts = pts[:: max(1, math.ceil(len(pts) / CALIB_SAMPLE))]
            if len(pts) >= 20:
                return pts, kind
    return [tuple(g["center"][:3]) for g in gts if isinstance(g.get("center"), list) and len(g["center"]) >= 3], "gt"


# ================================================================================================ measurements


def _field_stats(col: Any, k: int) -> dict:
    """{nan, inf, min, max, const} of one column."""
    if vec.enabled() and vec.is_array(col):
        np = vec.np
        a = np.asarray(col, dtype=np.float64)[:k]
        fin = np.isfinite(a)
        nfin = int(fin.sum())
        n_inf = int(np.isinf(a).sum())
        if nfin:
            f = a[fin]
            lo, hi = float(f.min()), float(f.max())
        else:
            lo = hi = None
        return {"nan": int(a.size - nfin - n_inf), "inf": n_inf, "min": _r(lo, 4), "max": _r(hi, 4),
                "const": bool(nfin > 10 and lo == hi)}
    n_nan = n_inf = nfin = 0
    lo = hi = None
    for i in range(k):
        v = float(col[i])
        if math.isnan(v):
            n_nan += 1
        elif math.isinf(v):
            n_inf += 1
        else:
            nfin += 1
            lo = v if lo is None or v < lo else lo
            hi = v if hi is None or v > hi else hi
    return {"nan": n_nan, "inf": n_inf, "min": _r(lo, 4), "max": _r(hi, 4), "const": bool(nfin > 10 and lo == hi)}


def _count_outside(col: Any, k: int, lo: float, hi: float) -> int:
    if col is None:
        return 0
    if vec.enabled() and vec.is_array(col):
        np = vec.np
        a = np.asarray(col, dtype=np.float64)[:k]
        fin = np.isfinite(a)
        return int((fin & ((a < lo) | (a > hi))).sum())
    n = 0
    for i in range(k):
        v = float(col[i])
        if math.isfinite(v) and (v < lo or v > hi):
            n += 1
    return n


def _range_outside(c, max_r: float) -> int:
    xs, ys = c.col("x"), c.col("y")
    if xs is None or ys is None:
        return 0
    if vec.enabled() and vec.is_array(xs):
        np = vec.np
        r = np.hypot(np.asarray(xs, np.float64), np.asarray(ys, np.float64))
        return int((np.isfinite(r) & (r > max_r)).sum())
    n = 0
    for i in range(c.k):
        r = math.hypot(float(xs[i]), float(ys[i]))
        if math.isfinite(r) and r > max_r:
            n += 1
    return n


def _roles(c) -> dict[str, int]:
    col = c.col("device_role")
    if col is None:
        return {}
    if vec.enabled() and vec.is_array(col):
        np = vec.np
        a = np.asarray(col, dtype=np.float64)
        a = a[np.isfinite(a)]
        u, n = np.unique(a, return_counts=True)
        return {str(int(r)): int(x) for r, x in zip(u.tolist(), n.tolist(), strict=True)}
    out: dict[str, int] = {}
    for i in range(c.k):
        v = float(col[i])
        if math.isfinite(v):
            out[str(int(v))] = out.get(str(int(v)), 0) + 1
    return out


def _stream_offset(fr: dict, names: list[str], timing_key: str) -> tuple[float | None, str | None]:
    """ms offset of the first stream in ``names`` found in ``frame.<timing_key>.stream_dt_ms`` (or one whose name a given
    source string contains); ``timing_key`` is the frame key the integration declares for sensor timing ("" = none)."""
    dt = ((fr.get(timing_key) or {}).get("stream_dt_ms")) or {} if timing_key else {}
    if not isinstance(dt, dict):
        return None, None
    for n in names:
        if not n:
            continue
        if n in dt and _f(dt[n]) is not None:
            return float(dt[n]), f"stream {n}"
        for k, v in dt.items():
            if k and k in n and _f(v) is not None:
                return float(v), f"stream {k}"
    return None, None


def _pose(fr: dict) -> list[float] | None:
    T = fr.get("ego_pose")
    if not (isinstance(T, list) and len(T) >= 3 and all(isinstance(r, list) and len(r) >= 4 for r in T[:3])):
        return None
    vals = [_f(T[0][3]), _f(T[1][3]), _f(T[0][0]), _f(T[1][0])]
    if any(v is None for v in vals):
        return None
    x, y, c, s = (float(v) for v in vals)  # type: ignore[arg-type]
    return [x, y, math.atan2(s, c)]


def _ego_of(fr: dict) -> dict | None:
    em = fr.get("ego_motion")
    if not isinstance(em, dict):
        return None
    v = em.get("velocity")
    if not (isinstance(v, (list, tuple)) and len(v) >= 2 and _f(v[0]) is not None and _f(v[1]) is not None):
        return None
    vx, vy = float(v[0]), float(v[1])
    return {"vx": _r(vx), "vy": _r(vy), "yaw_rate": _r(_f(em.get("yaw_rate")) or 0.0, 5),
            "speed": _r(math.hypot(vx, vy)), "source": str(em.get("source") or "frame.ego_motion")}


def _measure(run: Run, seq: str, index: int) -> dict:
    fr = run.frame(seq, index)
    t_ns = int(fr.get("timestamp_ns") or 0)
    specs = sensor_specs(run)
    clouds: dict = {}
    sensors: dict = {}
    timing_key = source_props().sensor_timing_key
    timing = fr.get(timing_key) or {} if timing_key else {}
    for s in specs:
        if s["kind"] == "camera":
            continue
        sid = s["id"]
        e: dict = {"kind": s["kind"], "present": False, "k": 0}
        try:
            c = load_cloud(run, seq, index, sid)
        except (NotFound, SchemaError) as ex:
            c = None
            e["error"] = getattr(ex, "message", str(ex))[:200]
        if c is not None:
            clouds[sid] = c
            e["present"], e["k"] = True, c.k
            e["fields"] = {n: _field_stats(c.cols[n], c.k) for n in c.names}
            oor: dict = {}
            if c.kind == "lidar":
                oor["range"] = _range_outside(c, LIDAR_MAX_RANGE_M)
                oor["height"] = _count_outside(c.col("z"), c.k, *LIDAR_Z)
            else:
                devs = [d for d in s.get("devices") or [] if isinstance(d, dict)]
                mr = max([_f(d.get("max_range_m")) or 0.0 for d in devs] or [0.0])
                oor["range"] = _range_outside(c, max(1.6 * mr, RADAR_MIN_RANGE_LIMIT_M))
                oor["rcs"] = _count_outside(c.col("rcs"), c.k, *RADAR_RCS_DBSM)
                vcol = c.col("radial_velocity_over_ground")
                if vcol is None:
                    vcol = c.col("radial_velocity")
                oor["velocity"] = _count_outside(vcol, c.k, -RADAR_MAX_ABS_V, RADAR_MAX_ABS_V)
                e["roles"] = _roles(c)
            e["oor"] = oor
        names = [str(s.get("stream") or ""), str(s.get("source") or "")]
        if s["kind"] == "radar":
            names.insert(0, str(timing.get("radar_stream") or ""))
        off, src = _stream_offset(fr, names, timing_key)
        if off is None and c is not None and c.col("point_time_offset") is not None:
            st = e["fields"].get("point_time_offset") or {}
            if st.get("min") is not None and st.get("max") is not None:
                off, src = 1000.0 * (st["min"] + st["max"]) / 2.0, "point_time_offset"
        e["time_offset_ms"], e["time_src"] = _r(off), src
        sensors[sid] = e
    # ---- cameras
    from ..geometry import make_projector
    gts = [g for g in fr.get("gt") or [] if not g.get("ignore")]
    ref, ref_src = _ref_points(clouds, gts)
    model_cams = {c["id"]: c for c in run.model.get("cameras") or [] if isinstance(c, dict) and "id" in c}
    frame_cams = {c.get("id"): c for c in fr.get("cameras") or [] if isinstance(c, dict)}
    cams: dict = {}
    for cid in list(model_cams) + [k for k in frame_cams if k not in model_cams]:
        cam = frame_cams.get(cid)
        e = {"in_frame": cam is not None, "image": None, "file": None,
             "declared_size": (cam or {}).get("image_size") or (model_cams.get(cid) or {}).get("image_size")}
        if cam is not None:
            rel = cam.get("image")
            e["image"] = rel if isinstance(rel, str) else None
            if e["image"]:
                try:
                    e["file"] = image_info_bytes(run.artifact(e["image"])[0]) if isinstance(run, VirtualRun) else image_info(safe_join(run.path, e["image"]))
                except Exception as ex:
                    e["file"] = {"exists": False, "error": f"illegal path: {ex}"}
            probs = calibration_problems(cam)
            e["calib_problems"] = probs
            e["hfov_deg"] = _r(hfov_deg(cam), 1)
            if not probs:
                f = make_projector(cam)
                n_in = sum(1 for p in ref if f(*p)[2])
                gt_in = sum(1 for g in gts if f(*g["center"][:3])[2])
                e["inside"] = {"n": len(ref), "in": n_in, "src": ref_src}
                e["gt_in"] = gt_in
            ts = cam.get("image_timestamp_ns")
            if isinstance(ts, int) and t_ns:
                e["time_offset_ms"], e["time_src"] = _r((ts - t_ns) / 1e6), "image_timestamp_ns"
            else:
                off, src = _stream_offset(fr, [str((model_cams.get(cid) or {}).get("stream") or "")], timing_key)
                e["time_offset_ms"], e["time_src"] = _r(off), src
        cams[cid] = e
    # ---- ego, GT, neighbours
    prev = run.prev_index(seq, index)
    pfr = run.frame(seq, prev) if prev is not None else None
    ego = _ego_of(fr)
    if ego is None:
        from .derived import ego_motion
        d = ego_motion(run, seq, index, clouds)
        if d:
            ego = {"vx": _r(d["vx"]), "vy": _r(d["vy"]), "yaw_rate": _r(d.get("yaw_rate") or 0.0, 5),
                   "speed": _r(math.hypot(d["vx"], d["vy"])), "source": str(d.get("source")), "derived": True}
    rec = fr.get("recorder") if isinstance(fr.get("recorder"), dict) else {}
    return {"t_ns": t_ns, "sensors": sensors, "cameras": cams, "background": rec.get("level") == "background",
            "ego": ego, "pose": _pose(fr),
            "prev": None if pfr is None else {"index": prev, "t_ns": int(pfr.get("timestamp_ns") or 0),
                                              "pose": _pose(pfr), "ego": _ego_of(pfr)},
            "gt": {"n": len(gts), "ignore": sum(1 for g in fr.get("gt") or [] if g.get("ignore"))}}


def _image_paths(run: Run, seq: str, index: int) -> list[str]:
    out = []
    for c in run.frame(seq, index).get("cameras") or []:
        rel = c.get("image") if isinstance(c, dict) else None
        if isinstance(rel, str):
            try:
                out.append(safe_join(run.path, rel))
            except Exception:
                continue
    return out


def measure_frame(run: Run, seq: str, index: int) -> dict:
    """Raw measurements of one frame: RAM LRU -> disk tier -> compute."""
    from .derived import frame_inputs
    inputs = [frame_inputs(run, seq, index), PS.file_identity(_image_paths(run, seq, index))]
    key = PS.content_key(P_HEALTH, inputs, {"np": vec.enabled()})
    rk = (*run.cache_key, "raw", key)
    if rk in RAW_CACHE:
        PS.ram_hit(f"health {seq}#{index}")
    return RAW_CACHE.get(rk, lambda: PS.through_json(P_HEALTH, key, lambda: _measure(run, seq, index),
                                                     runs=[run.key], desc=f"health {seq}#{index}", disk=not run.virtual)[0])


# ================================================================================================ baseline


def _median(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(statistics.median(xs)) if xs else None


def baseline(run: Run, seq: str) -> dict:
    """Sequence medians (cached per run state): point totals of every frame from the tensor index, radar device
    counts over sampled frames, frame interval; expected radar roles."""
    rk = (*run.cache_key, "baseline", seq, len(run.seq_frames.get(seq) or []))

    def build() -> dict:
        from ..guard import pace
        idxs = run.seq_frames[seq]
        specs = [s for s in sensor_specs(run) if s["kind"] != "camera"]
        totals: dict[str, list] = {s["id"]: [] for s in specs}
        for n, i in enumerate(idxs):
            if n % 50 == 0:
                pace(frames=f"{seq}#{i}")
            try:
                tens = run.idx(seq, i)["tensors"]
            except (NotFound, SchemaError):
                tens = {}
            for s in specs:
                t = tens.get(s["tensor"])
                if t and t.get("shape"):
                    totals[s["id"]].append(int(t["shape"][0]))
        step = max(1, math.ceil(len(idxs) / BASELINE_FRAMES))
        sample = list(idxs[::step])
        per_frame: dict[str, list[dict[str, int]]] = {}
        for i in sample:
            pace(frames=f"{seq}#{i}")
            for s in specs:
                if s["kind"] != "radar":
                    continue
                try:
                    c = load_cloud(run, seq, i, s["id"])
                except (NotFound, SchemaError):
                    c = None
                if c is not None:          # frames without the tensor (recorder background) are not dropouts
                    per_frame.setdefault(s["id"], []).append(_roles(c))
        roles: dict[str, dict[str, list]] = {}
        for sid, lst in per_frame.items():
            allr = sorted({r for d in lst for r in d}, key=float)
            roles[sid] = {r: [d.get(r, 0) for d in lst] for r in allr}
        ts = [int(f.get("timestamp_ns") or 0) for sq in run.manifest["sequences"] if sq["id"] == seq
              for f in sq["frames"]]
        dts = [(b - a) * 1e-9 for a, b in itertools.pairwise(ts) if b > a]
        expected: dict = {}
        names: dict = {}
        for s in specs:
            if s["kind"] != "radar":
                continue
            devs = [d for d in s.get("devices") or [] if isinstance(d, dict) and "role" in d]
            if any("recording" in d for d in devs):
                devs = [d for d in devs if d.get("recording") in (seq, None)]
            declared = {}
            for d in devs:
                with_role = str(int(d["role"])) if _f(d["role"]) is not None else None
                if with_role is not None and with_role not in declared:
                    declared[with_role] = str(d.get("id") or with_role)
            seen = {r for r, xs in roles.get(s["id"], {}).items() if any(xs)}
            exp = sorted((set(declared) & seen) if declared and seen & set(declared) else (set(declared) or seen),
                         key=lambda r: float(r))
            expected[s["id"]] = exp
            names[s["id"]] = {r: declared.get(r, f"role {r}") for r in exp}
            names[s["id"]]["__unseen__"] = sorted(declared.get(r, r) for r in set(declared) - seen)
        return {"totals": {k: _median(v) for k, v in totals.items()},
                "frames_with": {k: len(v) for k, v in totals.items()},
                "roles": {sid: {r: _median(xs) for r, xs in d.items()} for sid, d in roles.items()},
                "sampled": len(sample), "frames": len(idxs), "dt_s": _median(dts),
                "expected_roles": expected, "role_names": names}

    return SEQ_CACHE.get(rk, build)


# ================================================================================================ evaluation


def _count_item(iid: str, title: str, k: int, med: float | None, cfg: dict, what: str = "points") -> dict:
    exp = f"~{med:.0f} (sequence median)" if med else "no sequence median"
    if not med:
        return item(iid, title, OK if k else WARN, k, exp, None if k else f"0 {what} (and none in the sequence)")
    ratio = k / med
    if k == 0 or ratio < 0.1:
        return item(iid, title, FAIL, k, exp, f"dropout: {ratio:.0%} of the median")
    if ratio < cfg["dropout_ratio"]:
        return item(iid, title, WARN, k, exp, f"dropout: {ratio:.0%} of the median")
    if ratio > cfg["spike_ratio"]:
        return item(iid, title, WARN, k, exp, f"spike: {ratio:.1f}x the median")
    return item(iid, title, OK, k, exp)


def _offset_item(off: float | None, src: str | None, cfg: dict) -> dict:
    exp = f"|dt| <= {cfg['time_offset_warn_ms']:g} ms"
    if off is None:
        return item("time_offset", "time offset", OK, "n/a", exp, "no stream offsets / sensor timestamps in the bundle")
    a = abs(off)
    st = FAIL if a > cfg["time_offset_fail_ms"] else WARN if a > cfg["time_offset_warn_ms"] else OK
    return item("time_offset", "time offset", st, f"{off:+.1f} ms", exp,
                (f"{src}; outside the sync window" if st == FAIL else f"{src}; large offset" if st == WARN else src))


def _fields_item(sid: str, kind: str, e: dict) -> list[dict]:
    """The fields item, plus a separate ``known`` item for F-58 (lidar delta_t all-NaN) so that a real problem in the
    same sensor (x NaN, constant intensity, ...) is never hidden together with it."""
    k = e["k"]
    fails, warns, notes = [], [], []
    known: list[dict] = []
    for name, st in (e.get("fields") or {}).items():
        if not k:
            break
        if st["nan"] + st["inf"] == k:
            label = f"{name} all-NaN"
            if name in ("x", "y", "z"):
                fails.append(label)
            elif name in MODEL_FIELDS and kind == "lidar" and name == "delta_t":
                known.append(item("fields_f58", "Known finding F-58: lidar delta_t", WARN, f"{label} (F-58)", "finite delta_t",
                                  "F-58: the reference GT loader fills lidar delta_t with NaN (np.full_like(nan) on the uint intensity); "
                                  "NaN-sensitive consumers drop or mis-normalise it (docs/ground_truth/11_findings.md)", known="F-58"))
            elif name in MODEL_FIELDS:
                warns.append(label)
            else:
                notes.append(label)
            continue
        if name in ("x", "y", "z") and st["nan"] + st["inf"] > 0.01 * k:
            fails.append(f"{name} {100 * (st['nan'] + st['inf']) / k:.1f}% NaN")
        elif st["inf"]:
            warns.append(f"{name} {st['inf']} inf")
        elif st["nan"] and name in MODEL_FIELDS:
            notes.append(f"{name} {st['nan']} NaN")
        if st["const"]:
            if name in ("x", "y", "z"):
                fails.append(f"{name} constant {st['min']}")
            elif name in ("intensity", "rcs", "radial_velocity_over_ground", "radial_velocity"):
                warns.append(f"{name} constant {st['min']}")
            elif not any(c in name for c in CONST_OK):
                notes.append(f"{name} constant")
    st = FAIL if fails else WARN if warns else OK
    parts = fails + warns + notes
    hint = None
    if fails:
        hint = "positions missing: the points cannot be placed"
    elif notes and not warns:
        hint = "fields the model does not consume are all-NaN / constant (e.g. absent in this radar generation)"
    return [item("fields", "NaN / inf / constant fields", st, "; ".join(parts) if parts else "all finite",
                 "finite, non-constant model fields", hint), *known]


def _oor_item(kind: str, e: dict) -> dict:
    k = e["k"] or 1
    oor = e.get("oor") or {}
    bad = {n: v for n, v in oor.items() if v}
    frac = max([v / k for v in bad.values()] or [0.0])
    st = FAIL if frac > OOR_FAIL else WARN if frac > OOR_WARN else OK
    windows = (f"range <= {LIDAR_MAX_RANGE_M:g} m, z in [{LIDAR_Z[0]:g}, {LIDAR_Z[1]:g}] m" if kind == "lidar" else
               f"range <= max(1.6x device max range, {RADAR_MIN_RANGE_LIMIT_M:g} m), rcs in [{RADAR_RCS_DBSM[0]:g}, {RADAR_RCS_DBSM[1]:g}] dBsm, "
               f"|v| <= {RADAR_MAX_ABS_V:g} m/s")
    val = ", ".join(f"{n} {v} ({100 * v / k:.2f}%)" for n, v in bad.items()) or "none"
    return item("range", "out-of-range values", st, val, windows,
                "many implausible values: unit / frame / decoding problem?" if st != OK else None)


def evaluate(run: Run, seq: str, index: int, raw: dict, base: dict, cfg: dict) -> list[dict]:
    """Rows [{id, kind, label, parent?, status, present, items}] of one frame."""
    rows: list[dict] = []
    specs = sensor_specs(run)
    for s in specs:
        if s["kind"] == "camera":
            continue
        sid = s["id"]
        e = raw["sensors"].get(sid) or {"present": False, "k": 0}
        med = base["totals"].get(sid)
        items = []
        if not e["present"] and raw.get("background"):
            items.append(item("present", "present", OK, "not captured", None, BACKGROUND_HINT))
        elif not e["present"]:
            items.append(item("present", "present", FAIL if base["frames_with"].get(sid) else WARN, "no tensor",
                              f"in {base['frames_with'].get(sid, 0)} of {base['frames']} frames",
                              e.get("error") or "the frame has no points for this sensor"))
        else:
            items.append(_count_item("points", "point count", e["k"], med, cfg))
            items.append(_offset_item(e.get("time_offset_ms"), e.get("time_src"), cfg))
            items.extend(_fields_item(sid, s["kind"], e))
            items.append(_oor_item(s["kind"], e))
        rows.append({"id": sid, "kind": s["kind"], "label": sid, "items": items, "present": bool(e["present"]),
                     "captured": bool(e["present"] or not raw.get("background"))})
        if s["kind"] != "radar":
            continue
        exp = base["expected_roles"].get(sid) or []
        names = base["role_names"].get(sid) or {}
        got = e.get("roles") or {}
        missing = [names.get(r, r) for r in exp if not got.get(r)]
        capped = e["present"] and e["k"] == RADAR_LOADER_CAP
        cap_hint = (f"the radar cloud holds exactly {RADAR_LOADER_CAP} points: the loader cap (first 100 000 points, "
                    "alliance/loader/radar.py) truncates the devices stored last") if capped else None
        if exp and e["present"]:
            unseen = names.get("__unseen__") or []
            items.insert(1, item("devices", "radar devices", FAIL if missing else OK,
                                 f"{len(exp) - len(missing)} of {len(exp)}" + (f"; missing {', '.join(missing)}" if missing else ""),
                                 f"{len(exp)} devices ({', '.join(names.get(r, r) for r in exp)})",
                                 cap_hint if missing and capped else
                                 (f"declared but never seen in this sequence: {', '.join(unseen)}" if unseen else None)))
        for r in exp:
            k = int(got.get(r, 0))
            rmed = (base["roles"].get(sid) or {}).get(r)
            if e["present"]:
                it = _count_item("points", "device points", k, rmed, cfg)
                if k == 0:
                    it["hint"] = "device missing in this frame"
                if it["status"] != OK and capped:
                    it["hint"] = f"{it['hint']}; {cap_hint}"
            elif raw.get("background"):
                it = item("points", "device points", OK, "not captured", None, BACKGROUND_HINT)
            else:
                it = item("points", "device points", FAIL, 0, None, "radar tensor missing")
            rows.append({"id": f"{sid}:{names.get(r, r)}", "kind": "radar_device", "parent": sid, "role": r,
                         "label": names.get(r, r), "items": [it], "present": k > 0,
                         "captured": bool(e["present"] or not raw.get("background"))})
    # ---- cameras
    for cid, e in raw["cameras"].items():
        items = []
        if not e["in_frame"]:
            items.append(item("present", "in frame", FAIL, "no calibration in this frame", "camera entry",
                              "model.cameras lists it but frame.cameras has no entry"))
        else:
            fi = e.get("file")
            if not e["image"] and raw.get("background"):
                items.append(item("image", "image", OK, "not captured", None, BACKGROUND_HINT))
            elif not e["image"]:
                items.append(item("image", "image", WARN, "no image in the bundle", "image file",
                                  "the capture wrote no image for this frame (calibration only)"))
            elif not fi or not fi.get("exists"):
                items.append(item("image", "image", FAIL, "file missing", e["image"],
                                  "the frame names an image file that does not exist"))
            elif fi.get("error"):
                items.append(item("image", "image", FAIL, fi["error"], "decodable PNG / JPEG", "broken image file"))
            else:
                W, H = fi["width"], fi["height"]
                ds = e.get("declared_size") or [None, None]
                same_aspect = ds[0] and ds[1] and abs(W / H - ds[0] / ds[1]) < 0.01
                st = OK if list(ds) == [W, H] or same_aspect else WARN
                items.append(item("image", "image", st, f"{fi['format']} {W}x{H}, {fi['bytes'] // 1024} KB",
                                  f"{ds[0]}x{ds[1]} (calibration image_size)",
                                  None if list(ds) == [W, H] else "scaled (same aspect)" if same_aspect else
                                  "image size differs from the calibration: projections will be off"))
            probs = e.get("calib_problems") or []
            ins = e.get("inside")
            if probs:
                items.append(item("calibration", "calibration", FAIL, "; ".join(probs[:3]), "valid R, t, intrinsics",
                                  "check the R convention (row-major camera-to-vehicle, columns = camera axes)"))
            elif ins and ins["n"] >= 20:
                frac = ins["in"] / ins["n"]
                expf = min(1.0, (e.get("hfov_deg") or 90.0) / 360.0)
                ratio = frac / expf if expf else 0.0
                st = FAIL if ins["in"] == 0 else WARN if ratio < 0.2 else OK
                items.append(item("calibration", "calibration (projection)", st,
                                  f"{frac:.0%} of {ins['n']} {ins['src']} points in image; GT centres in image {e.get('gt_in', 0)}",
                                  f"~{expf:.0%} for a {e.get('hfov_deg') or '?'} deg camera",
                                  "no reference point lands in the image: extrinsics wrong?" if st == FAIL else
                                  "few points land in the image" if st == WARN else None))
            else:
                items.append(item("calibration", "calibration", OK, "R, t, intrinsics valid",
                                  "valid R, t, intrinsics", "no reference points to project"))
            items.append(_offset_item(e.get("time_offset_ms"), e.get("time_src"), cfg))
        rows.append({"id": cid, "kind": "camera", "label": cid, "items": items,
                     "present": bool(e["in_frame"] and e.get("file") and e["file"].get("exists")),
                     "captured": bool(e["image"] or not raw.get("background"))})
    # ---- ego
    rows.append({"id": "ego", "kind": "ego", "label": "ego motion", "items": _ego_items(raw, base, cfg),
                 "present": raw.get("ego") is not None})
    # ---- GT
    run_has_gt = run_has_gt_cached(run)
    g = raw["gt"]
    if g["n"]:
        gi = item("present", "GT boxes", OK, f"{g['n']} boxes" + (f" (+{g['ignore']} ignore)" if g["ignore"] else ""))
    elif run_has_gt:
        gi = item("present", "GT boxes", WARN, "none in this frame", "boxes (the run has GT)",
                  "no labels for this frame: TP / FN undefined here")
    else:
        gi = item("present", "GT boxes", OK, "no-GT run", None, "the run carries no labels")
    rows.append({"id": "gt", "kind": "gt", "label": "ground truth", "items": [gi], "present": bool(g["n"])})
    for r in rows:
        r["status"] = worst(i["status"] for i in _live(r["items"]))
    return rows


def _ego_items(raw: dict, base: dict, cfg: dict) -> list[dict]:
    ego, prev = raw.get("ego"), raw.get("prev")
    items = []
    if ego is None:
        has_radar = any(e["kind"] == "radar" and e["present"] for e in raw["sensors"].values())
        items.append(item("present", "ego motion", FAIL if has_radar else WARN, "none",
                          "frame.ego_motion (dataset odometry)",
                          "Doppler compensation and static-world curves need ego motion" if has_radar else None))
        return items
    items.append(item("present", "ego motion", WARN if ego.get("derived") else OK, ego["source"],
                      "frame.ego_motion", "derived (no odometry in the frame)" if ego.get("derived") else None))
    sp, yr = ego.get("speed") or 0.0, ego.get("yaw_rate") or 0.0
    items.append(item("speed", "speed", FAIL if sp > EGO_MAX_SPEED else OK, f"{sp:.2f} m/s",
                      f"<= {EGO_MAX_SPEED:g} m/s", "implausible speed" if sp > EGO_MAX_SPEED else None))
    items.append(item("yaw_rate", "yaw rate", WARN if abs(yr) > EGO_MAX_YAW_RATE else OK, f"{yr:+.3f} rad/s",
                      f"|w| <= {EGO_MAX_YAW_RATE:g} rad/s", "implausible yaw rate" if abs(yr) > EGO_MAX_YAW_RATE else None))
    if prev is None:
        return items
    dt = (raw["t_ns"] - prev["t_ns"]) * 1e-9
    med = base.get("dt_s")
    if dt <= 0:
        items.append(item("dt", "frame interval", FAIL, f"{dt * 1000:.0f} ms", "> 0", "timestamps not increasing"))
        return items
    st = OK
    if med:
        st = FAIL if dt > 3 * med else WARN if dt > 1.5 * med or dt < 0.5 * med else OK
    items.append(item("dt", "frame interval", st, f"{dt * 1000:.0f} ms",
                      f"~{med * 1000:.0f} ms (median)" if med else None,
                      "frames skipped / time gap" if st != OK else None))
    pv = (prev.get("ego") or {}).get("speed")
    if pv is not None:
        acc = abs(sp - pv) / dt
        items.append(item("accel", "speed change", FAIL if acc > 2 * EGO_MAX_ACCEL else WARN if acc > EGO_MAX_ACCEL else OK,
                          f"{acc:.1f} m/s^2", f"<= {EGO_MAX_ACCEL:g} m/s^2",
                          "speed jump between frames" if acc > EGO_MAX_ACCEL else None))
    p0, p1 = prev.get("pose"), raw.get("pose")
    if p0 and p1:
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        exp_d = 0.5 * (sp + (pv if pv is not None else sp)) * dt
        err = abs(d - exp_d)
        if d < 1e-6 and exp_d > 0.5 and all(abs(v) < 1e-9 for v in p0 + p1):
            items.append(item("jump", "pose advance", OK, "identity poses", None, "no ego-pose chain in the bundle"))
        else:
            st = FAIL if err > 3.0 + exp_d else WARN if err > max(1.0, 0.5 * exp_d) else OK
            items.append(item("jump", "pose advance", st, f"{d:.2f} m", f"~{exp_d:.2f} m (speed x dt)",
                              "pose jump: odometry / timestamps inconsistent" if st != OK else None))
    return items


def run_has_gt_cached(run: Run) -> bool:
    """Does the run carry labels (sampled frames)? Cached in the registered sequence cache."""
    def build() -> bool:
        for sq, idxs in run.seq_frames.items():
            for i in idxs[:: max(1, len(idxs) // 8)][:8]:
                if run.frame(sq, i).get("gt"):
                    return True
        return False
    return bool(SEQ_CACHE.get((*run.cache_key, "has_gt"), build))


def summarize(rows: list[dict]) -> dict:
    counts = {OK: 0, WARN: 0, FAIL: 0}
    bad = []
    known = []
    for r in rows:
        for it in r["items"]:
            if it.get("known"):         # listed, never counted
                known.append({"row": r["id"], "item": it["id"], "title": it["title"], "status": it["status"],
                              "value": it["value"], "hint": it["hint"], "known": it["known"]})
                continue
            counts[it["status"]] += 1
            if it["status"] != OK:
                bad.append({"row": r["id"], "item": it["id"], "title": it["title"], "status": it["status"],
                            "value": it["value"], "hint": it["hint"]})
    bad.sort(key=lambda x: -_RANK[x["status"]])
    return {"status": worst(r["status"] for r in rows), "counts": counts, "worst": bad[:10], "known": known}


# ================================================================================================ routes


def frame_health(run: Run, seq: str, index: int) -> dict:
    run.check_frame(seq, index)
    cfg = config(run.key)
    raw = measure_frame(run, seq, index)
    base = baseline(run, seq)
    rows = evaluate(run, seq, index, raw, base, cfg)
    detail = {sid: {"fields": e.get("fields"), "roles": e.get("roles"), "k": e.get("k")}
              for sid, e in raw["sensors"].items()}
    return {"run": run.key, "seq": seq, "index": index, "timestamp_ns": raw["t_ns"], "rows": rows,
            "summary": summarize(rows), "detail": detail, "ego": raw.get("ego"),
            "baseline": {"frames": base["frames"], "sampled": base["sampled"], "totals": base["totals"],
                         "dt_s": base["dt_s"]}, "config": cfg}


def _short(it: dict) -> str:
    v = it["value"]
    return f"{it['title']}: {v}" + (f" ({it['hint']})" if it.get("hint") and it["status"] != OK else "")


def sequence_health(run: Run, seq: str, max_frames: int | None = None) -> dict:
    """Per-frame status codes per row (0 ok, 1 warn, 2 fail, 3 not captured by design, -1 not evaluated), reasons for non-ok cells, the
    run-level summary of this sequence. Frame by frame through the caches / disk tier, guard.pace between frames."""
    from ..guard import pace
    if seq not in run.seq_frames:
        raise NotFound(f"run {run.key!r}: unknown sequence {seq!r}")
    cfg = config(run.key)
    mx = int(max_frames or cfg["seq_max_frames"])
    idxs = run.seq_frames[seq]
    step = max(1, math.ceil(len(idxs) / mx))
    frames = list(idxs[::step])
    key = (*run.cache_key, "seq", seq, len(idxs), mx, tuple(sorted(cfg.items())), vec.enabled())

    def build() -> dict:
        base = baseline(run, seq)
        order: list[dict] = []
        pos: dict[str, int] = {}
        cells: list[list[int]] = []
        reasons: dict[str, dict[str, str]] = {}
        agg: dict[tuple, dict] = {}
        known_agg: dict[tuple, dict] = {}
        for n, i in enumerate(frames):
            pace(frames=f"{seq}#{i}")
            rows = evaluate(run, seq, i, measure_frame(run, seq, i), base, cfg)
            for r in rows:
                if r["id"] not in pos:
                    pos[r["id"]] = len(order)
                    order.append({k: r[k] for k in ("id", "kind", "label") if k in r} | ({"parent": r["parent"]} if "parent" in r else {}))
                    cells.append([-1] * len(frames))
                cells[pos[r["id"]]][n] = CODE[r["status"]] if r.get("captured", True) else SKIP
                for it in r["items"]:
                    if it.get("known"):
                        a = known_agg.setdefault((r["id"], it["id"]), {"row": r["id"], "item": it["id"], "title": it["title"],
                                                                      "known": it["known"], "frames": 0, "text": f"{it['title']}: {it['value']}"[:120]})
                        a["frames"] += 1
                if r["status"] != OK:
                    bad = [it for it in _live(r["items"]) if it["status"] != OK]
                    reasons.setdefault(r["id"], {})[str(i)] = "; ".join(_short(it) for it in bad)[:240]
                    for it in bad:
                        a = agg.setdefault((r["id"], it["id"], it["status"]),
                                           {"row": r["id"], "item": it["id"], "title": it["title"], "status": it["status"],
                                            "frames": 0, "example": _short(it)[:200], "first": i,
                                            "text": f"{it['title']}: {it['value']}"[:120]})
                        a["frames"] += 1
        top = sorted(agg.values(), key=lambda a: (-_RANK[a["status"]], -a["frames"]))
        per_row = {o["id"]: {"fail": c.count(2), "warn": c.count(1)} for o, c in zip(order, cells, strict=True)}
        counts = {OK: sum(c.count(0) + c.count(SKIP) for c in cells), WARN: sum(c.count(1) for c in cells),
                  FAIL: sum(c.count(2) for c in cells)}
        st = FAIL if counts[FAIL] else WARN if counts[WARN] else OK
        return {"run": run.key, "seq": seq, "frames": frames, "total_frames": len(idxs), "stride": step,
                "rows": order, "cells": cells, "reasons": reasons,
                "summary": {"status": st, "counts": counts, "per_row": per_row, "worst": top[:12],
                            "known": sorted(known_agg.values(), key=lambda a: -a["frames"])}, "config": cfg}

    return SEQ_CACHE.get(key, build)


def run_summary(run: Run, max_frames: int = 20, max_seqs: int = 3) -> dict:
    """Compact run-level summary (Diagnostics tab): the sequences' worst items, sampled."""
    seqs = [s for s, i in run.seq_frames.items() if i][:max_seqs]
    worst_items: dict[tuple, dict] = {}
    known_items: dict[tuple, dict] = {}
    frames = 0
    counts = {OK: 0, WARN: 0, FAIL: 0}
    for s in seqs:
        r = sequence_health(run, s, max_frames)
        frames += len(r["frames"])
        for k in counts:
            counts[k] += r["summary"]["counts"][k]
        for w in r["summary"]["worst"]:
            a = worst_items.setdefault((w["row"], w["item"], w["status"]), dict(w, frames=0, seqs=[]))
            a["frames"] += w["frames"]
            a["seqs"].append(s)
        for w in r["summary"].get("known", []):
            a = known_items.setdefault((w["row"], w["item"]), dict(w, frames=0))
            a["frames"] += w["frames"]
    top = sorted(worst_items.values(), key=lambda a: (-_RANK[a["status"]], -a["frames"]))
    return {"status": FAIL if counts[FAIL] else WARN if counts[WARN] else OK, "counts": counts, "frames": frames,
            "sequences": len(seqs), "worst": top[:8], "known": sorted(known_items.values(), key=lambda a: -a["frames"])}
