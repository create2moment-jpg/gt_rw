"""Sensor player extension: sensor points (schema 1.2), derived quantities, statistics and interpretation hints.

Routes (GET, under /api/x/player/):
  ""                                            this route list
  fields                                        raw field catalogue, aliases, derived quantities
  hints [scope, sensor, q]                      knowledge/sensor_hints.json (+ validation problems)
  runs/{run}/sensors                            sensor specs (manifest.model.sensors + discovered), counts, has_gt
  runs/{run}/health                             [seq, frame]  sensor health of one frame (rows, items, summary)
  runs/{run}/health/sequence                    [seq, max_frames]  per-frame status strip per sensor + summary
  runs/{run}/track/{seq}                        track=<id> [frame, max_frames=60, score_thr, dist_thr]  per-frame evidence of
                                                a detection track (score, TP/FP, points, obs/exp, Doppler ok)
  runs/{run}/fp/{seq}                           [score_thr, dist_thr]  frames of the sequence with FP detections
  runs/{run}/frames/{seq}/{i}/summary           per-sensor counts, ego motion, ground model, static boundary
  runs/{run}/frames/{seq}/{i}/points            [sensor, format=bin|json, derived=1, fields=a,b, max=N]
        bin:  b"GTPC" + u32 header length + JSON header + float32 columns (column-major [C][K], NaN = missing)
        json: {columns, rows (row-major), ...}; refused above 10000 rows unless max is given
  runs/{run}/frames/{seq}/{i}/point             [sensor, i]  raw fields, derived, context, containing boxes, hints
  runs/{run}/frames/{seq}/{i}/boxes             [kind=gt|det, min_score]  per-box point statistics table
  runs/{run}/frames/{seq}/{i}/box               [kind=gt|det, id]  point statistics + hints (+ point indices)
  runs/{run}/frames/{seq}/{i}/stats/hist        [sensor, field, bins, min, max, group, scope=frame|seq, where]
  runs/{run}/frames/{seq}/{i}/stats/scatter     [sensor, x, y, bx, by, xmin, xmax, ymin, ymax, group, scope, where,
                                                 curve=static, max_points]
``where`` = ``field:min:max;field:min:max`` (empty bound = open). ``group`` = box_class | device_role |
synthetic_tag | sensor | any field. Hints are hypotheses, never classifications.

Persistent results (W30): ``boxes``, ``stats/hist`` and ``stats/scatter`` results are kept in a byte-bounded RAM LRU
(``player.stats``) and in the derived disk tier (``resources/persist.py``, producer ``player.stats``), keyed by the
input files of every frame in scope + all query parameters + the code version; derived point columns, box members,
ground model and static boundary persist through the frame context (``sensors/derived.py``).
"""
from __future__ import annotations

import array
import json
import math
import struct
import sys
from typing import Any

from ..resources import persist as PS
from ..sensors import fields as F
from ..sensors import hints as H
from ..sensors import vec
from ..sensors.derived import (
    _CODE,
    ORIGIN,
    RADAR_SCAN_DERIVED,
    frame_context,
    frame_inputs,
    point_context,
    radar_mounts,
    scan_config,
    scans_enabled,
    static_curve,
)
from ..sensors.points import sensor_problems, sensor_specs
from ..sensors.stats import (
    binned2d,
    box_context,
    box_stats,
    group_codes,
    group_labels,
    histogram,
    mask_where,
    parse_where,
)
from ..sensors.warm import foreground, schedule_neighbours
from ..store import LRU, SHARED_RUN_CACHES, BadRequest, NotFound
from . import ExtResponse

NAME = "player"
DESCRIPTION = "Sensor player: radar/lidar points with all fields, derived quantities, statistics, interpretation hints"
JSON_MAX_ROWS = 10000
MAGIC = b"GTPC"
SEQ_SCOPE_MAX_FRAMES = 40

ROUTES = [line.strip() for line in __doc__.split("\n") if line.strip().startswith(("runs/", "fields", "hints", '""'))]

# W30: statistics results, RAM tier (keys start with the run key: clear("run:<id>") drops them) + disk tier
P_STATS = PS.producer("player.stats", "1", (*_CODE, "gtdebug_backend.ext.player", "gtdebug_backend.sensors.stats",
                                            "gtdebug_backend.sensors.hints", "gtdebug_backend.sensors.fields"),
                      ram_caches=("player.stats",), kind="json",
                      description="sensor player box tables, histograms and scatter plots (frame or sequence scope)")
STATS_CACHE = LRU(256, name="player.stats", max_bytes=48 * 2**20)
STATS_CACHE.shared_by_run = True
SHARED_RUN_CACHES.append(STATS_CACHE)


def _q(q: dict, key: str, default=None):
    v = q.get(key, default)
    if isinstance(v, list):
        v = v[-1] if v else default
    return v


def _qf(q: dict, key: str, default: float | None = None) -> float | None:
    v = _q(q, key)
    if v in (None, ""):
        return default
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise BadRequest(f"{key} must be a number, got {v!r}")
    if not math.isfinite(x):
        raise BadRequest(f"{key} must be finite")
    return x


def _qi(q: dict, key: str, default: int, lo: int = 0, hi: int = 10**9) -> int:
    x = _qf(q, key, None)
    if x is None:
        return default
    return max(lo, min(hi, int(x)))


def _index(s: str) -> int:
    if not s.isdigit() or len(s) > 9:
        raise BadRequest(f"frame index must be a non-negative integer, got {s!r}")
    return int(s)


def _clean(v):
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return v


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    with foreground():          # (the HTTP server marks every request already; direct callers too)
        return _handle(app, method, parts, query, body)


def _handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if method not in ("GET", "HEAD"):
        raise BadRequest(f"{method} not allowed on /api/x/player")
    if not parts:
        return {"name": NAME, "description": DESCRIPTION, "routes": ROUTES}
    if parts == ["fields"]:
        return F.catalogue()
    if parts == ["hints"]:
        return _hints(app, query)
    if parts[0] == "runs" and len(parts) >= 3:
        run = app.store.get(parts[1])
        rest = parts[2:]
        if rest == ["sensors"]:
            return _sensors(run)
        if rest[0] == "health" and len(rest) <= 2:
            return _health(run, rest[1:], query)
        if rest[0] in ("track", "fp") and len(rest) == 2:
            return _track_or_fp(run, rest[0], rest[1], query)
        if rest[0] == "frames" and len(rest) >= 4:
            seq, index = rest[1], _index(rest[2])
            run.check_frame(seq, index)
            tail = rest[3:]
            fc = frame_context(run, seq, index)
            if tail == ["summary"]:
                return _summary(fc)
            if tail == ["points"]:
                return _points(fc, query)
            if tail == ["point"]:
                return _point(app, fc, query)
            if tail == ["boxes"]:
                return _stats_cached(app, fc, "boxes", query, lambda: _boxes(app, fc, query))
            if tail == ["box"]:
                return _box(app, fc, query)
            if tail == ["stats", "hist"]:
                return _stats_cached(app, fc, "hist", query, lambda: _hist(fc, query))
            if tail == ["stats", "scatter"]:
                return _stats_cached(app, fc, "scatter", query, lambda: _scatter(fc, query))
    raise NotFound(f"no player route /api/x/player/{'/'.join(parts)}")


# ---------------------------------------------------------------- catalogue / hints / sensors


def _health(run, tail: list[str], q: dict) -> dict:
    """Sensor health (sensors/health.py, features/sensor_health.md)."""
    from ..sensors import health as SH
    seq = _q(q, "seq")
    if not seq:
        seq = next((s for s, i in run.seq_frames.items() if i), None)
        if seq is None:
            raise NotFound(f"run {run.key!r} has no frames")
    if seq not in run.seq_frames:
        raise NotFound(f"run {run.key!r}: unknown sequence {seq!r}")
    if tail == ["sequence"]:
        mx = _qi(q, "max_frames", 0, 0, 5000)
        return SH.sequence_health(run, seq, mx or None)
    if tail:
        raise NotFound(f"no player health route {'/'.join(tail)!r}")
    fr = _q(q, "frame")
    index = _index(str(fr)) if fr not in (None, "") else run.seq_frames[seq][0]
    return SH.frame_health(run, seq, index)


def _track_or_fp(run, what: str, seq: str, q: dict) -> dict:
    """FP analysis (det3d_track_history.py): a detection track over the sequence, or the frames with FPs."""
    from .. import det3d_track_history as TH
    from ..analysis import params_from_query
    if seq not in run.seq_frames:
        raise NotFound(f"run {run.key!r}: unknown sequence {seq!r}")
    p = params_from_query({k: str(_q(q, k)) for k in ("score_thr", "dist_thr") if _q(q, k) not in (None, "")}, run.key)
    if what == "fp":
        return TH.fp_frames(run, seq, p)
    track = _qi(q, "track", -1, -1)
    frame = _qi(q, "frame", run.seq_frames[seq][0] if run.seq_frames[seq] else 0, 0)
    return TH.track_history(run, seq, track, frame, p, _qi(q, "max_frames", TH.DEFAULT_FRAMES, 1, TH.MAX_FRAMES))


def _hints(app, q: dict) -> dict:
    res = H.load(app.workspace_root)
    entries = res["kb"].get("entries", [])
    scope, sensor, text = _q(q, "scope"), _q(q, "sensor"), (_q(q, "q") or "").lower()
    if scope:
        entries = [e for e in entries if e.get("scope") == scope]
    if sensor:
        entries = [e for e in entries if e.get("sensor") in (sensor, "any")]
    if text:
        entries = [e for e in entries if text in json.dumps(e).lower()]
    kb = {k: v for k, v in res["kb"].items() if k != "entries"}
    return {**kb, "entries": entries, "count": len(entries), "problems": res["problems"], "label": H.LABEL}


def _sensors(run) -> dict:
    specs = sensor_specs(run)
    first = None
    for seq, idxs in run.seq_frames.items():
        if idxs:
            first = (seq, idxs[0])
            break
    has_gt = False
    for seq, idxs in run.seq_frames.items():
        for index in idxs[:: max(1, len(idxs) // 5)][:5]:
            if run.frame(seq, index).get("gt"):
                has_gt = True
                break
        if has_gt:
            break
    out = []
    for s in specs:
        e = {k: v for k, v in s.items()}
        if s["kind"] != "camera" and first is not None:
            try:
                t = run.idx(*first)["tensors"].get(s["tensor"])
            except Exception:  # noqa: BLE001 - a frame without tensors is fine here
                t = None
            e["first_frame"] = {"dtype": t["dtype"], "shape": t["shape"]} if t else None
            if s.get("debug_tensor"):      # MI-T-01: the debug tensor beside the points (None = absent in the first frame)
                d = run.idx(*first)["tensors"].get(s["debug_tensor"])
                e["debug_first_frame"] = {"dtype": d["dtype"], "shape": d["shape"]} if d else None
                if d and t and d["shape"][0] != t["shape"][0]:
                    e["debug_note"] = f"debug rows ({d['shape'][0]}) differ from the points ({t['shape'][0]}) in the first frame"
        out.append(e)
    return {"run": run.key, "schema_version": run.manifest.get("schema_version"), "sensors": out,
            "problems": sensor_problems(run.model), "has_gt": has_gt,
            "classes": run.classes, "cameras": run.camera_ids,
            "synthetic_point_tags": (run.manifest.get("synthetic") or {}).get("point_tags"),
            "derived": [{"name": k, **v} for k, v in F.DERIVED_FIELDS.items()
                        if k not in RADAR_SCAN_DERIVED or scans_enabled()]}


def _summary(fc) -> dict:
    sensors = {}
    for sid, c in fc.clouds.items():
        sensors[sid] = {"kind": c.kind, "points": c.k, "dtype": c.dtype, "fields": c.names,
                        "has_synthetic_tag": "synthetic_tag" in c.extra}
        if c.debug_names:
            sensors[sid]["debug_fields"] = list(c.debug_names)
        if c.debug_note:
            sensors[sid]["debug_note"] = c.debug_note
    return {"seq": fc.seq, "index": fc.index, "sensors": sensors, "ego_motion": fc.ego,
            "ground": fc.ground.source, "static_boundary": fc.static_boundary(), "has_gt": fc.has_gt,
            "num_gt": len(fc.gts), "num_detections": len(fc.dets)}


# ---------------------------------------------------------------- points


def _cloud(fc, q: dict):
    sid = _q(q, "sensor")
    if not sid:
        raise BadRequest(f"sensor is required (have {sorted(fc.clouds)})")
    if sid not in fc.clouds:
        raise NotFound(f"frame {fc.seq}/{fc.index} has no points for sensor {sid!r} (have {sorted(fc.clouds)})")
    return sid, fc.clouds[sid]


def _available(fc, sid: str, c, with_derived: bool) -> list[tuple[str, str]]:
    """[(name, kind raw|synthetic|derived)] the points route can send for this sensor."""
    out = [(n, "raw") for n in c.names]
    out += [(n, "debug") for n in c.debug_names]      # capture-only radar fields (not model input)
    if "synthetic_tag" in c.extra:
        out.append(("synthetic_tag", "synthetic"))
    if with_derived:
        out += [(n, "derived") for n in fc.derived_names(sid)]
    return out


def _column_list(fc, sid: str, c, q: dict) -> tuple[list[tuple[str, str, object]], list[tuple[str, str]]]:
    """([(name, kind, column)] to send, [(name, kind)] available). ``fields=a,b`` selects (raw or derived, aliases
    allowed); derived columns are computed only when sent (lazily per field group on the numpy path)."""
    want = {F.canonical(w) for w in (_q(q, "fields") or "").split(",") if w}     # aliases (snr, v_r ...) of any column
    avail = _available(fc, sid, c, _q(q, "derived", "1") not in ("0", "false", "no"))
    chosen = [x for x in avail if F.canonical(x[0]) in want] if want else avail
    cols = []
    for name, kind in chosen:
        col = c.cols[name] if kind in ("raw", "debug") else c.extra[name] if kind == "synthetic" else fc.derived(sid, name)
        cols.append((name, kind, col))
    return cols, avail


def _scan_status(fc, sid: str, c) -> str | None:
    """Why the radar scan columns are NaN / empty in this cloud (None = evaluated, or not a radar sensor, or switched off)."""
    if c.kind != "radar" or "model_used" not in fc.derived_names(sid):
        return None
    return fc.scan_result(sid).status


def _points(fc, q: dict):
    sid, c = _cloud(fc, q)
    cols, avail = _column_list(fc, sid, c, q)
    mx = _qi(q, "max", 0, 0)
    stride = max(1, math.ceil(c.k / mx)) if mx and c.k > mx else 1
    rows = range(0, c.k, stride)
    n = len(rows)
    header = {"sensor": sid, "kind": c.kind, "count": n, "total": c.k, "stride": stride,
              "columns": [name for name, _, _ in cols], "column_kinds": [k for _, k, _ in cols],
              "units": [F.field_info(name, c.spec.get("fields")).get("unit", "") for name, _, _ in cols],
              "source_dtype": c.dtype, "scan_status": _scan_status(fc, sid, c), "layout": "column-major float32 [C][count]; NaN = missing",
              "available": [name for name, _ in avail], "available_kinds": [k for _, k in avail],
              "ego_motion": fc.ego}
    if _q(q, "warm", "1") not in ("0", "false", "no"):
        schedule_neighbours(fc.run, fc.seq, fc.index, sid, [name for name, _, _ in cols])
    fmt = _q(q, "format", "bin")
    if fmt == "json":
        if n > JSON_MAX_ROWS:
            raise BadRequest(f"{n} points: too many for JSON (limit {JSON_MAX_ROWS}); use format=bin or max=")
        header["rows"] = [[_clean(float(col[i])) for _, _, col in cols] for i in rows]
        return header
    if fmt != "bin":
        raise BadRequest("format must be bin or json")
    hj = json.dumps(_sanitize(header), separators=(",", ":"), allow_nan=False).encode("utf-8")
    hj += b" " * ((-len(hj)) % 4)
    if vec.enabled() and all(vec.is_array(col) for _, _, col in cols):
        np = vec.np
        block = np.empty((len(cols), n), dtype="<f4")
        for j, (_, _, col) in enumerate(cols):
            block[j] = vec.np.asarray(col)[::stride][:n]
        return ExtResponse(200, MAGIC + struct.pack("<I", len(hj)) + hj + block.tobytes(), "application/octet-stream")
    buf = array.array("f")
    for _, _, col in cols:
        if stride == 1 and isinstance(col, array.array) and col.typecode == "f":
            buf.extend(col)
        else:
            buf.extend(float(col[i]) for i in rows)
    if sys.byteorder != "little":
        buf.byteswap()
    return ExtResponse(200, MAGIC + struct.pack("<I", len(hj)) + hj + buf.tobytes(), "application/octet-stream")


def _sanitize(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    return o


# ---------------------------------------------------------------- inspector


def _box_brief(b: dict, classes: list[str]) -> dict:
    return {"id": b["id"], "cls": b["cls"], "class_name": classes[b["cls"]] if 0 <= b["cls"] < len(classes) else None,
            "center": b["center"], "size": b["size"], "yaw": b["yaw"], "velocity": b.get("velocity"),
            "track_id": b.get("track_id"), "score": b.get("score")}


def _point(app, fc, q: dict) -> dict:
    sid, c = _cloud(fc, q)
    i = _qi(q, "i", -1, -1)
    if not 0 <= i < c.k:
        raise BadRequest(f"i must be in [0, {c.k})")
    ctx = point_context(fc, sid, i)
    spec_fields = c.spec.get("fields")
    raw = [{**F.field_info(n, spec_fields), "value": _clean(c.value(n, i))} for n in c.names]
    derived = [{**F.field_info(n), "value": ctx.get(n)} for n in fc.derived_columns(sid)]
    debug = [{**F.field_info(n, spec_fields), "value": _clean(c.value(n, i))} for n in c.debug_names]
    extra = {k: ctx.get(k) for k in F.POINT_CONTEXT_FIELDS if k in ctx}
    mount, origin = fc.mount_of(sid, i)
    gid = ctx.get("gt_id")
    gt = next((g for g in fc.gts if gid is not None and g["id"] == int(gid)), None)
    kb = H.load(app.workspace_root)
    hints = H.evaluate(kb["kb"], ctx, "point", c.kind)
    tags = (fc.run.manifest.get("synthetic") or {}).get("point_tags") or {}
    dbg = {"debug": debug, "debug_label": "debug fields (not model input)"} if debug else {}
    return {"sensor": sid, "kind": c.kind, "i": i, "raw": raw, "derived": derived, "context": extra, **dbg,
            "gt_box": _box_brief(gt, fc.run.classes) if gt else None,
            "in_det_box": ctx.get("in_det_box"), "det_score": ctx.get("det_score"),
            "los_origin": origin, "mount": {k: mount[k] for k in ("x", "y", "z") if k in mount} | {"id": mount.get("id")},
            "ego_motion": fc.ego, "ground": fc.ground.source, "has_gt": fc.has_gt,
            "synthetic_tag": ({"code": ctx["synthetic_tag"], "name": tags.get(str(ctx["synthetic_tag"]))}
                              if "synthetic_tag" in ctx else None),
            "hints": hints, "hint_label": H.LABEL, "hint_problems": kb["problems"][:5]}


def _boxes_of(fc, kind: str, q: dict) -> list[dict]:
    if kind == "gt":
        return fc.gts
    if kind == "det":
        ms = _qf(q, "min_score", 0.3)
        return [d for d in fc.dets if d.get("score", 0) >= ms]
    raise BadRequest("kind must be gt or det")


def _boxes(app, fc, q: dict) -> dict:
    kind = _q(q, "kind", "gt")
    kb = H.load(app.workspace_root)["kb"]
    rows = []
    for b in _boxes_of(fc, kind, q):
        st = box_stats(fc, b, kind)
        ctx = box_context(st)
        hs = H.evaluate(kb, ctx, "box", None)
        rows.append({k: _clean(ctx.get(k)) for k in (
            "class_name", "range_m", "speed_mps", "radar_points", "radar_points_raw_gate", "lidar_points",
            "lidar_points_expected", "lidar_observed_ratio", "rcs_max", "rcs_sum_dbsm", "snr_max",
            "doppler_consistent_frac", "doppler_residual_median_abs", "vr_og_std", "intensity_max", "score",
            "radar_no_lidar", "radar_only")} | {"radar_used_pts": _clean(ctx.get("radar_used_points")), "used_share": _clean(ctx.get("radar_used_share")),
                              "scan_status": ctx.get("radar_scan_status"),
                              "id": b["id"], "kind": kind, "track_id": b.get("track_id"),
                              "hints": [h["id"] for h in hs]})
    return {"kind": kind, "has_gt": fc.has_gt, "rows": rows, "sensors": sorted(fc.clouds)}


def _box(app, fc, q: dict) -> dict:
    kind = _q(q, "kind", "gt")
    bid = _qi(q, "id", -1, -1)
    boxes = fc.gts if kind == "gt" else fc.dets if kind == "det" else None
    if boxes is None:
        raise BadRequest("kind must be gt or det")
    b = next((x for x in boxes if x["id"] == bid), None)
    if b is None:
        raise NotFound(f"no {kind} box {bid} in frame {fc.seq}/{fc.index}")
    st = box_stats(fc, b, kind, with_indices=True)
    ctx = box_context(st)
    kbres = H.load(app.workspace_root)
    return {"box": _box_brief(b, fc.run.classes), "stats": st, "context": ctx,
            "hints": H.evaluate(kbres["kb"], ctx, "box", None), "hint_label": H.LABEL, "ego_motion": fc.ego}


# ---------------------------------------------------------------- statistics


def _scope_indices(fc, q: dict) -> list[int]:
    scope = _q(q, "scope", "frame")
    if scope == "frame":
        return [fc.index]
    if scope != "seq":
        raise BadRequest("scope must be frame or seq")
    idxs = fc.run.seq_frames[fc.seq]
    mx = _qi(q, "max_frames", SEQ_SCOPE_MAX_FRAMES, 1, 400)
    step = max(1, math.ceil(len(idxs) / mx))
    return list(idxs[::step])


def _scope_contexts(fc, q: dict) -> list:
    idxs = _scope_indices(fc, q)
    if idxs == [fc.index]:
        return [fc]
    return [frame_context(fc.run, fc.seq, i) for i in idxs]


def _stats_cached(app, fc, route: str, q: dict, compute):
    """RAM LRU -> disk tier -> compute for a statistics result (W30). The key covers the input files of every frame
    in scope (and the hints knowledge base for box tables), all query parameters, the numpy / stdlib path and the
    code version, so a changed input or parameter never reuses an old result."""
    idxs = [fc.index] if route == "boxes" else _scope_indices(fc, q)
    inputs: list = [frame_inputs(fc.run, fc.seq, i) for i in idxs]
    if route == "boxes":
        inputs.append(PS.file_identity([H.kb_path(app.workspace_root)]))
    params = {"route": route, "seq": fc.seq, "index": fc.index, "np": vec.enabled(),
              "q": sorted((str(k), str(_q(q, k))) for k in q), "scans": [scan_config(), fc.scan_params.key()]}
    key = PS.content_key(P_STATS, inputs, params)
    rk = (fc.run.key, route, key)
    if rk in STATS_CACHE:
        PS.ram_hit(f"player {route}")
    return STATS_CACHE.get(rk, lambda: PS.through_json(P_STATS, key, compute, runs=[fc.run.key],
                                                         desc=f"player {route}", disk=not fc.run.virtual)[0])


def _column_or_nan(f, sid: str, name: str) -> Any:
    """The column, or an all-NaN column when this frame lacks a capture-only debug field the run declares (the frame has no
    debug tensor, or its row count differs): a multi-frame query then counts NaN for it instead of failing as a whole."""
    col = f.column(sid, name)
    if col is not None:
        return col
    declared = {F.canonical(d) for d in ((f.specs.get(sid) or {}).get("debug_fields") or [])}
    if F.canonical(name) in declared:
        k = f.clouds[sid].k
        return vec.np.full(k, float("nan")) if vec.enabled() else [float("nan")] * k
    return None


def _gather_np(fcs: list, sid: str, names: list[str], group: str | None, where):
    """numpy path of _gather: ([float64 arrays], (codes, labels) | None, (frame indices, point indices))."""
    np = vec.np
    cols: list[list] = [[] for _ in names]
    codes_l: list = []
    labels: list[str] = []
    fr_l: list = []
    ix_l: list = []
    grouped = bool(group and group != "none")
    for f in fcs:
        if sid not in f.clouds:
            continue
        cs = [_column_or_nan(f, sid, n) for n in names]
        for n, col in zip(names, cs, strict=True):
            if col is None:
                raise BadRequest(f"unknown field {n!r} for sensor {sid!r} (raw: {f.clouds[sid].names}, "
                                 f"derived: {sorted(F.DERIVED_FIELDS)})")
        k = f.clouds[sid].k
        keep = mask_where(f, sid, where) if where else np.ones(k, dtype=bool)
        sel = np.flatnonzero(keep)
        for j, col in enumerate(cs):
            cols[j].append(np.asarray(col, dtype=np.float64)[sel])
        if grouped:
            gc = group_codes(f, sid, group)
            assert gc is not None
            local, labs = gc
            remap = []
            for x in labs:
                if x not in labels:
                    labels.append(x)
                remap.append(labels.index(x))
            codes_l.append(np.asarray(remap, dtype=np.int64)[local[sel]] if remap else np.zeros(sel.size, np.int64))
        fr_l.append(np.full(sel.size, f.index, dtype=np.int64))
        ix_l.append(sel)

    def cat(parts: list, dt):
        return np.concatenate(parts) if parts else np.zeros(0, dtype=dt)

    groups = (cat(codes_l, np.int64), labels) if grouped else None
    return [cat(c, np.float64) for c in cols], groups, (cat(fr_l, np.int64), cat(ix_l, np.int64))


def _use_np(fcs: list, sid: str) -> bool:
    return vec.enabled() and all(vec.is_array(f.clouds[sid].col("x")) for f in fcs if sid in f.clouds)


def _gather(fcs: list, sid: str, names: list[str], group: str | None, where) -> tuple[list[list[float]], list, list]:
    cols: list[list[float]] = [[] for _ in names]
    groups: list = [] if group and group != "none" else None
    refs: list = []
    for f in fcs:
        if sid not in f.clouds:
            continue
        cs = [_column_or_nan(f, sid, n) for n in names]
        for n, col in zip(names, cs):
            if col is None:
                raise BadRequest(f"unknown field {n!r} for sensor {sid!r} (raw: {f.clouds[sid].names}, "
                                 f"derived: {sorted(F.DERIVED_FIELDS)})")
        keep = mask_where(f, sid, where) if where else None
        gl = group_labels(f, sid, group) if groups is not None else None
        for i in range(f.clouds[sid].k):
            if keep is not None and not keep[i]:
                continue
            for j, col in enumerate(cs):
                cols[j].append(float(col[i]))
            if gl is not None:
                groups.append(gl[i])
            refs.append((f.index, i))
    return cols, groups, refs


def _hist(fc, q: dict) -> dict:
    sid = _q(q, "sensor")
    field = _q(q, "field")
    if not sid or not field:
        raise BadRequest("sensor and field are required")
    fcs = _scope_contexts(fc, q)
    group = _q(q, "group")
    gather = _gather_np if _use_np(fcs, sid) else _gather
    (vals,), groups, _ = gather(fcs, sid, [field], group, parse_where(_q(q, "where")))
    h = histogram(vals, _qi(q, "bins", 40, 1, 400), _qf(q, "min"), _qf(q, "max"), groups)
    info = F.field_info(field, (fc.specs.get(sid) or {}).get("fields"))
    return {"sensor": sid, "field": field, "unit": info.get("unit"), "description": info.get("description"),
            "scope": _q(q, "scope", "frame"), "frames": len(fcs), **h}


def _scatter(fc, q: dict) -> dict:
    sid, xf, yf = _q(q, "sensor"), _q(q, "x"), _q(q, "y")
    if not sid or not xf or not yf:
        raise BadRequest("sensor, x and y are required")
    fcs = _scope_contexts(fc, q)
    group = _q(q, "group")
    use_np = _use_np(fcs, sid)
    gather = _gather_np if use_np else _gather
    (xs, ys), groups, refs = gather(fcs, sid, [xf, yf], group, parse_where(_q(q, "where")))
    bins = _qi(q, "bins", 80, 1, 400)
    out = binned2d(xs, ys, _qi(q, "bx", bins, 1, 400), _qi(q, "by", bins, 1, 400),
                   (_qf(q, "xmin"), _qf(q, "xmax")), (_qf(q, "ymin"), _qf(q, "ymax")), groups,
                   _qi(q, "max_points", 3000, 0, 20000))
    for p in out["points"]:
        if use_np:
            fr, i = int(refs[0][p[3]]), int(refs[1][p[3]])
        else:
            fr, i = refs[p[3]]
        p[3] = i
        p.append(fr)
    spec = fc.specs.get(sid) or {}
    res = {"sensor": sid, "x": xf, "y": yf, "x_unit": F.field_info(xf, spec.get("fields")).get("unit"),
           "y_unit": F.field_info(yf, spec.get("fields")).get("unit"), "scope": _q(q, "scope", "frame"),
           "frames": len(fcs), "point_columns": ["x", "y", "group", "i", "frame"], **out, "curves": []}
    if _q(q, "curve") == "static" and xf in ("azimuth_deg",) and fc.ego:
        res["curves"] = _static_curves(fc, sid, yf)
    return res


def _static_curves(fc, sid: str, yf: str) -> list[dict]:
    """Static-world reference for Doppler-vs-azimuth plots (radar.md 3.6)."""
    canon = F.canonical(yf)
    spec = fc.specs.get(sid) or {}
    if canon == "radial_velocity_over_ground" or yf == "abs_vr_og":
        return [{"name": "static world (v_r_og = 0)", "points": [[-180.0, 0.0], [180.0, 0.0]]}]
    if canon not in ("radial_velocity", "static_doppler_expected_mps"):
        return []
    mounts = radar_mounts(spec)
    if not mounts:
        return [{"name": "static world (origin approx.)", "points": static_curve(fc.ego, ORIGIN)}]
    out = []
    for role, m in sorted(mounts.items()):
        out.append({"name": f"static world, {m.get('id', role)}", "device_role": role,
                    "points": static_curve(fc.ego, m, fov_deg=m.get("fov_deg"))})
    return out
