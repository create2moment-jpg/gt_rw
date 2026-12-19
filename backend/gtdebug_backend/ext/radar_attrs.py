"""Extension 'radar_attrs': which radar attributes separate water spray and vegetation from real objects? (W40, MI-T-03)

Routes (/api/x/radar_attrs/...). Everything is read-only analysis of a finished run; nothing is written into a bundle.
  GET   runs/{run}/catalogue                    radar sensors, the fields (raw / capture-only debug) with availability, context
                                                groups seen in the first frames, the hypotheses' labels, manifest notes about
                                                the radar debug fields (e.g. disabled by common_transforms)
  POST  runs/{run}/summary                      {sensor?, a?, b?, where?, selection?: [{seq, start_index, end_index, track_id?}],
                                                dist_thr?, score_thr?, wait?, force?} -> groups, separability ranking and table,
                                                distributions, hypotheses with TP and FP hit rates, scatter samples; a background
                                                job (202 + job status while computing, jobs/http.py)
  GET   runs/{run}/points                       the finished summary's scatter samples for two attributes: x, y, unit=boxes|points,
                                                max (same parameters as the summary, in the query); 404 until the summary exists
  GET   runs/{run}/track                        seq, track, kind=det|gt, sensor?: the time series of one track (synchronous)
``a`` / ``b`` = context group selectors (``FP:pedestrian``, ``TP``, ``selection``, ``bg``); ``where`` = the player's
``field:min:max;...`` over the per-box feature table. Hypotheses are provisional and labelled as such.
"""
from __future__ import annotations

import json
import math

from ..jobs.core import manager
from ..jobs.http import Pending, run_job
from ..jobs.kinds import run_signature
from ..radar_attrs import groups as G
from ..radar_attrs import job as JOB
from ..radar_attrs import presets as PR
from ..radar_attrs.track import track_series
from ..sensors.points import sensor_specs
from ..store import BadRequest, NotFound
from . import ExtResponse
from ._origin import same_origin_guard

NAME = "radar_attrs"
DESCRIPTION = "Radar attribute analysis: distributions, separability and provisional spray / vegetation hypotheses over every " \
              "radar field (raw and capture-only debug), per context group (TP / FP / FN / background)"
_JSON = "application/json; charset=utf-8"
MAX_WHERE = 400


def _q1(q: dict, k: str, default: str = "") -> str:
    v = q.get(k)
    if isinstance(v, list):
        v = v[-1] if v else None
    return default if v is None else str(v)


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:   # RecursionError: deeply nested input
        raise BadRequest(f"body is not JSON: {e!s:.200}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _radar_ids(run) -> list[str]:
    return [s["id"] for s in sensor_specs(run) if s["kind"] == "radar"]


def _num(src: dict, key: str, default: float, lo: float, hi: float) -> float:
    v = src.get(key)
    if v in (None, ""):
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise BadRequest(f"{key} must be a number, got {v!r}") from None
    if not math.isfinite(f) or not lo <= f <= hi:
        raise BadRequest(f"{key} must be in [{lo:g}, {hi:g}]")
    return f


def _opts(app, run, src: dict) -> dict:
    """The validated question of a request (body or query values)."""
    from ..analysis import params_from_query
    radars = _radar_ids(run)
    sensor = str(src.get("sensor") or (radars[0] if radars else ""))
    if sensor not in radars:
        raise BadRequest(f"run {run.key!r} has no radar sensor {sensor!r} (radar sensors: {radars})")
    p = params_from_query({"dist_thr": str(src["dist_thr"]) if src.get("dist_thr") not in (None, "") else "",
                           "score_thr": str(src["score_thr"]) if src.get("score_thr") not in (None, "") else ""}, run=run.key)
    where = str(src.get("where") or "").strip()
    if len(where) > MAX_WHERE:
        raise BadRequest(f"where is longer than {MAX_WHERE} characters")
    from ..sensors.stats import parse_where
    parse_where(where)       # BadRequest on a malformed filter
    a, b = str(src.get("a") or ""), str(src.get("b") or "")
    if len(a) > 80 or len(b) > 80:
        raise BadRequest("a and b are context group selectors (e.g. FP:pedestrian)")
    return {"sensor": sensor, "dist_thr": p.dist_thr, "score_thr": p.score_thr, "a": a, "b": b, "where": where,
            "selection": G.normalize_selection(src.get("selection"))}


def _spec(app, run, src: dict) -> JOB.RadarAttrsSpec:
    o = _opts(app, run, src)
    return JOB.RadarAttrsSpec(run, o, o["selection"], run_signature(run))


def _summary(app, run, body: dict, query: dict):
    spec = _spec(app, run, body)
    try:
        doc, _info = run_job(spec, {k: body.get(k, _q1(query, k)) for k in ("wait", "force")}, body)
    except Pending as p:
        return ExtResponse(p.status, p.body(), _JSON)
    return doc


def _query_selection(q: dict) -> list:
    """``selection`` of a GET query: a JSON list (the tab sends the same selection it sent to the summary)."""
    raw = _q1(q, "selection")
    if not raw:
        return []
    if len(raw) > 100_000:
        raise BadRequest("selection is too long")
    try:
        val = json.loads(raw)
    except (ValueError, RecursionError):   # RecursionError: deeply nested input
        raise BadRequest("selection must be a JSON list of {seq, start_index, end_index, track_id}") from None
    return val if isinstance(val, list) else []


def _points(app, run, q: dict) -> dict:
    """The scatter rows of the finished summary with the SAME question (sensor, a, b, where, thresholds, selection) as the
    summary request: the body of POST summary and these query values give one spec key."""
    spec = _spec(app, run, {**{k: _q1(q, k) for k in ("sensor", "a", "b", "where", "dist_thr", "score_thr")}, "selection": _query_selection(q)})
    got = manager().lookup(spec)
    if got is None:
        raise NotFound("no finished radar attribute summary for these parameters: POST runs/{run}/summary first")
    sc = got[0]["scatter"]
    unit = _q1(q, "unit", "boxes")
    if unit not in ("boxes", "points"):
        raise BadRequest("unit must be boxes or points")
    cols = sc["box_cols" if unit == "boxes" else "point_cols"]
    x, y = _q1(q, "x"), _q1(q, "y")
    if x not in cols or y not in cols:
        raise BadRequest(f"x and y must be columns of the {unit} table: {cols}")
    ix, iy, ic = cols.index(x), cols.index(y), cols.index("seq")
    mx = int(_num(q, "max", 5000, 1, 100000)) if "max" in q else 5000
    ia, ii = cols.index("frame"), cols.index("id" if unit == "boxes" else "idx")
    out = {}
    for g, rows in sc[unit].items():
        step = max(1, math.ceil(len(rows) / mx))
        out[g] = [[r[ix], r[iy], r[ic], r[ia], r[ii]] for r in rows[::step]]
    return {"x": x, "y": y, "unit": unit, "columns": [x, y, "seq", "frame", "id" if unit == "boxes" else "idx"],
            "seqs": sc["seqs"], "groups": out}


def _track(app, run, q: dict) -> dict:
    seq = _q1(q, "seq")
    try:
        tid = int(_q1(q, "track", "-1"))
    except ValueError:
        raise BadRequest("track must be an integer") from None
    if tid < 0:
        raise BadRequest("track is required (a non-negative track id)")
    o = _opts(app, run, {k: _q1(q, k) for k in ("sensor", "dist_thr", "score_thr")})
    s = JOB.settings_values()
    cfg = JOB.unit_config(run, o, s)
    kind = _q1(q, "kind", "det")
    if kind not in ("det", "gt"):
        raise BadRequest("kind must be det (detections) or gt (ground-truth boxes)")
    return track_series(run, seq, tid, cfg, [], kind)


def _catalogue(app, run) -> dict:
    specs = [s for s in sensor_specs(run) if s["kind"] == "radar"]
    notes = [n for n in str((run.manifest.get("source") or {}).get("notes") or "").splitlines() if "radar debug" in n.lower()]
    sensors = []
    for sp in specs:
        dbg = sp.get("debug_fields") or []
        sensors.append({"id": sp["id"], "fields": [f["name"] for f in sp.get("fields", [])], "debug_fields": list(dbg),
                        "debug_tensor": sp.get("debug_tensor"), "debug_frames_dropped": sp.get("debug_frames_dropped", 0)})
    s = JOB.settings_values()
    return {"run": run.key, "sensors": sensors, "has_debug": any(x["debug_fields"] for x in sensors), "notes": notes,
            "classes": run.classes, "sequences": list(run.seq_frames), "label": PR.LABEL,
            "defaults": {"a_gt": "FP:pedestrian", "b_gt": "TP:pedestrian", "a_nogt": "selection", "b_nogt": "other"},
            "range_bins": s["range_bins"], "model_input_fields": list(JOB.MODEL_RADAR_FEATURES)}


def request_guard(app, method: str, headers) -> None:
    """POST routes only: a browser request from another origin is refused (ext/_origin.py)."""
    same_origin_guard(app, method, headers, "radar attribute analysis")


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    if not parts and method in ("GET", "HEAD"):
        return {"name": NAME, "description": DESCRIPTION, "label": PR.LABEL,
                "routes": ["runs/{run}/catalogue", "runs/{run}/summary (POST)", "runs/{run}/points", "runs/{run}/track"]}
    if len(parts) == 3 and parts[0] == "runs":
        run, what = app.store.get(parts[1]), parts[2]
        if method in ("GET", "HEAD"):
            if what == "catalogue":
                return _catalogue(app, run)
            if what == "points":
                return _points(app, run, query)
            if what == "track":
                return _track(app, run, query)
        elif method == "POST" and what == "summary":
            return _summary(app, run, _body(body), query)
    raise NotFound(f"no radar_attrs route {method} /{'/'.join(parts)}")
