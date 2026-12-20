"""Extension 'refpoints': where do the queries sit in the ego frame? Reference-point distribution per slot group (all, learned, tracked,
radar), per sequence and over the run.

Routes (/api/x/refpoints/...). Read-only; nothing is written into a bundle.
  GET   (root)                       {name, enabled, routes, label}; always answers, also when the feature is switched off
  GET   status?run=                  cheap: does the run have q.ref_point tensors, which groups, sectors, grid, frame cap
  GET   data?run=[&seq=&score_min=&include_parked=&wait=&force=]
                                     the distribution of one scope (the run, or one sequence) with the run's histograms as reference and
                                     the per-sequence overview; a background job (202 + job status while computing, jobs/http.py).
                                     A run without tensors answers {no_tensors: true} at once, without a job.
Switch: setting ``refpoints.enabled`` (off: every route but the root answers 404).
"""
from __future__ import annotations

import math

from ..jobs.http import Pending, run_job
from ..refpoints import job as JOB
from ..store import BadRequest, NotFound
from . import ExtResponse

NAME = "refpoints"
DESCRIPTION = "Reference-point distribution of the queries (q.ref_point) per slot group, per sequence and over the run: bird's-eye " \
              "histogram, range / azimuth / z histograms, percentiles, FOV shares"
_JSON = "application/json; charset=utf-8"


def _q1(q: dict, k: str, default: str = "") -> str:
    v = q.get(k)
    if isinstance(v, list):
        v = v[-1] if v else None
    return default if v is None else str(v)


def _run(app, q: dict):
    key = _q1(q, "run")
    if not key:
        raise BadRequest("run is required")
    return app.store.get(key)


def _score(q: dict) -> float | None:
    t = _q1(q, "score_min").strip()
    if not t:
        return None
    try:
        v = float(t)
    except ValueError:
        raise BadRequest(f"score_min must be a number between 0 and 1, got {t!r}") from None
    if not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise BadRequest(f"score_min must be between 0 and 1, got {t!r}")
    return round(v, 4)


def _data(app, q: dict):
    run = _run(app, q)
    seq = _q1(q, "seq") or None
    if seq is not None and seq not in run.seq_frames:
        raise NotFound(f"run {run.key!r} has no sequence {seq!r}")
    score = _score(q)                                  # validated before any early answer
    if not JOB.probe(run):
        return {"run": run.key, "no_tensors": True, "label": JOB.LABEL, "notes": ["No q.ref_point tensor in this run (a slimmed run, or a capture without tensors)."]}
    try:
        spec = JOB.RefPointsSpec(run, score, _q1(q, "include_parked").lower() in ("1", "true", "yes"))
    except ValueError as e:
        raise BadRequest(str(e)) from e
    try:
        doc, _info = run_job(spec, {k: _q1(q, k) for k in ("wait", "force")})
    except Pending as p:
        return ExtResponse(p.status, p.body(), _JSON)
    return JOB.slice_doc(doc, seq)


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    on = JOB.enabled()
    if not parts and method in ("GET", "HEAD"):
        return {"name": NAME, "description": DESCRIPTION, "enabled": on, "label": JOB.LABEL,
                "routes": ["status?run=", "data?run=[&seq=&score_min=&include_parked=]"] if on else []}
    if not on:
        raise NotFound("refpoints is switched off (setting refpoints.enabled)")
    if parts == ["status"] and method in ("GET", "HEAD"):
        return JOB.status(_run(app, query))
    if parts == ["data"] and method in ("GET", "HEAD"):
        return _data(app, query)
    raise NotFound(f"no refpoints route {method} /{'/'.join(parts)}")
