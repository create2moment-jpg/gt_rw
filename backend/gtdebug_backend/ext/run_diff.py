"""Extension ``run_diff``: where do two runs differ most? A feature of the Compare tab, off unless the setting ``run_diff.enabled`` is on.

GET  /api/x/run_diff                  {enabled, ...}
POST /api/x/run_diff/frames           body {a, b, dist_thr?, score_thr?, wait?, force?}: the ranking (background job; 202 while it runs)
"""
from __future__ import annotations

import json

from ..jobs.core import run_signature
from ..jobs.http import Pending, run_job
from ..run_diff import job as JOB
from ..store import BadRequest, NotFound
from . import ExtResponse
from ._origin import same_origin_guard

NAME = "run_diff"
DESCRIPTION = "Where do two runs differ most: ranks the shared frames of two runs by how much their detections differ (no ground truth)"
_JSON = "application/json; charset=utf-8"


def _q1(q: dict, k: str) -> str:
    v = q.get(k)
    return str(v[-1] if isinstance(v, list) and v else v or "")


def _body(body: bytes | None) -> dict:
    try:
        d = json.loads(body.decode("utf-8")) if body else {}
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise BadRequest(f"body is not JSON: {e!s:.200}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _opts(ra, rb, src: dict) -> dict:
    """The thresholds: the request's (as the Compare header shows them) or the settings'. Without an explicit value the two runs must
    not have different per-run overrides: one threshold must apply to both."""
    from ..analysis import params_from_query
    q = {k: "" if src.get(k) in (None, "") else str(src[k]) for k in ("dist_thr", "score_thr")}
    p, pb = params_from_query(q, run=ra.key), params_from_query(q, run=rb.key)
    for name in ("dist_thr", "score_thr"):
        if not q[name] and getattr(p, name) != getattr(pb, name):
            raise BadRequest(f"runs {ra.key!r} and {rb.key!r} have different per-run settings for {name}: pass {name} explicitly")
    return {"dist_thr": p.dist_thr, "score_thr": p.score_thr}


def _frames(app, body: dict, query: dict):
    a, b = str(body.get("a") or ""), str(body.get("b") or "")
    if not a or not b:
        raise BadRequest("a and b (the two runs) are required")
    ra, rb = app.store.get(a), app.store.get(b)
    spec = JOB.RunDiffSpec(ra, rb, _opts(ra, rb, body), (run_signature(ra), run_signature(rb)), JOB.common_frames(ra, rb))
    wait = {k: body.get(k, _q1(query, k)) for k in ("wait", "force")}
    try:
        doc, _info = run_job(spec, wait, body)
    except Pending as p:
        return ExtResponse(p.status, p.body(), _JSON)
    return doc


def request_guard(app, method: str, headers) -> None:
    """POST routes only: a browser request from another origin is refused (ext/_origin.py)."""
    same_origin_guard(app, method, headers, "run difference")


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    on = JOB.enabled()
    if not parts and method in ("GET", "HEAD"):
        return {"name": NAME, "description": DESCRIPTION, "enabled": on, "note": JOB.NOTE, "score_help": JOB.SCORE_HELP,
                "top_frames": JOB.TOP_FRAMES, "routes": ["frames (POST)"] if on else []}
    if not on:
        raise NotFound("run_diff is switched off (setting run_diff.enabled)")
    if parts == ["frames"] and method == "POST":
        return _frames(app, _body(body), query)
    raise NotFound(f"no run_diff route {method} /{'/'.join(parts)}")
