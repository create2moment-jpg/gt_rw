"""Extension 'negative_effects': does a variant run B hurt anything that baseline run A got right? (MI-T-06, W37 item 6)

Routes (/api/x/negative_effects/...). Read-only analysis of two finished runs of the same sequences; nothing is written into a bundle.
  GET   (root)                       {name, enabled, routes, label}; always answers, also when the feature is switched off
  GET   check?a=&b=[&dist_thr=&score_thr=] the cheap comparability check: common sequences / frames, what is dropped; 400 with the reason
                                     when the runs cannot be compared (no GT, other classes, no common frames, different GT)
  POST  report                       {a, b, control?: [sequence ids], dist_thr?, score_thr?, wait?, force?} -> recall table with paired
                                     bootstrap intervals, new misses / hits, first detection per GT track, false positives, verdict;
                                     a background job (202 + job status while computing, jobs/http.py)
Switch: setting ``negative_effects.enabled`` (off: every route but the root answers 404). Matching, thresholds and the TP / FN logic are
the workbench's own (analysis.match_cached); nothing here has a second matcher.
"""
from __future__ import annotations

import json

from ..jobs.http import Pending, run_job
from ..jobs.kinds import run_signature
from ..negative_effects import job as JOB
from ..negative_effects import report as RP
from ..store import BadRequest, NotFound
from . import ExtResponse
from ._origin import same_origin_guard

NAME = "negative_effects"
DESCRIPTION = "Regression check (negative effects): recall per class x range x static / moving x sector with paired bootstrap " \
              "intervals, new misses, first-detection delay and false positives of a variant run against a baseline"
_JSON = "application/json; charset=utf-8"
MAX_CONTROL = 2000
MAX_ID = 128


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
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise BadRequest(f"body is not JSON: {e!s:.200}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _control(v: object) -> list[str]:
    if v in (None, ""):
        return []
    if isinstance(v, str):
        v = [x for x in v.replace(",", " ").split() if x]
    if not isinstance(v, list) or not all(isinstance(x, str) and len(x) <= MAX_ID for x in v) or len(v) > MAX_CONTROL:
        raise BadRequest(f"control must be a list of at most {MAX_CONTROL} sequence ids of at most {MAX_ID} characters")
    return sorted({x.strip() for x in v if x.strip()})


def _runs(app, src: dict):
    a, b = str(src.get("a") or ""), str(src.get("b") or "")
    if not a or not b:
        raise BadRequest("a and b (the baseline run and the variant run) are required")
    return app.store.get(a), app.store.get(b)


def _opts(ra, rb, src: dict) -> dict:
    """The thresholds of both runs: the request's (the header's, as the UI shows them) or the settings'. Without an explicit value
    the two runs must not have different per-run overrides of it: the comparison would not use one threshold for both."""
    from ..analysis import params_from_query
    q = {k: "" if src.get(k) in (None, "") else str(src[k]) for k in ("dist_thr", "score_thr")}
    p = params_from_query(q, run=ra.key)
    pb = params_from_query(q, run=rb.key)
    for name, label in (("score_thr", "eval.score_thr"), ("dist_thr", "eval.match_dist")):
        if not q[name] and getattr(p, name) != getattr(pb, name):
            raise BadRequest(f"run {ra.key!r} and run {rb.key!r} have different per-run settings {label} ({getattr(p, name):g} and "
                             f"{getattr(pb, name):g}): pass {name} explicitly or align the settings, one threshold must apply to both runs")
    return {"dist_thr": p.dist_thr, "score_thr": p.score_thr}


def _check(app, q: dict) -> dict:
    ra, rb = _runs(app, {"a": _q1(q, "a"), "b": _q1(q, "b")})
    c = JOB.comparability(ra, rb)
    s = JOB.settings_values()
    return {**c, "run_a": ra.key, "run_b": rb.key, "classes": list(ra.classes),
            "defaults": _opts(ra, rb, {"dist_thr": _q1(q, "dist_thr"), "score_thr": _q1(q, "score_thr")}),
            "min_sequences": s["min_sequences"], "min_n": s["min_n"]}


def _report(app, body: dict, query: dict):
    ra, rb = _runs(app, body)
    control = _control(body.get("control"))
    info = JOB.comparability(ra, rb)
    spec = JOB.NegativeEffectsSpec(ra, rb, _opts(ra, rb, body), control, (run_signature(ra), run_signature(rb)), info)
    try:
        doc, _info = run_job(spec, {k: body.get(k, _q1(query, k)) for k in ("wait", "force")}, body)
    except Pending as p:
        return ExtResponse(p.status, p.body(), _JSON)
    if isinstance(doc, dict) and doc.get("refused"):
        raise BadRequest(str(doc["refused"]))
    return doc


def request_guard(app, method: str, headers) -> None:
    """POST routes only: a browser request from another origin is refused (ext/_origin.py)."""
    same_origin_guard(app, method, headers, "negative-effect report")


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    on = JOB.enabled()
    if not parts and method in ("GET", "HEAD"):
        return {"name": NAME, "description": DESCRIPTION, "enabled": on, "label": RP.LABEL,
                "routes": ["check?a=&b=", "report (POST)"] if on else []}
    if not on:
        raise NotFound("negative_effects is switched off (setting negative_effects.enabled)")
    if parts == ["check"] and method in ("GET", "HEAD"):
        return _check(app, query)
    if parts == ["report"] and method == "POST":
        return _report(app, _body(body), query)
    raise NotFound(f"no negative_effects route {method} /{'/'.join(parts)}")
