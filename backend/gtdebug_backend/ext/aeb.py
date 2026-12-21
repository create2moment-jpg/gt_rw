"""Extension 'aeb': the AEB SURROGATE simulator (aeb/, ADR 0007): does an AEB activate on the model's predictions, and why?

Routes (/api/x/aeb/...). Every answer carries ``label`` = "surrogate AEB (gtdebug), not the production AEB". Nothing is ever
written into a run bundle; results live in the persistent cache (aeb/job.py ``jobs.aeb``) and, via the CLI, in artifacts/aeb/.
  GET  profiles                                 profiles (config/aeb/*.toml) with key, description and label; expectation choices
  GET  runs/{run}/report[?profile=&expect=&gt=&format=json|md|csv|html&table=events|sequences]
                                                the run report (verdict per sequence, events with evidence card and triage);
                                                a background job: 202 + job status while computing (jobs/http.py), repeat when done
  GET  runs/{run}/events/{event_id}[?profile=&expect=&gt=]
                                                one event: {event, sequence, label} (event_id = "<seq>:<first frame>")
  GET  runs/{run}/timeline/{seq}[?profile=]     per-frame stage / TTC / ego speed / ax, events, hard braking, bus intervals
  GET  runs/{run}/frames/{seq}/{index}[?profile=]
                                                BEV overlay of one frame: corridor polygon, sampled ego path, every object's
                                                box, predicted path, TTC, relevance reasons and gates
  POST screen                                   {runs: [run ids], profile?, expect?, gt?, format?: json|md|csv|html|session,
                                                wait?, force?} -> the screening aggregate (hours, km, rates with Poisson
                                                interval, breakdowns, review queue); a background job (202 while computing)
``expect``: none | unknown | activation | activation:<t0_s>-<t1_s> (for every sequence; empty = the campaign rules of
config/aeb/expectations, else unknown). Per-sequence sidecar CSVs are a CLI option (tools/aeb/aeb_report.py).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from urllib.parse import unquote

from .. import workspace
from ..aeb import expectations as EX
from ..aeb import overlay as OV
from ..aeb import params as PM
from ..aeb import report as RP
from ..aeb import screen as SC
from ..aeb import settings as AS
from ..aeb.job import AebScreenSpec, AebSpec
from ..aeb.model import SURROGATE_LABEL
from ..jobs.core import run_signature
from ..jobs.http import Pending, run_job
from ..store import BadRequest, NotFound
from . import ExtResponse
from ._origin import same_origin_guard

NAME = "aeb"
DESCRIPTION = "AEB surrogate simulator: run an AEB on the model's predictions (no ground truth needed), report whether it " \
              "activates and why; screening over many runs"
MAX_SCREEN_RUNS = 500
SIM_CACHE = 6
EXPECT_CHOICES = ({"value": "", "label": "campaign rules, else unknown"}, {"value": "none", "label": "none (known-negative drive)"},
                  {"value": "unknown", "label": "unknown (just report)"}, {"value": "activation", "label": "activation expected"})
_JSON = "application/json; charset=utf-8"
_lock = threading.Lock()


def _q1(query: dict, k: str, default: str = "") -> str:
    v = query.get(k)
    if isinstance(v, list):
        v = v[-1] if v else None
    return default if v is None else str(v)


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BadRequest(f"body is not JSON: {e}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _aeb_dir() -> str:
    return str(workspace.data_path("config", "aeb"))


def _profile(name: str) -> PM.Params:
    try:
        return AS.apply_settings(PM.load_profile(name or "default", _aeb_dir()))
    except PM.ParamError as e:
        raise BadRequest(str(e)) from e


def _setting(text: str) -> EX.Expectation | None:
    try:
        return EX.parse_setting(text)
    except EX.ExpectationError as e:
        raise BadRequest(str(e)) from e


def _rules() -> list[dict]:
    try:
        return EX.load_campaign_rules(str(workspace.data_path("config", "aeb", "expectations")))
    except EX.ExpectationError as e:
        raise BadRequest(str(e)) from e


def _gt(v: str) -> str:
    if v not in ("auto", "on", "off"):
        raise BadRequest(f"gt must be auto, on or off, got {v!r}")
    return v


def _pending(p: Pending) -> ExtResponse:
    return ExtResponse(p.status, p.body(), _JSON)


def _report(app, run_key: str, q: dict, body: dict | None = None):
    """(report, params) of a run for the request's profile / expect / gt (raises Pending)."""
    src = body if body is not None else {k: _q1(q, k) for k in q}
    params = _profile(str(src.get("profile") or "default"))
    run = app.store.get(run_key)
    spec = AebSpec(run, params, _setting(str(src.get("expect") or "")), _rules(), None, _gt(str(src.get("gt") or "auto")))
    rep, _info = run_job(spec, {k: _q1(q, k) for k in ("wait", "force")})
    return rep, params


def _simulated(app, run, seq: str, params: PM.Params) -> OV.Simulated:
    """The surrogate over one sequence, kept in a small LRU (the viewer asks frame by frame)."""
    if seq not in run.seq_frames:
        raise NotFound(f"run {run.key!r} has no sequence {seq!r}")
    sig = hashlib.sha256(json.dumps(run_signature(run), sort_keys=True, default=str).encode()).hexdigest()[:16]
    key = (run.path, seq, params.key8(), sig)
    cache = app.ext_state.setdefault(NAME, {}).setdefault("sim", OrderedDict())
    with _lock:
        hit = cache.get(key)
        if hit is not None:
            cache.move_to_end(key)
            return hit
    sim = OV.simulate(run, seq, params)
    with _lock:
        cache[key] = sim
        while len(cache) > SIM_CACHE:
            cache.popitem(last=False)
    return sim


def profiles() -> dict:
    out = []
    for n in PM.profile_names(_aeb_dir()):
        p = AS.apply_settings(PM.load_profile(n, _aeb_dir()))
        out.append({"name": n, "key8": p.key8(), "description": p.description, "label": p.label(),
                    "activation_stage": p.stages.activation_stage, "gates": {g: getattr(p.gates, g).mode for g in
                                                                              ("doppler", "motion", "slow_ped_static", "radar_support")}})
    return {"label": SURROGATE_LABEL, "profiles": out, "expect": list(EXPECT_CHOICES), "default": "default"}


def _report_response(rep: dict, fmt: str, table: str):
    if fmt == "json":
        return rep
    if fmt == "md":
        return ExtResponse(200, RP.render_markdown(rep).encode("utf-8"), "text/markdown; charset=utf-8")
    if fmt == "html":
        return ExtResponse(200, RP.render_html(rep).encode("utf-8"), "text/html; charset=utf-8")
    if fmt == "csv":
        data = RP.render_sequences_csv(rep) if table == "sequences" else RP.render_events_csv(rep)
        return ExtResponse(200, data, "text/csv; charset=utf-8")
    raise BadRequest(f"format must be json, md, csv or html, got {fmt!r}")


def _run_route(app, parts: list[str], query: dict):
    if len(parts) < 3:
        raise NotFound(f"no aeb route GET /{'/'.join(parts)}")
    run_key, what = parts[1], parts[2]
    if what == "report" and len(parts) == 3:
        fmt = _q1(query, "format", "json").lower()
        if fmt not in ("json", "md", "csv", "html"):
            raise BadRequest(f"format must be json, md, csv or html, got {fmt!r}")
        try:
            rep, _p = _report(app, run_key, query)
        except Pending as p:
            return _pending(p)
        return _report_response(rep, fmt, _q1(query, "table", "events"))
    if what == "events" and len(parts) == 4:
        eid = unquote(parts[3])
        try:
            rep, _p = _report(app, run_key, query)
        except Pending as p:
            return _pending(p)
        for q in rep["sequences"]:
            for e in q["events"]:
                if e["event_id"] == eid:
                    row = {k: v for k, v in q.items() if k != "events"}
                    return {"label": rep["label"], "run": rep["run"]["id"], "profile": rep["profile"]["name"],
                            "event": e, "sequence": row}
        raise NotFound(f"run {run_key!r} has no AEB event {eid!r} for this profile / expectation")
    if what in ("timeline", "frames"):
        run = app.store.get(run_key)
        params = _profile(_q1(query, "profile", "default"))
        seq = unquote(parts[3]) if len(parts) > 3 else ""
        sim = _simulated(app, run, seq, params)
        if what == "timeline" and len(parts) == 4:
            return OV.timeline(sim, params)
        if what == "frames" and len(parts) == 5:
            try:
                idx = int(parts[4])
            except ValueError:
                raise BadRequest(f"frame index must be an integer, got {parts[4]!r}") from None
            if idx not in sim.by_index:
                raise NotFound(f"sequence {seq!r} has no frame {idx}")
            return OV.frame_overlay(sim, idx, params, run.key)
    raise NotFound(f"no aeb route GET /{'/'.join(parts)}")


def _screen(app, b: dict, query: dict):
    runs = b.get("runs")
    if not isinstance(runs, list) or not runs or not all(isinstance(r, str) and r for r in runs):
        raise BadRequest("runs must be a non-empty list of run ids")
    runs = list(dict.fromkeys(runs))
    if len(runs) > MAX_SCREEN_RUNS:
        raise BadRequest(f"at most {MAX_SCREEN_RUNS} runs per screening, got {len(runs)}")
    fmt = str(b.get("format") or "json").lower()
    if fmt not in ("json", "md", "csv", "html", "session"):
        raise BadRequest(f"format must be json, md, csv, html or session, got {fmt!r}")
    params = _profile(str(b.get("profile") or "default"))
    expect = str(b.get("expect") or "")
    spec = AebScreenSpec(app.store, runs, params, _setting(expect), _rules(), _gt(str(b.get("gt") or "auto")), expect,
                         include_coarse=b.get("include_coarse") is True)
    try:
        doc, _info = run_job(spec, {k: b.get(k, _q1(query, k)) for k in ("wait", "force")}, b)
    except Pending as p:
        return _pending(p)
    if fmt == "json":
        return doc
    if fmt == "md":
        return ExtResponse(200, SC.render_markdown(doc).encode("utf-8"), "text/markdown; charset=utf-8")
    if fmt == "html":
        return ExtResponse(200, SC.render_html(doc).encode("utf-8"), "text/html; charset=utf-8")
    if fmt == "csv":
        return ExtResponse(200, SC.queue_csv(doc), "text/csv; charset=utf-8")
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return SC.session_document(doc, created)


def request_guard(app, method: str, headers) -> None:
    """POST routes only: a browser request from another origin is refused (ext/_origin.py)."""
    same_origin_guard(app, method, headers, "AEB screening")


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    p0 = parts[0] if parts else ""
    if method in ("GET", "HEAD"):
        if not parts:
            return {"name": NAME, "description": DESCRIPTION, "label": SURROGATE_LABEL,
                    "routes": ["profiles", "runs/{run}/report", "runs/{run}/events/{event_id}", "runs/{run}/timeline/{seq}",
                               "runs/{run}/frames/{seq}/{index}", "screen (POST)"]}
        if p0 == "profiles" and len(parts) == 1:
            return profiles()
        if p0 == "runs":
            return _run_route(app, parts, query)
        raise NotFound(f"no aeb route GET /{'/'.join(parts)}")
    if method == "POST":
        if parts == ["screen"]:
            return _screen(app, _body(body), query)
        raise NotFound(f"no aeb route POST /{'/'.join(parts)}")
    raise BadRequest(f"method {method} is not supported")
