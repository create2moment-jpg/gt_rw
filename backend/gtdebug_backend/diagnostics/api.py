"""/api/diagnostics (W26).

Routes:
  GET  /api/diagnostics[?deep=0]       every check {id, group, title, status ok|warn|fail, detail, hint, ms}, overall,
                                       counts; deep=0 skips the real-data sample-frame checks
  GET  /api/diagnostics/status         cheap summary for the header dot (shallow checks, cached 30 s)
  POST /api/diagnostics/client         browser report {client_id, errors, rejections, failed_requests, webgl2,
                                       webgl_renderer, frame_switch_ms, user_agent, selftest?}
  POST /api/diagnostics/selftest       {runs?: [ids]} -> steps per run (load frame, analysis, project one point,
                                       sensor points), evidence store query, settings resolve; timings
  GET  /api/diagnostics/export         bundle for a bug report: checks, timings, settings changed from the
                                       defaults, browser report summary; no data content (no points, images, boxes)
"""
from __future__ import annotations

import json
import platform
import sys
import threading
import time
from typing import Any

from ..sensors.calibration import calibration_problems, principal_ray
from ..store import BadRequest, NotFound, StoreError
from . import checks as K

STATUS_TTL_S = 30.0
SELFTEST_RUNS_MAX = 24
SELFTEST_BUDGET_S = 60.0
_lock = threading.Lock()


def service(app: Any) -> K.Diagnostics:
    st = app.ext_state.setdefault("diagnostics", {})
    d = st.get("service")
    if d is None:
        with _lock:
            d = st.get("service")
            if d is None:
                d = st["service"] = K.Diagnostics(app)
    return d


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BadRequest(f"body is not JSON: {e}") from None
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _step(name: str, fn) -> dict:
    t0 = time.perf_counter()
    try:
        detail = fn()
        return {"step": name, "status": K.OK if detail is not None else "skip", "detail": detail or "n/a",
                "ms": round((time.perf_counter() - t0) * 1000, 1)}
    except StoreError as e:
        return {"step": name, "status": K.FAIL, "detail": e.message, "ms": round((time.perf_counter() - t0) * 1000, 1)}
    except Exception as e:
        return {"step": name, "status": K.FAIL, "detail": f"{type(e).__name__}: {e}",
                "ms": round((time.perf_counter() - t0) * 1000, 1)}


def selftest(app: Any, only: list[str] | None = None) -> dict:
    from ..analysis import frame_with_analysis, params_from_query
    from ..geometry import project_cylindrical
    t0 = time.perf_counter()
    runs = [r["run_id"] for r in app.store.list_runs() if not r.get("error")]
    if only:
        runs = [r for r in runs if r in only]
    results = []
    for rid in runs[:SELFTEST_RUNS_MAX]:
        if time.perf_counter() - t0 > SELFTEST_BUDGET_S:
            results.append({"run": rid, "steps": [{"step": "skipped", "status": "skip", "detail": "time budget", "ms": 0}]})
            continue
        steps = []
        run = app.store.get(rid)
        seq, idxs = next(((s, i) for s, i in run.seq_frames.items() if i), (None, []))
        if seq is None:
            results.append({"run": rid, "steps": [{"step": "frame", "status": K.FAIL, "detail": "no frames", "ms": 0}]})
            continue
        ix = idxs[0]
        holder: dict = {}

        def load(run=run, seq=seq, ix=ix, holder=holder):
            holder["fr"] = run.frame(seq, ix)
            return f"{seq}/{ix}: {len(holder['fr'].get('detections') or [])} det, {len(holder['fr'].get('gt') or [])} GT"

        steps.append(_step("load frame", load))

        def analysis(run=run, seq=seq, ix=ix):
            a = frame_with_analysis(run, seq, ix, params_from_query({}, run=run.key))
            ana = a.get("analysis") or {}
            return f"{len(ana.get('det') or [])} det analysed"

        steps.append(_step("analysis", analysis))

        def project(holder=holder):
            cams = (holder.get("fr") or {}).get("cameras") or []
            cam = next((c for c in cams if not calibration_problems(c)), None)
            if cam is None:
                return None
            u, v, valid = principal_ray(cam)
            if not valid:
                raise ValueError(f"{cam.get('id')}: a point 10 m along the optical axis is outside the image")
            g = next(iter((holder.get("fr") or {}).get("gt") or []), None)
            extra = ""
            if g is not None:
                gu, gv, gvalid = project_cylindrical(g["center"], cam)
                extra = f"; GT {g.get('id')} -> ({gu:.0f}, {gv:.0f}) {'in view' if gvalid else 'outside'}"
            return f"{cam.get('id')}: optical axis -> ({u:.0f}, {v:.0f}){extra}"

        steps.append(_step("project one point", project))

        def points(run=run, seq=seq, ix=ix):
            from ..sensors.points import frame_clouds, sensor_specs
            if not any(s.get("kind") != "camera" for s in sensor_specs(run)):
                return None
            cl = frame_clouds(run, seq, ix)
            return ", ".join(f"{sid} {c.k}" for sid, c in cl.items()) or "no points"

        steps.append(_step("sensor points", points))
        results.append({"run": rid, "steps": steps})

    def evidence():
        from ..plugins import registry
        mod: Any = registry().route_module("evidence")
        if mod is None:
            return None
        ds = mod.handle(app, "GET", ["datasets"], {}, None)
        rows = ds.get("datasets") if isinstance(ds, dict) else ds
        if not rows:
            return None
        dv = rows[0].get("dataset_version") if isinstance(rows[0], dict) else rows[0]
        res = mod.handle(app, "POST", ["datasets", str(dv), "query"], {},
                         json.dumps({"sql": "SELECT 1 AS one", "limit": 1}).encode())
        return f"dataset {dv}: query returned {len(res.get('rows') or [])} row"

    def settings():
        from ..settings.api import registry_for
        reg = registry_for(app)
        reg.invalidate()
        return f"{len(reg.resolve())} settings resolved"

    services = [_step("evidence store query", evidence), _step("settings resolve", settings)]
    allsteps = [s for r in results for s in r["steps"]] + services
    failed = [s for s in allsteps if s["status"] == K.FAIL]
    return {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": K.FAIL if failed else K.OK,
            "runs": results, "services": services, "failed": len(failed),
            "ms": round((time.perf_counter() - t0) * 1000, 1)}


def export(app: Any) -> dict:
    from .. import __version__
    from ..settings.api import registry_for, runtime_values
    svc = service(app)
    diag = svc.run(deep=True)
    for c in diag["checks"]:
        if isinstance(c.get("data"), dict) and c["group"] in ("real_data",):
            c.pop("data", None)   # sensor ids and point counts only, but keep the bundle minimal
    d = registry_for(app).describe(None, runtime_values(app))
    changed = {r["key"]: {"value": r["value"], "source": r["source"]} for r in d["settings"]
               if r["source"] not in ("default",)}
    clients = [{k: v for k, v in c.items() if k in ("client_id", "errors", "rejections", "failed_requests", "webgl2",
                                                    "webgl_renderer", "frame_switch_ms", "user_agent", "selftest")}
               for c in svc.client_list()]
    t = getattr(app, "timings", None)
    return {"schema": "gtwb.diagnostics.export/1", "generated": diag["generated"],
            "backend": {"version": __version__, "python": sys.version.split()[0], "platform": platform.platform()},
            "overall": diag["overall"], "counts": diag["counts"], "checks": diag["checks"],
            "timings": t.snapshot(top=20) if t is not None else None, "settings_non_default": changed,
            "clients": clients, "note": "no data content: no points, images, boxes or annotations"}


def handle(app: Any, method: str, parts: list[str], query: dict, body: bytes | None):
    svc = service(app)
    read = method in ("GET", "HEAD")
    if not parts and read:
        return svc.run(deep=query.get("deep", "1") not in ("0", "false", "no"))
    if parts == ["status"] and read:
        st = app.ext_state["diagnostics"]
        cached = st.get("status")
        if cached and time.time() - cached["t"] < STATUS_TTL_S:
            return cached["body"]
        res = svc.run(deep=False)
        worst = [{"id": c["id"], "status": c["status"], "title": c["title"]} for c in res["checks"]
                 if c["status"] != K.OK][:8]
        body_ = {"overall": res["overall"], "counts": res["counts"], "issues": worst, "generated": res["generated"]}
        st["status"] = {"t": time.time(), "body": body_}
        return body_
    if parts == ["client"] and method == "POST":
        app.ext_state["diagnostics"].pop("status", None)
        return svc.report_client(_body(body))
    if parts == ["selftest"] and method == "POST":
        d = _body(body)
        only = d.get("runs")
        if only is not None and not (isinstance(only, list) and all(isinstance(x, str) for x in only)):
            raise BadRequest("runs must be a list of run ids")
        return selftest(app, only)
    if parts == ["export"] and read:
        return export(app)
    raise NotFound(f"no diagnostics route {method} /api/diagnostics/{'/'.join(parts)}")
