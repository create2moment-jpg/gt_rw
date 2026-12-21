"""Server hook of the guard (one call in server.py ``_dispatch``) and the /api/guard routes.

``serve(handler, app, method, segs, q, t0, route)``:
  - ``/api/health``: answered here, before ``foreground()`` and without any lock shared with heavy work
    (liveness even when every heavy slot is busy); includes the guard level, busy workers and the top advisory.
  - ``/api/guard/...``: status, advisories (+ adjustments), actions; ``/api/hardware``: the W29 hardware report.
  - every other request: classified (interactive | frame_points | aggregate | studies | evidence | explain |
    trainprobe | export), run under a deadline token (client disconnect detected on the socket), heavy classes pass
    admission control (503 memory_pressure / busy with Retry-After), points routes get the dynamic decimation cap
    (``X-GTWB-Decimated`` response header). Latency of interactive routes feeds the advisor.
"""
from __future__ import annotations

import contextlib
import json
import select
import socket
import time
from typing import Any

from . import actions as A
from . import deadline as DL
from . import get

MB = 1024 ** 2
HEAVY_EXT = {"evidence": "evidence", "explain": "explain", "trainprobe": "trainprobe", "insights": "studies",
             "training": "aggregate", "patches": "aggregate", "recorder": "aggregate"}


def classify(method: str, segs: list[str], q: dict) -> tuple[str, int | None, str]:
    """(class, peak estimate bytes or None = class default, label)."""
    label = "/" + "/".join(segs)
    a = segs[1:] if segs[:1] == ["api"] else []
    if not a:
        return "interactive", None, label
    if "export" in a or "exports" in a:
        return "export", None, label
    if a[0] == "x" and len(a) >= 2:
        ext = a[1]
        if ext == "player":
            if a[-1] == "points":
                mx = _int(q.get("max"))
                return "frame_points", (mx * 16 * 4 if mx else None), label
            if len(a) >= 5 and a[2] == "runs" and a[4] in ("track", "fp"):   # a window / a whole sequence of frames
                return "aggregate", None, label
            if q.get("scope") in ("sequence", "seq", "run"):
                return "aggregate", None, label
            return "interactive", None, label
        if ext == "aeb" and ("frames" in a or "timeline" in a):   # simulates a whole sequence (cached afterwards)
            return "aggregate", None, label
        if ext == "evidence":
            return ("evidence" if "materialize" in a else "interactive"), None, label
        if ext in ("explain", "trainprobe", "insights") or (ext in HEAVY_EXT and method in ("POST", "PUT")):
            return HEAVY_EXT[ext], None, label
        return "interactive", None, label
    if a[0] == "runs" and len(a) >= 3 and a[2] in ("summary", "tracks"):
        return "aggregate", None, label
    return "interactive", None, label


def _int(v: Any) -> int | None:
    try:
        return int(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _disconnected(sock: Any) -> Any:
    def check() -> bool:
        try:
            r, _, _ = select.select([sock], [], [], 0)
            if not r:
                return False
            return sock.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True
    return check


def health_doc(app: Any) -> dict:
    from .. import SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS, __version__

    g = get()
    adm = g.admission.status()
    pool = g.pool.status() if g.pool is not None else {}
    from ..codeversion import status as code_status

    return {"ok": True, "version": __version__, "schema_version": SCHEMA_VERSION,
            "supported_schema_versions": SUPPORTED_SCHEMA_VERSIONS, "runs_dir": app.store.runs_dir, "code": code_status(),
            "guard": {**g.summary(), "busy_workers": int(sum(adm["running"].values())) + int(pool.get("busy", 0)),
                      "queued": adm["queue_depth"], "active_jobs": len(DL.active()), "watchdog": g.running()}}


def advisories_doc(g: Any) -> dict:
    advs = g.advisories.list()
    for adv in advs:
        for act in adv.get("actions") or []:
            est = A.estimate(g, act)
            if est:
                act["effect"] = est
    evs = list(g.events)
    return {"level": g.level, "mode": g.controller.mode, "summary": g.summary(), "advisories": advs,
            "adjustments": [e for e in evs if e.get("kind") == "adjustment"][-50:],
            "events": evs[-50:], "resolved": list(g.advisories.resolved)[-20:],
            "knobs": g.controller.status()["knobs"]}


def _body(raw: bytes | None) -> dict:
    from ..api.errors import BadRequest
    if not raw:
        return {}
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BadRequest(f"body is not JSON: {e}") from None
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def guard_route(app: Any, method: str, parts: list[str], body: bytes | None) -> Any:
    from ..api.errors import BadRequest, NotFound
    g = get()
    read = method in ("GET", "HEAD")
    if not parts and read:
        return g.status()
    if parts == ["advisories"] and read:
        return advisories_doc(g)
    if len(parts) == 2 and parts[0] == "actions" and method == "POST":
        return A.run(g, parts[1], _body(body), app)
    if parts == ["pin"] and method == "POST":
        return A.run(g, "pin", _body(body), app)
    if parts == ["actions"] and read:
        return {"actions": A.ACTIONS}
    if not read and method != "POST":
        raise BadRequest(f"{method} not allowed on /api/guard")
    raise NotFound(f"no guard route {method} /api/guard/{'/'.join(parts)}")


def serve(handler: Any, app: Any, method: str, segs: list[str], q: dict, t0: float, route: Any) -> None:
    """Run one request under the guard. ``route()`` runs the normal routing (inside ``foreground()``)."""
    handler._guard_headers = {}
    if segs == ["api", "health"] and method in ("GET", "HEAD"):
        return handler._json(health_doc(app), t0=t0)
    if segs == ["api", "hardware"] and method in ("GET", "HEAD"):
        from ..hardware import hardware_report
        return handler._json(hardware_report(refresh=q.get("refresh") in ("1", "true")), t0=t0)
    if segs[:2] == ["api", "guard"]:
        body = handler._read_body() if method in ("POST", "PUT") else None
        return handler._json(guard_route(app, method, segs[2:], body), t0=t0)
    g = get()
    cls, est, label = classify(method, segs, q)
    deadline = float((g.cfg["classes"].get(cls) or {}).get("deadline_s", 60))
    conn = getattr(handler, "connection", None)
    disc = _disconnected(conn) if conn is not None else None
    if cls == "frame_points":
        cap, dec = g.points_cap(_int(q.get("max")))
        if dec and cap:
            q["max"] = str(cap)
            handler._guard_headers["X-GTWB-Decimated"] = f"max={cap}; reason=memory guard level {g.level}"
    t = time.perf_counter()
    with DL.scope(cls, deadline, f"{method} {label}", disconnected=disc):
        if cls == "interactive":
            route()
        else:
            with g.admission.admit(cls, est, label):
                route()
    with contextlib.suppress(Exception):
        g.record_latency(cls, time.perf_counter() - t)
    return None
