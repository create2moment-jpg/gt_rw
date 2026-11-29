"""Live what-if replay (W19, ``gtdebug.live/1``): interventions on the sparse head with a result + diff per request.

Routes (/api/x/live/...), the shared route table of ``adapters/live/gtdebug_live/routes.py`` plus:
  GET  ""                                  api version, engines, intervention ops, routes
  GET  config                              proxy config (config/live.toml) and its validation state
  GET  health                              model server status (never raises)
  POST sessions                            {engine: "synthetic" (default) | "model", run, seq, frame | frames: [a, b],
                                           focus?} -> session; engine "model" proxies every call of that session to
                                           the model server (localhost only, no proxies, no redirects)
  ...  sessions/{sid}/(baseline|intervene|sweep|history|undo|compare|export)   see features/what_if_replay.md
"""
from __future__ import annotations

import json
import threading

from ..live import SessionError, SessionStore, dispatch, proxy
from ..live import protocol as P
from ..live.synthetic import SyntheticEngine
from ..store import StoreError
from . import ExtResponse

NAME = "live"
DESCRIPTION = "Live what-if replay: interventions (drop sensors, clear memory, move/inject queries, thresholds, " \
              "stride, ego motion / Δt relative to the recording, calibration, attention blocks) with result + diff; synthetic engine or model server proxy"
_lock = threading.Lock()


class LiveError(StoreError):
    def __init__(self, status: int, code: str, message: str, details=None):
        super().__init__(message, details)
        self.status = status
        self.code = code


def _state(app) -> dict:
    st = app.ext_state.setdefault(NAME, {})
    with _lock:
        if "store" not in st:
            eng = SyntheticEngine(app.store)
            st["synthetic"] = eng
            st["store"] = SessionStore({"synthetic": eng})
            st["model_sessions"] = {}
    return st


def _cfg(app) -> dict:
    return proxy.load_config(app.workspace_root, app.ext_state.setdefault(NAME, {}))


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise LiveError(400, "bad_request", f"body is not JSON: {e}") from e
    if not isinstance(d, dict):
        raise LiveError(400, "bad_request", "body must be a JSON object")
    return d


def _proxy(app, st: dict, method: str, parts: list[str], query: dict, body: bytes | None):
    cfg = _cfg(app)
    b = _body(body) if method == "POST" else None
    res = proxy.request(cfg, method, parts, query if method in ("GET", "HEAD") else None, b)
    if method == "DELETE" and len(parts) == 2:
        st["model_sessions"].pop(parts[1], None)
    return res


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    st = _state(app)
    store: SessionStore = st["store"]
    try:
        if not parts or parts == ["info"]:
            from gtdebug_live.routes import info_doc

            doc = info_doc(store)
            cfg = _cfg(app)
            doc["engines"]["model"] = {"engine": "model", "proxy": proxy.public_config(cfg),
                                       "note": "real model via the model-side server (adapters/live)"}
            return {"name": NAME, "description": DESCRIPTION, **doc}
        if parts == ["config"]:
            return proxy.public_config(_cfg(app))
        if parts == ["health"]:
            return proxy.health(_cfg(app))
        if parts[0] != "sessions":
            raise LiveError(404, "not_found", f"no live route {'/'.join(parts)}")
        if len(parts) == 1 and method == "POST":
            b = _body(body)
            eng = b.get("engine") or "synthetic"
            if eng == "model":
                res = proxy.request(_cfg(app), "POST", ["sessions"], None, {k: v for k, v in b.items() if k != "engine"})
                sid = str(res.get("id") or "")
                if not proxy.SID_RE.match(sid):
                    raise LiveError(502, "upstream_error", "model server returned an invalid session id")
                st["model_sessions"][sid] = True
                return dict(res, engine="model")
            if eng != "synthetic":
                raise LiveError(400, "bad_request", f"unknown engine {eng!r} (synthetic | model)")
            syn: SyntheticEngine = st["synthetic"]
            return dispatch(store, method, parts, query, body, frames_of=syn.frames_of, engine_hook=lambda _b: "synthetic")
        if len(parts) == 1 and method in ("GET", "HEAD"):
            return {"sessions": store.list() + [{"id": s, "engine": "model"} for s in st["model_sessions"]]}
        if len(parts) >= 2:
            sid = parts[1]
            if not proxy.SID_RE.match(sid):
                raise LiveError(400, "bad_request", f"bad session id {sid!r}")
            if sid in st["model_sessions"]:
                return _proxy(app, st, method, parts, query, body)
        res = dispatch(store, method, parts, query, body)
        if parts[-1:] == ["export"] and method == "GET":
            return ExtResponse(200, json.dumps(res, indent=1, default=str).encode("utf-8"), "application/json; charset=utf-8")
        return res
    except (SessionError, P.InterventionError) as e:
        raise LiveError(getattr(e, "status", 400), getattr(e, "code", "bad_request"), getattr(e, "message", str(e))) from e
    except P.UnsupportedIntervention as e:
        raise LiveError(e.status, e.code, str(e), {"op": e.op, "reason": e.reason}) from e
