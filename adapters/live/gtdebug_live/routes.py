"""Route table of ``gtdebug.live/1`` (shared by the model server and the backend extension).

Paths are relative to the API root (``/v1/`` on the model server, ``/api/x/live/`` in the backend):

  GET    info                                   api version, engine(s), intervention ops
  GET    sessions                               open sessions
  POST   sessions                               {run, seq, frame | frames: [a, b], focus?, engine?} -> session
  GET    sessions/{sid}                         session (model info, unsupported ops with reasons, history)
  DELETE sessions/{sid}
  GET    sessions/{sid}/baseline[?frame=&dist_thr=]   baseline result (no intervention)
  POST   sessions/{sid}/intervene               {interventions: [...], frame?, label?, watch?: [slots], dist_thr?}
                                                -> result + diff (stored in the history)
  POST   sessions/{sid}/sweep                   {variants: [{label, interventions}], slot?, frame?} -> rows (not stored)
  GET    sessions/{sid}/history                 history rows
  GET    sessions/{sid}/history/{hid}           one stored result
  POST   sessions/{sid}/undo                    drop the last history entry
  GET    sessions/{sid}/compare?a=hX&b=hY       diff of entry b vs entry a
  GET    sessions/{sid}/export                  the whole session (interventions + results) as JSON
  POST   sessions/{sid}/export/save             model server only: write the export into the output root
"""
from __future__ import annotations

import json
from typing import Any, Callable

from . import protocol as P
from .sessions import SessionError, SessionStore

ROUTES = [ln.strip() for ln in __doc__.split("\n") if ln.strip().startswith(("GET", "POST", "DELETE"))]


def parse_body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SessionError(f"body is not JSON: {e}")
    if not isinstance(d, dict):
        raise SessionError("body must be a JSON object")
    return d


def _q(query: dict, k: str):
    v = query.get(k)
    return v[-1] if isinstance(v, list) else v


def _qint(query: dict, k: str):
    v = _q(query, k)
    if v in (None, ""):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        raise SessionError(f"{k} must be an integer, got {v!r}")


def info_doc(store: SessionStore) -> dict:
    return {"api_version": P.API_VERSION, "engines": {n: e.describe() for n, e in store.engines.items()},
            "ops": {k: {"description": v[0], "default_scope": v[1]} for k, v in P.OPS.items()},
            "limits": P.LIMITS, "routes": ROUTES}


def dispatch(store: SessionStore, method: str, parts: list[str], query: dict, body: bytes | None, *,
             frames_of: Callable | None = None, save_export: Callable[[str, dict], str] | None = None,
             engine_hook: Callable[[dict], str | None] | None = None) -> Any:
    """Route one request. Raises SessionError / InterventionError / UnsupportedIntervention on errors."""
    if not parts or parts == ["info"]:
        if method not in ("GET", "HEAD"):
            raise SessionError(f"{method} not allowed here", 405, "method_not_allowed")
        return info_doc(store)
    if parts[0] != "sessions":
        raise SessionError(f"no route {'/'.join(parts)}", 404, "not_found")
    if len(parts) == 1:
        if method in ("GET", "HEAD"):
            return {"sessions": store.list()}
        if method == "POST":
            b = parse_body(body)
            return store.create(b, engine_hook(b) if engine_hook else None, frames_of=frames_of)
        raise SessionError(f"{method} not allowed on sessions", 405, "method_not_allowed")
    sid, rest = parts[1], parts[2:]
    if not rest:
        if method in ("GET", "HEAD"):
            return store.get(sid).public()
        if method == "DELETE":
            return store.delete(sid)
    elif rest == ["baseline"] and method in ("GET", "HEAD", "POST"):
        b = parse_body(body) if method == "POST" else {"frame": _qint(query, "frame")}
        if method != "POST" and _q(query, "dist_thr") not in (None, ""):
            try:
                b["dist_thr"] = float(_q(query, "dist_thr"))
            except ValueError:
                raise SessionError("dist_thr must be a number")
        return store.baseline(sid, b)
    elif rest == ["intervene"] and method == "POST":
        return store.intervene(sid, parse_body(body))
    elif rest == ["sweep"] and method == "POST":
        return store.sweep(sid, parse_body(body))
    elif rest == ["history"] and method in ("GET", "HEAD"):
        return store.history(sid)
    elif len(rest) == 2 and rest[0] == "history" and method in ("GET", "HEAD"):
        return store.entry(sid, rest[1])
    elif rest == ["undo"] and method == "POST":
        return store.undo(sid)
    elif rest == ["compare"] and method in ("GET", "HEAD"):
        a, b = _q(query, "a"), _q(query, "b")
        if not a or not b:
            raise SessionError("compare needs a=<history id>&b=<history id>")
        return store.compare(sid, str(a), str(b))
    elif rest == ["export"] and method in ("GET", "HEAD"):
        return store.export(sid)
    elif rest == ["export", "save"] and method == "POST":
        if save_export is None:
            raise SessionError("saving exports is only available on the model server", 404, "not_found")
        doc = store.export(sid)
        return {"saved": save_export(sid, doc)}
    raise SessionError(f"no route {method} sessions/{sid}/{'/'.join(rest)}", 404, "not_found")
