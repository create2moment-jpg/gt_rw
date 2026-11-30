"""/api/x/resources/... : data cache and resource management (W24, docs/architecture/DATA_CACHE_RESOURCES_DESIGN.md).

Routes
  GET  status                 L1 per namespace / run, L2 (RAM registry), L3 (browser reports), system RAM / disk,
                              prefetch, sources, limits, warnings
  GET  limits                 user-changeable limits + allowed ranges
  PUT  limits                 {"disk.max_gb": 40, "ram.max_mb": 2048, ...} -> persisted to <cache_root>/settings.json
  POST clear                  {"scope": "ram|disk|run:<id>|namespace:<n>|all", "dry_run": true (default),
                               "include_pinned": false, "include_stale_running": false}
  POST pin / unpin            {"group": "run:<id>" | "dataset:<id>" | "key:<k>"}
  POST gc                     {"dry_run": true (default)}
  POST verify                 {"limit": N}  re-hash cached objects (corrupt ones removed)
  GET  prefetch               prefetcher stats
  POST prefetch/focus         {"run", "seq", "frame"}  queue read-ahead around a frame
  POST client                 {"client_id", "frame_buffer": {...stats()}, "js_heap_bytes"}  L3 report
  POST attach                 make cache bundles visible in /api/runs (also done on the first call)
"""
from __future__ import annotations

import json

from ..resources import api as A
from ..resources.disk import CacheError
from ..store import BadRequest, Forbidden, NotFound

NAME = "resources"
DESCRIPTION = "Data cache (L1 disk) and resource management: status, limits, clear with dry run, pins, gc, prefetch"


def _body(body: bytes | None) -> dict:
    if not body:
        return {}
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise BadRequest(f"invalid JSON body: {e}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _bool(v, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.lower() in ("1", "true", "yes")
    raise BadRequest(f"expected a boolean, got {v!r}")


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    m = A.manager(app)
    route = "/".join(parts)
    read = method in ("GET", "HEAD")
    try:
        if route in ("", "status") and read:
            return m.status(app)
        if route == "limits" and read:
            return m.limits()
        if route == "limits" and method == "PUT":
            return m.put_limits(_body(body))
        if route == "prefetch" and read:
            return m.prefetcher.stats()
        if method != "POST":
            raise NotFound(f"no route {method} /api/x/resources/{route}")
        b = _body(body)
        if route == "clear":
            return m.clear(str(b.get("scope") or ""), dry_run=_bool(b.get("dry_run"), True),
                           include_pinned=_bool(b.get("include_pinned"), False),
                           include_stale_running=_bool(b.get("include_stale_running"), False))
        if route in ("pin", "unpin"):
            return m.pin(str(b.get("group") or ""), route == "pin")
        if route == "gc":
            return m.gc(dry_run=_bool(b.get("dry_run"), True))
        if route == "verify":
            lim = b.get("limit")
            return m.verify(int(lim) if isinstance(lim, int) and lim > 0 else None)
        if route == "prefetch/focus":
            fr = b.get("frame")
            if not isinstance(b.get("run"), str) or not isinstance(b.get("seq"), str) or not isinstance(fr, int):
                raise BadRequest("body needs run (str), seq (str), frame (int)")
            try:
                return m.prefetch_focus(app, b["run"], b["seq"], fr)
            except KeyError as e:
                raise NotFound(str(e)) from e
        if route == "client":
            return m.report_client(b)
        if route == "attach":
            return A.attach_runs(app, m)
        raise NotFound(f"no route POST /api/x/resources/{route}")
    except A.ResourceRefused as e:
        raise Forbidden(str(e), {"problems": m.problems}) from e
    except (ValueError, CacheError) as e:
        raise BadRequest(str(e)) from e
