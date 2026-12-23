"""Extension 'storage': what uses disk space (runs, caches, checkpoints) and a safe way to give it back (decision 0011).

Routes (/api/x/storage/...). Only the runs folder of the workbench (``app.store.runs_dir``) is ever changed; caches, workspace folders,
checkpoint folders, the results store and the Model Forensic download folder are listed read-only.
  GET   (root)                      {name, enabled, routes}; always answers
  GET   inventory                   the last scan: runs (size per part, checkpoint, pinned / protected), totals, per checkpoint, caches,
                                    checkpoint folders, free disk space, the results store with its copies and night work folders; plus {scan: {state, progress}} and the live trash list
  POST  scan                        start the background size scan (one at a time, time-bounded; 202-style status in the body)
  GET   disk                        free / total of the runs drive and the warning threshold (cheap)
  POST  pin                         {run_id, pinned: bool, note?}
  POST  trash                       {run_id, force?}: atomic move to <runs>/_trash/<id>__<time>; refused for pinned / referenced / live runs
                                    (force overrides only the "live" reasons of a capture known to be stopped); the folder must be a valid bundle
  GET   trash                       the trash entries
  POST  restore                     {trash_id}: move back; refused when the name is taken
  POST  empty_trash                 {older_than_days?, ids?, confirm?}: without confirm only the preview {items, count, bytes, complete, token};
                                    with confirm == that token and the preview's ids exactly those entries are deleted for good (the token is
                                    a sha256 over the sorted "trash_id:bytes" of a fresh, complete measure; ids == [] deletes nothing)
  GET   slim_preview?run=           bytes a slim would free
  POST  slim                        {run_id, confirm: "<run_id>:<bytes>"}: remove tensors/ and images/ (irreversible), note it in the manifest;
                                    refused when the size walk is incomplete; leftovers of an interrupted slim count and are finished
  POST  clear_cache                 {scope: "namespace:derived"}: the existing clear of the resources layer (a regenerable cache)
Destructive POSTs (trash, restore, empty_trash, slim, clear_cache, and unpinning) need the launch gate (loopback bind or GTWB_ALLOW_LAUNCH=1), every POST
the same-origin guard and a JSON body. Switch: setting ``storage.enabled`` (off: every route but the root answers 404).
"""
from __future__ import annotations

import contextlib
import json
import os
import time

from ..storage import inventory as INV
from ..storage import ops as OPS
from ..storage.state import State, StateError
from ..store import BadRequest, NotFound
from ._origin import launch_gate, require_json, same_origin_guard

INV.ARTIFACTS.setdefault("mf_bridge", "files of the Model Forensic add-on")   # named here: the storage package knows no add-on

NAME = "storage"
DESCRIPTION = "Storage: size of every run by part, caches and checkpoints (read-only), pin, move to trash / restore / empty, slim a run"
SUBJECT = "the Storage tab"
DESTRUCTIVE = {"trash", "restore", "empty_trash", "slim", "clear_cache"}
CLEARABLE = {"namespace:derived"}
MAX_ID = 300


def _setting(key: str, default):
    try:
        from ..settings.registry import get
        return get(key, default)
    except ImportError:
        return default


def enabled() -> bool:
    return bool(_setting("storage.enabled", True))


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


def request_guard(app, method: str, headers) -> None:
    same_origin_guard(app, method, headers, SUBJECT)
    if method == "POST":
        require_json(headers, SUBJECT)


def route_guard(app, method: str, parts: list[str], headers) -> None:
    if method == "POST" and parts and parts[0] in DESTRUCTIVE and enabled():
        launch_gate(app, SUBJECT)


# ---------------------------------------------------------------------------------------------------------------- helpers


def _state(app) -> State:
    """One State per app (one lock for every writer of the pin file)."""
    st = app.ext_state.setdefault(NAME, {})
    if "state" not in st:
        st["state"] = State(os.path.join(app.workspace_root, "artifacts", "storage", "state.json"))
    return st["state"]


def _forbidden(app) -> OPS.Guards:
    """Where the runs root may not be: not the workspace, home or the reference project or a folder above them, not inside the reference project."""
    ancestors = [app.workspace_root, os.path.expanduser("~")]
    inside: list[str] = []
    try:
        from ..resources import config as C
        ref = C.reference_root()
        if ref:
            ancestors.append(str(ref))
            inside.append(str(ref))
    except Exception:
        pass
    return OPS.Guards(tuple(ancestors), tuple(inside), app.workspace_root)


def _mf_cache(app) -> str:
    """The Model Forensic download folder, read-only; '' without the add-on (optional lazy import, the Storage tab works without it)."""
    try:
        from ..plugins import registry
        D = registry().data_module("mf_discovery")      # the Model Forensic add-on, when its plugin is on
        if D is None:
            return ""
        b = D.discover(D.load_config(), app.workspace_root)
        return b.cache_dir if b.available else ""
    except Exception:
        return ""


def _cache_root() -> str:
    try:
        from ..resources import config as C
        return str(C.load_config()["cache"]["root"])
    except Exception:
        return ""


def _results_store() -> str:
    """The folder the card "Results store" shows, read-only: the results folder of one model when one is open, else the store; '' while the sensor state is
    off or no folder is chosen."""
    if not _setting("sensor_state.enabled", False):
        return ""
    return str(_setting("sensor_state.results_folder", "") or _setting("sensor_state.store_folder", "") or "").strip()


def _loaded(app) -> list[str]:
    st = app.store
    lock = getattr(st, "_lock", None)
    runs = getattr(st, "_runs", None)
    if lock is None or runs is None:
        return []
    with lock:
        return list(runs)


def _params(app) -> INV.ScanParams:
    roots = _setting("model.checkpoint_roots", []) or []
    return INV.ScanParams(root=app.store.runs_dir, sessions_root=getattr(app.sessions, "root", None), state=_state(app),
                          workspace=app.workspace_root, timeout_s=float(_setting("storage.scan_timeout_s", 120)),
                          warn_free_gb=float(_setting("storage.warn_free_gb", 20.0)),
                          checkpoint_roots=[str(r) for r in roots if isinstance(r, str) and r][:20], mf_cache_dir=_mf_cache(app),
                          cache_root=_cache_root(), results_store=_results_store(), loaded=lambda: _loaded(app))


def _scanner(app) -> INV.Scanner:
    st = app.ext_state.setdefault(NAME, {})
    if "scanner" not in st:
        st["scanner"] = INV.Scanner()
    return st["scanner"]


def _forget_run(app, run_id: str) -> None:
    """Other tabs must stop listing / serving a run that was removed or slimmed: drop it from the Store's run cache."""
    st = app.store
    lock = getattr(st, "_lock", None)
    runs = getattr(st, "_runs", None)
    if lock is None or runs is None:
        return
    with lock:
        r = runs.pop(run_id, None)
    if r is not None:
        with contextlib.suppress(Exception):
            r.release()


def _why_fn(app, run_id: str, force: bool = False):
    """The protection check as a callable (ops calls it again inside its lock). An unreadable pin file fails closed (409)."""
    def why() -> list[str]:
        try:
            pins = _state(app).pins()
        except StateError as e:
            raise OPS.Conflict(str(e)) from None
        return OPS.protection(app.store.runs_dir, run_id, pins, getattr(app.sessions, "root", None), None, force)
    return why


def _run_id(b: dict, key: str = "run_id") -> str:
    v = b.get(key)
    if not isinstance(v, str) or not v or len(v) > MAX_ID:
        raise BadRequest(f"{key} is required")
    return v


def _overlay(app, res: dict) -> dict:
    pins, problem = _state(app).pins_safe()
    runs = []
    for r in res["runs"]:
        if not os.path.isdir(os.path.join(res["root"], r["run_id"])):
            continue                                          # removed after this scan: never serve it
        why = [w for w in r.get("protected", []) if w != "pinned"]
        runs.append({**r, "pinned": r["run_id"] in pins, "protected": (["pinned"] if r["run_id"] in pins else []) + why})
    return {**res, "runs": runs, "state_problem": problem}


def _inventory(app) -> dict:
    sc = _scanner(app).snapshot()
    res = sc.pop("result")
    return {"scan": sc, "inventory": _overlay(app, res) if res else None, "trash": OPS.list_trash(app.store.runs_dir),
            "disk": INV.disk_info(_params(app))}


# ---------------------------------------------------------------------------------------------------------------- mutations


def _refresh_entry(app, run_id: str) -> None:
    p = _params(app)
    pins = p.state.pins_safe()[0]
    refs = OPS.session_refs(p.sessions_root, {run_id})
    _scanner(app).patch_run(INV.run_entry(p, run_id, time.monotonic() + 60, pins, p.state.opened(), refs))


def _pin(app, b: dict) -> dict:
    rid = _run_id(b)
    OPS.run_dir(app.store.runs_dir, rid)
    pinned = b.get("pinned", True)
    if not isinstance(pinned, bool):
        raise BadRequest("pinned must be true or false")
    if not pinned:
        launch_gate(app, SUBJECT)                  # unpinning lifts a protection: as sensitive as the removal it allows
    try:
        _state(app).set_pin(rid, pinned, str(b.get("note") or ""))
    except StateError as e:
        raise OPS.Conflict(str(e)) from None
    return {"run_id": rid, "pinned": pinned}


def _trash(app, b: dict) -> dict:
    rid = _run_id(b)
    root = app.store.runs_dir
    OPS.run_dir(root, rid)                              # a bad id or a link is refused before anything else is looked at
    why = _why_fn(app, rid, b.get("force") is True)
    w = why()
    if w:
        raise OPS.Conflict(f"{rid}: not removed, it is {'; '.join(w)}")
    _forget_run(app, rid)                               # release the open files first (Windows cannot rename a folder in use)
    out = OPS.trash_run(root, rid, why, _forbidden(app))
    _scanner(app).patch_remove(rid)
    return out


def _restore(app, b: dict) -> dict:
    out = OPS.restore(app.store.runs_dir, b.get("trash_id"), _forbidden(app))
    _forget_run(app, out["run_id"])
    with contextlib.suppress(Exception):      # the cached inventory is only a convenience: a failed refresh shows at the next scan
        _refresh_entry(app, out["run_id"])
    return out


def _slim(app, b: dict) -> dict:
    rid = _run_id(b)
    root = app.store.runs_dir
    OPS.run_dir(root, rid)
    why = _why_fn(app, rid, b.get("force") is True)
    w = why()
    if w:
        raise OPS.Conflict(f"{rid}: not slimmed, it is {'; '.join(w)}")
    _forget_run(app, rid)
    out = OPS.slim_run(root, rid, b.get("confirm"), why, _forbidden(app))
    _forget_run(app, rid)
    with contextlib.suppress(Exception):
        _refresh_entry(app, rid)
    return out


def _clear_cache(app, b: dict) -> dict:
    scope = str(b.get("scope") or "")
    if scope not in CLEARABLE:
        raise BadRequest(f"scope must be one of {sorted(CLEARABLE)}")
    from ..resources import api as A
    return A.manager(app).clear(scope, dry_run=b.get("dry_run") is not False)


# ---------------------------------------------------------------------------------------------------------------- routing


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    on = enabled()
    read = method in ("GET", "HEAD")
    if not parts and read:
        return {"name": NAME, "description": DESCRIPTION, "enabled": on, "available": on,
                "routes": ["inventory", "scan (POST)", "disk", "trash", "pin (POST)", "trash (POST)", "restore (POST)", "empty_trash (POST)",
                           "slim_preview?run=", "slim (POST)", "clear_cache (POST)"] if on else []}
    if not on:
        raise NotFound("storage is switched off (setting storage.enabled)")
    if len(parts) == 1:
        r = parts[0]
        if read:
            if r == "inventory":
                return _inventory(app)
            if r == "disk":
                return INV.disk_info(_params(app))
            if r == "trash":
                return OPS.list_trash(app.store.runs_dir)
            if r == "slim_preview":
                return OPS.slim_preview(app.store.runs_dir, _q1(query, "run"))
        elif method == "POST":
            b = _body(body)
            if r == "scan":
                started = _scanner(app).start(_params(app))
                sc = _scanner(app).snapshot()
                sc.pop("result")
                return {"started": started, "scan": sc}
            if r == "pin":
                return _pin(app, b)
            if r == "trash":
                return _trash(app, b)
            if r == "restore":
                return _restore(app, b)
            if r == "empty_trash":
                return OPS.empty_trash(app.store.runs_dir, b, _forbidden(app))
            if r == "slim":
                return _slim(app, b)
            if r == "clear_cache":
                return _clear_cache(app, b)
    raise NotFound(f"no storage route {method} /{'/'.join(parts)}")

