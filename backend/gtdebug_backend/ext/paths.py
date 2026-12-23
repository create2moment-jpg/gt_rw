"""/api/x/paths/... : Settings > Paths & variables (paths_page).

Routes
  GET   status                the path rows with their checks and suggestions, and the known and own variables (secrets masked)
  POST  project  {path}       write config/reference_project.local.toml (refused without evaluate.py)
  POST  python   {path}       the model Python given to started commands ("" clears it)
  POST  variable {name, value}            add or change an own variable
  POST  variable/remove {name}

These values decide which code started commands run, so every POST needs what a Start needs (loopback bind or GTWB_ALLOW_LAUNCH=1,
same origin, JSON); the GET answers without paths on a workbench that is not on loopback. The dataset folder and the results store are
ordinary settings (sensor_state.*) and are saved with PUT /api/settings.
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

from .. import launcher as L
from .. import launcher_memory as M
from ..paths_page import rows as PR
from ..paths_page import variables as V
from ..plugins import registry
from ..sensor_state_view.linked import belongs
from ..settings import registry as R
from ..store import BadRequest, Forbidden, NotFound
from ._origin import LOOPBACK_BIND, launch_gate, require_json, strict_guard

NAME = "paths"
DESCRIPTION = "Settings > Paths & variables: model project, model Python, dataset, results store, variables of started commands"
SUBJECT = "Paths & variables"
REFERENCE_ENV = V.REFERENCE_ENV
NO_ANSWER = "This path did not answer in time (is the network drive mounted?)."


def request_guard(app, method: str, headers) -> None:
    strict_guard(app, headers, SUBJECT)
    if method == "POST":
        require_json(headers, SUBJECT)
        launch_gate(app, SUBJECT)


def _allowed(app) -> bool:
    return str(getattr(app, "bind_host", "127.0.0.1")) in LOOPBACK_BIND or os.environ.get("GTWB_ALLOW_LAUNCH") == "1"


def _last_used(mem: M.FormMemory, names: list[tuple[str, str]]) -> list[str]:
    """Values the forms started with, newest command first; ``names`` = [(command id, parameter name)]."""
    hits = sorted(((mem["last_at"].get(c, 0), str((mem["last"].get(c) or {}).get(p) or "").strip()) for c, p in names), reverse=True)
    return [v for _at, v in hits if v]


def _timed(lc: L.Launcher, items: list[tuple[str, str]], check: Callable[[], dict]) -> dict:
    """``check()``, unless one of the ``items`` (kind, path) it looks at does not answer within the time limit."""
    items = [(k, p) for k, p in items if p]
    if items and "unknown" in lc.path_states(items).values():
        return {"state": "missing", "text": NO_ANSWER}
    return check()


def _project_check(lc: L.Launcher, folder: str, marker: str) -> dict:
    items = [("dir", folder), ("file", os.path.join(folder, marker))] if folder else []
    return _timed(lc, items, lambda: PR.check_project(folder, marker))


def _python_check(lc: L.Launcher, path: str) -> dict:
    return _timed(lc, [("file", path)], lambda: PR.check_python(path))


def _results_of(lc: L.Launcher, store: str, results: str) -> str:
    """The open results folder of one model: "" = none, "same" = its scene facts are in ``store``, "other" = they are not, "unknown" = the store
    cannot be looked at (no answer in time, or no such folder: perhaps only a typing mistake), so nothing is decided."""
    if not results:
        return ""
    states = lc.path_states([("dir", p) for p in (store, results) if p])
    if "unknown" in states.values() or (store and states[("dir", store)] != "ok"):
        return "unknown"
    return "same" if store and belongs(Path(results), Path(store)) else "other"


def _project_row(lc: L.Launcher, info, env_local: dict, stored: str) -> dict | None:
    """``stored``: the folder that commands started here get from this page ('' = none)."""
    if info is None:
        return None
    marker = info.PROJECT_MARKER
    in_file = PR.file_value(lc.ws)
    override, source = next(((m[REFERENCE_ENV], s) for s, m in (("env.local.sh", env_local), ("the shell", os.environ)) if m.get(REFERENCE_ENV)), ("", ""))
    override = L._expand(override, lc.ws) if override else ""   # env.local.sh may say $HOME/...
    used = stored or override or in_file
    hint = PR.suggest_project(lc.ws, marker)
    note = ""
    if override and override != in_file:
        note = (f"Commands started here use this folder. In a terminal, {REFERENCE_ENV} still wins." if stored else
                f"{REFERENCE_ENV} from {source} wins over this field: {override}. Save the folder here and commands started here use it.")
    return {"value": in_file, "used": used, "check": _project_check(lc, used, marker), "suggested": hint if hint != in_file else "",
            "note": note}


def status(app) -> dict:
    lc = L.get(app)
    if not _allowed(app):
        return {"allowed": False, "reason": "Paths are shown only on a workbench bound to 127.0.0.1 (use an SSH tunnel)."}
    reg = R.registry()
    data = L.commands_data()
    info = registry().data_module("paths_info")
    env_local = lc.env_local()
    own = lc.own_variables()
    mem = lc.form_memory()
    project = _project_row(lc, info, env_local, own.get(REFERENCE_ENV, ""))

    shell_py = os.environ.get("GTVAL_PYTHON", "")
    if shell_py == os.environ.get("GTWB_AUTO_PYTHON"):   # the workbench's own python, which the commands drop
        shell_py = ""
    python, source = next(((v, s) for s, v in (("Settings", own.get("GTVAL_PYTHON")), ("env.local.sh", env_local.get("GTVAL_PYTHON")), ("shell", shell_py)) if v), ("", ""))
    python = L._expand(python, lc.ws) if python else ""
    used_py = [L._expand(v, lc.ws) for v in _last_used(mem, [(c.id, "GTVAL_PYTHON") for c in data.CATALOG])]
    states = lc.path_states([("file", p) for p in used_py if p])
    hint = PR.suggest_python(project["used"] if project else "", [p for p in used_py if states.get(("file", p)) == "ok"])
    py_row = {"value": python, "source": source, "check": _python_check(lc, python), "suggested": hint if hint != python else ""}

    folders = {}
    facts = getattr(data, "RUN_FACTS", {})
    for key, fact, setting, check in (("dataset", "data", "sensor_state.dataset_folder", PR.check_dataset),
                                      ("store", "store", "sensor_state.store_folder", PR.check_store)):
        if setting not in reg.schema():   # the sensor state plugin is switched off
            folders[key] = None
            continue
        value = str(reg.get(setting, "") or "")

        def timed(folder: str, check: Callable[[str], dict] = check, key: str = key) -> dict:
            items = [("dir", folder)] + ([("dir", os.path.join(folder, "catalog"))] if key == "store" else []) if folder else []
            return _timed(lc, items, lambda: check(folder))

        hint = next((v for v in _last_used(mem, [(c, f[fact]) for c, f in facts.items() if fact in f]) if timed(v)["state"] == "found"), "")
        extra = {"results": _results_of(lc, value, str(reg.get("sensor_state.results_folder", "") or "").strip())} if key == "store" else {}
        folders[key] = {"value": value, "setting": setting, "check": timed(value), "suggested": hint if hint != value else "", **extra}

    declared = [*V.KNOWN, *(info.KNOWN if info else ())]
    params = {p.name: p for c in data.CATALOG for p in c.params if not p.name.startswith("ARG:")}
    declared += [(n, p.label) for n, p in params.items()]
    from_settings = {n: v for n in data.PARAM_SETTINGS if (v := L.setting_default(n, data.PARAM_SETTINGS)) is not None}
    listed = V.listing(declared, own, from_settings, env_local, os.environ, {n: p.default for n, p in params.items() if p.default})
    listed.append({"name": "Bind address", "help": "Where the workbench listens (start option)", "value": str(getattr(app, "bind_host", "127.0.0.1")),
                   "source": "start option", "layers": [], "own": False, "editable": False, "why": "set when the workbench starts"})
    return {"allowed": True, "reason": "", "project": project, "python": py_row, **folders, "variables": listed}


def _text(d: dict, key: str) -> str:
    v = d.get(key)
    if not isinstance(v, str):
        raise BadRequest(f"{key} must be a text")
    return v


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    route = "/".join(parts)
    if route == "status" and method in ("GET", "HEAD"):
        return status(app)
    if method != "POST":
        raise NotFound(f"no route {method} /api/x/paths/{route}")
    if not _allowed(app):   # the server's guard refused already; this holds when handle is called directly
        raise Forbidden(f"{SUBJECT}: changes need a loopback-bound workbench")
    try:
        d = json.loads((body or b"{}").decode("utf-8"))
        if not isinstance(d, dict):
            raise ValueError("body must be a JSON object")
        if route == "project":
            info = registry().data_module("paths_info")
            if info is None:
                raise NotFound("no integration names a model project")
            lc = L.get(app)
            typed = os.path.expanduser(_text(d, "path").strip())
            if typed and os.path.isabs(typed) and _project_check(lc, typed, info.PROJECT_MARKER)["text"] == NO_ANSWER:
                raise BadRequest(f"{NO_ANSWER} Tried: {typed}")
            folder = PR.write_project(lc.ws, typed, info.PROJECT_MARKER)
            R.registry().edit_private({V.PREFIX + REFERENCE_ENV: folder})   # commands started here use it over the shell
        elif route == "python":
            typed = os.path.expanduser(_text(d, "path").strip())
            if typed and os.path.isabs(typed) and _python_check(L.get(app), typed)["text"] == NO_ANSWER:
                raise BadRequest(f"{NO_ANSWER} Tried: {typed}")
            value = PR.python_value(typed)
            R.registry().edit_private({V.PREFIX + "GTVAL_PYTHON": value or None})
        elif route == "variable":
            V.set_variable(_text(d, "name"), _text(d, "value"))
        elif route == "variable/remove":
            V.remove_variable(_text(d, "name"))
        else:
            raise NotFound(f"no route POST /api/x/paths/{route}")
    except (ValueError, OSError) as e:   # includes SettingError
        raise BadRequest(str(e)) from None
    return status(app)
