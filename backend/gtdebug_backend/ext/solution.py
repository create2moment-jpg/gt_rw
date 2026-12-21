"""Extension 'solution': the configurator page (features/solutions.md, decision 0013).

Routes (/api/x/solution/...); every POST answers with the document of GET:
  GET  (root)     {active, active_env, solutions, plugins, config, overridden, problems, user_dir, hash}
  POST activate   {id}: the active solution; "" = none
  POST save       {id, title, description?, activate?}: what is set now as a user solution
  POST remove     {id}: take a user solution out of the list (the file is renamed, not deleted)
  POST plugin     {id, on}: switch a plugin on (with what it needs) or off
  POST fix        {problem}: run the fix of one listed problem (solutions/checks.py)
Reads need a loopback Host and no foreign Origin (``strict_guard``); writes the same-origin guard and a JSON body. Only user
solution files and the settings ``solution.active`` / ``plugins.disabled`` are ever written.
"""
from __future__ import annotations

import json
import threading
from typing import Any

from ..plugins import registry as plugin_registry
from ..settings.api import registry_for
from ..settings.registry import SettingsRegistry
from ..solutions import snapshot
from ..solutions.checks import Checker
from ..store import BadRequest, NotFound
from ._origin import require_json, same_origin_guard, strict_guard

NAME = "solution"
DESCRIPTION = "Configurator: the active solution, plugins on / off, the effective configuration, problems with their fixes"
SUBJECT = "the solution page"
_writes = threading.Lock()       # an action reads, changes and writes: two pages must not undo each other


def request_guard(app: Any, method: str, headers: Any) -> None:
    if method in ("GET", "HEAD"):
        strict_guard(app, headers, SUBJECT)         # the answer names folders of this machine
    else:
        same_origin_guard(app, method, headers, SUBJECT)
        require_json(headers, SUBJECT)


def _config(reg: SettingsRegistry) -> tuple[list[dict[str, Any]], list[str]]:
    """The settings a solution may hold, and the keys where the user's own value hides the solution's (a reset shows it again)."""
    rows, schema = reg.resolve(), reg.schema()
    config, hidden = [], []
    for key, s in schema.items():
        if s.locked:
            continue
        r = rows[key]
        config.append({"plugin": s.plugin, "key": key, "label": s.label or key, "value": r["value"], "source": r["source"]})
        if "solution" in r["layers"] and r["source"] == "user" and r["value"] != r["layers"]["solution"]:
            hidden.append(key)
    return sorted(config, key=lambda c: (c["plugin"], c["key"])), sorted(hidden)


def state(reg: SettingsRegistry) -> dict[str, Any]:
    plugins, files = plugin_registry(), reg.solution_files()
    config, hidden = _config(reg)
    row = reg.resolve()["solution.active"]
    return {
        "active": reg.active_solution(), "active_env": row["layers"].get("env_var") if row["source"] == "env" else None,
        "solutions": [{"id": e.id, "origin": e.origin, "plugin": e.plugin or None, "error": e.error or None,
                       "title": e.solution.title if e.solution else e.id, "description": e.solution.description if e.solution else "",
                       "plugins": list(e.solution.plugins) if e.solution else [], "keys": len(e.solution.config) if e.solution else 0}
                      for e in files.entries()],
        "plugins": plugins.available(), "config": config, "overridden": hidden,
        "problems": [p.public() for p in Checker(reg, plugins, files).problems()],
        "user_dir": str(files.user_dir()), "hash": snapshot.build(reg, plugins)["hash"]}


def _body(body: bytes | None) -> dict[str, Any]:
    try:
        d = json.loads((body or b"").decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise BadRequest(f"body is not JSON: {str(e)[:200]}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _text(d: dict[str, Any], key: str, default: str | None = None) -> str:
    v = d.get(key, default)
    if not isinstance(v, str):
        raise BadRequest(f"{key} must be text")
    return v


def _act(check: Checker, action: str, d: dict[str, Any]) -> None:
    if action == "activate":
        check.activate(_text(d, "id"))
    elif action == "save":
        sid = _text(d, "id")
        check.capture_current(sid, _text(d, "title"), _text(d, "description", ""))
        if d.get("activate") is True:
            check.activate(sid)
    elif action == "remove":
        check.remove(_text(d, "id"))
    elif action == "plugin":
        if not isinstance(d.get("on"), bool):
            raise BadRequest("on must be true or false")
        check.switch(_text(d, "id"), d["on"])
    elif action == "fix":
        check.apply(_text(d, "problem"))
    else:
        raise NotFound(f"no solution route POST /{action}")


def handle(app: Any, method: str, parts: list[str], query: dict, body: bytes | None) -> dict[str, Any]:
    reg = registry_for(app)
    if not parts and method in ("GET", "HEAD"):
        return state(reg)
    if method != "POST" or len(parts) != 1:
        raise NotFound(f"no solution route {method} /{'/'.join(parts)}")
    d = _body(body)
    try:
        with _writes:
            _act(Checker(reg, plugin_registry(), reg.solution_files()), parts[0], d)
    except ValueError as e:          # FixError, NotWritableError, SolutionError, SettingError
        raise BadRequest(str(e)) from None
    except OSError as e:
        raise BadRequest(f"the solution file could not be written: {e.strerror or type(e).__name__}") from None
    return state(reg)
