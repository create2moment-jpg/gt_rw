"""Extension 'layouts': named views of the workbench (decision: features/layouts.md).

Routes (/api/x/layouts/...). Repo layouts are config/layouts/*.toml (read-only here); local layouts are one TOML each in the ``layouts``
folder next to the user settings file (env GTWB_LAYOUTS_DIR overrides), so a pull never touches them.
  GET     (root)          {name, enabled, routes, layouts, problems, local_dir, repo_dir}; always answers (layouts only when enabled)
  GET     list            summaries: id, title, description, source, based_on, repo_changed
  GET     get?id=         one layout (validated document)
  PUT     local           the layout document as JSON: validated, saved atomically as a local layout; {layout, warnings}
  DELETE  local?id=       delete a local layout
  POST    rename          {id}: a local layout whose id a repo layout now uses is saved under a free id (old file removed)
  POST    import          {text}: TOML text -> a new local layout (a taken id gets a suffix)
  GET     export?id=      the TOML text (text/plain) of any layout, to download
Reads need a loopback Host and no foreign Origin (``strict_guard``); writes the same-origin guard and a JSON body. The ``values`` of a layout may set only appearance / camera / plot settings that are
not per-run and not read-only (everything else is dropped with a warning). Switch: setting ``layouts.enabled`` (default off: every route
but the root answers 404).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from .. import workspace
from ..layouts import files as F
from ..layouts import model as M
from ..store import BadRequest, NotFound, StoreError
from ._origin import require_json, same_origin_guard, strict_guard

NAME = "layouts"
DESCRIPTION = "Layouts: named views of the workbench (tabs, order, start tab, display settings, panel sizes); repo and local files"
SUBJECT = "layouts"
ENV_DIR = "GTWB_LAYOUTS_DIR"


class Conflict(StoreError):
    status = 409
    code = "conflict"


def _setting(key: str, default):
    try:
        from ..settings.registry import get
        return get(key, default)
    except ImportError:
        return default


def enabled() -> bool:
    return bool(_setting("layouts.enabled", False))


def request_guard(app, method: str, headers) -> None:
    if method in ("GET", "HEAD"):
        strict_guard(app, headers, SUBJECT)            # the answers name folders of this machine: no other web page may read them
    else:
        same_origin_guard(app, method, headers, SUBJECT)
    if method in ("POST", "PUT"):
        require_json(headers, SUBJECT)


def local_dir() -> str:
    explicit = os.environ.get(ENV_DIR)
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    from ..settings.registry import registry
    return os.path.join(os.path.dirname(registry().user_path()), "layouts")


def check_value(key: str, value: Any) -> tuple[Any, str | None]:
    """Is a layout allowed to set this setting, and is the value valid (the registry validates like a PUT /api/settings)?"""
    try:
        from ..settings.registry import coerce, registry
        reg = registry()
        s = reg.schema().get(key)
        if s is None:
            # the browser registers its own (frontend-only) settings after it connects: until then keep a plausible value as it is, so a
            # restart of the backend never strips the stored values of a layout; it is validated at the next read once the schema is known
            if reg.client_registered_at is None and _CLIENT_KEY.fullmatch(key) and M.key_allowed(key) and _plain(value):
                return value, None
            return None, "unknown setting"
        if not M.allowed_group(s.group) or s.scope == "run" or s.readonly or not M.key_allowed(key):
            return None, "not allowed in a layout (only appearance, camera and plot settings that are not per-run)"
        return coerce(s, value), None
    except ValueError as e:
        return None, str(e)[:120]
    except Exception as e:
        return None, f"settings not available: {type(e).__name__}"


_CLIENT_KEY = re.compile(r"^(appearance|camera|player|ui)\.[a-z0-9_.]{1,60}$")


def _plain(v: Any) -> bool:
    if isinstance(v, (bool, int, float, str)):
        return not isinstance(v, str) or len(v) <= 4096
    return isinstance(v, list) and len(v) <= 256 and all(isinstance(x, (bool, int, float, str)) for x in v)


def schema_registered() -> bool:
    try:
        from ..settings.registry import registry
        return registry().client_registered_at is not None
    except Exception:
        return False


def _store(app) -> F.LayoutStore:
    return F.LayoutStore(str(workspace.data_path("config", "layouts", root=app.workspace_root)), local_dir(), check_value)


def _q1(q: dict, k: str) -> str:
    v = q.get(k)
    if isinstance(v, list):
        v = v[-1] if v else None
    return "" if v is None else str(v)


def _body(body: bytes | None) -> dict:
    if not body:
        raise BadRequest("a JSON body is required")
    try:
        d = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise BadRequest(f"body is not JSON: {str(e)[:200]}") from e
    if not isinstance(d, dict):
        raise BadRequest("body must be a JSON object")
    return d


def _summary(d: dict) -> dict:
    return {k: d.get(k) for k in ("id", "title", "description", "source", "based_on", "repo_changed", "repo_missing")}


def _translate(e: Exception):
    if isinstance(e, F.NotFoundError):
        return NotFound(str(e))
    if isinstance(e, F.ConflictError):
        return Conflict(str(e))
    return BadRequest(str(e))


def handle(app, method: str, parts: list[str], query: dict, body: bytes | None):
    from . import ExtResponse
    on = enabled()
    read = method in ("GET", "HEAD")
    if not parts and read:
        out: dict[str, Any] = {"name": NAME, "description": DESCRIPTION, "enabled": on, "available": on,
                               "routes": ["list", "get?id=", "local (PUT, DELETE)", "import (POST)", "rename (POST)", "export?id="] if on else []}
        if on:
            snap = _store(app).snapshot()
            out.update(layouts=snap["layouts"], problems=snap["problems"], collisions=snap["collisions"], schema_registered=schema_registered(), local_dir=local_dir(), repo_dir="config/layouts")
        return out
    if not on:
        raise NotFound("layouts are switched off (setting layouts.enabled)")
    if len(parts) != 1:
        raise NotFound(f"no layouts route {method} /{'/'.join(parts)}")
    r = parts[0]
    st = _store(app)
    try:
        if read and r == "list":
            return {"layouts": [_summary(d) for d in st.snapshot()["layouts"]]}
        if read and r == "get":
            return st.get(_q1(query, "id"))
        if read and r == "export":
            lid = _q1(query, "id")
            return ExtResponse(200, st.export_text(lid).encode("utf-8"), "text/plain; charset=utf-8")
        if method == "PUT" and r == "local":
            doc, warns = st.save_local(_body(body))
            return {"layout": doc, "warnings": warns, "schema_registered": schema_registered()}
        if method == "DELETE" and r == "local":
            st.delete_local(_q1(query, "id"))
            return {"deleted": _q1(query, "id")}
        if method == "POST" and r == "rename":
            lid = _body(body).get("id")
            if not isinstance(lid, str):
                raise BadRequest("id is required")
            return {"layout": st.rename_collision(lid)}
        if method == "POST" and r == "import":
            text = _body(body).get("text")
            if not isinstance(text, str) or not text.strip():
                raise BadRequest("text (the TOML of the layout) is required")
            doc, warns = st.import_text(text)
            return {"layout": doc, "warnings": warns}
    except (F.NotFoundError, F.ConflictError, M.LayoutError) as e:
        raise _translate(e) from None
    raise NotFound(f"no layouts route {method} /{'/'.join(parts)}")
