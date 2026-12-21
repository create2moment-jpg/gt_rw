"""/api/settings (W25): schema + effective values + source layer per key, validated PUT, reset, export / import, and
the registration of the frontend-only declarations. Live changes are applied here (``wire``): resource limits and
the RAM budget (resources manager), request logging (``app.verbose``), the diagnostics timing window.

Routes:
  GET  /api/settings[?run=<id>]          {settings: [{key, type, default, value, source, layers, modified, ...}], groups,
                                          user_file, layers, orphans, declaration_errors, client_schema_registered}
  PUT  /api/settings                     {values: {key: value}, run?: <id>} -> {saved, changed, restart_required,
                                          reload_required, settings: <GET body>}
  POST /api/settings/reset               {keys?: [..] | group?: <id> | all?: true, run?: <id>}
  POST /api/settings/auto                {keys: [..]} "use auto": follow the hardware (auto) layer for these keys
  POST /api/settings/hardware/refresh    re-read gtdebug_backend.hardware.recommendations() (cached 5 min)
  GET  /api/settings/export              {schema, values, run_overrides, auto} (the user layer; no data content)
  POST /api/settings/import              {values, run_overrides?, mode?: merge | replace}
  POST /api/settings/schema              {settings: [declarations]} frontend-only keys (frontend/js/core/settingsSchema.js)
"""
from __future__ import annotations

import contextlib
import json
import weakref
from typing import Any

from ..api.errors import BadRequest, NotFound
from . import registry as R


def registry_for(app: Any) -> R.SettingsRegistry:
    st = app.ext_state.setdefault("settings", {})
    reg = st.get("registry") or R.registry()
    if st.get("wired") is not reg:
        wire(app, reg)
        st["wired"] = reg
    return reg


def wire(app: Any, reg: R.SettingsRegistry) -> None:
    ref = weakref.ref(app)

    def on_resources(key: str, _value: Any) -> None:
        a = ref()
        if a is not None:
            apply_resources(a, reg)

    def on_logging(_key: str, value: Any) -> None:
        a = ref()
        if a is not None:
            a.verbose = bool(value)

    def on_window(_key: str, value: Any) -> None:
        a = ref()
        t = getattr(a, "timings", None) if a is not None else None
        if t is not None:
            t.resize(int(value))

    reg.subscribe("resources.", on_resources)
    reg.subscribe("advanced.debug_logging", on_logging)
    reg.subscribe("advanced.diagnostics_window", on_window)


def apply_resources(app: Any, reg: R.SettingsRegistry) -> dict | None:
    """Push the effective resource limits into the running resources manager (live keys only)."""
    from ..resources import api as RA
    from ..resources import config as C
    vals = reg.group_values("resources.")
    limits = {}
    for k, s in reg.schema().items():
        if s.store == "cache_root" and s.limit and k in vals:
            limits[s.limit] = vals[k]
    clean, probs = C.validate_limits(limits)
    if probs:
        return {"problems": probs}
    mgr = RA.manager(app)
    return mgr.apply_limits(clean)


def runtime_values(app: Any) -> dict:
    out: dict[str, Any] = {"advanced.debug_logging": bool(getattr(app, "verbose", False))}
    if getattr(app, "port", None) is not None:
        out["server.port"] = app.port
    m = (app.ext_state.get("resources") or {}).get("manager")
    if m is not None:
        out["resources.cache_root"] = m.root
    return out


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


def _run(app: Any, run: Any) -> str | None:
    if run in (None, ""):
        return None
    if not isinstance(run, str):
        raise BadRequest("run must be a run id")
    app.store.get(run)   # NotFound for an unknown run
    return run


def handle(app: Any, method: str, parts: list[str], query: dict, body: bytes | None):
    reg = registry_for(app)
    read = method in ("GET", "HEAD")
    try:
        if not parts:
            if read:
                return reg.describe(_run(app, query.get("run")), runtime_values(app))
            if method == "PUT":
                d = _body(body)
                run = _run(app, d.get("run"))
                vals = d.get("values")
                if not isinstance(vals, dict):
                    raise BadRequest("PUT /api/settings needs {values: {key: value}}")
                rep = reg.set_values(vals, run=run)
                return {**rep, "settings": reg.describe(run, runtime_values(app))}
        elif parts == ["reset"] and method == "POST":
            d = _body(body)
            run = _run(app, d.get("run"))
            keys = d.get("keys")
            if keys is not None and not (isinstance(keys, list) and all(isinstance(k, str) for k in keys)):
                raise BadRequest("keys must be a list of setting keys")
            if not (keys or d.get("group") or d.get("all") is True):
                raise BadRequest("reset needs keys, group or all: true")
            rep = reg.reset(keys=keys, group=d.get("group"), everything=d.get("all") is True, run=run)
            return {**rep, "settings": reg.describe(run, runtime_values(app))}
        elif parts == ["auto"] and method == "POST":
            d = _body(body)
            keys = d.get("keys")
            if not (isinstance(keys, list) and keys and all(isinstance(k, str) for k in keys)):
                raise BadRequest("use auto needs {keys: [setting keys]}")
            rep = reg.use_auto(keys)
            return {**rep, "settings": reg.describe(None, runtime_values(app))}
        elif parts == ["hardware", "refresh"] and method == "POST":
            reg.refresh_hardware()
            return reg.describe(None, runtime_values(app))
        elif parts == ["export"] and read:
            return reg.export()
        elif parts == ["import"] and method == "POST":
            d = _body(body)
            rep = reg.import_(d, mode=str(d.get("mode") or "merge"))
            return {**rep, "settings": reg.describe(None, runtime_values(app))}
        elif parts == ["schema"] and method == "POST":
            d = _body(body)
            return reg.register_client(d.get("settings") or [])
        else:
            raise NotFound(f"no settings route {method} /api/settings/{'/'.join(parts)}")
    except R.SettingError as e:
        raise BadRequest(f"invalid settings: {e}", {"problems": e.problems}) from None
    raise BadRequest(f"{method} not allowed on /api/settings")


def safe_get(key: str, default: Any = None, run: str | None = None) -> Any:
    with contextlib.suppress(Exception):
        return R.registry().get(key, default, run)
    return default
