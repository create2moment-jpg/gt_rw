"""Setting declarations of the Storage add-on (named in a manifest, builtin_plugins/*.toml). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/storage (Storage add-on, decision 0011)"
_G = "advanced"


def _s(key: str, typ: str, default, label: str, desc: str, **kw) -> dict:
    return {"key": key, "type": typ, "default": default, "label": label, "description": desc, "group": _G, "owner": OWNER, "locked": True, **kw}


SETTINGS: list[dict] = [
    _s("storage.enabled", "bool", True, "Storage tab", "Switch for the Storage tab and its routes (/api/x/storage). Off: every route but "
       "the root answers 404; no file is ever touched.", apply="reload"),
    _s("storage.warn_free_gb", "float", 20.0, "Low free space warning", "The Storage tab warns when the drive of the runs folder has "
       "less free space than this.", min=0.0, max=100000.0, unit="GB"),
    _s("storage.scan_timeout_s", "int", 120, "Size scan time limit", "The background size scan stops after this many seconds; what "
       "was not reached is shown as 'not measured' (scan again to continue).", min=5, max=3600, unit="s"),
]
