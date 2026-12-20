"""Backend extensions: one module per feature, mounted at /api/x/<name>/...

Contract for an extension module ``gtdebug_backend/ext/<name>.py``:

    NAME: str                      # equals the module name
    DESCRIPTION: str
    def handle(app, method: str, parts: list[str], query: dict[str, list[str]], body: bytes | None):
        '''Return a JSON-serialisable object, or ExtResponse for binary/other content.
        Raise store.BadRequest / store.NotFound / store.StoreError for errors.'''

``app`` is server.App: ``app.store`` (runs), ``app.sessions``, ``app.workspace_root`` and ``app.ext_state``
(a dict for per-extension caches; use ``app.ext_state.setdefault(NAME, {})``). Python stdlib only.
Modules are imported lazily; a missing or broken module does not break the server.
"""
from __future__ import annotations

import importlib
import re
from dataclasses import dataclass

# Registered extensions (module names). Add a name here when adding a module.
EXTENSIONS = ("player", "evidence", "insights", "training", "explain", "live", "recorder", "patches",
              "featuremaps", "resources", "trainprobe", "launcher", "jobs", "update", "aeb", "aeb_review", "radar_attrs",
              "negative_effects", "mf_bridge", "storage", "refpoints", "layouts")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_cache: dict[str, object] = {}
_errors: dict[str, str] = {}


@dataclass(frozen=True)
class ExtResponse:
    status: int
    body: bytes
    content_type: str = "application/octet-stream"


def get(name: str):
    """The extension module, or None if unknown or failing to import (error kept in errors())."""
    if name not in EXTENSIONS or not _NAME_RE.match(name):
        return None
    if name in _cache:
        return _cache[name]
    try:
        mod = importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as e:
        if e.name == f"{__name__}.{name}":
            _errors[name] = "not installed"
            return None
        _errors[name] = f"{type(e).__name__}: {e}"
        return None
    except Exception as e:  # keep the server alive if one extension is broken
        _errors[name] = f"{type(e).__name__}: {e}"
        return None
    _cache[name] = mod
    return mod


def available() -> list[dict]:
    out = []
    for n in EXTENSIONS:
        m = get(n)
        out.append({"name": n, "loaded": m is not None,
                    "description": getattr(m, "DESCRIPTION", "") if m else "",
                    "error": _errors.get(n)})
    return out
