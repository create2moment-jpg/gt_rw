"""Backend extensions: one module per feature, mounted at /api/x/<name>/...

Contract for an extension module (named by ``[provides.routes]`` of a plugin manifest, ``builtin_plugins/*.toml``):

    NAME: str                      # equals the route name
    DESCRIPTION: str
    def handle(app, method: str, parts: list[str], query: dict[str, list[str]], body: bytes | None):
        '''Return a JSON-serialisable object, or ExtResponse for binary/other content.
        Raise store.BadRequest / store.NotFound / store.StoreError for errors.'''

``app`` is server.App: ``app.store`` (runs), ``app.sessions``, ``app.workspace_root`` and ``app.ext_state``
(a dict for per-extension caches; use ``app.ext_state.setdefault(NAME, {})``). Python stdlib only.
Modules are imported lazily; a missing or broken module does not break the server, a switched-off plugin answers 404.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType

from ..plugins import registry


@dataclass(frozen=True)
class ExtResponse:
    status: int
    body: bytes
    content_type: str = "application/octet-stream"


def get(name: str) -> ModuleType | None:
    """The extension module, or None if unknown, switched off or failing to import (the error is in available())."""
    return registry().route_module(name)


def why_not(name: str) -> str:
    """Why get(name) is None, in one line."""
    return registry().why_no_route(name)


def available() -> list[dict]:
    """Every extension that is not switched off: ``{name, plugin, loaded, description, error}``."""
    return registry().routes()
