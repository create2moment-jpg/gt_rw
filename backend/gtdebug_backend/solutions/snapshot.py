"""The effective configuration of a run: what the launcher hands to a started command (card P3.2).

``{schema, solution, plugins: {id: version}, values: {setting key: value}, hash}``. ``values`` holds the settings a solution
may set and that the backend declares: settings of this machine or user (``Setting.locked``: folders, ports, limits) and
of the browser are left out, so a bundle never carries a local path from here and two machines compare equal.

The capture validates the hash and records the document (``gtdebug_capture.config_snapshot``, same rules).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..plugins import PluginRegistry
    from ..settings.registry import SettingsRegistry

SCHEMA = "gtwb.config/1"
ENV = "GTDEBUG_CONFIG"
HASHED = ("solution", "plugins", "values")
NOT_RECORDED = ("plugins.disabled",)       # ``plugins`` already says it


def digest(doc: Mapping[str, Any]) -> str:
    text = json.dumps({k: doc.get(k) for k in HASHED}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def build(settings: SettingsRegistry, plugins: PluginRegistry) -> dict[str, Any]:
    res = settings.resolve()
    values = {k: res[k]["value"] for k, s in settings.declarations().items() if not s.locked and k not in NOT_RECORDED}
    doc: dict[str, Any] = {
        "schema": SCHEMA, "solution": settings.active_solution() or None,
        "plugins": {p.id: p.manifest.version for p in plugins.enabled() if p.manifest is not None}, "values": values}
    return {**doc, "hash": digest(doc)}
