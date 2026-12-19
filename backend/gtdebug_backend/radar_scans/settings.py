"""Setting declarations of the radar scan analysis (named in settings/registry.py DECLARING_MODULES). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/radar_scans (radar scan age / model filter)"
_G = "advanced"


def _s(key: str, typ: str, default, label: str, desc: str, **kw) -> dict:
    return {"key": key, "type": typ, "default": default, "label": label, "description": desc, "group": _G, "owner": OWNER, **kw}


SETTINGS: list[dict] = [
    _s("radar_scans.enabled", "bool", True, "Radar scan columns",
       "Compute scan_age and model_used for radar points (Sensor Player colour / filter fields, box scan table, radar attributes). "
       "Off: the two columns, their statistics and the hint disappear; nothing else changes.", apply="reload"),
    _s("radar_scans.fresh_max_age", "int", 1, "Fresh scan: oldest age",
       "A radar point counts as fresh when its scan_age (0 = newest scan of its sensor) is at most this.", min=0, max=63,
       apply="reload"),
    _s("radar_scans.old_min_age", "int", 3, "Old scan: youngest age",
       "A radar point counts as old when its scan_age is at least this (hint R-B-OLD-SCAN-SUPPORT).", min=1, max=63,
       apply="reload"),
]

DEFAULTS: dict[str, object] = {d["key"].split(".", 1)[1]: d["default"] for d in SETTINGS}
