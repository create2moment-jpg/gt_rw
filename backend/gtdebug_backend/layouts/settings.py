"""Setting declarations of the Layouts add-on (named in settings/registry.py DECLARING_MODULES). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/layouts (Layouts add-on)"

SETTINGS: list[dict] = [
    {"key": "layouts.enabled", "type": "bool", "default": False, "label": "Layouts", "group": "advanced", "owner": OWNER, "apply": "reload",
     "description": "Switch for layouts: named views of the workbench (tabs shown, order, start tab, panel sizes) with a quick switcher in "
                    "the top bar and a Layouts section in Settings. Repo layouts are config/layouts/*.toml, yours are saved next to the "
                    "settings file and survive a pull. Off: no routes (404), no switcher, every tab shown as before."},
]
