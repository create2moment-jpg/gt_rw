"""Setting declarations of the configurator (named in settings/registry.py DECLARING_MODULES). Stdlib only."""
from __future__ import annotations

SETTINGS: list[dict] = [
    {"key": "solution.active", "type": "str", "default": "", "label": "Active solution", "group": "advanced", "locked": True,
     "owner": "backend/gtdebug_backend/solutions (configurator)", "apply": "reload",
     "action": {"tab": "solution", "label": "Open Solution"},
     "description": "Id of the solution whose values are used below your own settings; empty = none. Pick it on the Solution page."},
    {"key": "ui.single_tab", "type": "str", "default": "", "label": "Show only this tab", "group": "advanced",
     "owner": "backend/gtdebug_backend/solutions (configurator)", "apply": "reload",
     "description": "Id of the one tab to show (for example player); the sidebar is hidden and the settings are behind the gear in the "
                    "top bar. For solutions that serve one purpose. Empty = the whole workbench."},
]
