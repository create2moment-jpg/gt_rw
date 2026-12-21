"""Setting declarations of the configurator (named in settings/registry.py DECLARING_MODULES). Stdlib only."""
from __future__ import annotations

SETTINGS: list[dict] = [
    {"key": "solution.active", "type": "str", "default": "", "label": "Active solution", "group": "advanced", "locked": True,
     "owner": "backend/gtdebug_backend/solutions (configurator)", "apply": "reload",
     "action": {"tab": "solution", "label": "Open Solution"},
     "description": "Id of the solution whose values are used below your own settings; empty = none. Pick it on the Solution page."},
]
