"""Setting declarations of the plugin registry (named in settings/registry.py DECLARING_MODULES). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/plugins (plugin registry)"

SETTINGS: list[dict] = [
    {"key": "plugins.disabled", "type": "list", "items": "str", "default": [], "label": "Switched-off plugins", "group": "advanced",
     "owner": OWNER, "apply": "reload",
     "description": "Ids of plugins to switch off, e.g. app.aeb: their tabs disappear and their routes answer 404. Plugins the "
                    "workbench cannot run without stay on. A plugin that needs a switched-off one is off too."},
]
