"""Setting declaration of the run difference finder (named in a manifest, builtin_plugins/*.toml). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/run_diff (where two runs differ most)"

SETTINGS: list[dict] = [
    {"key": "run_diff.enabled", "type": "bool", "default": False, "label": "Find the frames where two runs differ",
     "description": "Adds a panel to the Compare tab that ranks the frames of two runs by how much their detections differ "
                    "(no ground truth needed; it shows difference, not which run is better). Off: the routes "
                    "(/api/x/run_diff) answer that the feature is off and nothing is computed.",
     "group": "advanced", "owner": OWNER, "apply": "reload"},
]
