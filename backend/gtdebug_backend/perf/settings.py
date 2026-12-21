"""Setting declarations of the profiling switch (named in settings/registry.py DECLARING_MODULES). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/perf (profiling mode, decision 0009)"

SETTINGS: list[dict] = [
    {"key": "perf.mode", "locked": True, "type": "enum", "default": "off", "choices": ["off", "L0", "L1", "L2"], "group": "advanced",
     "label": "Performance profiling", "owner": OWNER, "apply": "live",
     "description": "off (default): nothing changes. L0: every capture measures where its time goes (host-side, no "
                    "extra GPU syncs) and writes profile/report.html + report.md next to its bundle. L1 / L2 are "
                    "reserved for deeper levels that are not built yet and run as L0. The command line "
                    "(--profile) and the environment (GTDEBUG_PROFILE) override this setting."},
]

DEFAULTS: dict[str, object] = {d["key"].split(".", 1)[1]: d["default"] for d in SETTINGS}
