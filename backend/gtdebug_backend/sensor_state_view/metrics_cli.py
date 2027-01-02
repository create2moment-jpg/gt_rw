"""The command line of the ``sensor_state`` module, as the workbench calls it: argument lists only (never a shell), never an import.

The one place that knows how the module is started and what its metrics command is called.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

from .. import workspace
from ..api.errors import StoreError

METRICS = ("-m", "sensor_state", "metrics")
MATCH = ("-m", "sensor_state", "match")
WEAKSPOTS = ("-m", "sensor_state", "weakspots")
WHY = ("-m", "sensor_state", "why")
GT_QUALITY = ("-m", "sensor_state", "gt-quality")
MISSING_LABELS = ("-m", "sensor_state", "missing-labels")
TURNING = ("-m", "sensor_state", "turning")
SCENARIOS = ("-m", "sensor_state", "scenarios")
REPORT = ("-m", "sensor_state", "report")
SETS = ("-m", "sensor_state", "sets")
VERSIONS = ("-m", "sensor_state", "versions")
VIEWS = ("-m", "sensor_state", "views")


class ModuleMissing(StoreError):
    status = 424
    code = "module_missing"


def module_source() -> Path | None:
    """The module next to the workbench (``modules/sensor_state``); None when it is installed in this Python instead."""
    src = workspace.root() / "modules" / "sensor_state" / "src"
    if (src / "sensor_state" / "__init__.py").is_file():
        return src
    if importlib.util.find_spec("sensor_state") is not None:
        return None
    raise ModuleMissing("The sensor_state module is not in this copy of the workbench, so nothing can be calculated. Put the folder "
                        "modules/sensor_state next to backend/ (it is part of the repository), then press Try again.")


def command(what: tuple[str, ...], *args: str) -> list[str]:
    return [sys.executable, "-B", "-P", "-s", *what, *args]       # -P: the current folder is not searched for modules


def environment() -> dict[str, str]:
    src = module_source()
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME")}
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    if src is not None:
        env["PYTHONPATH"] = str(src)
    return env
