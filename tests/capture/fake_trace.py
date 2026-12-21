"""Event trace of a golden capture run (see golden_capture.py).

The fakes append one small JSON-able dict per boundary crossing (config override, data module call, model build,
hook registration, attribute set, batch transfer, predict step, decoder call ...). The run writes the list to
``trace.json`` at exit. Values are plain ints / strings / bools (no floats, no tensors), so the file is stable.
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
from typing import Any

EVENTS: list[dict[str, Any]] = []
_ENV_OUT = "GTDEBUG_GOLDEN_TRACE"


def record(event: str, **fields: Any) -> None:
    """Append one event (``e`` = its name) to the trace."""
    EVENTS.append({"e": event, **{k: _plain(v) for k, v in fields.items()}})


def _plain(v: Any) -> Any:
    """Reduce a value to JSON types (bool / int / str / None / list / dict)."""
    if v is None or isinstance(v, bool | int | str):
        return v
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    return f"{type(v).__name__}"


def write(path: str | os.PathLike[str]) -> None:
    Path(path).write_text(json.dumps(EVENTS, indent=1), encoding="utf-8")


def install_at_exit() -> None:
    """Write the trace to ``$GTDEBUG_GOLDEN_TRACE`` when the process ends (also after SystemExit / Ctrl-C)."""
    target = os.environ.get(_ENV_OUT)
    if target:
        atexit.register(write, target)
