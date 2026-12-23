"""The dataset versions of the store that differ in their data, and what changed between the two newest of them, for the card "Results store".

The comparison is the command ``versions`` of the sensor_state module (its own process); here its answer is kept until the catalog folder
changes. A store with one dataset version starts no process.

    versions(view) -> {"versions": [{"id", "ids", "dataset", "number", "split", "created_utc", "sequences", "labels"}, ...]}      newest first, [] for one
    changes(view)  -> {"changes": {..., "words": [text, ...]}}
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..guard.singleflight import SingleFlight
from ..resources.registry import MappingCache
from ..sensor_state_view import metrics_cli as CLI
from ..sensor_state_view.catalog import _stamp, check_layout, list_versions
from ..sensor_state_view.linked import store_args
from ..sensor_state_view.metrics_run import Runner
from ..sensor_state_view.service import View

TIMEOUT_S = 120.0
_lock = threading.RLock()
_cache: dict[tuple, dict[str, Any]] = {}
_reg = MappingCache("result_layers.versions", _cache, max_items=4, lock=_lock)
_flights = SingleFlight(timeout_s=2 * TIMEOUT_S)
_runner = Runner()


def _ask(root: Path, *args: str) -> dict[str, Any]:
    key = (str(root), _stamp(root), args)
    with _lock:
        hit = _cache.get(key)
    _reg.touch(hit is not None)
    if hit is not None:
        return hit

    def make() -> dict[str, Any]:
        got = _runner.run(" ".join(("versions", str(root), *args)), CLI.command(CLI.VERSIONS, *store_args(root), "--json", *args), TIMEOUT_S)
        with _lock:
            _cache[key] = got
        _reg.added(key)
        return got

    return _flights.do(key, make)


def versions(view: View) -> dict[str, Any]:
    root = view.store_root()
    check_layout(root)
    if len(list_versions(root)) < 2:
        return {"versions": []}
    rows = _ask(root)["versions"]
    return {"versions": rows if len(rows) > 1 else []}


def changes(view: View) -> dict[str, Any]:
    root = view.store_root()
    check_layout(root)
    return _ask(root, "--changes")
