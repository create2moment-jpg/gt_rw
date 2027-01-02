"""The dataset versions of the store that differ in their data, and what changed between the two newest of them, for the card "Results store".

The comparison is the command ``versions`` of the sensor_state module (its own process); here its answer is kept until the catalog folder
changes. A store with one dataset version starts no process. For the results folder of one model these are the versions of its base store: the
folder itself works on one of them only.

    versions(view) -> {"versions": [{"id", "ids", "dataset", "number", "split", "created_utc", "sequences", "labels"}, ...]}      newest first, [] for one
    changes(view)  -> {"changes": {..., "words": [text, ...]}}
    use(view, id)  -> {"used": {"version": {...}, "previous": id, "status": "in_use" | "nothing_to_do"}}      every part of the tool works on it from then on
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest
from ..guard.singleflight import SingleFlight
from ..resources.registry import MappingCache
from ..sensor_state_view import metrics_cli as CLI
from ..sensor_state_view.catalog import ID_RE, _stamp, changed_ns, check_layout, list_versions
from ..sensor_state_view.linked import facts_root, is_linked, store_args
from ..sensor_state_view.metrics_run import WAIT_S, Runner
from ..sensor_state_view.service import View
from ..sensor_state_view.settings import value

MAX_LIMIT_S = 3600.0                            # the largest value of the setting sensor_state.metrics_timeout_s
_lock = threading.RLock()
_cache: dict[tuple, dict[str, Any]] = {}
_reg = MappingCache("result_layers.versions", _cache, max_items=4, lock=_lock)
_flights = SingleFlight(timeout_s=MAX_LIMIT_S + WAIT_S)     # who waits for the same answer; the calculation itself ends at the limit of the settings
_runner = Runner()


def _ask(root: Path, *args: str) -> dict[str, Any]:
    key = (str(root), _stamp(root), changed_ns(facts_root(root)), args)
    with _lock:
        hit = _cache.get(key)
    _reg.touch(hit is not None)
    if hit is not None:
        return hit

    def make() -> dict[str, Any]:
        got = _runner.run(" ".join(("versions", str(root), *args)), CLI.command(CLI.VERSIONS, *store_args(root), "--json", *args), float(value("sensor_state.metrics_timeout_s")))
        with _lock:
            _cache[key] = got
        _reg.added(key)
        return got

    return _flights.do(key, make)


def versions(view: View) -> dict[str, Any]:
    root = view.store_root()
    check_layout(root)
    list_versions(root)                                                 # a results folder whose version is not in the base store is refused here, with the fix
    if len(list_versions(facts_root(root))) < 2:
        return {"versions": []}
    rows = _ask(root)["versions"]
    return {"versions": rows if len(rows) > 1 else []}


def changes(view: View) -> dict[str, Any]:
    root = view.store_root()
    check_layout(root)
    return _ask(root, "--changes")


def use(root: Path, ident: str) -> dict[str, Any]:
    """Writes one catalog entry (the module does): the caller makes sure that no run is writing to the store."""
    check_layout(root)
    if is_linked(root):
        raise BadRequest("This is the results folder of one model, which belongs to one version of the scene facts. Open the store with the scene facts to change the version there.")
    if not ID_RE.match(ident) or ident.startswith("-") or not any(e["id"] == ident for e in list_versions(root)):
        raise BadRequest("The store has no such dataset version. Open the card again.")
    return _runner.run(f"use {root}", CLI.command(CLI.VERSIONS, *store_args(root), "--json", "--use", ident), float(value("sensor_state.metrics_timeout_s")))
