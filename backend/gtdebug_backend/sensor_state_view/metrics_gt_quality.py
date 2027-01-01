"""The ground truth checks in the workbench (``sensor_state gt-quality``): on the scene facts of the store, no run needed, the answer is kept. The same runner and cache as the other answers."""
from __future__ import annotations

import time
from typing import Any

from ..api.errors import BadRequest
from . import linked as LK
from . import metrics_cli as CLI
from .catalog import set_stamp
from .metrics import client_of
from .settings import value


def key(metrics: Any) -> tuple:
    """Changes when the answer may be another one (something was added to the store, or another store is set)."""
    root = metrics._root()
    return ("gt_quality", str(root), set_stamp(root), LK.link_stamp(root))


def run(metrics: Any, doc: dict[str, Any]) -> dict[str, Any]:
    """``metrics``: the :class:`~.metrics.Metrics` that owns the runner and the cache."""
    if extra := set(doc) - {"client"}:
        raise BadRequest(f"unknown field {min(extra)!r}")
    root, client = metrics._root(), client_of(doc)
    asked = key(metrics)
    if (hit := metrics._cache.get(asked)) is not None:
        return {**hit, "cached": True}
    began = time.monotonic()
    got = metrics._runner.run(client, CLI.command(CLI.GT_QUALITY, *LK.store_args(root), "--json"), float(value("sensor_state.metrics_timeout_s")), done=lambda: metrics._cache.get(asked))
    if "answer" in got:                                           # somebody else calculated the same while this one waited
        return {**got, "cached": True}
    out = {"answer": got, "seconds": round(time.monotonic() - began, 2), "cached": False}
    metrics._cache.put(asked, out)
    return out
