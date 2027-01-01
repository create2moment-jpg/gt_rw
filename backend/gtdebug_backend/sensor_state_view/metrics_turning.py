"""The turn error check in the workbench (``sensor_state turning``): one matched run, its answer is kept. The same checks, runner and cache as the other answers."""
from __future__ import annotations

import time
from typing import Any

from ..api.errors import BadRequest
from . import linked as LK
from . import metrics_cli as CLI
from .catalog import set_stamp
from .metrics import Request
from .settings import value

FIELDS = {"runs", "label_kind", "client"}


def run(metrics: Any, doc: dict[str, Any]) -> dict[str, Any]:
    """``metrics``: the :class:`~.metrics.Metrics` that owns the runner and the cache."""
    if extra := set(doc) - FIELDS:
        raise BadRequest(f"unknown field {min(extra)!r}")
    root = metrics._root()
    q = Request(doc, root)
    if len(q.runs) != 1:
        raise BadRequest("runs: one match set")
    key = ("turning", str(root), set_stamp(root), q.runs[0], q.kind)
    if (hit := metrics._cache.get(key)) is not None:
        return {**hit, "cached": True}
    began = time.monotonic()
    args = [*LK.store_args(root), f"--run={q.runs[0]}", "--json", *([f"--label-kind={q.kind}"] if q.kind else [])]
    got = metrics._runner.run(q.client, CLI.command(CLI.TURNING, *args), float(value("sensor_state.metrics_timeout_s")), done=lambda: metrics._cache.get(key))
    if "answer" in got:                                           # somebody else calculated the same while this one waited
        return {**got, "cached": True}
    out = {"answer": got, "seconds": round(time.monotonic() - began, 2), "cached": False, "synthetic": [r["run_name"] for r in q.rows if r["synthetic"]]}
    metrics._cache.put(key, out)
    return out
