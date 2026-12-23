"""The "why" breakdown in the workbench: a request is checked, translated into the arguments of ``sensor_state why`` and its answer kept.

The selection is the one of the metrics view (same text, same checks: ``metrics.Request``), so the numbers are those of the metrics for the same
selection. Same runner (one calculation at a time, cancel, time limit) and the same answer cache. The module does the counting."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest
from . import linked as LK
from . import metrics_cli as CLI
from .catalog import set_stamp
from .metrics import Request, client_of
from .settings import value

FIELDS = {"text", "runs", "kind", "score", "distance", "label_kind", "list", "sensor_set", "client"}
KINDS = ("misses", "false", "both")
_LIST = re.compile(r"^[a-z_]{1,40}$")


class WhyRequest:
    def __init__(self, doc: dict[str, Any], root: Path) -> None:
        extra = set(doc) - FIELDS
        if extra:
            raise BadRequest(f"unknown field {sorted(extra)[0]!r}")
        self.client = client_of(doc)
        base = Request({k: doc[k] for k in ("text", "runs", "score", "distance", "label_kind", "sensor_set", "client") if k in doc}, root)
        if base.select:
            raise BadRequest("a complete SELECT is a table, not a selection: use a condition")
        self.base = base
        self.kind = doc.get("kind") or "both"
        if self.kind not in KINDS:
            raise BadRequest(f"kind: one of {', '.join(KINDS)}")
        self.list = doc.get("list") or ""
        if not isinstance(self.list, str) or (self.list and not _LIST.match(self.list)):
            raise BadRequest("list: the name of one cause")

    @property
    def rows(self) -> list[dict[str, Any]]:
        return self.base.rows

    def key(self, root: Path) -> tuple:
        return ("why", str(root), set_stamp(root), tuple(self.base.runs), self.base.text, self.base.score, self.base.distance, self.base.kind, self.base.sensor_set, self.kind, self.list)

    def args(self, root: Path) -> list[str]:
        from .metrics_text import condition_parts

        b = self.base
        a = [*LK.store_args(root), *(f"--run={r}" for r in b.runs), f"--kind={self.kind}", f"--distance={b.distance!r}", "--json"]
        if b.score is not None:
            a.append(f"--score={b.score!r}")
        a += [f"--where={p}" for p in (condition_parts(b.text) if b.text else [])]                  # one argument each: a text that starts with "-" is no option
        if b.kind:
            a.append(f"--label-kind={b.kind}")
        if b.sensor_set:
            a.append(f"--sensor-set={b.sensor_set}")
        if self.list:
            a.append(f"--list={self.list}")
        return a


def run(metrics: Any, doc: dict[str, Any]) -> dict[str, Any]:
    """Why the objects of a selection were missed (two runs: the change per cause). ``metrics``: the :class:`~.metrics.Metrics` that owns the runner and the cache."""
    root = metrics._root()
    q = WhyRequest(doc, root)
    key = q.key(root)
    hit = metrics._cache.get(key)
    if hit is not None:
        return {**hit, "cached": True}
    began = time.monotonic()
    got = metrics._runner.run(q.client, CLI.command(CLI.WHY, *q.args(root)), float(value("sensor_state.metrics_timeout_s")), done=lambda: metrics._cache.get(key))
    if "answer" in got:
        return {**got, "cached": True}
    out = {"answer": got, "seconds": round(time.monotonic() - began, 2), "cached": False, "synthetic": [r["run_name"] for r in q.rows if r["synthetic"]]}
    metrics._cache.put(key, out)
    return out
