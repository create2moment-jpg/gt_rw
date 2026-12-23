"""The weak spot finder in the workbench: a request is checked, translated into the arguments of ``sensor_state weakspots`` and its answer kept.

Same runner (one calculation at a time, cancel, time limit), same answer cache and the same guards as the metrics (``metrics.py``). The module
does the counting; nothing here is statistics."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest
from . import linked as LK
from . import metrics_cli as CLI
from . import results as R
from . import sets as SETS
from .catalog import set_stamp
from .metrics import NoResults, client_of
from .settings import value

FIELDS = {"runs", "kind", "top", "label_kind", "score", "distance", "sensor_set", "client"}
KINDS = ("misses", "false", "both")


class WeakRequest:
    def __init__(self, doc: dict[str, Any], root: Path) -> None:
        extra = set(doc) - FIELDS
        if extra:
            raise BadRequest(f"unknown field {sorted(extra)[0]!r}")
        self.client = client_of(doc)
        runs = doc.get("runs")
        if not isinstance(runs, list) or not 1 <= len(runs) <= 2 or not all(isinstance(r, str) for r in runs) or len(set(runs)) != len(runs):
            raise BadRequest("runs: one match set, or two different ones to compare")
        sets = {r["match_set_id"]: r for r in R.overview(root)["match_sets"]}
        if not sets:
            raise NoResults("This store has no matched run yet, so there is nothing to score.")
        if any(r not in sets for r in runs):
            raise BadRequest("this match set is not in the store any more; load the list of runs again")
        self.runs: list[str] = runs
        self.rows = [sets[r] for r in runs]
        self.kind = doc.get("kind") or "both"
        if self.kind not in KINDS:
            raise BadRequest(f"kind: one of {', '.join(KINDS)}")
        top = doc.get("top", 10)
        if isinstance(top, bool) or not isinstance(top, int) or not 1 <= top <= 50:
            raise BadRequest("top is a whole number from 1 to 50")
        self.top = top
        self.score = doc.get("score")
        if self.score is not None and (isinstance(self.score, bool) or not isinstance(self.score, int | float) or not 0 <= self.score <= 1):
            raise BadRequest("score is a number from 0 to 1")
        dist = doc.get("distance", 2.0)
        if isinstance(dist, bool) or not isinstance(dist, int | float) or not 0.05 <= dist <= 100:
            raise BadRequest("distance is a number from 0.05 to 100")
        self.distance = float(dist)
        self.sensor_set = SETS.check_name(doc["sensor_set"]) if doc.get("sensor_set") else ""
        self.label_kind = doc.get("label_kind") or ""
        if not isinstance(self.label_kind, str) or not re.fullmatch(r"[A-Za-z0-9_ -]{0,40}", self.label_kind):
            raise BadRequest("label_kind: not a kind of label")

    def key(self, root: Path) -> tuple:
        return ("weak", str(root), set_stamp(root), tuple(self.runs), self.kind, self.top, self.score, self.distance, self.label_kind, self.sensor_set)

    def args(self, root: Path) -> list[str]:
        a = [*LK.store_args(root), *(f"--run={r}" for r in self.runs), f"--kind={self.kind}", f"--top={self.top}", f"--distance={self.distance!r}", "--json"]
        if self.score is not None:
            a.append(f"--score={float(self.score)!r}")
        if self.label_kind:
            a.append(f"--label-kind={self.label_kind}")
        if self.sensor_set:
            a.append(f"--sensor-set={self.sensor_set}")
        return a


def run(metrics: Any, doc: dict[str, Any]) -> dict[str, Any]:
    """The weak spots of one match set (two: also what changed). ``metrics``: the :class:`~.metrics.Metrics` that owns the runner and the cache."""
    root = metrics._root()
    q = WeakRequest(doc, root)
    key = q.key(root)
    hit = metrics._cache.get(key)
    if hit is not None:
        return {**hit, "cached": True}
    began = time.monotonic()
    got = metrics._runner.run(q.client, CLI.command(CLI.WEAKSPOTS, *q.args(root)), float(value("sensor_state.metrics_timeout_s")), done=lambda: metrics._cache.get(key))
    if "answer" in got:
        return {**got, "cached": True}
    out = {"answer": got, "seconds": round(time.monotonic() - began, 2), "cached": False, "synthetic": [r["run_name"] for r in q.rows if r["synthetic"]]}
    metrics._cache.put(key, out)
    return out
