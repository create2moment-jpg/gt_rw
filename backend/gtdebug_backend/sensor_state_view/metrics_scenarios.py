"""How well up to four models follow the objects of one driving situation (``sensor_state scenarios``, design SC-1): a request is checked, translated into
arguments and its answer kept. The same runner, cache, time limit and guards as the metrics (``metrics.py``); the module does the counting."""
from __future__ import annotations

import math
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest
from . import linked as LK
from . import metrics_cli as CLI
from .catalog import set_stamp
from .metrics import MAX_RUNS, DistanceMissing, Request
from .metrics_text import MAX_PARTS, MAX_TEXT, condition_parts, is_select
from .settings import value

FIELDS = {"runs", "where", "split", "edges", "label_kind", "at", "case", "client"}
SPLITS = ("none", "distance", "target_speed", "closing_speed", "target_turn", "our_turn", "our_speed")
LIMITS = ("own", "equal")
TIME_FACTOR = 5                # of the time limit of the metrics: 1M labels with four models take nearly the 120 s one calculation gets by default
MAX_EDGES = 20
SEEN_WITHIN_M = 4.0            # a box of the right class up to here counts as seen: the match sets need this distance and the rule "any class"


class ScenarioRequest:
    """A checked request. ``edges`` are in the units of the split (m, m/s, deg/s); the last may be infinite, an open band."""

    def __init__(self, doc: dict[str, Any], root: Path) -> None:
        if extra := set(doc) - FIELDS:
            raise BadRequest(f"unknown field {min(extra)!r}")
        base = Request({k: doc[k] for k in ("runs", "label_kind", "client") if k in doc}, root, MAX_RUNS)
        self.client, self.runs, self.rows, self.kind = base.client, base.runs, base.rows, base.kind
        self.where = _where(doc.get("where"))
        self.split, self.at = doc.get("split", "none"), doc.get("at", "own")
        if self.split not in SPLITS:
            raise BadRequest(f"split: one of {', '.join(SPLITS)}")
        if self.at not in LIMITS:
            raise BadRequest(f"at: one of {', '.join(LIMITS)}")
        self.edges = _edges(doc.get("edges"), self.split)
        self.case = _case(doc.get("case"), len(self.runs))
        self._check_rules()

    def _check_rules(self) -> None:
        """Place, heading and time need the two wider rules. What lacks the distance is matched with its own rules and this one more; what lacks "any class" with the rules of the module."""
        lacking = [(i, r) for i, r in enumerate(self.rows) if r.get("distances") and (SEEN_WITHIN_M not in r["distances"] or not r.get("any_class"))]
        if lacking:
            raise DistanceMissing(f"{' and '.join(r['run_name'] for _, r in lacking)} {'was' if len(lacking) == 1 else 'were'} matched before boxes up to 4 m away and boxes of another class were kept. "
                                  "Without them nobody can say how far off a box is. Match again, no GPU needed; the match sets you have stay.",
                                  {"match": [{"index": i, **({"match_set_id": r["match_set_id"]} if r.get("any_class") else {"run_id": r["run_id"]})} for i, r in lacking], "distances": []})

    def key(self, root: Path) -> tuple:
        return ("scenarios", str(root), set_stamp(root), LK.link_stamp(root), tuple(self.runs), tuple(self.where), self.split, self.edges, self.kind, self.at, self.case)

    def args(self, root: Path) -> list[str]:
        a = [*LK.store_args(root), *(f"--run={r}" for r in self.runs), *(f"--where={w}" for w in self.where), f"--split={self.split}", f"--at={self.at}", "--json"]
        if self.edges:
            a.append(f"--edges={','.join(f'{e:g}' if float(f'{e:g}') == e else repr(e) for e in self.edges)}")
        if self.kind:
            a.append(f"--label-kind={self.kind}")
        if self.case:
            run, band = self.case
            a += [f"--case-run={run}", *([] if band is None else [f"--case-band={band}"])]
        return a


def _where(given: Any) -> list[str]:
    """The conditions, one argument each: a text that starts with "-" is no option, and a condition on the scene stands on its own."""
    if given is None:
        return []
    if not isinstance(given, list) or not all(isinstance(w, str) for w in given):
        raise BadRequest("where: a list of conditions in SQL")
    texts = [w.replace("\r\n", "\n").strip() for w in given]
    if any(not t or "\0" in t for t in texts) or sum(map(len, texts)) > MAX_TEXT:
        raise BadRequest(f"where: conditions in SQL, none empty, {MAX_TEXT} characters together at most")
    if any(is_select(t) for t in texts):
        raise BadRequest("A complete SELECT cannot be used here. Write a condition, as after WHERE.")
    parts = [p for t in texts for p in condition_parts(t)]
    if len(parts) > MAX_PARTS:
        raise BadRequest(f"where: at most {MAX_PARTS} conditions")
    return parts


def _edges(given: Any, split: str) -> tuple[float, ...]:
    if given is None or given == []:
        return ()
    if split == "none":
        raise BadRequest("edges: without a split there are no bands")
    if not isinstance(given, list) or not 2 <= len(given) <= MAX_EDGES:
        raise BadRequest(f"edges: 2 to {MAX_EDGES} numbers; the last one may be null, an open band")
    given = [*given[:-1], math.inf if given[-1] is None else given[-1]]
    if any(isinstance(e, bool) or not isinstance(e, int | float) or math.isnan(e) or (abs(e) > 1e6 and (e != math.inf or i < len(given) - 1)) for i, e in enumerate(given)):
        raise BadRequest(f"edges: 2 to {MAX_EDGES} numbers")
    if any(a >= b for a, b in pairwise(given)):
        raise BadRequest("edges: each number must be larger than the one before")
    return tuple(float(e) for e in given)


def _case(given: Any, runs: int) -> tuple[int, int | None] | None:
    """(model, band) whose cases are asked for; band None: the whole situation."""
    if given is None:
        return None
    if not isinstance(given, dict) or not set(given) <= {"run", "band"}:
        raise BadRequest("case: {run, band}")
    run, band = given.get("run"), given.get("band")
    if isinstance(run, bool) or not isinstance(run, int) or not 0 <= run < runs:
        raise BadRequest("case: run is the place of one of the models, from 0")
    if band is not None and (isinstance(band, bool) or not isinstance(band, int) or not 0 <= band <= MAX_EDGES):
        raise BadRequest("case: band is the place of a band, from 0")
    return run, band


def run(metrics: Any, doc: dict[str, Any]) -> dict[str, Any]:
    """``metrics``: the :class:`~.metrics.Metrics` that owns the runner and the cache."""
    root = metrics._root()
    q = ScenarioRequest(doc, root)
    key = q.key(root)
    if (hit := metrics._cache.get(key)) is not None:
        return {**hit, "cached": True}
    began = time.monotonic()
    got = metrics._runner.run(q.client, CLI.command(CLI.SCENARIOS, *q.args(root)), TIME_FACTOR * float(value("sensor_state.metrics_timeout_s")), done=lambda: metrics._cache.get(key))
    if "answer" in got:                                           # somebody else calculated the same while this one waited
        return {**got, "cached": True}
    out = {"answer": got, "seconds": round(time.monotonic() - began, 2), "cached": False, "synthetic": [r["run_name"] for r in q.rows if r["synthetic"]]}
    metrics._cache.put(key, out)
    return out
