"""The evaluation range when a match set is read (DR-45): what it was matched with and what that means for the reader.

The numbers follow the range the match set was MADE with. Nothing is filtered here, because a label or box outside must be gone before the matching; runs
with different ranges are therefore compared with match sets made within the same range (``store.eval_range.comparable``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import duckdb

from sensor_state.core.eval_range import COUNTED_NOWHERE, GRID_UNKNOWN, EvalRange
from sensor_state.core.ignore_areas import FIELD as AREAS_FIELD
from sensor_state.core.ignore_areas import OUT
from sensor_state.core.run_names import run_letter
from sensor_state.store.eval_range import Noted

NOT_COUNTED = "(" + ", ".join(f"'{r}'" for r in COUNTED_NOWHERE) + ")"  # for `result NOT IN ...`


def boxes_outside(rule: str) -> str:
    """For ``prediction_key NOT IN ...``: the boxes that count nowhere under this rule. Under another rule the same box can count: its label in an ignore area takes it
    along only where the two are a pair."""
    return f"(SELECT prediction_key FROM match WHERE rule_id = '{rule.replace(chr(39), chr(39) * 2)}' AND result IN ('outside_range', 'ignored') AND prediction_key IS NOT NULL)"


@dataclass
class RangeUse:
    """The range of one opened match set. ``made``: the match set was made with it, and the numbers follow it; ``noted``: what holds for the run now;
    ``to_compare``: the match set stands in for the run's own one, because another run of the comparison has a smaller range."""

    con: duckdb.DuckDBPyConnection
    made: EvalRange | None
    noted: Noted
    to_compare: bool = False
    areas: str | None = OUT  # how ignore areas are handled in the match set; None: it was made before they were left out (DR-48)

    @classmethod
    def of(cls, con: duckdb.DuckDBPyConnection, match: Mapping[str, Any], noted: Noted) -> RangeUse:
        return cls(con, EvalRange.from_doc(match.get("evaluation_range")), noted, areas=match.get(AREAS_FIELD))

    @property
    def state(self) -> str:
        """``known``, ``unknown`` or ``match_again`` (a range was set after the match set was made)."""
        if not self.to_compare and self.noted.range is not None and not self.noted.range.agrees(self.made):
            return "match_again"
        return "unknown" if self.made is None else "known"

    @property
    def source(self) -> str | None:
        """Where ``made`` comes from (:class:`Noted`); None: it is not the one that holds for the run."""
        return self.noted.source if self.made is not None and self.made.agrees(self.noted.range) else None

    def counts(self, rule: str) -> dict[str, int]:
        """Labels and boxes outside the range."""
        far = "SELECT count(*) FILTER (WHERE object_key IS NOT NULL), count(*) FILTER (WHERE object_key IS NULL) FROM match WHERE rule_id = ? AND result = 'outside_range'"
        labels, boxes = self.con.execute(far, [rule]).fetchall()[0]  # all rows: a result that is still open blocks the next query
        return {"labels_outside": int(labels), "boxes_outside": int(boxes)}

    def in_areas(self, rule: str) -> dict[str, Any]:
        """The field ``ignore_areas`` of a run in an answer: whether they are left out, and how many labels and boxes lie in them."""
        n = self.con.execute("SELECT count(*) FILTER (WHERE object_key IS NOT NULL), count(*) FILTER (WHERE object_key IS NULL) FROM match WHERE rule_id = ? AND result = 'ignored'",
                             [rule]).fetchall()[0]
        return {"left_out": self.areas == OUT, "labels": int(n[0]), "boxes": int(n[1])}

    def info(self, rule: str) -> dict[str, Any]:
        """The field ``evaluation_range`` of a run in an answer."""
        def doc(r: EvalRange | None) -> dict[str, Any] | None:
            return None if r is None else r.doc()

        return {"state": self.state, "text": None if self.made is None else self.made.words(), "match_set": doc(self.made), "noted": doc(self.noted.range),
                "source": self.source, "to_compare": self.to_compare, **self.counts(rule)}


def said(uses: Sequence[RangeUse], rules: Sequence[str]) -> list[tuple[str, str]]:
    """(level, text) for the reader: unknown, to be matched again, or which range applies and what lies outside."""
    out: list[tuple[str, str]] = []
    for i, (u, rule) in enumerate(zip(uses, rules, strict=True)):
        who = f"run {run_letter(i)}: " if len(uses) > 1 else ""
        if u.areas is None:
            out.append(("warning", f"{who}these boxes were matched before ignore areas were left out, so a box in such an area still counts as false. Press \"Match again\" beside the "
                                   "result, or use `match --run RUN` (no GPU needed)"))
        elif u.areas != OUT:
            out.append(("warning", f"{who}matched as the model's own project does it (ignore areas: {u.areas}), only for the check against it"))
        elif any((a := u.in_areas(rule))[k] for k in ("labels", "boxes")):
            out.append(("note", f"{who}{a['labels']} labels and {a['boxes']} boxes lie in ignore areas and count nowhere"))
        if u.state == "match_again" and u.noted.range is not None:
            out.append(("warning", f"{who}the evaluation range {u.noted.range.words()} was set after these boxes were matched "
                                   f"({'without a range' if u.made is None else 'with ' + u.made.words()}), so it is not in the numbers yet. Press \"Match again\" beside the result, "
                                   "or use `match --run RUN` (no GPU needed)"))
        elif u.made is None:
            out.append(("warning", f"{who}{u.noted.why_unknown}"))
        if u.made is not None:
            n = u.counts(rule)
            own = "is not known" if u.noted.range is None else f"is {u.noted.range.words()}"
            why = f", for this comparison only (its own range {own})" if u.to_compare else ""
            grid = "" if u.to_compare else f". {GRID_UNKNOWN}" if u.made.grid is None else ". The sides are for labels only: a box beyond them still counts" if u.made.grid_matters else ""
            out.append(("note", f"{who}judged within {u.made.words()} of the car{why}; {n['labels_outside']} labels and {n['boxes_outside']} boxes lie outside this range and count nowhere{grid}"))
    return out


__all__ = ["NOT_COUNTED", "RangeUse", "boxes_outside", "said"]
