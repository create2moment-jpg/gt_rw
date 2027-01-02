"""Where the evaluation range of a run is kept (DR-45), and which match sets two or more runs are compared with.

A new run has the range in its manifest (``evaluation_range``, beside the limits and outside of the run id: it says how a model is judged, not what it
delivered). ``match --evaluation-range`` writes one append-only catalog entry of kind ``evalrange``; a manifest is never changed. A run and the runs it
was appended from are one model, so all of them are asked: an entry (somebody set it) wins over every manifest, the nearest run's latest one first.
Without an entry the manifests count, but only when they agree: two different values are "not known", never a silent choice. The numbers follow the range
the MATCH SET was made with.
"""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any, Literal

from sensor_state.core.errors import AreasDiffer, RangesDiffer, UsageError
from sensor_state.core.eval_range import FIX, GRID_OPTION, OPTION, UNKNOWN, EvalRange, Grid, common
from sensor_state.core.ignore_areas import OUT
from sensor_state.core.run_names import listed, run_letter
from sensor_state.store.location import Location
from sensor_state.store.manifest import (
    TO_COMPARE,
    append_catalog,
    catalog_entries,
    lineage,
    nearest_entry,
    read_unit,
    run_manifest,
)

KIND = "evalrange"
FIELD = "evaluation_range"


@dataclass(frozen=True)
class Noted:
    """The range that holds for a run. ``source``: ``set`` (for the run, after its import) or ``import`` (given with the predictions); None: not known.
    ``differing``: the values that contradict each other when it is therefore not known."""

    range: EvalRange | None
    source: Literal["set", "import"] | None = None
    differing: tuple[EvalRange, ...] = ()

    @property
    def grid(self) -> Grid | None:
        """The grid, also when only the distances contradict each other."""
        return _one_grid([self.range] if self.range is not None else self.differing)

    def with_given(self, wanted: EvalRange | None, grid: Grid | None) -> EvalRange | None:
        """What was asked for a run: a range without a grid keeps the grid that is known, and a grid alone keeps the range. None: nothing was asked."""
        if grid is not None and wanted is None:
            if self.range is None:
                raise UsageError(f"{GRID_OPTION} needs the evaluation range too, which is not known for this run: give {OPTION} METRES with it")
            return replace(self.range, grid=grid)
        return None if wanted is None else replace(wanted, grid=grid or self.grid)

    @property
    def why_unknown(self) -> str:
        if not self.differing:
            return UNKNOWN
        return (f"evaluation range unknown: the parts of this run were imported with different ranges ({' and '.join(r.words() for r in self.differing)}), so none is used "
                f"and labels far away count as missed. {FIX}")


def _one_grid(ranges: Sequence[EvalRange]) -> Grid | None:
    """The grid all of these have that have one; None: none has, or they differ."""
    grids = [r.grid for r in ranges if r.grid is not None]
    return grids[0] if grids and all(g == grids[0] for g in grids) else None


def noted(loc: Location, run_id: str) -> Noted:
    entry = nearest_entry(loc, KIND, run_id)
    if entry is not None and (found := EvalRange.from_doc(entry[1].get(FIELD))) is not None:
        return Noted(found, "set")
    given = [r for x in lineage(loc, run_id) if (r := EvalRange.from_doc(run_manifest(loc, x).get(FIELD))) is not None]
    different = tuple(r for i, r in enumerate(given) if r not in given[:i])
    grid = _one_grid(different)
    if len(different) > 1 and grid is not None and len({r.all_m for r in different}) == 1 and all(r.by_class == different[0].by_class for r in different):
        return Noted(replace(different[0], grid=grid), "import")  # a part from before the grid was kept contradicts nothing
    if len(different) > 1:
        return Noted(None, None, different[::-1])  # the oldest part first
    return Noted(different[0], "import") if different else Noted(None)


def noted_range(loc: Location, run_id: str) -> EvalRange | None:
    """The range that holds for a run now; None: nobody said it, or its parts contradict each other."""
    return noted(loc, run_id).range


def note_range(loc: Location, run_id: str, wanted: EvalRange) -> bool:
    """Write the range of a run that is in the store. False: it had this one already, nothing is written."""
    if noted_range(loc, run_id) == wanted:
        return False
    append_catalog(loc, KIND, run_id, {"run_id": run_id, FIELD: wanted.doc()})
    return True


def take_range(src: Location, dst: Location, run_id: str) -> bool:
    """Give ``dst`` the range ``src`` has for the run. One that was set in ``dst`` stays. True: something was written."""
    wanted = noted_range(src, run_id)
    if wanted is None or nearest_entry(dst, KIND, run_id) is not None:
        return False
    return note_range(dst, run_id, wanted)


# -------------------------------------------------------------------------------------------------------------- several runs
def _made(match: Mapping[str, Any]) -> EvalRange | None:
    return EvalRange.from_doc(match.get(FIELD))


def _same(a: EvalRange | None, b: EvalRange | None) -> bool:
    return a is b if a is None or b is None else a.agrees(b)


def _same_but_range(like: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether ``other`` was matched like ``like``, whatever the range: it has all its rules, and path facts for at least the same boxes."""
    rules = other.get("rules") or {}
    return (all(other.get(k) == like.get(k) for k in ("run_id", "dataset_version", "matcher", "link_max_offset_ms", "limits", "ignore_areas"))
            and all(rules.get(k) == v for k, v in (like.get("rules") or {}).items())
            and float((other.get("path") or {}).get("score_min", 0)) <= float((like.get("path") or {}).get("score_min", 0)))


def comparable(loc: Location, ids: Sequence[str]) -> list[str]:
    """The match sets to compare two or more runs with (one: as it is). Made within the same range: ``ids`` as they are. Else all have to be matched within the smaller range of
    every class (a range that is not known narrows nothing): a match set of that kind takes the place of the one named. One is missing:
    :class:`RangesDiffer` with every run to match, because finished pairs cannot be cut to a smaller range (a box outside may have taken the label of a box inside)."""
    sets = [read_unit(loc, "match", i)[1] for i in ids]  # type: ignore[index]
    areas = [m.get("ignore_areas") for m in sets]
    old = [i for i, a in enumerate(areas) if a != OUT]

    def refuse_old() -> None:
        raise AreasDiffer(f"run {listed([run_letter(i) for i in old])} {'were' if len(old) > 1 else 'was'} matched before ignore areas were left out, so there is no fair comparison yet: match it again (no GPU: `match --run RUN`)",
                          {"match": [{"index": i, "match_set_id": ids[i]} for i in old]})

    if any(a != areas[0] for a in areas):
        refuse_old()
    ranges = [_made(m) for m in sets]
    if all(_same(a, b) for a, b in combinations(ranges, 2)) or len({m.get("dataset_version") for m in sets}) > 1:
        return list(ids)
    if old:  # a match within another range is made with today's rule, so it could never stand in for one of these
        refuse_old()
    wanted = common(ranges)
    assert wanted is not None  # they differ, so one is known
    out: list[str] = []
    todo: list[dict[str, Any]] = []
    for i, (ident, match, made) in enumerate(zip(ids, sets, ranges, strict=True)):
        found = ident if wanted.agrees(made) else next(
            (e["id"] for e in reversed(catalog_entries(loc, "match")) if e.get("run_id") == match["run_id"]
             and wanted.agrees(_made(m := read_unit(loc, "match", e["id"])[1])) and _same_but_range(match, m)), None)  # type: ignore[index]
        if found is None:
            todo.append({"index": i, "match_set_id": ident, "command": shlex.join(["match", TO_COMPARE_OPTION, ident, *wanted.arguments()])})
        else:
            out.append(found)
    if todo:
        words = ["not known" if r is None else r.words() for r in ranges]
        who = listed([f"run {run_letter(t['index'])}" for t in todo])
        raise RangesDiffer(f"different evaluation ranges ({', '.join(f'{run_letter(i)} {w}' for i, w in enumerate(words))}), so there is no comparison yet: {'both' if len(ids) == 2 else 'all'} must be matched within {wanted.words()}. Match {who} within that, "
                           f"only for comparisons (no GPU; its own numbers stay): {'; '.join('`' + t['command'] + '`' for t in todo)}", {"range": wanted.doc(), "range_text": wanted.words(), "ranges": words, "match": todo})
    return out


TO_COMPARE_OPTION = "--" + TO_COMPARE.replace("_", "-")
