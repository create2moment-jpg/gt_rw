"""What two to four runs are compared on, and the table of three or more (DR-53).

:class:`Ground` is found with small queries BEFORE the rows of any run are read, so the engine never holds more than the rows of the first run and of one
other. :class:`Many` keeps of every run only what the table needs: one flag and one number per label.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sensor_state.core.errors import UsageError
from sensor_state.core.run_names import listed, run_letter
from sensor_state.metrics import numbers as nb
from sensor_state.metrics.rows import Run, shared_borders

Say = Callable[[str, str], None]  # (level, text)


@dataclass(frozen=True)
class Ground:
    """What counts for every run: the frames all evaluated, the labels all support, the boxes inside what all support."""

    frames: set[str]
    labels: set[str]
    recordings: set[str]
    outside: str | None  # the condition on ``box_v`` for a box that counts for nobody when it has no label

    def counts(self) -> dict[str, int]:
        return {"frames": len(self.frames), "labels": len(self.labels), "recordings": len(self.recordings)}


def _each(values: Sequence[int]) -> str:
    return listed([f"{v} of {run_letter(i)}" for i, v in enumerate(values)])


def find_ground(runs: Sequence[Run], rules: Sequence[str], cut: float, say: Say) -> Ground:
    """The ground of two or more prepared runs; ``rules``: the rule of each. ``say`` gets what was left out. Three or more with nothing in common are refused."""
    two = len(runs) == 2
    evaluated, recordings = [r.evaluated_frames() for r in runs], [set(r.recordings()) for r in runs]
    frames = set.intersection(*evaluated)
    all_recordings = set.intersection(*recordings)
    sizes = ", ".join(f"{run_letter(i)} {len(f)}" for i, f in enumerate(evaluated))
    if any(f != frames for f in evaluated):
        lost = (f"Recordings only in A: {len(recordings[0] - recordings[1])}, only in B: {len(recordings[1] - recordings[0])}" if two
                else f"Recordings not in every run: {len(set.union(*recordings) - all_recordings)}")
        say("warning", f"the runs did not evaluate the same frames ({sizes}, {'both' if two else 'all'} {len(frames)}); only the common frames count. {lost}")
    if not frames and not two:
        raise UsageError(f"there is no frame that all {len(runs)} runs evaluated ({sizes}), so there is nothing to compare")
    outside = shared_borders(runs)
    gone = [0 if outside is None else r.false_outside(rule, frames, outside, cut) for r, rule in zip(runs, rules, strict=True)]
    if any(gone):
        say("note", f"boxes outside the range or the classes {'both' if two else f'all {len(runs)}'} models support are no false boxes: {_each(gone)} "
                    f"were left out ({'the other' if two else 'another'} model could not have found anything there)")
    labels: set[str] = set()
    n_labels: list[int] = []
    for i, (r, rule) in enumerate(zip(runs, rules, strict=True)):  # one set of keys beside the common one, never all of them
        own = r.label_keys(rule, frames)
        n_labels.append(len(own))
        labels = own if i == 0 else labels & own
    alone = [n - len(labels) for n in n_labels]
    if any(alone):
        say("warning", f"{sum(alone)} labels are supported by only one of the runs; they are left out" if two
            else f"labels that not every run supports are left out: {_each(alone)}")
    if not labels and not two:
        raise UsageError(f"there is no label that all {len(runs)} runs support ({', '.join(f'{run_letter(i)} {n}' for i, n in enumerate(n_labels))} in the common frames), "
                         "so there is nothing to compare")
    return Ground(frames, labels, all_recordings, outside)


class Many:
    """The fields ``many`` and ``first_decides`` of three or more runs: :meth:`add` every run in turn, then :meth:`tables`."""

    def __init__(self, ground: Ground, first: Run, distances: Sequence[float]) -> None:
        self.ground, self.distances = ground, list(distances)
        kind_of = dict(first.con.execute("SELECT recording_key, label_kind FROM recording").fetchall())
        self._recordings = [kind_of.get(k) for k in ground.recordings]
        self._frames = first.count_frames([], ground.frames)
        self._keys: np.ndarray | None = None
        self._kind = np.zeros(0, dtype=object)
        self._found: list[np.ndarray] = []  # per run, one value per common label: found, inside the selection
        self._error: list[np.ndarray] = []
        self._map: list[dict[str | None, float | None]] = []
        self._own: list[dict[str | None, dict[str, int]]] = []  # what the run has alone
        self._boxes: list[dict[str | None, int]] = []  # and how many boxes of it count

    def add(self, run: Run, rule: str, rows: nb.Rows, ap: Mapping[Any, Mapping[float, Mapping[str, Mapping[str, Any]]]] | None, cut: float) -> None:
        """``rows``: of the main distance, cut to the ground. ``ap``: label kind -> distance -> ``numbers.ap_by_class``."""
        lab = rows.is_label
        if self._keys is None:
            self._keys, self._kind = rows.object_key[lab], rows.label_kind[lab]
        elif not np.array_equal(self._keys, rows.object_key[lab]):  # the rows are in the order of their keys, so equal labels stand at equal places
            raise RuntimeError("the common labels of the runs are not in the same order: a fault of the program")
        self._found.append((nb.hits(rows) & (rows.label_in == nb.IN))[lab])
        self._error.append(rows.pos_err[lab])
        self._map.append({} if ap is None else {k: nb.mean_if_known([s["map_by_distance"][f"{d:g}"] for d in self.distances]) for k, v in ap.items() for s in [nb.ap_summary(v)]})
        frames = run.count_frames([])
        rows_of = run.count_rows(rule, cut)
        self._own.append({k: {"frames": frames.get(k, 0), "labels": rows_of.get(k, (0, 0))[0], "boxes": rows_of.get(k, (0, 0))[1]} for k in {*frames, *rows_of}})
        kinds = rows.label_kind[rows.is_box].tolist()
        self._boxes.append({k: kinds.count(k) for k in set(kinds)})

    def tables(self, kinds: Sequence[str | None], comparisons: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """One table per label kind. The numbers of a model are those of its comparison with the first one, so the two can never differ."""
        return [self._table(k, [c for c in comparisons if c["label_kind"] == k]) for k in kinds]

    def _table(self, kind: str | None, pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        def of(counts: Mapping[str | None, int]) -> int:
            return sum(counts.values()) if kind is None else counts.get(kind, 0)

        mine = np.ones(self._kind.shape[0], dtype=bool) if kind is None else self._kind == kind
        by_all = np.logical_and.reduce(self._found) & mine
        ground = {"recordings": len(self._recordings) if kind is None else self._recordings.count(kind), "frames": of(self._frames), "labels": int(mine.sum()),
                  "hit_by_all": int(by_all.sum())}
        counted = [pairs[0]["rows"][0]["a"], *(c["rows"][0]["b"] for c in pairs)]
        models = []
        for i, (run, n) in enumerate(zip([pairs[0]["a"], *(c["b"] for c in pairs)], counted, strict=True)):
            own = {name: of({k: v[name] for k, v in self._own[i].items()}) for name in ("frames", "labels", "boxes")}
            models.append({"run": run, **{k: n[k] for k in ("recall", "precision", "f1", "fp", "fp_per_100_frames")}, "map": self._map[i].get(kind) if self.distances else None,
                           "position_error_m": nb.quantiles(self._error[i][by_all])["median"],
                           "left_out": {"frames": own["frames"] - ground["frames"], "labels": own["labels"] - ground["labels"], "boxes": own["boxes"] - of(self._boxes[i])}})
        return {"label_kind": kind, "ground": ground, "map_distances": self.distances, "models": models}


def pair_of_many(comparison: Mapping[str, Any], tables: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A comparison beside other ones: on the ground of all runs, and without AP and errors. Those are of this pair alone (its distances, the labels both
    found), so they would contradict the table."""
    ground = next(t["ground"] for t in tables if t["label_kind"] == comparison["label_kind"])
    return {**{k: v for k, v in comparison.items() if k not in ("ap", "errors_on_common_hits")}, "common": {k: ground[k] for k in ("frames", "labels", "recordings")}}
