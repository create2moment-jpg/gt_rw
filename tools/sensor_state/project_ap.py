"""Our AP against the project's mAP, on the same recordings (commands/67_compare_ap.sh). ``read`` takes the numbers of the project from the ``metrics.csv`` its
evaluation leaves, ``compare`` puts them beside ours (``python -m sensor_state ap-check``), ``text`` says it in words. Only the standard library; it reads, and
never guesses: what is not in the file is said."""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SAME = 0.01  # AP: a smaller difference counts as the same (order of equal scores, rounding of the boxes in the file)
USUAL_SCORE = 0.05  # what a night stores (Settings.score_min); the pages of the workbench are made from it
# torch_<task>_nuscenes_detection.<group of recordings>.<class or all>.<number>; the variants for a part of the view (.._fov_..) have another name before the dot
_COLUMN = re.compile(r"^(?:.*_)?nuscenes_detection[./](?:(?P<group>.+)[./])?(?P<cls>[^./]+)\.(?P<key>AP_per_distance_(?P<whole>\d+)_(?P<part>\d+)|mAP|num_samples)$")


class NoNumbers(Exception):
    """There is nothing to compare with; the text says why and what to do."""


@dataclass
class Project:
    """What the project's evaluation says. ``ap``: class -> distance as we write it ("0.5", "1") -> AP."""

    file: Path
    group: str
    ap: dict[str, dict[str, float]] = field(default_factory=dict)
    map: float | None = None  # as the project prints it: a class without labels counts as 0
    labels: int | None = None
    other_groups: list[str] = field(default_factory=list)


def _last_values(path: Path) -> dict[str, float]:
    """The last value of every column: a metric is only in the row of the step it was logged at."""
    out: dict[str, float] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k and isinstance(v, str) and v.strip():
                    try:
                        out[k] = float(v)
                    except ValueError:
                        continue
    return out


def read(outputs: Path) -> Project:
    """The numbers in the newest ``metrics.csv`` below the evaluator's output folder that has them. :class:`NoNumbers` when there are none."""
    files = sorted(outputs.rglob("metrics.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise NoNumbers(f"the evaluator left no metrics.csv in {outputs}: did its own metrics fail? See the end of its log")
    for path in files:
        groups: dict[str, Project] = {}
        for name, value in _last_values(path).items():
            m = _COLUMN.match(name)
            if m is None or not math.isfinite(value):
                continue
            p = groups.setdefault(m["group"] or "", Project(path, m["group"] or ""))
            if m["whole"]:
                p.ap.setdefault(m["cls"], {})[f"{float(m['whole'] + '.' + m['part']):g}"] = value
            elif m["key"] == "mAP" and m["cls"] == "all":
                p.map = value
            elif m["key"] == "num_samples" and m["cls"] == "all":
                p.labels = int(value)
        groups = {g: p for g, p in groups.items() if p.ap}
        if groups:
            best = max(groups.values(), key=lambda p: (p.labels or 0, p.group))
            best.other_groups = sorted(set(groups) - {best.group})
            return best
    raise NoNumbers(f"{files[0]} has no detection AP (no column ..._nuscenes_detection.<group>.<class>.AP_per_distance_...). Was the project changed? "
                    "Its first columns: " + ", ".join(sorted(_last_values(files[0]))[:5]))


@dataclass(frozen=True)
class Line:
    cls: str
    distance: str
    project: float | None
    ours: float | None  # counted the project's way
    page: float | None  # as the workbench shows it

    @property
    def gap(self) -> float | None:
        return None if self.project is None or self.ours is None else self.ours - self.project


def compare(project: Project, doc: Mapping[str, Any], wanted: int = 0) -> dict[str, Any]:
    """``doc``: the result of ``ap-check``. Lines for every class with a label here and every distance, the means over exactly these, and what does not fit.
    ``wanted``: how many recordings were asked for (0: not said). :class:`NoNumbers` when no value is on both sides."""
    ours, page = doc["as_project"], doc["own"]
    with_labels = [c for c, x in ours["classes"].items() if x["labels"] > 0]
    missing = [c for c in with_labels if c not in project.ap]
    classes = [c for c in with_labels if c in project.ap]
    if not classes:
        raise NoNumbers(f"no class is in both: the project has {', '.join(sorted(project.ap)) or 'none'}, the labels here have {', '.join(with_labels) or 'none'}")
    distances = [f"{d:g}" for d in doc["distances"]]
    lines = [Line(c, d, project.ap[c].get(d), ours["classes"][c]["ap"].get(d), (page["classes"].get(c) or {"ap": {}})["ap"].get(d)) for c in classes for d in distances]
    both = [x for x in lines if x.gap is not None]
    if not both:
        raise NoNumbers(f"no value is on both sides: the project has the distances {', '.join(sorted({d for c in classes for d in project.ap[c]})) or 'none'}, here are {', '.join(distances)}")
    notes: list[str] = []
    missed = max(0, wanted - ours["recordings"])
    if missed:
        notes.append(f"Only {ours['recordings']} of {wanted} recordings are in this comparison; the evaluator gave no result for the others, see its log.")
    if project.labels is not None and project.labels != ours["labels"]:
        notes.append(f"Not the same objects: the project counted {project.labels}, here are {ours['labels']}. Look at this first: other frames, another range or other labels.")
    if project.labels is None:
        notes.append("The project's file does not say how many objects it counted, so it is not checked that both used the same ones.")
    if missing:
        notes.append(f"Not in the project's file: {', '.join(missing)}.")
    empty = sorted(set(project.ap) - set(with_labels))
    if empty:
        notes.append(f"No labels in these recordings: {', '.join(empty)}. The project counts such a class as 0 in its mAP, so its own mAP is lower than the mean below.")
    if len(both) < len(lines):
        notes.append(f"{len(lines) - len(both)} of {len(lines)} values are missing on one side and are not compared.")
    if project.other_groups:
        notes.append(f"The project has {len(project.other_groups) + 1} groups of recordings; compared is the largest, so ours can hold more recordings than it.")

    def mean(values: Sequence[float | None]) -> float | None:
        known = [v for v in values if v is not None]
        return sum(known) / len(known) if known else None

    worst = max(both, key=lambda x: abs(x.gap or 0.0))
    same = not missed and abs(worst.gap or 0.0) <= SAME and len(both) == len(lines) and not missing and project.labels in (None, ours["labels"])
    return {"same": same, "missed_recordings": missed, "lines": lines, "worst": worst, "notes": notes, "project_map": project.map, "areas": doc["areas"], "recordings": ours["recordings"], "frames": ours["frames"],
            "labels": ours["labels"], "map": {"project": mean([x.project for x in both]), "ours": mean([x.ours for x in both]), "page": mean([x.page for x in lines])}, "page_score": page["score_min"],
            "low_score": ours["score_min"]}


AREAS = {"off": "it does not leave out ignore areas", "boxes": "it leaves out boxes of the model in ignore areas", "labels": "it leaves out labels in ignore areas",
         "boxes_and_labels": "it leaves out boxes and labels in ignore areas, before the pairs are made"}


def _n(v: float | None, sign: bool = False) -> str:
    return "-" if v is None else f"{v:+.3f}" if sign else f"{v:.3f}"


def text(c: Mapping[str, Any]) -> str:
    m, worst = c["map"], c["worst"]
    if c["same"]:
        verdict = f"THE SAME: no value differs by more than {SAME:g} AP. Our calculation gives what the project's gives."
    elif abs(worst.gap) <= SAME:
        verdict = f"The values that could be compared are the same (none differs by more than {SAME:g} AP), but not everything fits: see the notes."
    else:
        verdict = f"DIFFERENT: up to {abs(worst.gap):.3f} AP ({worst.cls} at {worst.distance} m)."
    gap = None if m["ours"] is None or m["project"] is None else m["ours"] - m["project"]
    out = ["OUR AP AGAINST THE PROJECT'S", verdict, "",
           f"{c['recordings']} recordings, {c['frames']} frames, {c['labels']} labelled objects", "",
           f"{'class':<18}{'distance':>9}{'project':>9}{'ours':>9}{'diff':>9}   {'workbench':>9}"]
    last = ""
    for x in c["lines"]:
        out.append(f"{x.cls if x.cls != last else '':<18}{x.distance + ' m':>9}{_n(x.project):>9}{_n(x.ours):>9}{_n(x.gap, True):>9}   {_n(x.page):>9}")
        last = x.cls
    out += [f"{'mean of these':<18}{'':>9}{_n(m['project']):>9}{_n(m['ours']):>9}{_n(gap, True):>9}   {_n(m['page']):>9}", ""]
    if c["project_map"] is not None:
        out.append(f"The project itself prints mAP {c['project_map']:.3f}.")
    out += [f"ours: our matching and AP, counted as this configuration of the project does ({AREAS[c['areas']]}).",
            f"workbench: what our pages show. Ignore areas always count nowhere, and boxes under a score of {c['page_score']:g} are not stored, so it may differ from the project."]
    return "\n".join([*out, *(f"NOTE {x}" for x in c["notes"])])


def as_doc(c: Mapping[str, Any]) -> dict[str, Any]:
    """The same as plain JSON (``ap_check.json``)."""
    return {**c, "lines": [{"class": x.cls, "distance_m": float(x.distance), "project": x.project, "ours": x.ours, "difference": x.gap, "workbench": x.page} for x in c["lines"]],
            "worst": {"class": c["worst"].cls, "distance_m": float(c["worst"].distance), "difference": c["worst"].gap}}
