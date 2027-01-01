"""How far away the project of a model counts labels and boxes (its evaluation range), read from the settings its evaluator resolved.

The evaluator writes ``outputs/composed_config.yaml``; ``map_detection_ranges`` in it is one number per class (m, radial, the limit itself is outside).
The box label loader in it has the grid labels are loaded from (``bev_layout``, m, a maximum itself is outside).
Nothing is guessed: a value that is missing, no number, or not the same in two places is "not known". Standard library only (no yaml library).
"""

from __future__ import annotations

import contextlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KEY = "map_detection_ranges"
TASK = "sparse_detection"  # the detection task of the evaluator; another task may have ranges of its own
_LINE = re.compile(r"^(\s*)([^\s#:][^:]*?)\s*:(?:\s+(.*?))?\s*$")


def _number(text: str) -> float | None:
    try:
        value = float(text.strip().strip("'\""))
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def _blocks(text: str) -> list[tuple[str, dict[str, float | None]]]:
    """(path of the key, class -> metres) of every ``map_detection_ranges`` in a block YAML text."""
    out: list[tuple[str, dict[str, float | None]]] = []
    above: list[tuple[int, str]] = []
    inside: tuple[int, dict[str, float | None]] | None = None
    for line in text.splitlines():
        m = _LINE.match(line)
        if m is None:
            continue
        depth, name, value = len(m[1]), m[2].strip("'\""), (m[3] or "").split(" #")[0].strip()
        if inside is not None:
            if depth > inside[0]:
                inside[1][name] = _number(value)
                continue
            inside = None
        while above and above[-1][0] >= depth:
            above.pop()
        above.append((depth, name))
        if name == KEY:
            found: dict[str, float | None] = {}
            if value.startswith("{") and value.endswith("}"):
                for part in filter(str.strip, value[1:-1].split(",")):
                    cls, _, raw = part.partition(":")
                    found[cls.strip().strip("'\"")] = _number(raw)
            else:
                inside = (depth, found)
            out.append((".".join(n for _, n in above), found))
    return out


LOADER, LAYOUT = "data_loader_config", "bev_layout"
SIDES = ("x_min", "x_max", "y_min", "y_max")
METRIC_GRID = "fusion_bev_layout"  # a second grid, in the metric itself, for labels AND boxes; the release settings leave it empty


def _entries(text: str) -> list[tuple[tuple[tuple[int, str], ...], str]]:
    """(path, value) of every key of a block YAML text; a step of the path is (line, name), so two entries of a list stay apart."""
    out: list[tuple[tuple[tuple[int, str], ...], str]] = []
    above: list[tuple[int, int, str]] = []
    for i, line in enumerate(text.splitlines()):
        bare = line.lstrip(" -") if line.lstrip().startswith("- ") else line.lstrip()
        m = _LINE.match(bare)
        if m is None:
            continue
        depth = len(line) - len(bare)
        while above and above[-1][0] >= depth:
            above.pop()
        above.append((depth, i, m[2].strip("'\"")))
        out.append((tuple((n, name) for _, n, name in above), (m[3] or "").split(" #")[0].strip()))
    return out


def grid_from_config(composed: Path) -> tuple[list[str], str]:
    """(x_min, x_max, y_min, y_max for ``--evaluation-grid``, "") from the box label loader in a composed_config.yaml, or ([], why it is not known)."""
    try:
        entries = _entries(composed.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return [], "the evaluator left no composed_config.yaml"
    loaders: dict[tuple[tuple[int, str], ...], dict[tuple[str, ...], str]] = {}
    for path, value in entries:
        names = [n for _, n in path]
        if names[-1] == METRIC_GRID and TASK in names and value not in ("null", "~"):
            return [], f"the evaluator's settings have a {METRIC_GRID}, a second grid that also cuts the boxes of the model; that is not supported"
        if LOADER in names:
            at = names.index(LOADER) + 1
            loaders.setdefault(path[:at], {})[tuple(names[at:])] = value
    boxes = {p: v for p, v in loaders.items() if ("max_box_count",) in v}  # the loader of box labels, not of an encoder or another task
    boxes = {p: v for p, v in boxes.items() if TASK in [n for _, n in p]} or boxes
    if not boxes:
        return [], "the evaluator's settings have no loader of box labels"
    found: list[list[float]] = []
    for v in boxes.values():
        grid = []
        for side in SIDES:
            try:
                grid.append(float(v.get((LAYOUT, side), "")))
            except ValueError:
                return [], f"{LAYOUT} of the box label loader has no number for {side}"
        if not all(map(math.isfinite, grid)) or grid[0] >= grid[1] or grid[2] >= grid[3]:
            return [], f"{LAYOUT} of the box label loader is no rectangle"
        if grid not in found:
            found.append(grid)
    if len(found) > 1:
        return [], f"the evaluator's settings have {len(found)} different {LAYOUT} for box labels"
    return [f"{x:g}" for x in found[0]], ""


def grid_words(grid: Sequence[str], options: Sequence[str]) -> str:
    """``, 48 m to each side`` as the module says it: only the sides nearer than the range."""
    if not grid:
        return ""
    far = max(float(o.rpartition("=")[2]) for o in options)
    x0, x1, y0, y1 = map(float, grid)
    ahead = f", x {x0:g} to {x1:g} m" if x0 > -far or x1 < far else ""
    return ahead + ((f", {y1:g} m to each side" if y0 == -y1 else f", y {y0:g} to {y1:g} m") if y0 > -far or y1 < far else "")


def ignore_areas(composed: Path) -> tuple[str, str]:
    """What the project's own detection metric takes out in ignore areas (the ``--areas`` of ``ap-check``, ""), or ("", why it is not known). The tracking metric
    has switches of the same name, which do not count here."""
    try:
        entries = _entries(composed.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return "", "the evaluator left no composed_config.yaml"
    found: dict[str, set[str]] = {"filter_predictions_in_ignore_regions": set(), "filter_ground_truth_in_ignore_regions": set()}
    for path, value in entries:
        names = [n for _, n in path]
        if names[-1] in found and "detection_kpis" in names and TASK in names:
            found[names[-1]].add(value.lower())
    on = []
    for name, values in found.items():
        if len(values) > 1 or not values <= {"true", "false"}:
            return "", f"the evaluator's settings do not say clearly whether {name} is on ({', '.join(sorted(values))})"
        on.append(values == {"true"})  # not there: an older project without the switch, which takes nothing out
    return {(False, False): "off", (True, False): "boxes", (False, True): "labels", (True, True): "boxes_and_labels"}[on[0], on[1]], ""


def as_options(ranges: dict[str, float]) -> list[str]:
    """The values for ``--evaluation-range``: one number when all classes have the same, else the largest and each class that differs."""
    top = max(ranges.values())
    return [f"{top:g}", *(f"{c}={v:g}" for c, v in sorted(ranges.items()) if v != top)]


def from_config(composed: Path) -> tuple[list[str], str]:
    """(values for ``--evaluation-range``, "") from a composed_config.yaml, or ([], why it is not known)."""
    try:
        blocks = _blocks(composed.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return [], "the evaluator left no composed_config.yaml"
    blocks = [b for b in blocks if TASK in b[0].split(".")] or blocks
    if not blocks:
        return [], f"the evaluator's settings have no {KEY}"
    first = blocks[0][1]
    if any(b[1] != first for b in blocks):
        return [], f"the evaluator's settings have {len(blocks)} different {KEY}"
    known = {c: v for c, v in first.items() if v is not None}
    if not known or len(known) != len(first):
        return [], f"{KEY} in the evaluator's settings has no number for every class"
    return as_options(known), ""


def from_doc(doc: dict[str, Any]) -> list[str]:
    """The range as the store writes it ({"all_m", "by_class"}) as values for ``--evaluation-range``."""
    return [f"{doc['all_m']:g}", *(f"{c}={v:g}" for c, v in (doc.get("by_class") or {}).items())]


def grid_of_doc(doc: dict[str, Any]) -> list[str]:
    grid = doc.get("grid")
    return [f"{grid[s]:g}" for s in SIDES] if isinstance(grid, dict) else []


@dataclass(frozen=True)
class InStore:
    """What the store knows of a run: somebody set a range for it; the different ranges its boxes were imported with, oldest first; it has a grid."""

    was_set: bool
    imported: list[list[str]]
    grid: bool


def in_store(store: Path, run_id: str) -> InStore:
    """A run and the runs it was appended from are one model: all are read, as the module does."""
    level, seen, found, grids = [run_id], set(), [], []
    entry: Path | None = None
    while level:
        seen.update(level)
        before: list[str] = []
        for run in level:
            entry = entry or max(store.glob(f"catalog/*-evalrange-{run}.json"), key=lambda p: p.name, default=None)
            with contextlib.suppress(OSError, ValueError):
                doc = json.loads((store / "runs" / run / "manifest.json").read_text(encoding="utf-8"))
                if isinstance(doc.get("evaluation_range"), dict):
                    found.append(from_doc(doc["evaluation_range"]))
                    grids.append(bool(grid_of_doc(doc["evaluation_range"])))
                before += [x for x in doc.get("appended_from") or [] if isinstance(x, str)]
        level = [x for x in dict.fromkeys(before) if x not in seen]
    if entry is not None:
        with contextlib.suppress(OSError, ValueError, KeyError):
            grids = [bool(grid_of_doc(json.loads(entry.read_text(encoding="utf-8"))["evaluation_range"]))]
    return InStore(entry is not None, distinct(found[::-1]), any(grids))


def distinct(ranges: Iterable[list[str]]) -> list[list[str]]:
    out: list[list[str]] = []
    for r in ranges:
        if not any(not differ(r, x) for x in out):
            out.append(r)
    return out


def by_hand(text: str) -> list[str]:
    """``100`` or ``100 Pedestrian=60`` (as NIGHT_EVAL_RANGE) as values for ``--evaluation-range``. ValueError: not of this form."""
    parts = [p for p in re.split(r"[\s,;]+", text) if p]
    if parts and (_number(parts[0]) is None or any(not c or _number(v) is None for c, _, v in (p.partition("=") for p in parts[1:]))):
        raise ValueError(f"'{text}' is no evaluation range: give metres, for example 100, or 100 Pedestrian=60")
    return parts


def differ(a: Iterable[str], b: Iterable[str]) -> bool:
    """Whether two lists of values mean different ranges (``100`` and ``100.0`` are the same)."""
    def read(options: Iterable[str]) -> tuple[float, dict[str, float]]:
        base, *own = options
        metres = {c: float(v) for c, _, v in (o.partition("=") for o in own)}
        return float(base), {c: v for c, v in metres.items() if v != float(base)}

    return read(a) != read(b)


def words(options: Iterable[str]) -> str:
    base, *own = options
    return f"{base} m" + (f" ({', '.join(o.replace('=', ' ') + ' m' for o in own)})" if own else "")
