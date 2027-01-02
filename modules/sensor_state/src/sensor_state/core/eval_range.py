"""The evaluation range of a run (DR-45): how far away an object may be and still count, in the evaluation the model is judged by.

Radial distance of the centre from the car on the ground, in m, one number for all classes or one per class. The limit itself is NOT inside
(``distance < range``), and every label and box is judged by its own class. This is how the project of the model filters labels and boxes before it matches.
A project can also load labels only from a rectangle around the car, the grid of the model (:class:`Grid`). That one is for LABELS: a box beyond it is still
judged, as the project does it.
It is not the range the model supports (``range_x_min_m`` ...): that one says what a model can deliver, this one says what it is asked for.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from sensor_state.core.errors import UsageError

OPTION = "--evaluation-range"
GRID_OPTION = "--evaluation-grid"
GRID_BOXES_OPTION = "--grid-cuts-boxes"
COUNTED_NOWHERE = ("not_supported", "ignored", "outside_range")  # labels and boxes with one of these results of a match are in no number
FIX = f"Set it with \"Set the evaluation range\" beside the result in the tool, or with `match --run RUN {OPTION} METRES` (no GPU needed)"
GRID_UNKNOWN = f"The grid of the model is not known, so labels far to the side can count as missed; set it with `match --run RUN {GRID_OPTION} X_MIN X_MAX Y_MIN Y_MAX`"
UNKNOWN = f"evaluation range unknown: labels far away count as missed. {FIX}"


def _metres(raw: Any, what: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = math.nan
    if isinstance(raw, bool) or not math.isfinite(value) or value <= 0:
        raise UsageError(f"{what}: '{raw}' is not a distance in m (a number above 0)")
    return value


def _short(value: float) -> str:
    return repr(value).removesuffix(".0")


@dataclass(frozen=True)
class Grid:
    """The rectangle labels are loaded from, m, x forward and y left. A centre counts when ``min <= value < max`` (the cell rule of a grid). ``boxes``: it cuts
    boxes as well; only for a comparison of runs with different grids, see :func:`common`."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    boxes: bool = False

    def __post_init__(self) -> None:
        try:
            sides = [math.nan if isinstance(v, bool) else float(v) for v in self.sides()]
        except (TypeError, ValueError):
            sides = [math.nan]
        if not all(map(math.isfinite, sides)) or not (sides[0] < sides[1] and sides[2] < sides[3]):
            raise UsageError(f"{GRID_OPTION}: give X_MIN X_MAX Y_MIN Y_MAX in m, each minimum below its maximum, for example -96 192 -48 48")
        for name, v in zip(("x_min", "x_max", "y_min", "y_max"), sides, strict=True):
            object.__setattr__(self, name, v)

    @classmethod
    def from_doc(cls, doc: Any) -> Grid | None:
        if doc is None:
            return None
        if not isinstance(doc, Mapping):
            raise UsageError(f"the evaluation grid in the store cannot be read. Set it again with `match --run RUN {GRID_OPTION} X_MIN X_MAX Y_MIN Y_MAX`")
        return cls(*(doc.get(k) for k in ("x_min", "x_max", "y_min", "y_max")), boxes=doc.get("boxes") is True)  # type: ignore[arg-type]  # checked by __post_init__

    def doc(self) -> dict[str, Any]:
        return {"x_min": self.x_min, "x_max": self.x_max, "y_min": self.y_min, "y_max": self.y_max, **({"boxes": True} if self.boxes else {})}

    def sides(self) -> tuple[float, float, float, float]:
        return self.x_min, self.x_max, self.y_min, self.y_max

    def inside(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        return (x_m >= self.x_min) & (x_m < self.x_max) & (y_m >= self.y_min) & (y_m < self.y_max)


def _within(grid: Grid | None, far: float) -> tuple[float, float, float, float]:
    """The sides of a grid as far as they matter when nothing from ``far`` on counts anyway; no grid = no side matters."""
    if grid is None:
        return -far, far, -far, far
    return max(grid.x_min, -far), min(grid.x_max, far), max(grid.y_min, -far), min(grid.y_max, far)


@dataclass(frozen=True)
class EvalRange:
    """``all_m``: the range of every class that ``by_class`` does not name. A class with the same range as all is not kept, so equal ranges are equal.
    ``grid`` None: not known, labels are then cut by the distance only."""

    all_m: float
    by_class: Mapping[str, float] = field(default_factory=dict)
    grid: Grid | None = None

    def __post_init__(self) -> None:
        base = _metres(self.all_m, OPTION)
        own = {str(c): _metres(v, f"{OPTION} {c}") for c, v in sorted(self.by_class.items())}
        object.__setattr__(self, "all_m", base)
        object.__setattr__(self, "by_class", {c: v for c, v in own.items() if v != base})

    @classmethod
    def parse(cls, items: Sequence[str], grid: Grid | None = None) -> EvalRange | None:
        """From the values of ``--evaluation-range``: one number for all classes, and CLASS=METRES for each that differs. None: nothing given."""
        base: str | None = None
        own: dict[str, float] = {}
        for text in items:
            name, sep, raw = text.rpartition("=")
            if sep and name.strip():
                own[name.strip()] = _metres(raw.strip(), f"{OPTION} {name.strip()}")
            elif sep or base is not None:
                raise UsageError(f"{OPTION}: give one number for all classes, and CLASS=METRES for each class that differs")
            else:
                base = text.strip()
        if base is None:
            if own:
                raise UsageError(f"{OPTION}: the number for all other classes is missing, for example {OPTION} 100 {OPTION} {next(iter(own))}={next(iter(own.values())):g}")
            return None
        return cls(_metres(base, OPTION), own, grid)

    @classmethod
    def from_doc(cls, doc: Any) -> EvalRange | None:
        """From a manifest or catalog entry; None: it says nothing. A damaged one is refused, never read as "unknown"."""
        if doc is None:
            return None
        if not isinstance(doc, Mapping) or not isinstance(doc.get("by_class", {}), Mapping):
            raise UsageError(f"the evaluation range in the store cannot be read. {FIX}")
        return cls(doc.get("all_m"), doc.get("by_class", {}), Grid.from_doc(doc.get("grid")))  # type: ignore[arg-type]  # checked by __post_init__

    def doc(self) -> dict[str, Any]:
        return {"all_m": self.all_m, "by_class": dict(self.by_class), **({} if self.grid is None else {"grid": self.grid.doc()})}

    @property
    def far(self) -> float:
        return max([self.all_m, *self.by_class.values()])

    def words(self) -> str:
        """``100 m (Pedestrian 60 m), 48 m to each side``; a side of the grid beyond the range changes nothing and is not named."""
        own = ", ".join(f"{c} {v:g} m" for c, v in self.by_class.items())
        text = f"{self.all_m:g} m" + (f" ({own})" if own else "")
        far, sides = self.far, _within(self.grid, self.far)
        if sides[:2] != (-far, far) and self.grid is not None:
            text += f", x {self.grid.x_min:g} to {self.grid.x_max:g} m"
        if sides[2:] != (-far, far) and self.grid is not None:
            text += f", {self.grid.y_max:g} m to each side" if self.grid.y_min == -self.grid.y_max else f", y {self.grid.y_min:g} to {self.grid.y_max:g} m"
        return text

    @property
    def grid_matters(self) -> bool:
        """Whether a side of the grid lies nearer than the range."""
        return _within(self.grid, self.far) != _within(None, self.far)

    def _cuts(self) -> tuple[Any, ...]:
        return self.all_m, dict(self.by_class), _within(self.grid, self.far), self.grid_matters and self.grid is not None and self.grid.boxes

    def agrees(self, other: EvalRange | None) -> bool:
        """Whether both let the same labels and boxes in (grids can differ where the range already ends)."""
        return other is not None and self._cuts() == other._cuts()

    def unknown_classes(self, classes: Sequence[str] | None) -> list[str]:
        """Classes with a range of their own that the model does not have (a typing mistake would else change nothing). ``classes`` None: not known."""
        return [] if classes is None else [c for c in self.by_class if c not in set(classes)]

    def of(self, name: str | None, parents: Mapping[str, str] | None = None) -> float:
        """The range of one class. A class without a range of its own has that of its parent, when ``parents`` (class -> parent) knows it."""
        if name is None:
            return self.all_m
        return self.by_class.get(name, self.by_class.get((parents or {}).get(name, name), self.all_m))

    def inside(self, x_m: np.ndarray, y_m: np.ndarray, classes: np.ndarray, parents: Mapping[str, str] | None = None, *, boxes: bool = False) -> np.ndarray:
        """Which labels count, or with ``boxes`` which boxes of the model: those are not cut by the grid (see :class:`Grid`)."""
        names = classes.tolist()
        limits = {c: self.of(c, parents) for c in set(names)}
        near = np.hypot(x_m, y_m) < np.array([limits[c] for c in names], dtype=np.float64)
        return near if self.grid is None or (boxes and not self.grid.boxes) else near & self.grid.inside(x_m, y_m)

    def arguments(self) -> list[str]:
        """The arguments of ``match`` that give this range again."""
        out = [a for v in (_short(self.all_m), *(f"{c}={_short(v)}" for c, v in self.by_class.items())) for a in (OPTION, v)]
        if self.grid is not None:
            out += [GRID_OPTION, *map(_short, self.grid.sides()), *([GRID_BOXES_OPTION] if self.grid.boxes else [])]
        return out


def common(ranges: Sequence[EvalRange | None]) -> EvalRange | None:
    """What lies inside ALL of these ranges: the smallest one of every class, and the common part of the grids. What is not known does not narrow the others.

    Different grids cut the boxes too: a right box of the wider model on a label only it was asked for would else become a false box, and the comparison
    would be against the wider model."""
    known = [r for r in ranges if r is not None]
    if not known:
        return None
    both = EvalRange(min(r.all_m for r in known), {c: min(r.by_class.get(c, r.all_m) for r in known) for c in sorted({c for r in known for c in r.by_class})})
    far = both.far
    sides = [_within(None if r is None else r.grid, far) for r in ranges]
    x_min, y_min = (max(s[i] for s in sides) for i in (0, 2))
    x_max, y_max = (min(s[i] for s in sides) for i in (1, 3))
    if (x_min, x_max, y_min, y_max) == _within(None, far):
        return both
    if x_min >= x_max or y_min >= y_max:
        raise UsageError(f"the grids of the {'two' if len(ranges) == 2 else len(ranges)} runs have no common part, so there is nothing to compare")
    return replace(both, grid=Grid(x_min, x_max, y_min, y_max, boxes=any(s != sides[0] for s in sides)))
