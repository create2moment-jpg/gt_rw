"""The matcher port (design/MATCHING.md): who belongs to whom, nothing else.

A matcher gets the boxes of ONE frame and returns pairs. Everything else (hit, miss, false, below_score, ignored,
not_supported, the errors, keys, storage) is decided once for all matchers by ``classify`` and the run code, so that
matchers differ only in who belongs to whom.

Rules for a matcher (checked by ``contract.check_matcher``, which any package can import):

1. Same input, same pairs. Ties are broken in a documented way: highest score first, equal scores by smaller x, then
   smaller y, then smaller ``row``; equal distances go to the label with the smaller ``row``.
2. It never filters by range, score or class on its own: that is the rule's job (``MatchRule``), so that it is visible.
3. A new ``version`` for every change of behaviour.
4. It does not change its input and keeps no state between calls.

Units: metres and degrees, car coordinates (x forward, y left). Arrays have one entry per box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

_F = np.float64
_I = np.int64


def _empty_i() -> np.ndarray:
    return np.zeros(0, dtype=_I)


def _empty_f() -> np.ndarray:
    return np.zeros(0, dtype=_F)


@dataclass(frozen=True)
class Boxes:
    """Boxes of one frame as numpy columns. ``class_id`` is an integer made by the caller (same class = same id).
    ``score`` is NaN for labels. ``ignore`` marks ignore regions (only labels have them). ``row`` is the row number in
    the caller's table: the matcher answers in rows, never in positions."""

    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    length_m: np.ndarray
    width_m: np.ndarray
    height_m: np.ndarray
    yaw_deg: np.ndarray
    class_id: np.ndarray
    score: np.ndarray
    ignore: np.ndarray
    row: np.ndarray

    @property
    def n(self) -> int:
        return int(self.x_m.shape[0])

    @staticmethod
    def make(x, y, *, z=None, length=None, width=None, height=None, yaw_deg=None, class_id=None, score=None,
             ignore=None, row=None) -> Boxes:
        """Build from plain sequences; missing columns get neutral values (zeros, class 0, no score, no ignore)."""
        xa = np.asarray(x, dtype=_F)
        n = xa.shape[0]

        def f(v, default=0.0):
            return np.full(n, default, dtype=_F) if v is None else np.asarray(v, dtype=_F)

        return Boxes(xa, np.asarray(y, dtype=_F), f(z), f(length, 4.0), f(width, 2.0), f(height, 1.5), f(yaw_deg),
                     np.zeros(n, dtype=_I) if class_id is None else np.asarray(class_id, dtype=_I),
                     f(score, np.nan), np.zeros(n, dtype=bool) if ignore is None else np.asarray(ignore, dtype=bool),
                     np.arange(n, dtype=_I) if row is None else np.asarray(row, dtype=_I))

    def take(self, idx: np.ndarray) -> Boxes:
        return Boxes(*(getattr(self, name)[idx] for name in _COLUMNS))


_COLUMNS = ("x_m", "y_m", "z_m", "length_m", "width_m", "height_m", "yaw_deg", "class_id", "score", "ignore", "row")


@dataclass(frozen=True)
class MatchRule:
    """What the matcher may decide with: the distance limit and whether classes must be equal. The score limit is NOT
    here: the core matches once at the lowest score stored and applies the limit afterwards (IMPROVEMENTS.md B)."""

    distance_m: float = 2.0
    same_class: bool = True


@dataclass(frozen=True)
class Pairs:
    """``label_row[i]`` belongs to ``prediction_row[i]`` with ``distance_m[i]`` (smaller is closer). Every row appears at
    most once on each side. ``absorbed``: prediction rows taken by an ignore region (not paired). Order: as the pairs
    were made."""

    label_row: np.ndarray = field(default_factory=_empty_i)
    prediction_row: np.ndarray = field(default_factory=_empty_i)
    distance_m: np.ndarray = field(default_factory=_empty_f)
    absorbed: np.ndarray = field(default_factory=_empty_i)

    @property
    def n(self) -> int:
        return int(self.label_row.shape[0])

    def as_set(self) -> set[tuple[int, int]]:
        return set(zip(self.label_row.tolist(), self.prediction_row.tolist(), strict=True))


class Matcher(Protocol):
    name: str
    version: str

    def match(self, labels: Boxes, predictions: Boxes, rule: MatchRule) -> Pairs: ...


def tie_order(predictions: Boxes) -> np.ndarray:
    """Positions of the predictions in matching order: highest score first, then smaller x, smaller y, smaller row."""
    return np.lexsort((predictions.row, predictions.y_m, predictions.x_m, -predictions.score))


__all__ = ["Boxes", "MatchRule", "Matcher", "Pairs", "tie_order"]
