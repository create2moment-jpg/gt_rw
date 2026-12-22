"""Records of the run side: what a prediction reader returns, and the limits of a run.

Units: metres, degrees, seconds, nanoseconds; car coordinates (x forward, y left, z up) at the time of the prediction.
Unknown is NaN in a real column and False in the ``has_*`` mask next to an integer column, never 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

LIMIT_NAMES = ("score_min", "max_boxes", "range_x_min_m", "range_x_max_m", "range_y_min_m", "range_y_max_m")


@dataclass(frozen=True)
class RunLimits:
    """What the model delivers at most: the lowest score stored, the most boxes per frame and the supported range.
    ``None`` = unknown; it is shown in every answer and can be given with ``add-run --limit``."""

    score_min: float | None = None
    max_boxes: int | None = None
    range_x_min_m: float | None = None
    range_x_max_m: float | None = None
    range_y_min_m: float | None = None
    range_y_max_m: float | None = None
    classes: tuple[str, ...] | None = None  # classes the model can predict (module names); None = unknown

    def known(self) -> dict[str, Any]:
        return {k: v for k, v in self.as_dict().items() if v is not None}

    def as_dict(self) -> dict[str, Any]:
        return {**{n: getattr(self, n) for n in LIMIT_NAMES}, "classes": None if self.classes is None else list(self.classes)}

    def unknown(self) -> list[str]:
        return [n for n in (*LIMIT_NAMES, "classes") if getattr(self, n) is None]

    def with_given(self, given: dict[str, float], source: dict[str, str] | None = None) -> RunLimits:
        """Fill the unknown limits from ``--limit``. A given value that contradicts a known one is refused."""
        from sensor_state.core.errors import UsageError

        fields: dict[str, Any] = {}
        for name, value in given.items():
            if name not in LIMIT_NAMES:
                raise UsageError(f"unknown limit '{name}'; choose from {', '.join(LIMIT_NAMES)}")
            if not math.isfinite(value):
                raise UsageError(f"limit {name} must be a finite number")
            have = getattr(self, name)
            if have is not None and not math.isclose(float(have), float(value), rel_tol=1e-9, abs_tol=1e-12):
                raise UsageError(f"--limit {name}={value:g} contradicts what the source says ({have:g}); "
                                 "--limit only fills a limit the source does not know")
            fields[name] = int(value) if name == "max_boxes" else float(value)
        return RunLimits(**{**{n: getattr(self, n) for n in (*LIMIT_NAMES, "classes")}, **fields})


@dataclass(frozen=True)
class SourceInfo:
    """What a prediction reader says about itself and the run: written to the run entry."""

    reader: str
    reader_version: str
    source_kind: str  # project_parquet, synthetic, ...
    limits: RunLimits = field(default_factory=RunLimits)
    settings: dict[str, Any] = field(default_factory=dict)  # everything that changes the rows (class map, ...)
    model: dict[str, Any] = field(default_factory=dict)  # facts the source knows about the model (never invented)
    notes: tuple[str, ...] = ()  # things the user should know (shown, never silent)


@dataclass(frozen=True)
class PredictionFrames:
    """The frames the model evaluated, in time order, EMPTY ONES INCLUDED (a labelled frame the model did not evaluate is
    not a miss; one it evaluated without a box is)."""

    time_ns: np.ndarray  # int64, camera time of the model output
    number: np.ndarray  # int64, the model's own frame number

    @property
    def n(self) -> int:
        return int(self.time_ns.shape[0])


@dataclass(frozen=True)
class PredictionBoxes:
    """All boxes of one recording as columns. ``frame_index`` points into :class:`PredictionFrames`."""

    frame_index: np.ndarray  # int64
    score: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    length_m: np.ndarray
    width_m: np.ndarray
    height_m: np.ndarray
    yaw_deg: np.ndarray  # NaN = unknown
    vx_m_s: np.ndarray  # NaN = unknown
    vy_m_s: np.ndarray
    track_id: np.ndarray  # int64; valid only where ``has_track``
    has_track: np.ndarray  # bool
    pred_class: np.ndarray  # object array of str, module class
    source_class: np.ndarray  # object array of str, as the source named it

    @property
    def n(self) -> int:
        return int(self.score.shape[0])


def empty_boxes() -> PredictionBoxes:
    f, i, b, o = (np.zeros(0, dtype=t) for t in (np.float64, np.int64, bool, object))
    return PredictionBoxes(i, f, f, f, f, f, f, f, f, f, f, i, b, o, o)
