"""Radar unit numbers (not a fact group)."""

from __future__ import annotations

import numpy as np


def whole_ids(sensor_id: np.ndarray) -> list[int | None]:
    """The radar number of each point as an integer; None when the reader gives none. Any other number is refused: rounding
    could join two radars."""
    known = np.isfinite(sensor_id)
    if np.any(sensor_id[known] != np.round(sensor_id[known])):
        raise ValueError("radar sensor_id must be whole numbers")
    return [int(v) if ok else None for v, ok in zip(sensor_id.tolist(), known.tolist(), strict=True)]
