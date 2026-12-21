"""Small numpy helpers for boxes (not a fact group)."""

from __future__ import annotations

import math

import numpy as np


def box_coordinates(x: np.ndarray, y: np.ndarray, cx: float, cy: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Points in the box's own axes: u along its length, v across (both from the centre)."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = x - cx, y - cy
    return c * dx + s * dy, -s * dx + c * dy


def box_corners_xy(cx: float, cy: float, length: float, width: float, yaw: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (cx + c * a * length / 2 - s * b * width / 2, cy + s * a * length / 2 + c * b * width / 2)
        for a in (-1, 1)
        for b in (-1, 1)
    ]
