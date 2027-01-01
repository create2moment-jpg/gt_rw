"""Ignore areas: places where nobody labelled reliably (label rows of kind ``ignore``). What lies in one counts nowhere, whatever the rule, the distance
or the matcher (DR-48).

``OUT`` (every number of the tool): the pairs are made first. Then a label with its centre in an area counts nowhere, with the box it was paired with, and so
does a box without a label with its centre in an area. A box in an area that belongs to a label outside stays a hit.

The other modes only exist to check the numbers against the evaluation of the model's own project (``ap-check``). That one takes boxes or labels out BEFORE
the pairs are made, as its settings say: a match set made like this never answers for its run."""

from __future__ import annotations

import numpy as np

OUT = "out"
OFF, BOXES, LABELS, BOXES_AND_LABELS = "off", "boxes", "labels", "boxes_and_labels"  # as the project does it, by its two switches
MODES = (OUT, OFF, BOXES, LABELS, BOXES_AND_LABELS)
FIELD = "ignore_areas"  # of a match set; without it the set was made before areas were left out


def inside(x_m: np.ndarray, y_m: np.ndarray, area_x_m: np.ndarray, area_y_m: np.ndarray, length_m: np.ndarray, width_m: np.ndarray, yaw_deg: np.ndarray) -> np.ndarray:
    """For each point (n,): does it lie strictly inside any of the turned rectangles (m,), seen from above. The rule of the project; an unknown value is outside."""
    yaw = np.radians(yaw_deg)[None, :]
    dx, dy = x_m[:, None] - area_x_m[None, :], y_m[:, None] - area_y_m[None, :]
    along, across = np.cos(yaw) * dx + np.sin(yaw) * dy, np.cos(yaw) * dy - np.sin(yaw) * dx
    return ((np.abs(along) < length_m[None, :] / 2) & (np.abs(across) < width_m[None, :] / 2)).any(axis=1)


__all__ = ["BOXES", "BOXES_AND_LABELS", "FIELD", "LABELS", "MODES", "OFF", "OUT", "inside"]
