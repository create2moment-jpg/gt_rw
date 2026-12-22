"""Which boxes of different models mean the same thing (RESULT_LAYERS.md, section 3). Stdlib only.

The rule of ``matching.match_frame`` (highest score first, nearest free partner of the same class, strictly nearer than the limit, equal
distances keep the earlier one), with clusters in the place of labels: a box joins the nearest cluster that has no box of its own layer, else it
opens one. A cluster stays where its first, best scored box is, so no model is the reference and the order of the layers decides only between
equal scores. It is a loop of its own because clusters appear while boxes are placed; a grid of cells of the size of the limit keeps it linear.
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def clusters(frame: Sequence[int], cls: Sequence[str], score: Sequence[float], x: Sequence[float], y: Sequence[float],
             layer: Sequence[int], distance_m: float) -> list[int]:
    """The cluster number of every box, counted through the recording from 0. The columns are aligned; ``layer`` is the number of the layer."""
    if not distance_m > 0:
        raise ValueError("the match distance must be above 0")
    out = [-1] * len(frame)
    order = sorted(range(len(frame)), key=lambda i: (frame[i], -score[i], layer[i], i))
    cells: dict[tuple[str, int, int], list[tuple[float, float, int]]] = {}
    members: list[set[int]] = []
    at = None
    for i in order:
        if frame[i] != at:
            at = frame[i]
            cells = {}
        bx, by, c, who = x[i], y[i], cls[i], layer[i]
        cx, cy = math.floor(bx / distance_m), math.floor(by / distance_m)
        best, pick = distance_m, -1
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for px, py, k in cells.get((c, gx, gy), ()):
                    d = math.hypot(px - bx, py - by)
                    if (d < best or (d == best and k < pick)) and who not in members[k]:
                        best, pick = d, k
        if pick < 0:
            pick = len(members)
            members.append(set())
            cells.setdefault((c, cx, cy), []).append((bx, by, pick))
        members[pick].add(who)
        out[i] = pick
    return out
