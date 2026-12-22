"""The path the car really drove, and where an object stands against it (not a fact group).

Everything is in world x/y, metres. The path is the polyline of the ego positions of the whole recording (past and
future). It is an estimate base for lane questions, not a map: no extrapolation beyond either end.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Path:
    pts: np.ndarray  # (m, 2) kept points
    s: np.ndarray  # (m,) arc length of each kept point


@dataclass(frozen=True)
class Projection:
    offset_m: float  # sideways distance to the path, left positive
    direction_rad: float  # direction of the path at the projected point


def make_path(points: list[np.ndarray], min_step_m: float, min_length_m: float) -> tuple[Path | None, list[float]]:
    """Polyline of ``points`` (ego positions in time order) without near-duplicates. Returns the path (None when it is
    shorter than ``min_length_m``: ego hardly moved) and, for each input point, the arc length of the last kept point."""
    kept = [points[0]]
    s = [0.0]
    arc: list[float] = []
    for p in points:
        step = float(np.hypot(*(p - kept[-1])))
        if step >= min_step_m:
            kept.append(p)
            s.append(s[-1] + step)
        arc.append(s[-1])
    if s[-1] < min_length_m or len(kept) < 2:
        return None, arc
    return Path(np.asarray(kept), np.asarray(s)), arc


def project(path: Path, p: np.ndarray, s_ref: float, ambiguity_m: float) -> Projection | None:
    """Project ``p`` onto the path. Candidates are the segments whose perpendicular foot lies inside the segment and
    whose distance is at most ``ambiguity_m`` more than the nearest point of the whole path. Among them the one whose
    arc length is closest to ``s_ref``, the arc length of ego's own position at that frame, wins: so when the path
    crosses or comes near itself (loop, U-turn) the part that continues from where ego is wins over a part that is only
    nearer in space. Without a candidate the nearest point of the path is used (corner wedges); None when that is an end
    of the path and the projection lies beyond it (no extrapolation)."""
    a = path.pts[:-1]
    d = path.pts[1:] - a
    seg = np.hypot(d[:, 0], d[:, 1])
    t_raw = ((p - a) * d).sum(axis=1) / seg**2
    t = np.clip(t_raw, 0.0, 1.0)
    q = a + t[:, None] * d
    dist = np.hypot(*(p - q).T)
    cand = np.flatnonzero((t_raw >= 0.0) & (t_raw <= 1.0) & (dist <= dist.min() + ambiguity_m))
    if cand.size:
        i = int(cand[np.lexsort((dist[cand], np.abs(path.s[cand] + t[cand] * seg[cand] - s_ref)))[0]])
    else:
        i = int(np.argmin(dist))
        if (i == 0 and t_raw[i] < 0.0) or (i == len(seg) - 1 and t_raw[i] > 1.0):
            return None
    side = d[i, 0] * (p[1] - q[i, 1]) - d[i, 1] * (p[0] - q[i, 0])
    return Projection(math.copysign(float(dist[i]), side) if dist[i] > 0 else 0.0, math.atan2(d[i, 1], d[i, 0]))


def lane_of(offset_m: float, lane_width_m: float) -> int:
    """Nearest lane index: 0 is the ego lane (|offset| <= half a lane width), 1 left, -1 right, ..."""
    n = math.ceil(abs(offset_m) / lane_width_m - 0.5)
    return n if offset_m >= 0 else -n


def lane_state(offset_m: float, lane_width_m: float, hysteresis_m: float) -> str | None:
    """'ego', 'neighbour' (next lane), 'other', or None inside the dead band around a lane line (state unchanged)."""
    a, half = abs(offset_m), lane_width_m / 2
    if a < half - hysteresis_m:
        return "ego"
    if half + hysteresis_m < a <= half + lane_width_m - hysteresis_m:
        return "neighbour"
    if a > half + lane_width_m + hysteresis_m:
        return "other"
    return None


def entered_ego_lane(offsets: list[float | None], times_s: list[float], lane_width_m: float,
                     hysteresis_m: float) -> list[tuple[bool, float | None] | None]:
    """For one track in time order: per frame (entered, seconds since the entry), or None when the offset is unknown.
    Entered = the object is in the ego lane now and its last lane before was the next lane (not 'other', not
    from the start). Without an entry the answer is (False, None): it does not apply."""
    out: list[tuple[bool, float | None] | None] = []
    state: str | None = None
    entry_s: float | None = None
    for off, t in zip(offsets, times_s, strict=True):
        if off is None:
            out.append(None)
            continue
        new = lane_state(off, lane_width_m, hysteresis_m)
        if new is not None and new != state:
            entry_s = t if (new == "ego" and state == "neighbour") else None
            state = new
        out.append((entry_s is not None and state == "ego", None if entry_s is None or state != "ego" else t - entry_s))
    return out
