"""Ego path and driving corridor of the AEB surrogate. Python stdlib only.

Frame: current ego frame, x forward, y left, origin on the rear axle (the ego path is the rear-axle track). The ego moves
with constant speed v and constant yaw rate w (documented simplification: no braking inside the horizon): a straight line
when |w| < ``corridor.yaw_rate_straight_rad_s`` (or ``corridor.path = "straight"``), else a circle of radius R = v / w
(R > 0 = left turn) with the centre at (0, R).

Corridor, two kinds:
- path corridor (default): the points whose lateral offset d from the ego path satisfies
  |d| <= ego.width / 2 + corridor.margin_m + (half extent of the object across the path), s > 0, s <= max_range;
- fixed corridor (``corridor.half_width_m > 0``, the evaluator's ``in_driving_corridor``): |y| <= half_width, x > 0,
  centre distance <= max_range, |box yaw| <= max_object_yaw_deg (evil/src/evil/components/datasets/loaders/numpyLoader.py:
  80-111, unused today, F-161).

Units: m, s, rad.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .params import CorridorCfg, EgoCfg


@dataclass(frozen=True)
class EgoPath:
    kind: str                  # straight | arc
    speed_m_s: float
    yaw_rate_rad_s: float      # 0.0 for straight
    radius_m: float            # signed, math.inf for straight


def make_path(speed_m_s: float, yaw_rate_rad_s: float, cfg: CorridorCfg) -> EgoPath:
    speed = max(0.0, float(speed_m_s))
    if cfg.path == "straight" or cfg.half_width_m > 0.0 or abs(yaw_rate_rad_s) < cfg.yaw_rate_straight_rad_s \
            or speed < 0.1:
        return EgoPath("straight", speed, 0.0, math.inf)
    return EgoPath("arc", speed, float(yaw_rate_rad_s), speed / yaw_rate_rad_s)


def pose_at(path: EgoPath, t_s: float) -> tuple[float, float, float]:
    """Rear-axle pose (x, y, heading) of the ego at time t on the path."""
    if path.kind == "straight":
        return path.speed_m_s * t_s, 0.0, 0.0
    w, r = path.yaw_rate_rad_s, path.radius_m
    return r * math.sin(w * t_s), r * (1.0 - math.cos(w * t_s)), w * t_s


def frenet(path: EgoPath, x: float, y: float) -> tuple[float, float]:
    """(s, d): arc length along the path to the point's foot and the signed lateral offset (left positive)."""
    if path.kind == "straight":
        return x, y
    r = path.radius_m
    sign = 1.0 if r > 0 else -1.0
    rr = abs(r)
    yy = y * sign                                   # mirror a right turn onto a left turn
    dist = math.hypot(x, yy - rr)
    ang = math.atan2(x, rr - yy)
    return rr * ang, sign * (rr - dist)


def half_width(cfg: CorridorCfg, ego: EgoCfg) -> float:
    return cfg.half_width_m if cfg.half_width_m > 0.0 else ego.width_m / 2.0 + cfg.margin_m


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def lateral_extent(length_m: float, width_m: float, rel_yaw: float) -> float:
    """Half extent of a box across the path direction, given its yaw relative to the path heading."""
    return 0.5 * (abs(length_m * math.sin(rel_yaw)) + abs(width_m * math.cos(rel_yaw)))


def in_corridor(path: EgoPath, cfg: CorridorCfg, ego: EgoCfg, x: float, y: float, yaw: float,
                length_m: float = 0.0, width_m: float = 0.0) -> bool:
    """True when the box centre (x, y) with yaw ``yaw`` (current ego frame) is in the corridor (see the module doc)."""
    if cfg.half_width_m > 0.0:
        if abs(y) > cfg.half_width_m or x <= 0.0 or math.hypot(x, y) > cfg.max_range_m:
            return False
        return not (cfg.max_object_yaw_deg > 0.0 and abs(math.degrees(_wrap(yaw))) > cfg.max_object_yaw_deg)
    s, d = frenet(path, x, y)
    if s <= 0.0 or s > cfg.max_range_m:
        return False
    psi = 0.0 if path.kind == "straight" else path.yaw_rate_rad_s * s / max(path.speed_m_s, 1e-6)
    return abs(d) <= half_width(cfg, ego) + lateral_extent(length_m, width_m, _wrap(yaw - psi))


def polygon(path: EgoPath, cfg: CorridorCfg, ego: EgoCfg, length_m: float | None = None,
            n: int = 24) -> list[list[float]]:
    """Closed outline [[x, y], ...] of the corridor for a BEV overlay (left boundary forwards, right boundary back)."""
    hw = half_width(cfg, ego)
    reach = min(cfg.max_range_m, length_m if length_m is not None else cfg.max_range_m)
    left, right = [], []
    for k in range(n + 1):
        s = reach * k / n
        if path.kind == "straight":
            cx, cy, psi = s, 0.0, 0.0
        else:
            r = path.radius_m
            ang = s / abs(r)
            sign = 1.0 if r > 0 else -1.0
            cx, cy, psi = abs(r) * math.sin(ang), sign * abs(r) * (1.0 - math.cos(ang)), sign * ang
        nx, ny = -math.sin(psi), math.cos(psi)
        left.append([round(cx + hw * nx, 3), round(cy + hw * ny, 3)])
        right.append([round(cx - hw * nx, 3), round(cy - hw * ny, 3)])
    return left + right[::-1]
