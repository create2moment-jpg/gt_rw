"""Constant-velocity / CTRV prediction and the circle-overlap time to collision of the AEB surrogate. Python stdlib only.

The maths mirrors the reference's collision scorer (read-only, no import; all of it is torch there). HM = the planner
package of the reference scorer, file and line references per item in integrations/gtwb_integ_ref/SOURCES.md (S2):
- TTC = time of the FIRST colliding timestep, "no collision" is the sentinel 999 s: HM/trajectory_scoring/collision/
  scoring.py:176-204 (here: ``None``);
- two circles overlap when the centre distance is < r_ego + r_actor + safety_margin: HM/trajectory_scoring/collision/
  detection.py:386-425 (``_check_bucket_circle_overlap``); safety_margin 0.2 m: HM/config.py:84;
- the "centre in front of the ego" test (dot > 0) is detection.py:361-383 (``_check_center_in_front``); the reference scorer
  calls it with ``filter_not_in_front=False`` (scoring.py:129), i.e. it does NOT filter there: see "Deliberate deviations";
- a vehicle is several overlapping circles along its length, a pedestrian one circle: HM/trajectory_scoring/collision/
  geometry.py:39-74 (coverage, ego count with a minimum of 3), 82-109 (actor count: ``ceil(spread / step) + 1`` clamped,
  1 when length <= width), 115-190 (circle centres, ego shifted from the rear axle to the vehicle centre by 1.3 m);
- ego 4.7 x 2.0 m: HM/ego_geometry.py:22-23, rear axle to centre 1.3 m: :45;
- diagnostic lead TTC = gap / closing speed along the line of sight, only when closing > 1e-3: treebased_planning/plai/
  metrics/actors/_preprocessing.py:723-733 (``ttc_long_s``).

Forward AEB only: an object whose centre is behind the ego rear axle gets no TTC.

Deliberate deviations from the reference (also listed in features/aeb_simulator.md):
1. The in-front filter IS applied (a forward AEB cannot brake for what is beside or behind it), where the reference scorer runs with
   ``filter_not_in_front=False`` (HM/trajectory_scoring/collision/scoring.py:129).
2. A pedestrian is one circle of radius ``max(length, width) / 2``; the reference uses ``width / 2`` (detection.py:410). For a
   pedestrian box the two differ when a tracker reports a non-square footprint; the larger radius is the more conservative choice.

Frame and units: the ego frame of the current frame is treated as inertial for the horizon. Object velocities are over
ground in these axes, the ego follows :class:`corridor.EgoPath` (constant speed and yaw rate). Positions m, yaw rad,
speeds m/s, times s. Deviation from the reference: the ego path comes from the measured speed / yaw rate, not from a
planned trajectory, and the CTRV option integrates the object's own yaw rate (a track-history estimate).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import corridor as C
from .model import AebObject, EgoState
from .params import EgoCfg, Params, PredictCfg


@dataclass(frozen=True)
class Prediction:
    ttc_s: float | None            # first colliding step (k * dt_s); None = no collision within the horizon
    t_enter_s: float | None        # first predicted time the object centre is in the corridor
    ttc_long_s: float | None       # diagnostic: reference-style gap / closing speed (centre distance), None if not closing
    closing_m_s: float             # speed of approach along the line of sight now (> 0 closing)
    range_m: float                 # centre distance now


def circle_count(length: float, width: float, cfg: PredictCfg, ego: bool, target_overlap: float | None = None) -> int:
    """geometry.py:39-109: 1 when length <= width, else ceil((l - w) / (w * (1 - overlap))) + 1 clamped to [min, max]
    (the ego count has no max but the same minimum, geometry.py:59-74)."""
    ov = cfg.target_overlap_ratio if target_overlap is None else target_overlap
    if length <= width or width <= 0.0:
        return 1 if width > 0.0 else max(1, cfg.min_circles)
    step = max(width * (1.0 - ov), 1e-6)
    n = math.ceil((length - width) / step) + 1
    n = max(cfg.min_circles, n)
    return n if ego else min(cfg.max_circles, n)


def circle_offsets(length: float, width: float, n: int) -> list[float]:
    """Centres along the long axis, evenly spaced over (length - width) (geometry.py:115-190); [0] for one circle."""
    if n <= 1:
        return [0.0]
    half = max(length - width, 0.0) / 2.0 if width > 0.0 else 0.45 * length
    return [-half + 2.0 * half * i / (n - 1) for i in range(n)]


def ego_circles(ego: EgoCfg, cfg: PredictCfg) -> tuple[list[float], float, float]:
    """(offsets from the ego centre along the heading, circle radius, rear-axle-to-centre shift)."""
    n = circle_count(ego.length_m, ego.width_m, cfg, ego=True)   # geometry.py:250-253: the config ratio and minimum
    return circle_offsets(ego.length_m, ego.width_m, n), ego.width_m / 2.0, ego.rear_axle_to_front_m - ego.length_m / 2.0


def object_state_at(o: AebObject, t: float, model: str) -> tuple[float, float, float]:
    """Centre and yaw at time t: constant velocity, or CTRV when the model says so and a yaw rate is known."""
    w = o.yaw_rate_rad_s
    if model == "ctrv" and w is not None and abs(w) > 1e-3:
        v = math.hypot(o.vx_m_s, o.vy_m_s)
        th = math.atan2(o.vy_m_s, o.vx_m_s)
        return (o.x_m + v / w * (math.sin(th + w * t) - math.sin(th)),
                o.y_m + v / w * (math.cos(th) - math.cos(th + w * t)), o.yaw_rad + w * t)
    return o.x_m + o.vx_m_s * t, o.y_m + o.vy_m_s * t, o.yaw_rad


def closing_speed(o: AebObject, ego: EgoState) -> tuple[float, float]:
    """(closing speed along the line of sight, range): (ego velocity - object velocity) . unit(ego -> object centre)."""
    rng = math.hypot(o.x_m, o.y_m)
    if rng < 1e-6:
        return 0.0, 0.0
    ux, uy = o.x_m / rng, o.y_m / rng
    return (ego.vx_m_s - o.vx_m_s) * ux + (ego.vy_m_s - o.vy_m_s) * uy, rng


def corridor_reach(p: Params, o: AebObject) -> float:
    """Upper bound of the distance from the ego origin at which a box centre can still be in the corridor (see corridor.in_corridor):
    the corridor's range plus, on the curved branch, its half width plus the box's own lateral extent (<= its diagonal)."""
    cfg = p.corridor
    if cfg.half_width_m > 0.0:
        return cfg.max_range_m
    return cfg.max_range_m + C.half_width(cfg, p.ego) + math.hypot(o.length_m, o.width_m)


def predict_object(o: AebObject, kind: str, ego: EgoState, path: C.EgoPath, p: Params) -> Prediction:
    """Time to collision of one object with the ego along ``path`` (see the module doc for the reference rules)."""
    closing, rng = closing_speed(o, ego)
    ttc_long = rng / closing if closing > 1e-3 and o.x_m > 0.0 else None
    pc = p.predict
    e_off, e_r, shift = ego_circles(p.ego, pc)
    if kind == "pedestrian" or o.length_m <= o.width_m:
        n_a = 1
        a_r = max(o.length_m, o.width_m) / 2.0 if kind == "pedestrian" else o.width_m / 2.0
    else:
        n_a = circle_count(o.length_m, o.width_m, pc, ego=False)
        a_r = o.width_m / 2.0
    a_off = circle_offsets(o.length_m, o.width_m, n_a)
    thr = e_r + a_r + pc.safety_margin_m
    # bounding test: centres further apart than this cannot overlap
    far = thr + max(abs(e_off[0]), abs(e_off[-1])) + max(abs(a_off[0]), abs(a_off[-1]))
    steps = round(pc.horizon_s / pc.dt_s)
    t_enter: float | None = None
    if o.x_m <= 0.0:                      # forward AEB: an object whose centre is behind the rear axle is never a target
        return Prediction(None, None, None, closing, rng)
    # Cheap exact skip (same result as the loop): the object centre moves at most v_obj * t from where it is now (also on a CTRV arc),
    # the ego at most v_ego * t. If it stays beyond the corridor's reach of the origin AND beyond the collision distance of the ego
    # centre for the whole horizon, neither a collision nor a corridor entry can happen.
    t_max = steps * pc.dt_s
    v_obj = math.hypot(o.vx_m_s, o.vy_m_s)
    reach = corridor_reach(p, o)
    if rng - v_obj * t_max > reach + 1e-6 and rng - abs(shift) - (v_obj + path.speed_m_s) * t_max > far + 1e-6:
        return Prediction(None, None, ttc_long, closing, rng)
    for k in range(steps + 1):
        t = k * pc.dt_s
        ox, oy, oyaw = object_state_at(o, t, pc.model)
        ex, ey, epsi = C.pose_at(path, t)
        ecx, ecy = ex + shift * math.cos(epsi), ey + shift * math.sin(epsi)
        if t_enter is None and math.hypot(ox, oy) <= reach and C.in_corridor(path, p.corridor, p.ego, ox, oy, oyaw, o.length_m, o.width_m):
            t_enter = t
        dx, dy = ox - ecx, oy - ecy
        if dx * dx + dy * dy > far * far:
            continue
        if dx * math.cos(epsi) + dy * math.sin(epsi) <= 0.0:       # centre not in front of the ego (detection.py:361-383)
            continue
        ce, se, ca, sa = math.cos(epsi), math.sin(epsi), math.cos(oyaw), math.sin(oyaw)
        for eo in e_off:
            px, py = ecx + eo * ce, ecy + eo * se
            for ao in a_off:
                qx, qy = ox + ao * ca, oy + ao * sa
                if (px - qx) ** 2 + (py - qy) ** 2 < thr * thr:    # detection.py:386-425
                    return Prediction(round(t, 6), t_enter, ttc_long, closing, rng)
    return Prediction(None, t_enter, ttc_long, closing, rng)
