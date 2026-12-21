"""Ego motion of the what-if replay (``gtdebug.live/1``): the recorded relative motion of a frame and the documented
ego interventions on it. Stdlib only; shared by the synthetic engine (backend) and the model engine (GPU server).

Conventions (as the model, the reference ``RelativeEgoMotionData``, S8 in integrations/gtwb_integ_ref/SOURCES.md)::

    rel = curr_T_prev = inv(T_curr) · T_prev        4x4, maps points of the previous ego frame into the current one
    dt  = t_curr - t_prev                           seconds (relative_ego_pose_timestamps_s)

The fusion head propagates its memory with it (``fusion_head.py`` ``TemporalPrediction``)::

    points_curr = rel · p_last
    v_curr      = rel[:2, :2] · v_last
    predicted   = points_curr + v_curr · dt           (memory reference points of the current frame)

Points equal to (0, 0, 0) are fresh memory and are not compensated.

Ego interventions (the recorded ``rel`` = [Rot | t], yaw θ = atan2(Rot[1][0], Rot[0][0])):

    as_recorded       rel' = rel                                   (no-op)
    no_compensation   rel' = I                                     (memory not ego-compensated)
    scale k           rel' = [Rz((k-1)·θ)·Rot | k·t]               (k = 1 exactly the recording; roll/pitch kept)
    zero_yaw          rel' = [Rz(-θ)·Rot | t]                      (keep translation, drop the rotation)
    zero_translation  rel' = [Rot | 0]
    delta             rel' = P(Δx, Δy, Δz, Δyaw) · rel             (extra motion on top; the old ``ego_perturb``)
    dt_override       dt'  = dt_s  (or 1 / hz)                     (what the head sees as Δt for target motion)

The *ego displacement* shown to users is the inverse motion prev→curr in previous-frame axes:
``inv(rel)`` translation = how far the ego moved (forward x, left y), its yaw = the ego's heading change.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

IDENT = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
MODES = ("as_recorded", "no_compensation", "scale", "zero_yaw", "zero_translation", "delta")
MODE_DOC = {
    "as_recorded": "the recorded relative ego motion (no change)",
    "no_compensation": "curr<-prev = identity: the memory is not ego-motion compensated",
    "scale": "scale the translation and yaw angle of the recorded relative motion by k (1 = as recorded)",
    "zero_yaw": "keep the recorded translation, drop the rotation (yaw)",
    "zero_translation": "keep the recorded rotation, drop the translation",
    "delta": "extra motion on top of the recording: rel' = P(dx, dy, dz, dyaw) · rel (alias: ego_perturb)",
}
EPS_IDENT = 1e-9


def eye() -> list[list[float]]:
    return [list(r) for r in IDENT]


def as4(m: Any) -> list[list[float]]:
    """A 4x4 list of floats (accepts 3x4 / nested sequences)."""
    rows = [[float(v) for v in r[:4]] for r in list(m)[:4]]
    if len(rows) == 3:
        rows.append([0.0, 0.0, 0.0, 1.0])
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ValueError("pose must be 4x4 (or 3x4)")
    return rows


def valid_pose(m: Any) -> bool:
    try:
        rows = as4(m)
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(v) for r in rows for v in r)


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def inv_rigid(m: Sequence[Sequence[float]]) -> list[list[float]]:
    """[R t; 0 1]^-1 = [R^T, -R^T t; 0 1]."""
    r = [[m[j][i] for j in range(3)] for i in range(3)]
    t = [m[0][3], m[1][3], m[2][3]]
    ti = [-(r[i][0] * t[0] + r[i][1] * t[1] + r[i][2] * t[2]) for i in range(3)]
    return [r[0] + [ti[0]], r[1] + [ti[1]], r[2] + [ti[2]], [0.0, 0.0, 0.0, 1.0]]


def inv_affine(m: Sequence[Sequence[float]]) -> list[list[float]]:
    """Exact inverse of [A t; 0 1] for any invertible A (recorded poses are rounded, so A^T is only approximately
    the inverse)."""
    a = [[float(m[i][j]) for j in range(3)] for i in range(3)]
    c = [[a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3] - a[(i + 1) % 3][(j + 2) % 3] * a[(i + 2) % 3][(j + 1) % 3]
          for j in range(3)] for i in range(3)]
    det = sum(a[0][j] * c[0][j] for j in range(3))
    if abs(det) < 1e-12:
        return inv_rigid(m)
    ai = [[c[j][i] / det for j in range(3)] for i in range(3)]
    t = [float(m[0][3]), float(m[1][3]), float(m[2][3])]
    ti = [-(ai[i][0] * t[0] + ai[i][1] * t[1] + ai[i][2] * t[2]) for i in range(3)]
    return [ai[0] + [ti[0]], ai[1] + [ti[1]], ai[2] + [ti[2]], [0.0, 0.0, 0.0, 1.0]]


def rz(theta: float, t: Sequence[float] = (0.0, 0.0, 0.0)) -> list[list[float]]:
    c, s = math.cos(theta), math.sin(theta)
    t = list(t) + [0.0] * (3 - len(t))
    return [[c, -s, 0.0, float(t[0])], [s, c, 0.0, float(t[1])], [0.0, 0.0, 1.0, float(t[2])], [0.0, 0.0, 0.0, 1.0]]


def yaw_of(m: Sequence[Sequence[float]]) -> float:
    return math.atan2(m[1][0], m[0][0])


def is_identity(m: Sequence[Sequence[float]], eps: float = EPS_IDENT) -> bool:
    return all(abs(m[i][j] - IDENT[i][j]) <= eps for i in range(4) for j in range(4))


def relative(T_curr: Any, T_prev: Any) -> list[list[float]]:
    """curr_T_prev = inv(T_curr) · T_prev from two world_from_ego poses (relative_odometry_processor.py)."""
    return matmul(inv_rigid(as4(T_curr)), as4(T_prev))


def from_rates(vx: float, vy: float, yaw_rate: float, dt: float) -> list[list[float]]:
    """curr_T_prev from a constant ego velocity (current ego axes, m/s) and yaw rate (rad/s) over dt: the ego moves
    by the chord of the arc (heading at mid-interval) and turns by yaw_rate·dt."""
    dyaw = yaw_rate * dt
    c, s = math.cos(dyaw / 2.0), math.sin(dyaw / 2.0)
    # exact constant-turn arc: chord = arc · sin(dyaw/2) / (dyaw/2), along the mid-interval heading (previous axes)
    k = math.sin(dyaw / 2.0) / (dyaw / 2.0) if abs(dyaw) > 1e-12 else 1.0
    dx = (vx * c - vy * s) * dt * k
    dy = (vx * s + vy * c) * dt * k
    prev_T_curr = rz(dyaw, (dx, dy, 0.0))
    return inv_rigid(prev_T_curr)


# ------------------------------------------------------------------------------------------------ readout
def _r(x: float | None, d: int = 4):
    return None if x is None or not math.isfinite(x) else round(float(x), d)


def readout(rel: Any, dt: float | None, *, source: str, rates: dict | None = None,
            rates_source: str | None = None, first: bool = False) -> dict:
    """Human readout of one frame's relative ego motion.

    ``rel``/``dx, dy, dz, dyaw_deg``: curr<-prev (what the model receives). ``ego_*``: the ego's own motion prev->curr
    in previous-frame axes (forward x, left y). ``speed_mps``/``yaw_rate_dps``: from ``rates`` (e.g. frame.ego_motion)
    when given, else derived from ``rel`` / ``dt``."""
    m = as4(rel) if rel is not None else eye()
    inv = inv_rigid(m)
    dyaw = yaw_of(m)
    ego_yaw = yaw_of(inv)
    disp = math.hypot(inv[0][3], inv[1][3])
    good_dt = dt is not None and math.isfinite(dt) and dt > 1e-6
    if rates is not None:
        speed = math.hypot(float(rates.get("vx", 0.0)), float(rates.get("vy", 0.0)))
        yr = float(rates.get("yaw_rate", 0.0))
        rsrc = rates_source or "frame.ego_motion"
    else:
        speed = disp / dt if good_dt else None
        yr = ego_yaw / dt if good_dt else None
        rsrc = "derived from the relative pose and Δt"
    return {"rel": [[_r(v, 6) for v in row] for row in m], "dt_s": _r(dt, 6) if dt is not None else None,
            "hz": _r(1.0 / dt, 3) if good_dt else None,
            "dx": _r(m[0][3]), "dy": _r(m[1][3]), "dz": _r(m[2][3]), "dyaw_deg": _r(math.degrees(dyaw)),
            "ego_dx": _r(inv[0][3]), "ego_dy": _r(inv[1][3]), "ego_dyaw_deg": _r(math.degrees(ego_yaw)),
            "displacement_m": _r(disp), "speed_mps": _r(speed, 3) if speed is not None else None,
            "yaw_rate_dps": _r(math.degrees(yr), 3) if yr is not None else None,
            "identity": is_identity(m), "first": bool(first), "source": source, "rates_source": rsrc}


def strip_row(index: int, ro: dict) -> dict:
    """Compact per-frame row of the per-sequence ego strip."""
    return {"index": int(index), "dt_s": ro["dt_s"], "speed_mps": ro["speed_mps"], "yaw_rate_dps": ro["yaw_rate_dps"],
            "dyaw_deg": ro["ego_dyaw_deg"], "displacement_m": ro["displacement_m"], "identity": ro["identity"],
            "first": ro["first"]}


# ------------------------------------------------------------------------------------------------ interventions
def apply_mode(rel: Any, spec: dict | None) -> list[list[float]]:
    """rel' for one normalised ``ego_motion`` intervention (see the module docstring). Exact no-op for
    ``as_recorded`` and ``scale`` with k = 1 (the input is returned unchanged)."""
    m = as4(rel)
    if not spec:
        return m
    mode = spec.get("mode", "as_recorded")
    if mode == "as_recorded":
        return m
    if mode == "no_compensation":
        return eye()
    th = yaw_of(m)
    if mode == "scale":
        k = float(spec.get("k", 1.0))
        if k == 1.0:
            return m
        out = matmul(rz((k - 1.0) * th), m)
        for i in range(3):
            out[i][3] = k * m[i][3]
        return out
    if mode == "zero_yaw":
        out = matmul(rz(-th), m)
        for i in range(3):
            out[i][3] = m[i][3]
        return out
    if mode == "zero_translation":
        out = [list(r) for r in m]
        for i in range(3):
            out[i][3] = 0.0
        return out
    if mode == "delta":
        t = list(spec.get("translation") or [0.0, 0.0, 0.0])
        yaw = float(spec.get("yaw_deg") or 0.0)
        if yaw == 0.0 and all(v == 0.0 for v in t):
            return m
        return matmul(rz(math.radians(yaw), t), m)
    raise ValueError(f"unknown ego_motion mode {mode!r}")


def apply_dt(dt: float | None, spec: dict | None) -> float | None:
    if not spec:
        return dt
    return float(spec["dt_s"])


def apply(rel: Any, dt: float | None, ego_spec: dict | None, dt_spec: dict | None) -> tuple[list[list[float]], float | None]:
    """(rel', dt') after an ``ego_motion`` and a ``dt_override`` (either may be None)."""
    return apply_mode(rel, ego_spec), apply_dt(dt, dt_spec)


def same(a: Any, b: Any) -> bool:
    """Exact equality of two poses (no tolerance: used to keep a no-op bit-identical)."""
    return all(a[i][j] == b[i][j] for i in range(4) for j in range(4))


def propagate(p_last: Sequence[float], v_last: Sequence[float] | None, rel: Any, dt: float | None) -> list[float]:
    """``TemporalPrediction``: rel·p_last + (rel[:2,:2]·v_last)·dt; a zero point stays zero (fresh memory)."""
    if all(float(v) == 0.0 for v in p_last[:3]):
        return [0.0, 0.0, 0.0]
    m = as4(rel)
    p = [sum(m[i][k] * float(p_last[k]) for k in range(3)) + m[i][3] for i in range(3)]
    if v_last is not None and len(v_last) >= 2:
        vx, vy = float(v_last[0]), float(v_last[1])
        d = float(dt or 0.0)
        p[0] += (m[0][0] * vx + m[0][1] * vy) * d
        p[1] += (m[1][0] * vx + m[1][1] * vy) * d
    return p


def memory_shift(points_last: Sequence[Sequence[float]], vel_last: Sequence[Sequence[float]] | None, rel: Any,
                 dt: float | None, rel2: Any, dt2: float | None, *, slot0: int, limit: int = 64,
                 order: Sequence[float] | None = None) -> dict:
    """Shift of every memory token's propagated reference point between (rel, dt) and (rel2, dt2) (model engine:
    from the memory state's last-frame points and velocities). ``slot0`` = slot of memory token 0."""
    rows = []
    for j, p in enumerate(points_last):
        v = vel_last[j] if vel_last is not None and j < len(vel_last) else None
        a = propagate(p, v, rel, dt)
        b = propagate(p, v, rel2, dt2)
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d <= 1e-9 and abs(b[2] - a[2]) <= 1e-9:
            continue
        rows.append({"slot": slot0 + j, "ref_base": [round(x, 3) for x in a], "ref_new": [round(x, 3) for x in b],
                     "shift_m": round(d, 4), "score_base": None if order is None else round(float(order[j]), 4)})
    if order is not None:
        rows.sort(key=lambda r: (-(r["score_base"] or 0.0), r["slot"]))
    else:
        rows.sort(key=lambda r: -r["shift_m"])
    sh = [r["shift_m"] for r in rows]
    return {"n": len(rows), "max_m": round(max(sh), 4) if sh else 0.0,
            "mean_m": round(sum(sh) / len(sh), 4) if sh else 0.0, "slots": rows[:limit]}


def propagated_shift(ref: Sequence[float], vel: Sequence[float], rel: Any, dt: float | None, rel2: Any,
                     dt2: float | None) -> list[float]:
    """Shift of a memory slot's propagated reference point when (rel, dt) is replaced by (rel2, dt2).

    The recorded propagation is ``ref = rel·p_last + v_curr·dt`` with ``v_curr = rel[:2,:2]·v_last``; given the
    recorded ``ref`` and ``v_curr`` this recovers ``p_last`` / ``v_last`` and returns ``ref' - ref``. A zero ``ref``
    (fresh memory) is never compensated: shift 0."""
    if all(float(v) == 0.0 for v in ref[:3]):
        return [0.0, 0.0, 0.0]
    m, m2 = as4(rel), as4(rel2)
    dt0 = float(dt or 0.0)
    dt1 = float(dt2 if dt2 is not None else dt0)
    if same(m, m2) and dt0 == dt1:
        return [0.0, 0.0, 0.0]
    vx, vy = (float(vel[0]), float(vel[1])) if vel is not None and len(vel) >= 2 else (0.0, 0.0)
    if same(m, m2):  # Δt only: predicted moves along v_curr
        return [vx * (dt1 - dt0), vy * (dt1 - dt0), 0.0]
    pc = [float(ref[0]) - vx * dt0, float(ref[1]) - vy * dt0, float(ref[2])]  # points_curr (recorded)
    inv = inv_affine(m)
    pl = [sum(inv[i][k] * pc[k] for k in range(3)) + inv[i][3] for i in range(3)]  # p_last
    vl = [inv[0][0] * vx + inv[0][1] * vy, inv[1][0] * vx + inv[1][1] * vy]          # v_last
    p2 = [sum(m2[i][k] * pl[k] for k in range(3)) + m2[i][3] for i in range(3)]
    v2 = [m2[0][0] * vl[0] + m2[0][1] * vl[1], m2[1][0] * vl[0] + m2[1][1] * vl[1]]
    new = [p2[0] + v2[0] * dt1, p2[1] + v2[1] * dt1, p2[2]]
    return [new[i] - float(ref[i]) for i in range(3)]


def describe_mode(spec: dict) -> str:
    mode = spec.get("mode", "as_recorded")
    if mode == "as_recorded":
        return "ego motion as recorded"
    if mode == "no_compensation":
        return "no ego compensation (curr←prev = I)"
    if mode == "scale":
        return f"ego motion ×{format(float(spec.get('k', 1.0)), 'g')}"
    if mode == "zero_yaw":
        return "ego motion without yaw"
    if mode == "zero_translation":
        return "ego motion without translation"
    t = spec.get("translation") or [0.0, 0.0, 0.0]
    return f"ego motion +({t[0]:.2f}, {t[1]:.2f}) m, yaw {float(spec.get('yaw_deg') or 0.0):+.2f}°"
