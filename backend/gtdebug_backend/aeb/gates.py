"""Plausibility gates of the AEB surrogate (docs/model_improvement/03_aeb_information.md, "AEB-side gate"). Stdlib only.

A gate asks whether the evidence behind an AEB target is plausible. Per object each gate returns a
:class:`~gtdebug_backend.aeb.model.GateResult`, or ``None`` when it does not apply or is switched off:
``passed`` True / False, or None = unavailable (the input is missing: no radar data, too short a history). Mode ``observe``
records the result and never suppresses; ``enforce`` suppresses the object when ``passed`` is False (an unavailable gate
never suppresses). Units m, s, m/s, rad; thresholds provisional.

- doppler: mean Doppler residual of the radar points in the box <= max_residual, judged when the radial part of the
  reported velocity is >= min_radial (else the gate does not apply) and the box holds >= min_points points (MI-04: invented
  velocity);
- motion: the velocity seen in the position change over ``window_s`` (ego-motion compensated) matches the reported velocity,
  and the box yaw did not change by more than ``max_heading_change_deg`` (MI-01 yaw flips, MI-04 sudden orientation change);
- slow_ped_static: a pedestrian slower than ``speed_m_s`` is treated as static: it is a target only when already inside the
  corridor, not for a path it is predicted to walk into (MI-03 vegetation);
- radar_support: an object in a camera sector, at least ``min_range_m`` away, needs >= min_points radar points (MI-02 spray).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .model import AebObject, GateResult
from .params import DopplerGate, GatesCfg, MotionGate, RadarSupportGate, SlowPedGate


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class TrackHistory:
    """Per-track samples in the sequence's dead-reckoned inertial frame: (t, x, y, yaw, vx, vy), oldest first."""
    samples: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)

    def add(self, t: float, x: float, y: float, yaw: float, vx: float, vy: float, keep_s: float) -> None:
        self.samples.append((t, x, y, yaw, vx, vy))
        while len(self.samples) > 2 and self.samples[0][0] < t - keep_s:
            self.samples.pop(0)

    def window(self, t: float, w: float) -> list[tuple[float, float, float, float, float, float]]:
        return [s for s in self.samples if s[0] >= t - w - 1e-9]


def doppler(o: AebObject, cfg: DopplerGate) -> GateResult | None:
    if cfg.mode == "off":
        return None
    rng = math.hypot(o.x_m, o.y_m)
    radial = (o.vx_m_s * o.x_m + o.vy_m_s * o.y_m) / rng if rng > 1e-6 else 0.0
    if o.radar is None:
        return GateResult("doppler", cfg.mode, None, None, cfg.max_residual_m_s, "no radar data in this frame")
    if o.radar.points < cfg.min_points or o.radar.doppler_residual_m_s is None:
        return GateResult("doppler", cfg.mode, None, None, cfg.max_residual_m_s,
                          f"{o.radar.points} radar point(s) in the box, need {cfg.min_points} with a Doppler value")
    if abs(radial) < cfg.min_radial_m_s:
        return None                     # not applicable: a (nearly) radially static object has no Doppler to check
    res = float(o.radar.doppler_residual_m_s)
    ok = res <= cfg.max_residual_m_s
    return GateResult("doppler", cfg.mode, ok, round(res, 3), cfg.max_residual_m_s,
                      f"Doppler residual {res:.2f} m/s vs reported radial speed {abs(radial):.2f} m/s")


def motion(hist: TrackHistory | None, t: float, cfg: MotionGate) -> GateResult | None:
    if cfg.mode == "off":
        return None
    win = hist.window(t, cfg.window_s) if hist is not None else []
    span = win[-1][0] - win[0][0] if len(win) >= 2 else 0.0
    if len(win) < 3 or span < 0.5 * cfg.window_s:
        return GateResult("motion", cfg.mode, None, None, cfg.max_speed_err_m_s,
                          f"history {span:.2f} s / {len(win)} sample(s) < {0.5 * cfg.window_s:.2f} s / 3")
    t0, x0, y0, yaw0 = win[0][:4]
    t1, x1, y1, yaw1 = win[-1][:4]
    vdx, vdy = (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
    mvx = sum(s[4] for s in win) / len(win)
    mvy = sum(s[5] for s in win) / len(win)
    err = math.hypot(vdx - mvx, vdy - mvy)
    head = abs(math.degrees(_wrap(yaw1 - yaw0)))
    if err > cfg.max_speed_err_m_s:
        return GateResult("motion", cfg.mode, False, round(err, 3), cfg.max_speed_err_m_s,
                          f"position change gives {math.hypot(vdx, vdy):.2f} m/s, reported {math.hypot(mvx, mvy):.2f} m/s "
                          f"(difference {err:.2f} m/s over {span:.2f} s)")
    if head > cfg.max_heading_change_deg:
        return GateResult("motion", cfg.mode, False, round(head, 1), cfg.max_heading_change_deg,
                          f"box yaw changed {head:.0f} deg over {span:.2f} s")
    return GateResult("motion", cfg.mode, True, round(err, 3), cfg.max_speed_err_m_s,
                      f"velocity difference {err:.2f} m/s, yaw change {head:.0f} deg over {span:.2f} s")


def slow_ped_static(o: AebObject, kind: str, in_corridor_now: bool, cfg: SlowPedGate) -> GateResult | None:
    if cfg.mode == "off" or kind != "pedestrian":
        return None
    speed = math.hypot(o.vx_m_s, o.vy_m_s)
    ok = speed >= cfg.speed_m_s or in_corridor_now
    return GateResult("slow_ped_static", cfg.mode, ok, round(speed, 3), cfg.speed_m_s,
                      "pedestrian above the static speed" if speed >= cfg.speed_m_s else
                      ("static pedestrian already in the corridor" if in_corridor_now else
                       f"static pedestrian ({speed:.2f} m/s) outside the corridor: no predicted path counts"))


def radar_support(o: AebObject, rng_m: float, radar_only_sector: bool, cfg: RadarSupportGate) -> GateResult | None:
    if cfg.mode == "off" or rng_m < cfg.min_range_m or (cfg.camera_sector_only and radar_only_sector):
        return None
    if o.radar is None:
        return GateResult("radar_support", cfg.mode, None, None, float(cfg.min_points), "no radar data in this frame")
    ok = o.radar.points >= cfg.min_points
    return GateResult("radar_support", cfg.mode, ok, float(o.radar.points), float(cfg.min_points),
                      f"{o.radar.points} radar point(s) in the box at {rng_m:.0f} m")


def evaluate(o: AebObject, kind: str, rng_m: float, in_corridor_now: bool, hist: TrackHistory | None, t: float,
             radar_only_sector: bool, cfg: GatesCfg) -> tuple[GateResult, ...]:
    out = (doppler(o, cfg.doppler), motion(hist, t, cfg.motion), slow_ped_static(o, kind, in_corridor_now,
                                                                                   cfg.slow_ped_static),
           radar_support(o, rng_m, radar_only_sector, cfg.radar_support))
    return tuple(g for g in out if g is not None)
