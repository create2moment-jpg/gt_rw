"""The AEB SURROGATE: per-frame decision from predicted objects and the ego state. Python stdlib only.

This is not the production AEB (there is none in the reference); it is a transparent stand-in with provisional thresholds
(config/aeb/*.toml) so that "does an AEB activate on these predictions, and because of which object" can be answered
without ground truth. A real function plugs in later through the same ``reset / step`` contract.

Per frame (``SurrogateAeb.step``):
1. every object is checked in this order, the first failing reason is recorded: class (vehicle / pedestrian / cyclist by
   name), score >= min_score, range <= corridor.max_range_m, a known speed (unknown is not "standing"), closing speed >= min_closing_m_s, a predicted collision or
   already in the corridor, in the fixed corridor when ``relevance.require_in_corridor``, persistence (relevant on
   ``persistence.min_confirm_s`` seconds of consecutive frames and track age >= ``min_track_age_s``, both from the frame
   timestamps so the decision does not depend on the frame rate; an untracked object can never persist), then the ``enforce`` plausibility gates (gates.py). The gates of ``observe`` mode are recorded only.
2. the most critical relevant object (lowest predicted TTC, predict.py) sets the raw stage: none / fcw / partial / full
   for TTC <= fcw_ttc_s / partial_ttc_s / full_ttc_s; nothing while the ego speed is outside [min, max].
3. the stage is held for ``min_hold_s`` after its last frame at that level or higher.
4. an Event is the rising edge of stage >= ``activation_stage`` until the stage falls below it.

The ego pose is dead-reckoned from ego speed and yaw rate (for the motion gate); frames must come in time order.
Deterministic: no randomness, objects in input order. Units m, s, m/s, rad.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

from . import corridor as C
from . import gates as G
from . import predict as P
from .model import (
    STAGES,
    AebObject,
    Event,
    FrameDecision,
    FrameInput,
    ObjectDecision,
    SequenceResult,
    stage_rank,
)
from .params import Params, class_kind

TIME_EPS_S = 1e-6                  # timestamp comparisons (persistence)
GATE_ORDER = ("doppler", "motion", "slow_ped_static", "radar_support")


def stage_for_ttc(ttc: float | None, p: Params) -> str:
    if ttc is None:
        return "none"
    s = p.stages
    if ttc <= s.full_ttc_s:
        return "full"
    if ttc <= s.partial_ttc_s:
        return "partial"
    if ttc <= s.fcw_ttc_s:
        return "fcw"
    return "none"


class SurrogateAeb:
    """Stateful per sequence: ``reset(seq)`` then ``step(frame)`` for every frame in time order."""

    def __init__(self, params: Params) -> None:
        self.p = params
        self.reset("")

    def reset(self, seq: str) -> None:
        self.seq = seq
        self._pose = (0.0, 0.0, 0.0)
        self._t_last: float | None = None
        self._hist: dict[int, G.TrackHistory] = {}
        self._since: dict[int, float] = {}               # track -> time of the first frame of its current run of relevant frames
        self._last_at = [-math.inf] * len(STAGES)       # per stage rank: time of the last raw frame at that rank or higher
        self._last_target: list[tuple[int | None, int | None]] = [(None, None)] * len(STAGES)

    # ------------------------------------------------------------------------------------------------ one frame
    def step(self, fr: FrameInput) -> FrameDecision:
        p = self.p
        self._advance_pose(fr)
        px, py, psi = self._pose
        c, s = math.cos(psi), math.sin(psi)
        for o in fr.objects:
            if o.track_id >= 0:
                h = self._hist.setdefault(o.track_id, G.TrackHistory())
                h.add(fr.t_s, px + c * o.x_m - s * o.y_m, py + s * o.x_m + c * o.y_m, psi + o.yaw_rad,
                      c * o.vx_m_s - s * o.vy_m_s, s * o.vx_m_s + c * o.vy_m_s, keep_s=max(2.0, p.gates.motion.window_s * 2))
        ego_ok = p.ego_speed.min_m_s <= fr.ego.speed_m_s <= p.ego_speed.max_m_s
        path = C.make_path(fr.ego.speed_m_s, fr.ego.yaw_rate_rad_s, p.corridor)
        decisions: list[ObjectDecision] = []
        seen: set[int] = set()
        for o in fr.objects:
            d, basic = self._object(o, fr, path)
            decisions.append(d)
            if basic and o.track_id >= 0:
                seen.add(o.track_id)
        for tid in list(self._since):
            if tid not in seen:
                del self._since[tid]
        for tid in seen:
            self._since.setdefault(tid, fr.t_s)
        # persistence needs this frame's counters: finalise relevance now
        final: list[ObjectDecision] = []
        for o, d in zip(fr.objects, decisions, strict=True):
            final.append(self._finalise(o, d, fr.t_s))
        cands = [d for d in final if d.relevant and d.ttc_s is not None]
        raw, target = "none", None
        if ego_ok and cands:
            target = min(cands, key=lambda d: (d.ttc_s if d.ttc_s is not None else math.inf, d.id))
            raw = stage_for_ttc(target.ttc_s, p)
        stage = self._hold(fr.t_s, raw, target)
        tgt = target if raw != "none" else None
        tid_, ttrack = (tgt.id, tgt.track_id) if tgt else (self._last_target[stage_rank(stage)] if stage != "none" else (None, None))
        return FrameDecision(fr.index, fr.t_s, stage, raw, tid_, ttrack, tgt.ttc_s if tgt else None, ego_ok, tuple(final))

    def _advance_pose(self, fr: FrameInput) -> None:
        if self._t_last is not None and fr.t_s > self._t_last:
            dt = fr.t_s - self._t_last
            x, y, psi = self._pose
            e = fr.ego
            x += (e.vx_m_s * math.cos(psi) - e.vy_m_s * math.sin(psi)) * dt
            y += (e.vx_m_s * math.sin(psi) + e.vy_m_s * math.cos(psi)) * dt
            self._pose = (x, y, psi + e.yaw_rate_rad_s * dt)
        self._t_last = fr.t_s

    def _object(self, o: AebObject, fr: FrameInput, path: C.EgoPath) -> tuple[ObjectDecision, bool]:
        """Everything but persistence and enforced gates. Returns (decision, passed the basic relevance checks)."""
        p, rel = self.p, self.p.relevance
        kind = class_kind(o.cls_name, rel)
        rng = math.hypot(o.x_m, o.y_m)
        incor = C.in_corridor(path, p.corridor, p.ego, o.x_m, o.y_m, o.yaw_rad, o.length_m, o.width_m)
        reasons: list[str] = []
        if kind == "other":
            reasons.append("class")
        if o.score < rel.min_score:
            reasons.append("score")
        if rng > p.corridor.max_range_m:
            reasons.append("range")
        if not o.velocity_known:
            reasons.append("unknown_speed")
        if reasons:
            return ObjectDecision(o.id, o.track_id, False, None, None, None, incor, tuple(reasons)), False
        pr = P.predict_object(o, kind, fr.ego, path, p)
        if pr.closing_m_s < rel.min_closing_m_s:
            reasons.append("not_closing")
        elif pr.ttc_s is None and not incor:
            reasons.append("no_path")
        if rel.require_in_corridor and not incor:
            reasons.append("outside_corridor")
        gts = G.evaluate(o, kind, rng, incor, self._hist.get(o.track_id), fr.t_s,
                         (o.sector or "").lower().startswith("radar"), p.gates)
        d = ObjectDecision(o.id, o.track_id, not reasons, pr.ttc_s, pr.t_enter_s, pr.ttc_long_s, incor,
                           tuple(reasons), gts, None, tuple(g.name for g in gts if g.passed is False))
        return d, not reasons

    def _finalise(self, o: AebObject, d: ObjectDecision, t_s: float) -> ObjectDecision:
        """Persistence and enforced gates on top of the basic checks."""
        if not d.relevant:
            return d
        pe = self.p.persistence
        reasons = list(d.reasons)
        if pe.min_confirm_s > 0 or pe.min_track_age_s > 0:
            if o.track_id < 0:
                reasons.append("untracked")
            elif (t_s - self._since.get(o.track_id, t_s) < pe.min_confirm_s - TIME_EPS_S
                  or o.track_age_s < pe.min_track_age_s - TIME_EPS_S):
                reasons.append("persistence")
        supp = next((g.name for g in sorted(d.gates, key=lambda g: GATE_ORDER.index(g.name))
                     if g.mode == "enforce" and g.passed is False), None)
        if supp is not None:
            reasons.append(f"gate:{supp}")
        if not reasons:
            return d
        return ObjectDecision(d.id, d.track_id, False, d.ttc_s, d.t_enter_s, d.ttc_long_s, d.in_corridor,
                              tuple(reasons), d.gates, supp, d.would_suppress)

    def _hold(self, t: float, raw: str, target: ObjectDecision | None) -> str:
        """Stage ``s`` is shown while a raw frame at ``s`` or higher is at most ``min_hold_s`` old; the highest such stage wins. So a
        lower stage seen during a higher hold keeps its own hold when the higher one has expired (doc, rule 3)."""
        hold = self.p.stages.min_hold_s
        rr = stage_rank(raw)
        tgt = (target.id, target.track_id) if target else (None, None)
        for r in range(1, rr + 1):
            self._last_at[r] = t
            self._last_target[r] = tgt
        for r in range(len(STAGES) - 1, rr, -1):
            if t <= self._last_at[r] + hold:
                return STAGES[r]
        return raw


def build_events(seq: str, decisions: list[FrameDecision], p: Params) -> list[Event]:
    """Rising edges of stage >= activation_stage (see the module doc)."""
    thr = stage_rank(p.stages.activation_stage)
    out: list[Event] = []
    cur: list[FrameDecision] = []

    def close() -> None:
        if not cur:
            return
        first, last = cur[0], cur[-1]
        peak = max(cur, key=lambda d: stage_rank(d.stage))
        with_ttc = [d for d in cur if d.ttc_s is not None]
        low = min(with_ttc, key=lambda d: d.ttc_s if d.ttc_s is not None else math.inf) if with_ttc else first
        tgt = low if with_ttc else first
        out.append(Event(f"{seq}:{first.index}", seq, first.index, last.index, first.t_s, last.t_s, peak.stage,
                         tgt.target_id, tgt.target_track_id, low.ttc_s, low.index))
        cur.clear()

    for d in decisions:
        if stage_rank(d.stage) >= thr:
            cur.append(d)
        else:
            close()
    close()
    return out


def run_sequence(params: Params, seq: str, frames: Iterable[FrameInput]) -> SequenceResult:
    """Run the surrogate over the frames of one sequence (time order) and extract the events."""
    sim = SurrogateAeb(params)
    sim.reset(seq)
    res = SequenceResult(seq)
    for fr in frames:
        res.decisions.append(sim.step(fr))
    res.events = build_events(seq, res.decisions, params)
    return res


__all__ = ["GATE_ORDER", "STAGES", "SurrogateAeb", "build_events", "run_sequence", "stage_for_ttc"]
