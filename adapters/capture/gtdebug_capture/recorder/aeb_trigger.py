"""Recorder trigger ``aeb_activation``: runs the AEB SURROGATE online on the captured detections and the ego motion and
opens a recorder window around every (escalating) activation. Pure stdlib; OFF by default (not in ``DEFAULT_TRIGGERS``;
``--recorder --trigger aeb_activation[:k=v,...]``).

Why: the heavy payload (camera images) is only kept inside trigger windows; per-frame light data (detections, ego motion)
is written for EVERY frame (background level ``standard``), so the backend can re-screen the whole run offline with any
profile. This trigger only decides where the camera images of the clip are kept. The authoritative event list is the
offline report (``tools/aeb/aeb_report.py``) on the written bundle; this trigger is a deliberately wider net (stage ``fcw``
by default) built from the same core, minus what only the bundle has (radar statistics, slot origin, FOV sector).

Parameters: ``profile`` (config/aeb/<name>.toml, default ``default``), ``stage`` (fcw | partial | full: fire from this stage;
default fcw), ``pre_s`` / ``post_s`` (seconds of video before / after the firing frame; defaults 4.0 / 1.5), ``fps`` (frame
rate used for the window length and for how many frames the ring buffer keeps; default 15), ``min_score`` (object score,
default: the profile's). It fires at the rising edge and again whenever the stage escalates, so the window follows the
event.

Failure isolation: every error inside the surrogate is caught; after 3 errors the trigger disables itself and says so in
``manifest.source.recorder.unavailable_triggers``. A missing AEB core does the same. The capture never stops because of it.
"""
from __future__ import annotations

import math
from typing import Any, ClassVar

from . import aeb_core
from .triggers import Trigger, TriggerContext, _event

STAGE_NAMES = ("fcw", "partial", "full")


class AebActivation(Trigger):
    id = "aeb_activation"
    needs = "detections + ego motion (Loomy odometry or the relative ego pose); the AEB core of the workspace"
    defaults: ClassVar[dict[str, Any]] = {"profile": "default", "stage": "fcw", "pre_s": 4.0, "post_s": 1.5, "fps": 15.0,
                                          "min_score": None}
    MAX_ERRORS = 3
    MAX_MISSING_EGO = 30    # consecutive frames without a usable ego before the trigger gives up (the first frame of a sequence has dt 0)
    errors = 0
    _core: tuple | None = None
    _sim: Any = None
    _rank: Any = None

    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        p = self.params
        if p["stage"] not in STAGE_NAMES:
            raise ValueError(f"trigger aeb_activation: stage must be one of {STAGE_NAMES}, got {p['stage']!r}")
        if float(p["pre_s"]) < 0 or float(p["post_s"]) < 0 or float(p["fps"]) <= 0:
            raise ValueError("trigger aeb_activation: pre_s / post_s must be >= 0 and fps > 0")
        try:
            model, params_mod, sim_mod = aeb_core.load()
            prm = params_mod.load_profile(str(p["profile"]))
            if p["min_score"] is not None:
                import dataclasses
                prm = dataclasses.replace(prm, relevance=dataclasses.replace(prm.relevance, min_score=float(p["min_score"])))
            self._core = (model, prm)
            self._sim = sim_mod.SurrogateAeb(prm)
            self._rank = model.stage_rank
            self.retain_frames = math.ceil(float(p["pre_s"]) * float(p["fps"])) + 1   # only a usable trigger holds frames
        except (aeb_core.AebCoreUnavailable, ValueError, OSError) as e:   # ParamError is a ValueError
            self.mark_unavailable(f"AEB core / profile not usable: {e}")

    def reset(self) -> None:
        super().reset()
        self.age: dict[int, int] = {}
        self.first_t: dict[int, float] = {}         # track id -> time of its first sighting (persistence.min_track_age_s)
        self.t0_ns: int | None = None
        self.dts: list[float] = []
        self.last_t: float | None = None
        self.fired_rank = 0
        self.missing_ego = 0
        if self._sim is not None:
            self._sim.reset("")

    # -- helpers -------------------------------------------------------------------------------------------------------
    def _fps(self) -> float:
        if len(self.dts) >= 3:
            s = sorted(self.dts)
            med = s[len(s) // 2]
            if med > 1e-6:
                return min(max(1.0 / med, 1.0), 120.0)
        return float(self.params["fps"])

    def _time(self, ctx: TriggerContext) -> float:
        if ctx.timestamp_ns:
            if self.t0_ns is None:
                self.t0_ns = ctx.timestamp_ns
            t = (ctx.timestamp_ns - self.t0_ns) / 1e9
        else:
            t = ctx.index / float(self.params["fps"])
        if self.last_t is not None and t > self.last_t:
            self.dts = [*self.dts, t - self.last_t][-15:]
        self.last_t = t
        return t

    @staticmethod
    def _ego(model: Any, ctx: TriggerContext) -> Any | None:
        em = ctx.ego_motion
        if isinstance(em, dict) and isinstance(em.get("velocity"), (list, tuple)) and len(em["velocity"]) >= 2:
            vx, vy = float(em["velocity"][0]), float(em["velocity"][1])
            yr = em.get("yaw_rate")
            if yr is None and isinstance(em.get("angular_rates"), (list, tuple)) and len(em["angular_rates"]) >= 3:
                yr = em["angular_rates"][2]                      # as the offline path (runinput._ego_raw)
            return model.EgoState(math.copysign(math.hypot(vx, vy), vx), vx, vy, float(yr or 0.0), None, "ego_motion")
        re_ = ctx.rel_ego
        if isinstance(re_, dict) and isinstance(re_.get("curr_T_prev"), list) and (re_.get("dt_s") or 0) > 1e-6:
            T, dt = re_["curr_T_prev"], float(re_["dt_s"])      # the previous origin in the current frame: the ego moved by -t
            vx, vy = -float(T[0][3]) / dt, -float(T[1][3]) / dt
            return model.EgoState(math.copysign(math.hypot(vx, vy), vx), vx, vy, -math.atan2(T[1][0], T[0][0]) / dt, None, "rel_ego")
        return None

    def _objects(self, model: Any, prm: Any, ctx: TriggerContext, t_s: float) -> tuple:
        out = []
        names = list(ctx.class_names)
        for d in ctx.detections:
            tid = int(d.get("track_id", -1))
            if tid >= 0:
                self.age[tid] = self.age.get(tid, 0) + 1          # presence of the id, also below min_score (as runinput)
                self.first_t.setdefault(tid, t_s)
            score = float(d["score"])
            if score < prm.relevance.min_score:
                continue
            c, sz = d["center"], d["size"]
            vel = d.get("velocity") or [0.0, 0.0]
            cls = int(d["cls"])
            out.append(model.AebObject(
                id=int(d["id"]), track_id=tid, cls=cls, cls_name=names[cls] if 0 <= cls < len(names) else str(cls),
                score=score, x_m=float(c[0]), y_m=float(c[1]), z_m=float(c[2]), length_m=float(sz[0]), width_m=float(sz[1]),
                height_m=float(sz[2]), yaw_rad=float(d["yaw"]), vx_m_s=float(vel[0]), vy_m_s=float(vel[1]),
                track_age_frames=self.age.get(tid, 0) if tid >= 0 else 0, slot=d.get("query"),
                track_age_s=t_s - self.first_t[tid] if tid >= 0 else 0.0))
        return tuple(out)

    # -- the trigger -----------------------------------------------------------------------------------------------------
    def evaluate(self, ctx: TriggerContext) -> list[dict]:
        if self._core is None or self._sim is None:
            return []
        try:
            model, prm = self._core
            t = self._time(ctx)
            ego = self._ego(model, ctx)
            if ego is None:      # a single frame without ego (first frame of a sequence: rel_ego dt 0) is skipped, not fatal
                self.missing_ego += 1
                if self.missing_ego >= self.MAX_MISSING_EGO:
                    return self.mark_unavailable(f"no ego motion for {self.missing_ego} frames in a row (needs ego_motion or rel_ego): "
                                                 "no AEB without the ego speed")
                return []
            self.missing_ego = 0
            dec = self._sim.step(model.FrameInput(ctx.seq_id, ctx.index, t, ego, self._objects(model, prm, ctx, t)))
            rank = self._rank(dec.stage)
            if rank < self._rank(str(self.params["stage"])):
                if dec.stage == "none":
                    self.fired_rank = 0
                return []
            if rank <= self.fired_rank:
                return []
            self.fired_rank = rank
            fps = self._fps()
            win = {"pre": min(math.ceil(float(self.params["pre_s"]) * fps), self.retain_frames),
                   "post": math.ceil(float(self.params["post_s"]) * fps)}
            ttc = dec.ttc_s
            ev = _event(rank, self._rank(str(self.params["stage"])),
                        f"surrogate AEB stage {dec.stage}" + (f", TTC {ttc:.2f} s" if ttc is not None else ""),
                        track_id=dec.target_track_id, key="aeb")
            ev.update(window=win, stage=dec.stage, ttc_s=None if ttc is None else round(float(ttc), 3),
                      target_id=dec.target_id, profile=prm.name)
            return [ev]
        except Exception as e:   # the surrogate must never stop a capture
            self.errors += 1
            if self.errors >= self.MAX_ERRORS:
                self.unavailable = f"disabled after {self.errors} errors (last: {type(e).__name__}: {e})"
            return []


__all__ = ["STAGE_NAMES", "AebActivation"]
