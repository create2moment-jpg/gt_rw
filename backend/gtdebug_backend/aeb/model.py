"""Data model of the AEB surrogate simulator (schema ``gtdebug.aeb.io/1``). Python stdlib only.

Units are SI everywhere: metres, seconds, radians, m/s, m/s^2. Frame: the current ego frame, x forward, y left, origin on
the rear axle (to confirm on the A6000). Object velocities are over ground, expressed in the ego axes of the same frame
(assert on the A6000: a static object has |v| ~ 0).

The simulator is a SURROGATE: it is not the production AEB (there is none in the reference, checked 2026-12-19). Every
report and every output of this package carries :data:`SURROGATE_LABEL`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA = "gtdebug.aeb.io/1"
SURROGATE_LABEL = "surrogate AEB (gtdebug), not the production AEB"
STAGES = ("none", "fcw", "partial", "full")          # ascending severity; "activated" = partial or more by default
GATE_MODES = ("off", "observe", "enforce")


def stage_rank(stage: str) -> int:
    return STAGES.index(stage)


@dataclass(frozen=True)
class EgoState:
    """Ego motion at one frame. ``ax_m_s2`` is None when it cannot be derived (first frames). ``speed_m_s`` is the SIGNED longitudinal
    speed (sign of ``vx_m_s``): negative while reversing, so no forward AEB speed window (``ego_speed.min_m_s`` > 0) accepts it."""
    speed_m_s: float
    vx_m_s: float
    vy_m_s: float
    yaw_rate_rad_s: float
    ax_m_s2: float | None = None
    source: str = "unknown"          # ego_motion | rel_ego | ego_pose | none


@dataclass(frozen=True)
class RadarStats:
    """Radar points inside the object's box (BEV footprint). ``doppler_residual_m_s``: mean |v_r - v . line of sight|."""
    points: int
    rcs_mean: float | None = None
    doppler_residual_m_s: float | None = None


@dataclass(frozen=True)
class AebObject:
    """One predicted (or GT) object. ``score`` is 1.0 for GT. ``yaw_rate_rad_s`` comes from the track history (CTRV)."""
    id: int
    track_id: int                    # -1 = no track
    cls: int
    cls_name: str
    score: float
    x_m: float
    y_m: float
    z_m: float
    length_m: float
    width_m: float
    height_m: float
    yaw_rad: float
    vx_m_s: float
    vy_m_s: float
    track_age_frames: int = 0
    slot_type: str | None = None             # learned | memory | radar (query slot kind at this frame)
    birth_slot_type: str | None = None       # slot kind at the track's first frame (memory is traced back)
    sector: str | None = None                # metric FOV sector (fc1 | radar-only | outside)
    radar: RadarStats | None = None
    yaw_rate_rad_s: float | None = None
    slot: int | None = None                  # query slot of the detection (link to the Queries tab)
    birth_slot: int | None = None            # slot of the track's origin query (memory traced back through the lineage)
    track_age_s: float = 0.0                 # seconds since the first sighting of the track id (persistence.min_track_age_s)
    velocity_known: bool = True              # False: vx / vy are placeholders (labels or detections without a speed); the object is never a target


@dataclass(frozen=True)
class FrameInput:
    seq: str
    index: int
    t_s: float
    ego: EgoState
    objects: tuple[AebObject, ...]
    vehicle_signals: dict[str, Any] | None = None


@dataclass(frozen=True)
class GateResult:
    """One plausibility gate on one object. ``passed`` None = unavailable (missing input), never a pass.

    mode ``observe``: recorded, never suppresses. ``enforce``: a failed gate suppresses the object. An unavailable gate
    never suppresses (the surrogate errs towards activation)."""
    name: str
    mode: str
    passed: bool | None
    value: float | None
    threshold: float | None
    reason: str = ""


@dataclass(frozen=True)
class ObjectDecision:
    id: int
    track_id: int
    relevant: bool                       # passed class / score / range / closing / persistence / corridor / enforced gates
    ttc_s: float | None                  # first predicted collision (reference rule), None = none within the horizon
    t_enter_s: float | None              # first predicted time the object centre is in the ego corridor
    ttc_long_s: float | None             # diagnostic: reference-style point TTC gap / closing speed
    in_corridor: bool
    reasons: tuple[str, ...] = ()        # why not relevant (first reason first)
    gates: tuple[GateResult, ...] = ()
    suppressed_by: str | None = None     # first enforced gate that failed
    would_suppress: tuple[str, ...] = () # gates (observe or enforce) that failed: the minimal-suppressor candidates


@dataclass(frozen=True)
class FrameDecision:
    index: int
    t_s: float
    stage: str                           # none | fcw | partial | full (after the hold)
    raw_stage: str                       # stage of this frame before the hold
    target_id: int | None
    target_track_id: int | None
    ttc_s: float | None
    ego_speed_ok: bool
    objects: tuple[ObjectDecision, ...] = ()


@dataclass(frozen=True)
class Event:
    """Rising edge of stage >= activation_stage until the stage falls below it."""
    event_id: str
    seq: str
    start_index: int
    end_index: int
    t_start_s: float
    t_end_s: float
    peak_stage: str
    target_id: int | None
    target_track_id: int | None
    min_ttc_s: float | None
    peak_index: int                      # frame of the lowest TTC while active

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SequenceResult:
    """Decisions of one sequence (mutable accumulator filled by :func:`simulator.run_sequence`)."""
    seq: str
    decisions: list[FrameDecision] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
