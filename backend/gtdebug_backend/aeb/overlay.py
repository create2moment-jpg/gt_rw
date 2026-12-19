"""Per-frame BEV overlay and per-sequence timeline of the AEB surrogate (what the AEB tab draws). Python stdlib only.

``simulate(run, seq, params)`` runs the surrogate once over a sequence (:class:`Simulated`); ``frame_overlay`` turns one
frame of it into the geometry the viewer draws in the frame's ego frame (x forward, y left, m): the corridor polygon, the
sampled ego path, every object's box and predicted path with its TTC, time of corridor entry, relevance reasons and gates.
``timeline`` gives the per-frame series (stage, TTC, ego speed, ax) and the intervals of hard braking / bus signals.
Nothing here writes; the output is plain JSON data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..store import Run
from . import corridor as C
from . import predict as P
from . import triage as TR
from .model import SURROGATE_LABEL, FrameInput, SequenceResult
from .params import Params, class_kind
from .runinput import SequenceInput, sequence_input
from .simulator import run_sequence

PATH_DT_S = 0.25


@dataclass
class Simulated:
    seq: str
    si: SequenceInput
    res: SequenceResult
    by_index: dict[int, int] = field(default_factory=dict)       # frame index -> position in si.frames


def simulate(run: Run, seq: str, params: Params, bundle=None) -> Simulated:
    si = sequence_input(run, seq, params, "pred", bundle)
    res = run_sequence(params, seq, si.frames)
    return Simulated(seq, si, res, {f.index: k for k, f in enumerate(si.frames)})


def _r(v: float, n: int = 3) -> float:
    return round(float(v), n)


def frame_overlay(sim: Simulated, index: int, params: Params, run_id: str = "") -> dict:
    """The drawing data of frame ``index`` (a frame index of the run). Raises KeyError for an unknown index."""
    k = sim.by_index[index]
    fr: FrameInput = sim.si.frames[k]
    dec = sim.res.decisions[k]
    path = C.make_path(fr.ego.speed_m_s, fr.ego.yaw_rate_rad_s, params.corridor)
    horizon = params.predict.horizon_s
    ts = [i * PATH_DT_S for i in range(int(horizon / PATH_DT_S) + 1)]
    ego_path = [[_r(x), _r(y)] for x, y, _psi in (C.pose_at(path, t) for t in ts)]
    by_id = {(d.id): d for d in dec.objects}
    objs = []
    for o in fr.objects:
        d = by_id.get(o.id)
        kind = class_kind(o.cls_name, params.relevance)
        pred = [[_r(x), _r(y)] for x, y, _ in (P.object_state_at(o, t, params.predict.model) for t in ts)]
        objs.append({
            "id": o.id, "track_id": o.track_id, "class": o.cls_name, "kind": kind, "score": _r(o.score),
            "x_m": _r(o.x_m, 2), "y_m": _r(o.y_m, 2), "yaw_rad": _r(o.yaw_rad), "length_m": _r(o.length_m, 2),
            "width_m": _r(o.width_m, 2), "vx_m_s": _r(o.vx_m_s, 2), "vy_m_s": _r(o.vy_m_s, 2), "predicted_path": pred,
            "relevant": bool(d and d.relevant), "ttc_s": d.ttc_s if d else None, "t_enter_s": d.t_enter_s if d else None,
            "in_corridor": bool(d and d.in_corridor), "reasons": list(d.reasons) if d else [],
            "suppressed_by": d.suppressed_by if d else None,
            "gates": [{"name": g.name, "mode": g.mode, "passed": g.passed, "value": g.value, "threshold": g.threshold,
                       "reason": g.reason} for g in (d.gates if d else ())],
            "is_target": dec.stage != "none" and dec.target_id == o.id,
        })
    return {
        "label": SURROGATE_LABEL, "run": run_id, "seq": sim.seq, "index": index, "t_s": _r(fr.t_s),
        "ego": {"speed_m_s": _r(fr.ego.speed_m_s, 2), "yaw_rate_rad_s": _r(fr.ego.yaw_rate_rad_s, 4),
                "ax_m_s2": None if fr.ego.ax_m_s2 is None else _r(fr.ego.ax_m_s2, 2), "source": fr.ego.source,
                "length_m": params.ego.length_m, "width_m": params.ego.width_m,
                "rear_axle_to_front_m": params.ego.rear_axle_to_front_m},
        "decision": {"stage": dec.stage, "raw_stage": dec.raw_stage, "target_id": dec.target_id,
                     "target_track_id": dec.target_track_id, "ttc_s": dec.ttc_s, "ego_speed_ok": dec.ego_speed_ok},
        "corridor": {"kind": path.kind, "polygon": C.polygon(path, params.corridor, params.ego),
                     "half_width_m": _r(C.half_width(params.corridor, params.ego))},
        "ego_path": ego_path, "path_dt_s": PATH_DT_S, "objects": objs,
    }


def timeline(sim: Simulated, params: Params) -> dict:
    """Per-frame series and reference intervals of one sequence (arrays aligned with ``index``)."""
    frs, decs = sim.si.frames, sim.res.decisions
    hard = TR.hard_braking(frs, params)
    bus = [{"t0_s": a, "t1_s": b, "role": r} for a, b, r in TR.bus_active_intervals(frs)]
    return {
        "label": SURROGATE_LABEL, "seq": sim.seq, "duration_s": _r(sim.si.duration_s), "has_radar": sim.si.has_radar,
        "index": [f.index for f in frs], "t_s": [_r(f.t_s) for f in frs], "stage": [d.stage for d in decs],
        "ttc_s": [None if d.ttc_s is None or not math.isfinite(d.ttc_s) else _r(d.ttc_s, 2) for d in decs],
        "ego_speed_m_s": [_r(f.ego.speed_m_s, 2) for f in frs],
        "ax_m_s2": [None if f.ego.ax_m_s2 is None else _r(f.ego.ax_m_s2, 2) for f in frs],
        "events": [e.to_dict() for e in sim.res.events], "hard_braking": hard, "bus": bus,
    }
