"""Match simulated activations to reference events (minimal, pass A). Python stdlib only.

A reference event is anything that says "an AEB activation was right here": an expectation window, a recorded vehicle-bus
AEB / FCW / brake request, or the surrogate run on GT boxes (GT side). A predicted event is ``true`` when its start is within
``classify.match_window_s`` of a reference event (after widening the reference interval by that window) and, when both know
a position, the predicted target is within ``classify.assoc_dist_m`` of the reference object; otherwise ``false``. A
reference without a predicted event is ``missed``. ``offset_s = t_pred_start - t_ref_start`` (positive = the surrogate is
late); ``late`` is set past ``classify.late_tol_s``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .model import Event
from .params import ClassifyCfg


@dataclass(frozen=True)
class RefEvent:
    kind: str                                  # expectation | bus | gt
    t0_s: float
    t1_s: float
    pos: tuple[float, float] | None = None     # reference object (x, y) in the ego frame at t0 (None = unknown)
    label: str = ""


def match(pred: list[Event], pred_pos: dict[str, tuple[float, float] | None], refs: list[RefEvent],
          cfg: ClassifyCfg) -> tuple[dict[str, dict], list[RefEvent]]:
    """({event_id: {"class", "ref_kind", "offset_s", "late"}}, missed references)."""
    out: dict[str, dict] = {}
    used: set[int] = set()
    for e in pred:
        best, best_i = None, -1
        for i, r in enumerate(refs):
            if not (e.t_end_s >= r.t0_s - cfg.match_window_s and e.t_start_s <= r.t1_s + cfg.match_window_s):
                continue
            pp = pred_pos.get(e.event_id)
            if r.pos is not None and pp is not None and math.hypot(pp[0] - r.pos[0], pp[1] - r.pos[1]) > cfg.assoc_dist_m:
                continue
            off = e.t_start_s - r.t0_s
            if best is None or abs(off) < abs(best[0]):
                best, best_i = (off, r), i
        if best is None:
            out[e.event_id] = {"class": "false", "ref_kind": None, "offset_s": None, "late": False}
        else:
            used.add(best_i)
            out[e.event_id] = {"class": "true", "ref_kind": best[1].kind, "offset_s": round(best[0], 3),
                               "late": best[0] > cfg.late_tol_s}
    return out, [r for i, r in enumerate(refs) if i not in used]
