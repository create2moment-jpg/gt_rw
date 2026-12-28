"""Why did the surrogate activate? Evidence card, counterfactuals, minimal suppressor and triage category per event.

Pure functions of the simulator input (``FrameInput`` list), its decisions and the parameters: no run access, so the same
code serves one run, a screening set and the tests. Everything here is a hypothesis aid: the labels say so.

Triage category, rules in order (first wins, every rule's outcome is recorded in ``triage.rules``):
1. real_critical: a recorded vehicle-bus AEB / FCW / brake request is active within +-reference.ref_window_s of the event,
   or the GT side (the surrogate on GT boxes, gates off) says that the object is critical while the activation is on (judge.py);
   likely_real: hard ego braking (smoothed ax <= reference.decel_hard_m_s2 for >= reference.hard_min_duration_s) within
   +-ref_window_s, without bus or GT confirmation;
2. ignore_region / not_judged: with GT, the label at this place cannot say anything (an ignore region; a label without speed or
   track id; judge.label_verdict): neither confirmed nor refuted;
3. prediction_error: with GT, the GT side does not activate; without GT, at least one plausibility gate fails (observe or
   enforce) on the target during the event, or a counterfactual removes the event while the motion gate does not corroborate
   the track (a real crossing pedestrian also vanishes with v = 0, but its motion is consistent);
4. surrogate_sensitive: every evaluated gate passes, none unavailable, and no counterfactual removes the event: a plausible
   object that the provisional thresholds react to (calibrate before blaming the model);
5. undetermined: nothing above (gates unavailable, no recorded signal, no GT).

A counterfactual or a gate "removes" the event when no event of the same track overlaps it, or when the activation only
starts more than 0.5 s later (a late brake does not help at the original time; the delay is reported).

Counterfactuals re-run the surrogate on a +-3 s window with the target track altered in every frame: ``v_zero`` (velocity
0), ``yaw_heading`` (box yaw := heading of its velocity when it moves >= 0.5 m/s), ``v_smooth`` (velocity averaged over
the trailing 0.5 s). The minimal suppressor is the first gate (order doppler, motion, slow_ped_static, radar_support)
whose ``enforce`` mode alone removes the event.

MI hint (a hypothesis, from docs/model_improvement/02_issues_and_levers.md): yaw_heading removes the event -> MI-01;
v_zero removes it -> MI-04 (MI-03 for a pedestrian); neither removes it and the radar_support gate fails -> MI-02 (a
camera-only object, e.g. spray); neither removes it otherwise -> a stationary in-path object, real or ghost (MI-02 / MI-03).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import replace

from .model import AebObject, Event, FrameDecision, FrameInput, ObjectDecision, SequenceResult
from .params import Params, from_mapping
from .simulator import GATE_ORDER, run_sequence

CATEGORIES = ("real_critical", "likely_real", "ignore_region", "not_judged", "prediction_error", "surrogate_sensitive", "undetermined")
VARIANTS = ("v_zero", "yaw_heading", "v_smooth")
CONTEXT_S = 3.0
DELAY_REMOVES_S = 0.5     # an activation that only starts this much later counts as removed at the original time
BUS_ROLES = ("aeb_active", "fcw_active", "brake_request")
YAW_FLIP_DEG = 30.0
SIGNAL_NOTE = ("vehicle-bus signals are not decoded yet (no confirmed signal map): bus confirmation is only used when a "
               "run carries frame.vehicle_signals")


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def with_gate_modes(p: Params, modes: dict[str, str]) -> Params:
    d = p.to_dict()
    for g, m in modes.items():
        d["gates"][g]["mode"] = m
    return from_mapping(d)


def hard_braking(frames: list[FrameInput], p: Params) -> list[dict]:
    """Intervals where the (smoothed) ego ax stays <= decel_hard_m_s2 for >= hard_min_duration_s."""
    r = p.reference
    out, start, prev = [], None, None
    for f in frames:
        hard = f.ego.ax_m_s2 is not None and f.ego.ax_m_s2 <= r.decel_hard_m_s2
        if hard and start is None:
            start = f
        if (not hard or f is frames[-1]) and start is not None:
            end = f if hard else prev
            if end is not None and end.t_s - start.t_s >= r.hard_min_duration_s:
                axs = [g.ego.ax_m_s2 for g in frames if start.t_s <= g.t_s <= end.t_s and g.ego.ax_m_s2 is not None]
                out.append({"start_index": start.index, "end_index": end.index, "t_start_s": start.t_s,
                            "t_end_s": end.t_s, "min_ax_m_s2": round(min(axs), 3)})
            start = None
        prev = f
    return out


def bus_active_intervals(frames: list[FrameInput]) -> list[tuple[float, float, str]]:
    """(t0, t1, role) where a recorded bus signal of BUS_ROLES is active (frame.vehicle_signals; none yet in real runs)."""
    out: list[tuple[float, float, str]] = []
    open_: dict[str, float] = {}
    last_t = None
    for f in frames:
        sig = f.vehicle_signals or {}
        for role in BUS_ROLES:
            v = sig.get(role)
            on = isinstance(v, dict) and bool(v.get("active"))
            if on and role not in open_:
                open_[role] = f.t_s
            if not on and role in open_:
                out.append((open_.pop(role), last_t if last_t is not None else f.t_s, role))
        last_t = f.t_s
    for role, t0 in open_.items():
        out.append((t0, last_t if last_t is not None else t0, role))
    return out


def _alter(o: AebObject, variant: str, hist: list[AebObject], t_hist: list[float], t: float) -> AebObject:
    speed = math.hypot(o.vx_m_s, o.vy_m_s)
    if variant == "v_zero":
        return replace(o, vx_m_s=0.0, vy_m_s=0.0, yaw_rate_rad_s=None)
    if variant == "yaw_heading":
        return replace(o, yaw_rad=math.atan2(o.vy_m_s, o.vx_m_s) if speed >= 0.5 else o.yaw_rad, yaw_rate_rad_s=None)
    use = [h for h, th in zip(hist, t_hist, strict=True) if t - 0.5 <= th <= t] or [o]
    return replace(o, vx_m_s=sum(h.vx_m_s for h in use) / len(use), vy_m_s=sum(h.vy_m_s for h in use) / len(use))


def variant_frames(frames: list[FrameInput], track_id: int, variant: str) -> list[FrameInput]:
    """The frames with one track altered (see the module doc)."""
    out, hist, th = [], [], []
    for f in frames:
        objs = []
        for o in f.objects:
            if o.track_id == track_id:
                hist.append(o)
                th.append(f.t_s)
                objs.append(_alter(o, variant, hist, th, f.t_s))
            else:
                objs.append(o)
        out.append(FrameInput(f.seq, f.index, f.t_s, f.ego, tuple(objs), f.vehicle_signals))
    return out


def _window(frames: list[FrameInput], ev: Event) -> list[FrameInput]:
    return [f for f in frames if ev.t_start_s - CONTEXT_S <= f.t_s <= ev.t_end_s + CONTEXT_S]


def _overlapping(res: SequenceResult, ev: Event, track_id: int | None) -> Event | None:
    """The event of ``res`` that stands for ``ev``: overlapping in time, preferring the same target track, else ANY target (an AEB
    that fires on another object at the same time has not removed the activation)."""
    over = [e for e in res.events if e.t_end_s >= ev.t_start_s and e.t_start_s <= ev.t_end_s]
    same = [e for e in over if track_id is not None and e.target_track_id == track_id]
    return (same or over or [None])[0]


def _gone(res: SequenceResult, ev: Event, track_id: int | None) -> tuple[bool, Event | None]:
    """(removed, overlapping event): removed when NO event overlaps (any target), or the one that does starts > DELAY_REMOVES_S later."""
    hit = _overlapping(res, ev, track_id)
    return hit is None or hit.t_start_s - ev.t_start_s > DELAY_REMOVES_S, hit


def _changed(hit: Event | None, track_id: int | None) -> bool:
    """True when the activation that remains is on another target than the original one."""
    return hit is not None and track_id is not None and hit.target_track_id != track_id


def counterfactuals(frames: list[FrameInput], ev: Event, p: Params) -> dict[str, dict]:
    """{variant: {"removed", "min_ttc_s", "events"}} for the event's target track; {} when the target has no track id."""
    tid = ev.target_track_id
    if tid is None or tid < 0:
        return {}
    ctx = _window(frames, ev)
    out = {}
    for v in VARIANTS:
        res = run_sequence(p, ev.seq, variant_frames(ctx, tid, v))
        gone, hit = _gone(res, ev, tid)
        out[v] = {"removed": gone, "min_ttc_s": hit.min_ttc_s if hit else None, "events": len(res.events),
                  "delay_s": round(hit.t_start_s - ev.t_start_s, 3) if hit else None, "target_changed": _changed(hit, tid)}
    return out


def minimal_suppressor(frames: list[FrameInput], ev: Event, p: Params) -> dict:
    """Which single gate, enforced alone, removes the event; ``all_gates_remove`` when only the four together do."""
    ctx = _window(frames, ev)
    rows = []
    for g in GATE_ORDER:
        if getattr(p.gates, g).mode == "enforce":
            gone, hit = _gone(run_sequence(p, ev.seq, ctx), ev, ev.target_track_id)
        else:
            gone, hit = _gone(run_sequence(with_gate_modes(p, {g: "enforce"}), ev.seq, ctx), ev, ev.target_track_id)
        rows.append({"gate": g, "removes_event": gone, "target_changed": _changed(hit, ev.target_track_id)})
    first = next((r["gate"] for r in rows if r["removes_event"]), None)
    allg = None
    if first is None:
        res = run_sequence(with_gate_modes(p, {g: "enforce" for g in GATE_ORDER}), ev.seq, ctx)
        allg = _gone(res, ev, ev.target_track_id)[0]
    return {"gate": first, "per_gate": rows, "all_gates_remove": allg}


def mi_hint(cf: dict[str, dict], gates_failed: list[str], cls_name: str, kind: str) -> dict:
    if cf.get("yaw_heading", {}).get("removed"):
        return {"id": "MI-01", "rule": "yaw_heading counterfactual removes the event",
                "text": "unstable box yaw makes the object's footprint reach into the path (orientation of a neighbour)"}
    if cf.get("v_zero", {}).get("removed"):
        ped = kind == "pedestrian"
        return {"id": "MI-03" if ped else "MI-04", "rule": "v_zero counterfactual removes the event",
                "text": "the predicted velocity brings the object into the path"
                        + (" (pedestrian-like object: vegetation or a real pedestrian)" if ped else " (invented velocity)")}
    if cf and "radar_support" in gates_failed:
        return {"id": "MI-02", "rule": "event persists with v = 0 and radar_support fails",
                "text": "camera-only object without radar points in the path (spray or a ghost)"}
    if cf:
        return {"id": "MI-02/MI-03", "rule": "event persists with v = 0",
                "text": "stationary object in the path: a real obstacle or a stationary ghost"}
    return {"id": None, "rule": "target without a track id: no counterfactual possible", "text": ""}


def _track_samples(frames: list[FrameInput], ev: Event, tid: int | None, oid: int | None, pad_s: float = 1.0) -> list[dict]:
    rows = []
    for f in frames:
        if not (ev.t_start_s - pad_s <= f.t_s <= ev.t_end_s + pad_s):
            continue
        for o in f.objects:
            if (tid is not None and tid >= 0 and o.track_id == tid) or ((tid is None or tid < 0) and o.id == oid):
                rows.append({"index": f.index, "t_s": round(f.t_s, 3), "score": round(o.score, 3), "x_m": round(o.x_m, 2),
                             "y_m": round(o.y_m, 2), "vx_m_s": round(o.vx_m_s, 2), "vy_m_s": round(o.vy_m_s, 2),
                             "yaw_deg": round(math.degrees(o.yaw_rad), 1)})
    return rows


def _links(run_id: str, seq: str, index: int, det_id: int | None, slot: int | None, birth_index: int | None,
           birth_slot: int | None) -> dict[str, str]:
    """Hash routes of the workbench tabs for one event at its peak frame (``aeb``: this event in the AEB tab, found by
    run / seq / frame; ``queries``: the query slot at that frame, ``birth_queries``: the slot the track started from)."""
    base = f"run={run_id}&seq={seq}"
    links = {"detections": f"#/detections?{base}&frame={index}" + (f"&det={det_id}" if det_id is not None else ""),
             "player": f"#/player?{base}&frame={index}",
             "explain": f"#/explain?{base}&frame={index}" + (f"&det={det_id}" if det_id is not None else "")}
    links["aeb"] = f"#/aeb?{base}&frame={index}"
    if slot is not None:
        links["queries"] = f"#/queries?{base}&frame={index}&q={slot}"
    if birth_index is not None and birth_slot is not None:
        links["birth_queries"] = f"#/queries?{base}&frame={birth_index}&q={birth_slot}"
    return links


def _find(d: FrameDecision, ev: Event) -> ObjectDecision | None:
    for od in d.objects:
        if (ev.target_track_id is not None and ev.target_track_id >= 0 and od.track_id == ev.target_track_id) or \
                (od.id == ev.target_id and (ev.target_track_id is None or ev.target_track_id < 0)):
            return od
    return None


def triage_event(ev: Event, frames: list[FrameInput], res: SequenceResult, p: Params, *, run_id: str = "",
                 hard: list[dict] | None = None, bus: list[tuple[float, float, str]] | None = None,
                 gt_confirm: dict | None = None, has_gt: bool = False) -> dict:
    """Evidence card + triage of one event. ``gt_confirm``: {"confirmed": True | False | None (the label
    cannot say), "reason": str, "detail": str} from the GT side."""
    by_idx = {d.index: d for d in res.decisions}
    f_by_idx = {f.index: f for f in frames}
    start_d, peak_d = by_idx[ev.start_index], by_idx[ev.peak_index]
    tgt_obj = next((o for o in f_by_idx[ev.peak_index].objects
                    if (ev.target_track_id is not None and ev.target_track_id >= 0 and o.track_id == ev.target_track_id)
                    or ((ev.target_track_id is None or ev.target_track_id < 0) and o.id == ev.target_id)), None)
    gate_rows: dict[str, dict] = {}
    for d in (start_d, peak_d):
        od = _find(d, ev)
        for g in (od.gates if od else ()):
            if g.name not in gate_rows or (g.passed is False and gate_rows[g.name]["passed"] is not False):
                gate_rows[g.name] = {"name": g.name, "mode": g.mode, "passed": g.passed, "value": g.value,
                                     "threshold": g.threshold, "reason": g.reason}
    # a gate that fails anywhere in the event also counts
    for d in res.decisions:
        if ev.start_index <= d.index <= ev.end_index:
            od = _find(d, ev)
            for g in (od.gates if od else ()):
                if g.passed is False and gate_rows.get(g.name, {}).get("passed") is not False:
                    gate_rows[g.name] = {"name": g.name, "mode": g.mode, "passed": False, "value": g.value,
                                         "threshold": g.threshold, "reason": g.reason}
    gates = [gate_rows[g] for g in GATE_ORDER if g in gate_rows]
    failed = [g["name"] for g in gates if g["passed"] is False]
    unavailable = [g["name"] for g in gates if g["passed"] is None]
    cf = counterfactuals(frames, ev, p)
    sup = minimal_suppressor(frames, ev, p) if failed or cf else {"gate": None, "per_gate": [], "all_gates_remove": None}
    kind = "other"
    if tgt_obj is not None:
        from .params import class_kind
        kind = class_kind(tgt_obj.cls_name, p.relevance)
    w = p.reference.ref_window_s
    bus_hit = [b for b in (bus or []) if b[1] >= ev.t_start_s - w and b[0] <= ev.t_end_s + w]
    hard_hit = [h for h in (hard or []) if h["t_end_s"] >= ev.t_start_s - w and h["t_start_s"] <= ev.t_end_s + w]
    motion_ok = any(g["name"] == "motion" and g["passed"] for g in gates)
    # a counterfactual only counts as evidence of a wrong prediction when the motion check does not corroborate the track
    removed = [] if motion_ok else [v for v, r in cf.items() if r["removed"]]
    gt_denies = has_gt and gt_confirm is not None and gt_confirm["confirmed"] is False
    gt_silent = has_gt and gt_confirm is not None and gt_confirm["confirmed"] is None
    pe_applies = gt_denies or (not has_gt and (bool(failed) or bool(removed)))
    parts = []
    if gt_denies:
        parts.append(f"the GT side does not activate ({(gt_confirm or {}).get('detail', '')})")
    if failed:
        parts.append("gates failing: " + ", ".join(failed))
    if removed:
        parts.append("counterfactual removes the event: " + ", ".join(removed))
    pe_detail = "; ".join(parts) or "no gate fails, no counterfactual removes the event"
    rules = [
        {"rule": "bus_or_gt_confirms", "applies": bool(bus_hit) or bool(gt_confirm and gt_confirm["confirmed"]),
         "detail": (f"bus signal {bus_hit[0][2]} active" if bus_hit else (gt_confirm or {}).get("detail", "no GT side")
                    if gt_confirm else "no bus signal in this run, no GT side")},
        {"rule": "hard_ego_braking", "applies": bool(hard_hit),
         "detail": (f"ego ax {hard_hit[0]['min_ax_m_s2']} m/s2 within {w:.1f} s" if hard_hit else "no hard braking")},
        {"rule": "prediction_error", "applies": pe_applies, "detail": pe_detail},
        {"rule": "surrogate_sensitive", "applies": bool(gates) and not unavailable and not failed and not removed,
         "detail": "all evaluated gates pass" if gates and not unavailable and not failed else
                   "gates unavailable or failing, or no gate evaluated"},
    ]
    if gt_silent:                                             # recorded in its place in the order, only when it applies
        rules.insert(2, {"rule": "label_cannot_judge", "applies": True, "detail": (gt_confirm or {}).get("detail", "")})
    applies = {r["rule"]: r["applies"] for r in rules}
    if applies["bus_or_gt_confirms"]:
        cat = "real_critical"
    elif applies["hard_ego_braking"]:
        cat = "likely_real"
    elif gt_silent:
        cat = "ignore_region" if (gt_confirm or {}).get("reason") == "ignore_region" else "not_judged"
    elif applies["prediction_error"]:
        cat = "prediction_error"
    elif applies["surrogate_sensitive"]:
        cat = "surrogate_sensitive"
    else:
        cat = "undetermined"
    first_idx = next((f.index for f in frames for o in f.objects
                      if tgt_obj is not None and tgt_obj.track_id >= 0 and o.track_id == tgt_obj.track_id), None)
    first_obj = next((o for f in frames for o in f.objects
                      if tgt_obj is not None and tgt_obj.track_id >= 0 and o.track_id == tgt_obj.track_id), None)
    samples = _track_samples(frames, ev, ev.target_track_id, ev.target_id)
    flips = []
    for a, b in itertools.pairwise(samples):
        dd = abs(math.degrees(_wrap(math.radians(b["yaw_deg"] - a["yaw_deg"]))))
        if dd > YAW_FLIP_DEG:
            flips.append({"index": b["index"], "delta_deg": round(dd, 1)})
    pk = f_by_idx[ev.peak_index]
    card = {
        "event_id": ev.event_id,
        "target": None if tgt_obj is None else {
            "det_id": tgt_obj.id, "track_id": tgt_obj.track_id, "class": tgt_obj.cls_name, "score": round(tgt_obj.score, 3),
            "range_m": round(math.hypot(tgt_obj.x_m, tgt_obj.y_m), 1), "x_m": round(tgt_obj.x_m, 2),
            "y_m": round(tgt_obj.y_m, 2), "speed_m_s": round(math.hypot(tgt_obj.vx_m_s, tgt_obj.vy_m_s), 2),
            "track_age_frames": tgt_obj.track_age_frames, "first_index": first_idx,
            "first_t_s": None if first_idx is None else round(f_by_idx[first_idx].t_s, 3)},
        "history": samples, "yaw_flips": flips,
        "origin": None if tgt_obj is None else {"slot_type": tgt_obj.slot_type, "birth_slot_type": tgt_obj.birth_slot_type,
                                                 "slot": tgt_obj.slot, "birth_slot": tgt_obj.birth_slot,
                                                 "sector": tgt_obj.sector},
        "sensor_support": None if tgt_obj is None else (
            {"radar_available": False} if tgt_obj.radar is None else
            {"radar_available": True, "radar_points": tgt_obj.radar.points, "rcs_mean": tgt_obj.radar.rcs_mean,
             "doppler_residual_m_s": tgt_obj.radar.doppler_residual_m_s}),
        "gates": gates, "minimal_suppressor": sup, "counterfactuals": cf,
        "mi_hint": {**(mi_hint(cf, failed, tgt_obj.cls_name if tgt_obj else "", kind)
                       if cat in ("prediction_error", "undetermined") else
                       {"id": None, "rule": f"not suspected: triage {cat}", "text": ""}), "label": "hypothesis"},
        "links": _links(run_id, ev.seq, ev.peak_index, tgt_obj.id if tgt_obj else None, tgt_obj.slot if tgt_obj else None,
                        first_idx, first_obj.birth_slot if first_obj else None) if run_id else {},
        "attribution": {"camera_vs_radar": "not available: needs drop_radar / radar_off re-runs (a later pass)",
                        "explain": "FP backtrace link: use the detections link, level detailed or explain"},
        "peak_frame": {"index": ev.peak_index, "t_s": round(pk.t_s, 3), "ego_speed_m_s": round(pk.ego.speed_m_s, 2)},
    }
    return {"category": cat, "rules": rules, "card": card, "signals_note": SIGNAL_NOTE if not bus else ""}


__all__ = ["CATEGORIES", "VARIANTS", "bus_active_intervals", "counterfactuals", "hard_braking", "mi_hint",
           "minimal_suppressor", "triage_event", "variant_frames", "with_gate_modes"]
