"""Every verdict about an activation, read from the frame tables. Python stdlib only, no run access.

Two sides, both from the decision core's own per-object result (classify.state_of):

* ``ModelSide``: in which frames could the function have reacted to the predictions? A frame without ego motion or without the speed of an
  object is *untested*, unless ``classify.bridge`` closes the gap. A frame *hides* an activation when something in it, or right beside
  it, is critical (``_hidden``): then "no activation" is "not testable", never a pass. Everything else is judged for the tested time,
  and the report shows this coverage. Exposure is the tested time in unbroken stretches at least as long as the persistence.
* ``LabelSide``: the label table and its episodes (one critical stretch of one label = one real event).

An activation is **true** when a critical label is at the place of an object that causes it, in a frame in which it is active;
**not judged** when there is no such label but one that cannot say (or no label at all in these frames); else **false**.
An episode is **answered** when a true activation is active during it; **missed** when the function had to activate and could;
else **not judged**, with the reason. So each activation and each episode gets exactly one result.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .classify import (
    CRITICAL,
    UNKNOWN,
    Episode,
    RefEvent,
    Table,
    bridge,
    build_table,
    could_be_critical,
    critical_stage,
    distance,
    episodes,
    ids_with_speed,
    in_time,
    need_s,
    runs,
    same_place,
    soonest,
    state_of,
)
from .model import AebObject, Event, FrameDecision, FrameInput, ObjectDecision
from .params import Params, class_kind
from .simulator import TIME_EPS_S, run_sequence

REPORT_SCHEMA = "gtdebug.aeb.report/2"      # the judging rule: +1 whenever a verdict, a check or a rate changes its meaning
# Why a frame could not be tested, with the fix. ``{lo}`` / ``{hi}``: the ego speed window of the profile.
CAUSES = {
    "no_ego": "the run has no ego motion there. Fix: record the run again with the ego odometry (Run Control)",
    "no_track": "objects on the way carry no track ids, and the function needs an object to stay for a moment. Fix: record the run again with tracking on (Run Control)",
    "no_speed": "objects carry no speed there. Fix: record the run again with the velocity output on (Run Control)",
    "ego_speed": "the car does not drive forward at {lo:g} to {hi:g} m/s there (it stands, reverses or is too fast). Fix: use a recording with normal driving",
}
# Why the labels (or an expected activation) cannot be judged.
LABEL_REASONS = {
    "ignore_region": "object in an ignore region: the labels say nothing about it",
    "no_speed": "the label at this place has no speed: it can neither confirm nor refute the activation",
    "no_track": "the label at this place has no track id: the label side cannot follow it",
    "no_ego": "the ego motion is missing in these frames",
    "label_gap": "the label at this place is missing in some of these frames",
    "no_label_frame": "there are no labels in some or all of these frames",
    "no_reference": "no labels, no recorded signal and no expectation to compare with",
    "too_short": "the danger is seen for too short a time to ask for an activation",
}


def _stretches(frames: list[FrameInput], ok: Sequence[bool], p: Params) -> list[tuple[int, int]]:
    """Unbroken stretches of ``ok`` frames that are long enough for the function to react."""
    return [(a, b) for a, b in runs(ok) if frames[b].t_s - frames[a].t_s >= need_s(p) - TIME_EPS_S]


def _seconds(frames: list[FrameInput], ok: Sequence[bool], p: Params) -> float:
    return sum((frames[b].t_s - frames[a].t_s for a, b in _stretches(frames, ok, p)), 0.0)


@dataclass(frozen=True)
class ModelSide:
    """The predictions of one sequence: what the function saw, frame by frame."""
    frames: list[FrameInput]
    decisions: list[FrameDecision]
    cause: tuple[str, ...]             # per frame: why it was not tested ("" = tested)
    hides: tuple[bool, ...]            # per frame: an activation may be lost there
    bridged: int                       # frames in short harmless gaps, counted as tested
    params: Params

    def tested(self) -> list[bool]:
        return [not c for c in self.cause]

    def seconds(self) -> float:
        return _seconds(self.frames, self.tested(), self.params)

    def metres(self) -> float:
        fr = self.frames
        return sum((0.5 * (abs(fr[k].ego.speed_m_s) + abs(fr[k + 1].ego.speed_m_s)) * (fr[k + 1].t_s - fr[k].t_s)
                    for a, b in _stretches(fr, self.tested(), self.params) for k in range(a, b)), 0.0)

    def causes(self) -> dict[str, int]:
        """Frames per cause (tested frames left out)."""
        return {c: self.cause.count(c) for c in CAUSES if c in self.cause}

    def text(self, cause: str) -> str:
        return CAUSES[cause].format(lo=self.params.ego_speed.min_m_s, hi=self.params.ego_speed.max_m_s)

    def why_not(self, t0: float = -math.inf, t1: float = math.inf) -> str:
        """"" when "no activation between t0 and t1" means something, else the main reason with its fix."""
        if self.frames and t0 > self.frames[-1].t_s + TIME_EPS_S:
            return f"the expected time lies after the end of the recording ({self.frames[-1].t_s:.1f} s). Fix: correct the expected time"
        inside = [k for k, f in enumerate(self.frames) if t0 - TIME_EPS_S <= f.t_s <= t1 + TIME_EPS_S]
        hidden = [self.cause[k] for k in inside if self.hides[k]]
        if hidden:
            return f"{len(hidden)} of {len(inside)} frames can hide an activation: {self.text(max(CAUSES, key=hidden.count))}"
        lost = [self.cause[k] for k in inside if self.cause[k] in ("no_ego", "no_speed")]
        if lost and (t0 > -math.inf or t1 < math.inf):             # asked for at this time, and this time was not tested completely
            return f"{len(lost)} of {len(inside)} frames around the expected time were not tested: {self.text(max(CAUSES, key=lost.count))}"
        if _stretches(self.frames, [k in inside and not c for k, c in enumerate(self.cause)], self.params):
            return ""
        bad = [self.cause[k] for k in inside if self.cause[k]]
        if bad:
            return self.text(max(CAUSES, key=bad.count))
        return f"less than {need_s(self.params):g} s of data: too short for the function to react. Fix: use a longer sequence"

    def active(self, ev: Event) -> dict[int, list[AebObject]]:
        """Frame position -> the objects that cause the activation there (all of them, not only the closest; hold frames have none)."""
        out = {}
        for k, (f, fd) in enumerate(zip(self.frames, self.decisions, strict=True)):
            if ev.start_index <= f.index <= ev.end_index and fd.ego_speed_ok:
                objs = [o for o, d in zip(f.objects, fd.objects, strict=True) if d.relevant and critical_stage(d.ttc_s, self.params)]
                if objs:
                    out[k] = objs
        return out

    def blocked_at(self, k: int, label: AebObject) -> str:
        """Why the function could not react to a prediction at the label's place in frame ``k`` ("" = nothing in the way)."""
        f, fd = self.frames[k], self.decisions[k]
        for o, d in zip(f.objects, fd.objects, strict=True):
            state, reason = state_of(d, f, fd, self.params)
            if state == UNKNOWN and same_place(o, label, self.params.classify.assoc_dist_m):
                return reason
        return ""


def _lost(d: ObjectDecision, f: FrameInput) -> str:
    """What is missing for this object ("" = nothing). Wider than ``state_of``: an object that is on the way but not critical yet counts
    too, because one frame without its id, its speed or the ego motion restarts the persistence."""
    why = set(d.reasons)
    if why & {"class", "score", "range"}:
        return ""
    return "no_ego" if f.ego.source == "none" else "no_speed" if "unknown_speed" in why else "no_track" if "untracked" in why else ""


def _hidden(frames: list[FrameInput], decisions: list[FrameDecision], gap: list[str], p: Params) -> dict[int, str]:
    """Frame position -> reason, where an activation may be lost: (1) an object is critical but for its track id; (2) a critical object
    still waits for the persistence because something was missing up to ``need_s`` before; (3) a gap (``gap``: reason per frame) has a
    critical object in the frame before or after it; (4) an object without a speed in its whole life could be critical."""
    out: dict[int, str] = {}
    states = [[state_of(d, f, fd, p) for d in fd.objects] for f, fd in zip(frames, decisions, strict=True)]
    danger = [any(s == CRITICAL or r == "no_track" for s, r in row) for row in states]
    with_speed = ids_with_speed(frames)
    for k, (f, fd) in enumerate(zip(frames, decisions, strict=True)):
        for o, d, (s, r) in zip(f.objects, fd.objects, states[k], strict=True):
            if r == "no_track" or (r == "no_speed" and o.track_id not in with_speed and could_be_critical(o, f, p)):
                out[k] = r
            if s == CRITICAL and "persistence" in d.reasons:
                for j in range(k - 1, -1, -1):
                    if f.t_s - frames[j + 1].t_s > need_s(p) + TIME_EPS_S:
                        break
                    lost = {} if o.track_id < 0 else {q.track_id: _lost(e, frames[j]) for q, e in zip(frames[j].objects, decisions[j].objects, strict=True)}
                    why = lost.get(o.track_id) or (next((x for x in lost.values() if x), "") if o.track_id not in lost else "") or gap[j]
                    if why:
                        out[k] = why
                        break
    for a, b in runs([bool(g) for g in gap]):
        if (a > 0 and danger[a - 1]) or (b + 1 < len(frames) and danger[b + 1]):
            out |= {k: gap[k] for k in range(a, b + 1)}
    return out


def model_side(frames: list[FrameInput], decisions: list[FrameDecision], p: Params) -> ModelSide:
    """Which frames the function could react in (see the module doc). ``decisions``: the simulator's, one per frame."""
    gap = ["no_ego" if f.ego.source == "none" else "no_speed" if any(_lost(d, f) == "no_speed" for d in fd.objects) else ""
           for f, fd in zip(frames, decisions, strict=True)]
    hidden = _hidden(frames, decisions, gap, p)
    bridged = bridge(frames, [bool(g) for g in gap], [k not in hidden and not g for k, g in enumerate(gap)], soonest(frames, decisions), p) - set(hidden)
    cause = [hidden.get(k) or ("" if k in bridged else gap[k]) or ("" if fd.ego_speed_ok or k in bridged else "ego_speed") for k, fd in enumerate(decisions)]
    return ModelSide(frames, decisions, tuple(cause), tuple(k in hidden for k in range(len(frames))), len(bridged), p)


class LabelInput(Protocol):
    """What the label side needs from the run input (runinput.SequenceInput)."""
    frames: list[FrameInput]
    ignored: dict[int, tuple[AebObject, ...]]


@dataclass(frozen=True)
class LabelSide:
    """The label table of one sequence and its episodes."""
    frames: list[FrameInput]
    table: Table
    episodes: list[Episode]
    labelled: tuple[bool, ...]                 # per frame: has a label or an ignore box, or lies in a short harmless gap
    params: Params

    def confirm(self, ev: Event, model: ModelSide) -> dict[str, Any]:
        """{"confirmed": True | False | None (the labels cannot say), "reason", "detail", "distance_m", "hits": [(frame, track id)]}."""
        limit = self.params.classify.assoc_dist_m
        active = model.active(ev)
        here = [(k, s, distance(o, s.obj)) for k, objs in active.items() for o in objs for s in self.table[k] if same_place(o, s.obj, limit)]
        crit = [(k, s, m) for k, s, m in here if s.state == CRITICAL]
        out: dict[str, Any] = {"distance_m": None, "hits": [(k, s.obj.track_id) for k, s, _m in crit]}
        if crit:
            return {**out, "confirmed": True, "reason": "", "detail": "a label at this place is a reason to brake", "distance_m": round(min(m for _k, _s, m in crit), 2)}
        reason = next((s.reason for _k, s, _m in here if s.state == UNKNOWN), "")
        causes = {o.track_id for objs in active.values() for o in objs}
        checked = {o.track_id for k, objs in active.items() if self.labelled[k] for o in objs}
        if not reason and (causes - checked or (here and not all(self.labelled[k] for k in active))):
            reason = "no_label_frame"          # one of the objects is never checked, or a harmless one may be critical in a frame without labels
        if reason:
            return {**out, "confirmed": None, "reason": reason, "detail": LABEL_REASONS[reason]}
        if here:
            return {**out, "confirmed": False, "reason": "label_no_activation", "detail": "there is a labelled object at this place, and it is no reason to brake"}
        return {**out, "confirmed": False, "reason": "no_label", "detail": "there is no labelled object at this place (this is also so beyond the labelled range)"}

    def judged(self) -> list[bool]:
        """Per frame: every label is known there, so a missed activation would be seen. A frame without any label is not judged (an empty
        road looks the same), nor one where an ignore box or a label that has just ended could be critical. Nothing is judged when a label could be critical all the time and lacks its speed or track id."""
        covered = {k for ep in self.episodes for k in ep.rows}
        if any(s.strict or (s.reason == "no_track" and k not in covered) for k, row in enumerate(self.table) for s in row):
            return [False] * len(self.frames)
        return [on and not any(s.state == UNKNOWN and s.blocks for s in row) for on, row in zip(self.labelled, self.table, strict=True)]

    def unknown_speed(self) -> dict[str, int]:
        """{"objects", "boxes"} of the relevant labels without a speed (``objects``: different track ids)."""
        boxes = [o for f in self.frames for o in f.objects if not o.velocity_known and class_kind(o.cls_name, self.params.relevance) != "other"]
        return {"objects": len({o.track_id for o in boxes if o.track_id >= 0}), "boxes": len(boxes)}


def label_side(si: LabelInput, p: Params) -> LabelSide | None:
    """Run the core on the labels (``si``: run input of source "gt"; ``p``: the profile with the gates off). None when the
    sequence has no label box at all: an unlabelled sequence refutes nothing."""
    labelled = tuple(bool(f.objects or si.ignored.get(f.index)) for f in si.frames)
    if not any(labelled):
        return None
    decisions = run_sequence(p, si.frames[0].seq, si.frames).decisions
    table = build_table(si.frames, decisions, si.ignored, p)
    harmless = [on and not any(s.state == CRITICAL or s.reason == "no_track" for s in row) for on, row in zip(labelled, table, strict=True)]
    short = bridge(si.frames, [not on for on in labelled], harmless, soonest(si.frames, decisions), p)
    return LabelSide(si.frames, table, episodes(table), tuple(on or k in short for k, on in enumerate(labelled)), p)


def judged_seconds(model: ModelSide, labels: LabelSide | None, refs: list[RefEvent]) -> float:
    """The time in which a missed activation would be seen: tested on the model side, and known on the label side. Without labels, a
    signal or an expected window speaks for the whole sequence; without anything it is 0."""
    if model.why_not() or not (labels or refs):
        return 0.0
    known = labels.judged() if labels else [True] * len(model.frames)
    return _seconds(model.frames, [a and b for a, b in zip(model.tested(), known, strict=True)], model.params)


# ------------------------------------------------------------------------------------------------ activations
def check_events(events: list[Event], model: ModelSide, labels: LabelSide | None, refs: list[RefEvent],
                 expect: str) -> tuple[dict[str, dict], dict[str, dict | None]]:
    """({event_id: check}, {event_id: what the labels say, None without labels}). ``check``: {"class": true | false | not_judged, "ref_kind",
    "ref_label", "offset_s", "late", "basis", "distance_m", "reason"}. With labels the place decides and a reference that only names a time
    cannot overrule it; without labels the time decides (basis "time"). The expectation "none" is a statement of its own: an activation
    that the labels cannot judge stays false."""
    cfg = model.params.classify
    checks: dict[str, dict] = {}
    said: dict[str, dict | None] = {}
    first: set[tuple[str, int]] = set()                   # episodes / references that an earlier activation has answered: only the first can be late
    for e in events:
        c: dict[str, Any] = {"class": "false", "ref_kind": None, "ref_label": "", "offset_s": None, "late": False, "basis": None, "distance_m": None, "reason": ""}
        lab = labels.confirm(e, model) if labels else None
        cands: list[tuple[float, str, str, tuple[str, int]]] = []
        if labels and lab:
            c.update({"class": {True: "true", False: "false", None: "not_judged"}[lab["confirmed"]], "reason": lab["reason"], "distance_m": lab["distance_m"]})
            if lab["confirmed"]:
                c.update({"ref_kind": "gt", "basis": "same_time"})
            cands = [(e.t_start_s - labels.frames[ep.due[0]].t_s, "gt", episode_id(labels, ep), ("gt", i)) for i, ep in enumerate(labels.episodes)
                     if ep.due and any(tid == ep.track_id and k in ep.rows for k, tid in lab["hits"])]
        else:
            cands = [(e.t_start_s - r.t0_s, r.kind, r.label, ("time", i)) for i, r in enumerate(refs) if in_time(e, r.t0_s, r.t1_s, cfg)]
            if cands:
                c.update({"class": "true", "basis": "time"})
            elif not refs and expect == "unknown":
                c.update({"class": "not_judged", "reason": "no_reference"})
        if cands:
            off, kind, label, key = min(cands, key=lambda x: abs(x[0]))
            c.update({"ref_kind": kind, "ref_label": label, "offset_s": round(off, 3), "late": off > cfg.late_tol_s and key not in first, "early": off < -cfg.late_tol_s})
            first |= {x[3] for x in cands}
        if expect == "none" and c["class"] == "not_judged":
            c["class"] = "false"
        checks[e.event_id], said[e.event_id] = c, lab
    return checks, said


# ------------------------------------------------------------------------------------------------ expected activations
def episode_id(labels: LabelSide, ep: Episode) -> str:
    f = labels.frames[(ep.due or [ep.first])[0]]
    return f"{f.seq}:{f.index}"


def _episode_result(ep: Episode, labels: LabelSide, model: ModelSide, active: Mapping[str, Iterable[int]], checks: Mapping[str, dict]) -> tuple[str, str]:
    during = {checks[i]["class"] for i, ks in active.items() if any(ep.first <= k <= ep.last for k in ks)}
    if "true" in during:
        return "answered", ""
    why = ep.why_not_due(labels.frames, labels.params.classify.late_tol_s)
    if why:
        return "not_judged", LABEL_REASONS[why]
    blocked = next((r for r in (model.blocked_at(k, ep.rows[k].obj) for k in ep.due) if r), "")
    if blocked:
        return "not_judged", model.text(blocked)
    if "not_judged" in during:
        return "not_judged", "there is an activation at this time, but it cannot be judged"
    return "missed", ""


def expected(events: list[Event], checks: Mapping[str, dict], model: ModelSide, labels: LabelSide | None,
             refs: list[RefEvent]) -> tuple[list[dict], list[dict]]:
    """(missed, not judged) as report rows, one per real event: an episode, or signals / an expected window at a time without one.
    ``sources`` lists everything that asks for this activation. Answered ones are left out."""
    w = model.params.classify.match_window_s
    items: list[tuple[str, dict]] = []                    # (result, row)
    active = {e.event_id: list(model.active(e)) for e in events}
    if labels:
        for ep in labels.episodes:
            k = (ep.due or [ep.first])[0]
            f, o = labels.frames[k], ep.rows[k].obj
            res, why = _episode_result(ep, labels, model, active, checks)
            items.append((res, {"kind": "gt", "sources": ["gt"], "label": episode_id(labels, ep), "t0_s": f.t_s, "t1_s": labels.frames[ep.last].t_s, "index": f.index,
                                "class": o.cls_name, "track_id": o.track_id, "range_m": round(math.hypot(o.x_m, o.y_m), 1), "reason": why}))
    for r in refs:
        classes = {checks[e.event_id]["class"] for e in events if in_time(e, r.t0_s, r.t1_s, model.params.classify)}
        if "true" in classes:
            continue
        why = model.why_not(r.t0_s - w, r.t1_s + w) or ("there is an activation at this time, but it cannot be judged" if "not_judged" in classes else "")
        i = next((i for i, (_res, x) in enumerate(items) if x["t0_s"] <= r.t1_s + w and x["t1_s"] >= r.t0_s - w), None)
        name = f"{r.kind} {r.label}".strip()
        if i is None:
            items.append(("not_judged" if why else "missed", {
                "kind": r.kind, "sources": [name], "label": r.label, "t0_s": r.t0_s, "t1_s": r.t1_s, "class": None, "track_id": None, "range_m": None, "reason": why,
                "index": next((f.index for f in model.frames if f.t_s >= r.t0_s - TIME_EPS_S), model.frames[-1].index if model.frames else 0)}))
            continue
        res, row = items[i]
        row["sources"].append(name)
        if res == "not_judged" and not why:                # the label could not say, this signal can
            items[i] = ("missed", {**row, "reason": ""})
    return [x for res, x in items if res == "missed"], [x for res, x in items if res == "not_judged"]


# ------------------------------------------------------------------------------------------------ report parts
def warnings(model: ModelSide, labels: LabelSide | None, labels_wanted: bool = False) -> list[str]:
    """What the reader must know about the evidence of one sequence. Missing ego motion has its own warning (runinput.py)."""
    out = []
    why = model.why_not()
    if why:
        out.append(f"not testable: {why}")
    if model.bridged:
        out.append(f"{model.bridged} frame(s) without ego motion or object speed count as tested: the gaps are at most {need_s(model.params):g} s long and nothing "
                   "critical is beside or inside them")
    ids = [o.track_age_frames <= 1 for f in model.frames[1:] for o in f.objects if o.track_id >= 0]
    if ids and sum(ids) >= 0.9 * len(ids):
        out.append("almost every track id is new in its frame: no object stays long enough for an activation. Fix: record the run again with tracking on (Run Control)")
    if labels is None:
        return [*out, "no labels in this sequence: its activations are judged without labels"] if labels_wanted else out
    n = labels.unknown_speed()
    if n["boxes"]:
        out.append(f"{n['boxes']} label boxes ({n['objects']} tracked objects) have no speed: they neither confirm nor refute an activation. "
                   "Fix: use labels with speeds")
    if any(s.reason == "no_track" for row in labels.table for s in row):
        out.append("labels on the way without a track id: missed activations are not known there. Fix: use labels with track ids")
    blank = sum(not ok and f.ego.source != "none" for ok, f in zip(labels.judged(), labels.frames, strict=True))      # lost ego motion has its own warning
    if blank and not n["boxes"]:
        out.append(f"{blank} of {len(labels.frames)} frames have no label, an incomplete one, or an ignore region ahead: a missed activation there is not known "
                   "(an empty road looks the same). Fix: use labels in every frame of the run, or a run at the frame rate of the labels")
    return out


def untested_s(rows: list[dict]) -> float:
    """Seconds of the sequences that were not tested (0 = full coverage; only then a zero may be shown as good)."""
    return round(sum(q["duration_s"] - float(q.get("tested_s", q["duration_s"])) for q in rows), 3)


def summary(rows: list[dict]) -> dict[str, Any]:
    """Counts over sequence rows: not testable, missed (by kind), checks of the activations, labels without a speed."""
    missed = [m for q in rows for m in q.get("missed_references") or []]
    checks = [e["classify"] for q in rows for e in q["events"]]
    speeds = [q.get("label_speed_unknown") or {} for q in rows]
    kinds: dict[str, int] = {}
    for m in missed:
        kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
    return {"untested_s": untested_s(rows), "tested_hours": round(sum(float(q.get("tested_s", q["duration_s"])) for q in rows) / 3600.0, 4),
            "not_testable": sum(1 for q in rows if q["verdict"]["verdict"] == "NOT_TESTABLE"),
            "missed": {"total": len(missed), "by_kind": dict(sorted(kinds.items())),
                       "judged_sequences": sum(1 for q in rows if q.get("judged_s")),
                       "judged_s": round(sum(float(q.get("judged_s") or 0.0) for q in rows), 3), "duration_s": round(sum(q["duration_s"] for q in rows), 3),
                       "not_judged": sum(len(q.get("not_judged_references") or []) for q in rows)},
            "checks": {**{k: sum(1 for c in checks if c["class"] == k) for k in ("true", "false", "not_judged")},
                       "late": sum(1 for c in checks if c.get("late"))},
            "label_speed_unknown": {k: sum(int(n.get(k, 0)) for n in speeds) for k in ("objects", "boxes")}}


__all__ = ["CAUSES", "LABEL_REASONS", "REPORT_SCHEMA", "LabelSide", "ModelSide", "check_events", "expected", "judged_seconds", "label_side", "model_side",
           "summary", "untested_s", "warnings"]
