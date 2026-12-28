"""What the labels say, frame by frame: the one table every verdict of judge.py is read from. Python stdlib only.

``state_of`` turns the decision core's own result for one object in one frame into

* ``critical``: the function has to brake for it now (predicted collision within the activation stage; persistence left out,
  because whether an object is dangerous does not depend on how long it has been seen);
* ``not_critical``;
* ``unknown`` with a reason: something that the answer depends on is missing (ego motion, speed, track id).

It is used for both sides. ``build_table`` applies it to the labels and adds what is not a labelled box: an ignore box (unknown),
and a tracked label that is missing in a frame although it is seen at most ``classify.match_window_s`` before or after
(unknown, at the moved position). ``bridge`` is the one rule for short gaps: a gap no longer than the persistence time, with nothing
critical on both sides and nothing that could become critical inside it, counts as not critical. ``episodes`` cuts the table into stretches: one critical stretch of one label is one
real event that asks for one activation.

``in_time`` is the only rule for references without a place (bus signal, expected window).
Units m, s; positions in the ego frame of their own time.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from .corridor import in_corridor, make_path
from .model import AebObject, Event, FrameDecision, FrameInput, ObjectDecision, stage_rank
from .params import ClassifyCfg, Params, class_kind
from .predict import predict_object
from .simulator import TIME_EPS_S, stage_for_ttc

CRITICAL, NOT_CRITICAL, UNKNOWN = "critical", "not_critical", "unknown"


@dataclass(frozen=True)
class RefEvent:
    """A reference that names a time but no object: a recorded bus signal or the expected window."""
    kind: str                                  # expectation | bus
    t0_s: float
    t1_s: float
    label: str = ""


def in_time(e: Event, t0_s: float, t1_s: float, cfg: ClassifyCfg) -> bool:
    """The activation starts within ``match_window_s`` of the reference (an activation that starts long before it is another one)."""
    return t0_s - cfg.match_window_s <= e.t_start_s <= t1_s + cfg.match_window_s


def critical_stage(ttc_s: float | None, p: Params) -> bool:
    return stage_rank(stage_for_ttc(ttc_s, p)) >= stage_rank(p.stages.activation_stage)


def state_of(d: ObjectDecision, f: FrameInput, fd: FrameDecision, p: Params) -> tuple[str, str]:
    """(state, reason) of one object in one frame; ``reason`` ("" unless unknown): no_ego | no_speed | no_track."""
    why = set(d.reasons)
    if why & {"class", "score", "range"}:
        return NOT_CRITICAL, ""
    if f.ego.source == "none":
        return UNKNOWN, "no_ego"
    if not fd.ego_speed_ok:
        return NOT_CRITICAL, ""
    if "unknown_speed" in why:
        return UNKNOWN, "no_speed"
    if why - {"untracked", "persistence"} or not critical_stage(d.ttc_s, p):
        return NOT_CRITICAL, ""
    return (UNKNOWN, "no_track") if "untracked" in why else (CRITICAL, "")


def could_be_critical(o: AebObject, f: FrameInput, p: Params) -> bool:
    """An object without a speed that is in the ego corridor and would be critical if it came towards the ego at the highest speed the core
    considers (``ego_speed.max_m_s``)."""
    path = make_path(f.ego.speed_m_s, f.ego.yaw_rate_rad_s, p.corridor)
    if not in_corridor(path, p.corridor, p.ego, o.x_m, o.y_m, o.yaw_rad, o.length_m, o.width_m):
        return False
    r = max(math.hypot(o.x_m, o.y_m), 1e-6)
    v = p.ego_speed.max_m_s
    worst = replace(o, vx_m_s=-v * o.x_m / r, vy_m_s=-v * o.y_m / r, velocity_known=True)
    return _critical_at(worst, f, p)


def _critical_at(o: AebObject, f: FrameInput, p: Params) -> bool:
    path = make_path(f.ego.speed_m_s, f.ego.yaw_rate_rad_s, p.corridor)
    return critical_stage(predict_object(o, class_kind(o.cls_name, p.relevance), f.ego, path, p).ttc_s, p)


def ids_with_speed(frames: list[FrameInput]) -> set[int]:
    return {o.track_id for f in frames for o in f.objects if o.track_id >= 0 and o.velocity_known}


def need_s(p: Params) -> float:
    """How long the function must see an object without interruption before it can react."""
    return max(p.persistence.min_confirm_s, p.persistence.min_track_age_s)


def runs(flags: Sequence[bool]) -> list[tuple[int, int]]:
    """(first, last) position of every unbroken run of true flags."""
    out: list[tuple[int, int]] = []
    for k, x in enumerate(flags):
        if x and out and out[-1][1] == k - 1:
            out[-1] = (out[-1][0], k)
        elif x:
            out.append((k, k))
    return out


def soonest(frames: list[FrameInput], decisions: list[FrameDecision], track_id: int | None = None) -> list[float]:
    """Per frame: the lowest time to collision of the objects (or of one track) that the function looks at; inf without any."""
    return [min((d.ttc_s for o, d in zip(f.objects, fd.objects, strict=True) if d.ttc_s is not None and track_id in (None, o.track_id)
                 and not {"class", "score", "range"} & set(d.reasons)), default=math.inf) for f, fd in zip(frames, decisions, strict=True)]


def bridge(frames: list[FrameInput], unknown: Sequence[bool], harmless: Sequence[bool], soon: Sequence[float], p: Params) -> set[int]:
    """The unknown frames that count as not critical: their gap has a harmless frame on both sides, at most ``need_s`` apart, and nothing
    before it (``soon``: see ``soonest``) can become critical inside it. The last condition is needed because the persistence of an object
    on the way is already complete before it is critical: one lost frame could then hide the activation."""
    out: set[int] = set()
    for a, b in runs(unknown):
        if a == 0 or b + 1 == len(frames) or not (harmless[a - 1] and harmless[b + 1]):
            continue
        gap = frames[b + 1].t_s - frames[a - 1].t_s
        if gap <= need_s(p) + TIME_EPS_S and not critical_stage(soon[a - 1] - gap, p):
            out |= set(range(a, b + 1))
    return out


@dataclass(frozen=True)
class LabelState:
    obj: AebObject
    state: str
    reason: str = ""                           # why unknown: no_ego | no_speed | no_track | ignore_region | label_gap
    due: bool = False                          # critical, and the function itself (persistence included) activates on it
    strict: bool = False                       # no speed in its whole life, and it could be critical: nothing about "missed" can be said
    blocks: bool = True                        # unknown only: something critical may be there, so a missed activation in this frame would not be seen


Table = list[list[LabelState]]                 # one list per frame, in frame order


def _inside(a: AebObject, b: AebObject) -> bool:
    c, s = math.cos(b.yaw_rad), math.sin(b.yaw_rad)
    dx, dy = a.x_m - b.x_m, a.y_m - b.y_m
    return abs(c * dx + s * dy) <= b.length_m / 2.0 and abs(c * dy - s * dx) <= b.width_m / 2.0


def distance(a: AebObject, b: AebObject) -> float:
    return math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)


def same_place(a: AebObject, b: AebObject, limit_m: float) -> bool:
    """Centres within ``limit_m``, or the centre of one box inside the other (long vehicles)."""
    return distance(a, b) <= limit_m or _inside(a, b) or _inside(b, a)


def _moved(k: int, seen: list[tuple[int, AebObject]], frames: list[FrameInput], window_s: float) -> tuple[AebObject, bool] | None:
    """(the label at frame ``k``, where it is not labelled, seen on both sides). None: no sighting within ``window_s``."""
    t = frames[k].t_s
    before = next((s for s in reversed(seen) if s[0] < k), None)
    after = next((s for s in seen if s[0] > k), None)
    near = min((s for s in (before, after) if s), key=lambda s: abs(frames[s[0]].t_s - t))
    dt = t - frames[near[0]].t_s
    if abs(dt) > window_s + TIME_EPS_S:
        return None
    o = near[1]
    if before and after:
        t0, t1 = frames[before[0]].t_s, frames[after[0]].t_s
        w = (t - t0) / (t1 - t0)
        a, b = before[1], after[1]
        return replace(o, x_m=a.x_m + w * (b.x_m - a.x_m), y_m=a.y_m + w * (b.y_m - a.y_m)), True
    if not o.velocity_known:
        return o, False
    ego = frames[near[0]].ego
    return replace(o, x_m=o.x_m + (o.vx_m_s - ego.vx_m_s) * dt, y_m=o.y_m + (o.vy_m_s - ego.vy_m_s) * dt), False


def build_table(frames: list[FrameInput], decisions: list[FrameDecision], ignored: Mapping[int, Iterable[AebObject]], p: Params) -> Table:
    """The label states of every frame (see the module doc). ``decisions``: the core's, on the same label frames."""
    table: Table = []
    seen: dict[int, list[tuple[int, AebObject]]] = {}
    with_speed = ids_with_speed(frames)
    for k, (f, fd) in enumerate(zip(frames, decisions, strict=True)):
        row = []
        for o, d in zip(f.objects, fd.objects, strict=True):
            state, reason = state_of(d, f, fd, p)
            strict = reason == "no_speed" and o.track_id not in with_speed and could_be_critical(o, f, p)
            row.append(LabelState(o, state, reason, state == CRITICAL and d.relevant, strict))
            if o.track_id >= 0 and not {"class", "range"} & set(d.reasons):
                seen.setdefault(o.track_id, []).append((k, o))
        table.append(row + [LabelState(b, UNKNOWN, "ignore_region", blocks=could_be_critical(b, f, p)) for b in ignored.get(f.index, ())])
    for tid, sightings in seen.items():
        for k, f in enumerate(frames):
            if any(o.track_id == tid for o in f.objects):
                continue
            m = _moved(k, sightings, frames, p.classify.match_window_s)
            if m:
                o, inner = m                   # before its first / after its last sighting it blocks only where it would be critical
                blocks = inner or (_critical_at if o.velocity_known else could_be_critical)(o, f, p)
                table[k].append(LabelState(o, UNKNOWN, "label_gap", blocks=blocks))
    for tid, rows in _by_track(table).items():
        states = [rows[k].state if k in rows else "" for k in range(len(table))]
        for k in bridge(frames, [s == UNKNOWN for s in states], [s == NOT_CRITICAL for s in states], soonest(frames, decisions, tid), p):
            table[k] = [replace(s, state=NOT_CRITICAL, reason="") if s is rows[k] else s for s in table[k]]
    return table


def _by_track(table: Table) -> dict[int, dict[int, LabelState]]:
    """Track id -> frame position -> state (the critical one if an id is there twice); ignore boxes left out."""
    out: dict[int, dict[int, LabelState]] = {}
    for k, row in enumerate(table):
        for s in row:
            if s.obj.track_id >= 0 and s.reason != "ignore_region":
                old = out.setdefault(s.obj.track_id, {}).get(k)
                if old is None or (s.state == CRITICAL and old.state != CRITICAL):
                    out[s.obj.track_id][k] = s
    return out


@dataclass(frozen=True)
class Episode:
    """One critical stretch of one label: from its first to its last critical frame, with no frame in between in which it is known
    not to be critical. ``rows``: frame position -> state."""
    track_id: int
    rows: dict[int, LabelState]
    after: str                                 # state right after the last critical frame ("" = not labelled any more, or the end)

    @property
    def first(self) -> int:
        return min(self.rows)

    @property
    def last(self) -> int:
        return max(self.rows)

    @property
    def due(self) -> list[int]:
        """The frames in which the function itself activates on this label."""
        return [k for k, s in self.rows.items() if s.due]

    def why_not_due(self, frames: list[FrameInput], late_tol_s: float) -> str:
        """"" when a function that sees everything has to activate, and has the allowed delay to do so; else the reason."""
        runs: list[list[int]] = []
        for k in self.due:
            if runs and runs[-1][-1] == k - 1:
                runs[-1].append(k)
            else:
                runs.append([k])
        for r in runs:
            nxt = self.after if r[-1] == self.last else self.rows[r[-1] + 1].state
            if nxt == NOT_CRITICAL or frames[r[-1]].t_s - frames[r[0]].t_s >= late_tol_s - TIME_EPS_S:
                return ""
        return next((s.reason for s in self.rows.values() if s.state == UNKNOWN), "too_short")


def episodes(table: Table) -> list[Episode]:
    out = []
    for tid, rows in _by_track(table).items():
        cur: list[int] = []
        for k in range(len(table) + 1):
            if k in rows and rows[k].state != NOT_CRITICAL:
                cur.append(k)
                continue
            crit = [j for j in cur if rows[j].state == CRITICAL]
            if crit:
                nxt = rows.get(crit[-1] + 1)
                out.append(Episode(tid, {j: rows[j] for j in cur if crit[0] <= j <= crit[-1]}, nxt.state if nxt else ""))
            cur = []
    return sorted(out, key=lambda e: (e.first, e.track_id))


__all__ = ["CRITICAL", "NOT_CRITICAL", "UNKNOWN", "Episode", "LabelState", "RefEvent", "Table", "bridge", "build_table", "could_be_critical",
           "critical_stage", "distance", "episodes", "ids_with_speed", "in_time", "need_s", "runs", "same_place", "soonest", "state_of"]
