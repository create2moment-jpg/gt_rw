"""Recorder triggers (RECORDER_PATCHES_DESIGN.md §1, "Triggers"). Pure stdlib.

Every trigger is config-agnostic: it reads only what :class:`TriggerContext` provides, works without GT (``gt`` is
``None`` or empty), with radar slots (slot groups come from the manifest, memory lineage uses ``memory_start``), and
with any frame rate (rates are per second, windows can be given in seconds with ``w_s``). A trigger whose inputs are
missing in a run reports a reason once (``unavailable``) instead of failing.

Common parameters of every trigger: ``cooldown`` (frames; the same key -- track id / slot / frame -- does not fire again
within this many frames), ``max_events`` (per frame, strongest first).

Custom triggers (``custom:path=pkg.module:function``) import and run arbitrary Python inside the capture process:
only point it at your own code. The function gets ``(ctx, params)`` and returns falsy, ``True``, a number (fires
when non-zero, used as ``value``), a dict or a list of dicts with event fields (``slot``, ``track_id``, ``value``,
``threshold``, ``summary``). It sees CPU copies only (never the model); after 3 exceptions it is disabled.
"""
from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ..points import count_in_box


def _tl(x: Any) -> Any:
    return x.tolist() if hasattr(x, "tolist") else x


def _last_layer(x: Any) -> Any:
    """Last layer of an [L, ...] array / nested list as a python list (None passes)."""
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return _tl(x[-1]) if x else None
    return _tl(x[-1])


@dataclass
class TriggerContext:
    """What the triggers see for one frame (all CPU, python values; built by :func:`context_from_capture`)."""

    seq_id: str
    index: int
    timestamp_ns: int = 0
    detections: list = field(default_factory=list)  # frame detections (no threshold)
    gt: list | None = None                          # None or [] = no GT for this frame
    slot_score: list | None = None                  # [N] last-layer score
    slot_cls: list | None = None                    # [N]
    slot_center: list | None = None                 # [N][3]
    slot_track_id: list | None = None               # [N]
    memory_start: int | None = None
    memory_size: int = 0
    memory_selected_prev: list | None = None        # previous frame's memory_selected_slots
    kept_by_boost: list | None = None               # [N] (explain_topk)
    contrib: list | None = None                     # [N][M] last layer (explain_contrib)
    sensor_norm: list | None = None                 # [N][M] or [N][P][M] last layer (detailed)
    feature_maps: list = field(default_factory=list)
    points: dict | None = None                      # sensor id -> PointIndex
    sensor_kinds: dict = field(default_factory=dict)  # sensor id -> lidar | radar
    ego_motion: dict | None = None
    rel_ego: dict | None = None
    score_threshold: float | None = None
    class_names: list = field(default_factory=list)  # class index -> name (manifest.model.classes)

    @property
    def has_gt(self) -> bool:
        return bool(self.gt)

    @property
    def thr(self) -> float:
        return 0.3 if self.score_threshold is None else float(self.score_threshold)


def context_from_capture(seq_id: str, index: int, timestamp_ns: int, frame: dict, tensors: dict, model: dict,
                         *, prev_memory_selected: list | None = None, points: dict | None = None,
                         sensor_kinds: dict | None = None) -> TriggerContext:
    """Build the context from the frame record and tensor dict of a capture (name -> (dtype, value[, shape]))."""
    def val(name):
        spec = tensors.get(name)
        return spec[1] if spec is not None else None

    groups = model.get("slot_groups") or []
    mem = next((g for g in groups if g.get("kind") == "memory"), None)
    gt = frame.get("gt")
    return TriggerContext(
        seq_id=seq_id, index=int(index), timestamp_ns=int(timestamp_ns or 0),
        detections=list(frame.get("detections") or []), gt=list(gt) if gt else None,
        slot_score=_last_layer(val("q.layer.score")), slot_cls=_last_layer(val("q.layer.cls")),
        slot_center=_last_layer(val("q.layer.center")), slot_track_id=_tl(val("q.track_id")),
        memory_start=int(mem["start"]) if mem else None, memory_size=int(mem["count"]) if mem else 0,
        memory_selected_prev=list(prev_memory_selected) if prev_memory_selected else None,
        kept_by_boost=_tl(val("mem.kept_by_boost")), contrib=_last_layer(val("q.layer.contrib")),
        sensor_norm=_last_layer(val("q.layer.sensor_norm")), feature_maps=list(model.get("feature_maps") or []),
        points=points, sensor_kinds=dict(sensor_kinds or {}), ego_motion=frame.get("ego_motion"),
        rel_ego=frame.get("rel_ego"), score_threshold=model.get("score_threshold"),
        class_names=[str(c) for c in model.get("classes") or []],
    )


# ------------------------------------------------------------------------------------------------- helpers
def bev_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def match_detections(dets: list, gt: list | None, dist: float, score: float) -> list[bool]:
    """Greedy (by score) same-class BEV-centre matching like the backend summary; ignore GTs absorb but do not count.

    Returns a TP flag per detection (False also for detections below ``score``)."""
    tp = [False] * len(dets)
    if not gt:
        return tp
    free = [g for g in gt]
    for k in sorted(range(len(dets)), key=lambda i: -float(dets[i]["score"])):
        d = dets[k]
        if float(d["score"]) < score:
            continue
        best, bd = None, dist
        for g in free:
            if int(g.get("cls", -1)) != int(d.get("cls", -2)):
                continue
            dd = bev_dist(d["center"], g["center"])
            if dd <= bd:
                best, bd = g, dd
        if best is not None:
            free.remove(best)
            tp[k] = True  # matched (a match to an ignore box is not an FP either)
    return tp


def near_gt(center: Sequence[float], cls: int | None, gt: list | None, dist: float) -> bool:
    for g in gt or ():
        if (cls is None or int(g.get("cls", -1)) == int(cls)) and bev_dist(center, g["center"]) <= dist:
            return True
    return False


def map_group(fm: dict) -> str:
    """camera | lidar | radar | <sensor>: sensor group of a feature map (manifest.model.feature_maps entry)."""
    if fm.get("kind") == "camera":
        return "camera"
    s = str(fm.get("sensor") or fm.get("id") or "")
    for g in ("lidar", "radar"):
        if g in s:
            return g
    return s or "other"


class BirthTracker:
    """New tracks per frame. Track ids when the run has them; otherwise proximity (no detection of the same class
    within ``dist`` m in the previous frame) so non-tracking configs still work."""

    def __init__(self, dist: float = 2.0) -> None:
        self.dist = dist
        self.reset()

    def reset(self) -> None:
        self.seen: set[int] = set()
        self.prev: list = []

    def births(self, ctx: TriggerContext, score: float) -> list[dict]:
        dets = ctx.detections
        has_ids = any(int(d.get("track_id", -1)) >= 0 for d in dets) or any(
            int(t) >= 0 for t in (ctx.slot_track_id or []))
        out = []
        if has_ids:
            for d in dets:
                tid = int(d.get("track_id", -1))
                if tid >= 0 and tid not in self.seen and float(d["score"]) >= score:
                    out.append(d)
            self.seen.update(int(d.get("track_id", -1)) for d in dets)
            self.seen.update(int(t) for t in (ctx.slot_track_id or []) if int(t) >= 0)
        else:
            for d in dets:
                if float(d["score"]) >= score and not any(
                        int(p["cls"]) == int(d["cls"]) and bev_dist(p["center"], d["center"]) <= self.dist
                        for p in self.prev):
                    out.append(d)
        self.prev = [d for d in dets if float(d["score"]) >= score]
        return out


# ------------------------------------------------------------------------------------------------- base
class Trigger:
    id = ""
    needs = ""
    defaults: ClassVar[dict[str, Any]] = {}
    default_cooldown = 0
    retain_frames = 0  # frames the ring buffer must keep for this trigger's windows (beyond --recorder-pre)

    def __init__(self, params: dict | None = None) -> None:
        params = dict(params or {})
        self.params = {**self.defaults, "cooldown": self.default_cooldown, "max_events": 8, **params}
        unknown = set(params) - set(self.defaults) - {"cooldown", "max_events"}
        if unknown and self.id != "custom":
            raise ValueError(f"trigger {self.id}: unknown parameters {sorted(unknown)} (known {sorted(self.params)})")
        self.unavailable: str | None = None
        self._fired: dict[Any, int] = {}
        self.reset()

    def p(self, name: str, ctx: TriggerContext | None = None) -> Any:
        v = self.params.get(name)
        if v is None and name == "score" and ctx is not None:
            return ctx.thr
        return v

    def reset(self) -> None:
        """New sequence."""
        self._fired = {}

    def evaluate(self, ctx: TriggerContext) -> list[dict]:
        raise NotImplementedError

    def run(self, ctx: TriggerContext) -> list[dict]:
        """evaluate + cooldown + max_events. Returned dicts lack event_id / trigger / seq_id / index (core adds)."""
        if self.unavailable is not None:  # inputs missing in this run (reported once in the manifest)
            return []
        evs = self.evaluate(ctx) or []
        cd = int(self.params.get("cooldown") or 0)
        out = []
        for e in sorted(evs, key=lambda e: -abs(float(e.get("value") or 0.0))):
            key = e.pop("_key", (e.get("track_id"), e.get("slot")))
            last = self._fired.get(key)
            if cd and last is not None and ctx.index - last < cd:
                continue
            self._fired[key] = ctx.index
            out.append(e)
            if len(out) >= int(self.params.get("max_events") or 8):
                break
        return out

    def mark_unavailable(self, reason: str) -> list:
        if self.unavailable is None:
            self.unavailable = reason
        return []

    def describe(self) -> dict:
        return {"id": self.id, "params": dict(self.params)}


def _event(value: float, threshold: Any, summary: str, *, slot: int | None = None, track_id: int | None = None,
           key: Any = None) -> dict:
    e = {"value": float(value), "threshold": threshold, "summary": summary}
    if slot is not None:
        e["slot"] = int(slot)
    if track_id is not None and int(track_id) >= 0:
        e["track_id"] = int(track_id)
    if key is not None:
        e["_key"] = key
    return e


# ------------------------------------------------------------------------------------------------- triggers
class UnsupportedBirth(Trigger):
    id = "unsupported_birth"
    needs = "sensor points (sensor export path) in the capture"
    defaults: ClassVar[dict[str, Any]] = {"min_points": 3, "score": None, "margin": 0.25, "sensors": None, "dist": 2.0}

    def reset(self) -> None:
        super().reset()
        self.births = BirthTracker(float(self.params.get("dist", 2.0)))

    def evaluate(self, ctx):
        born = self.births.births(ctx, self.p("score", ctx))
        # availability is a property of the CAPTURE (which sensors / kinds exist), not of one frame's points
        known = set(ctx.sensor_kinds) | set(ctx.points or {})
        if not known:
            if born:
                self.mark_unavailable("no sensor points in this capture (needs the batch point clouds)")
            return []
        sensors = self.params.get("sensors")
        sensors = [s.strip() for s in str(sensors).split("+")] if sensors else None
        if sensors is not None:   # tokens are sensor ids or kinds ("lidar", "radar"); several ids can share a kind
            wanted = [sid for sid in sorted(known) if sid in sensors or ctx.sensor_kinds.get(sid) in sensors]
            if not wanted:
                self.mark_unavailable(f"no point sensor of {sensors} in this capture (have {sorted(known)})")
                return []
            sensors = [sid for sid in wanted if ctx.points and sid in ctx.points]
        elif not ctx.points:
            return []
        if sensors is not None and not sensors:
            return []   # the sensor exists, this frame carries none of its points: nothing to judge, not "unavailable"
        out = []
        for d in born:
            counts = count_in_box(ctx.points, d, float(self.params["margin"]), sensors)
            total = sum(counts.values())
            if total < int(self.params["min_points"]):
                out.append(_event(total, int(self.params["min_points"]),
                                  f"track born with {total} sensor points in its box {counts} (score "
                                  f"{float(d['score']):.2f})", slot=d.get("query"), track_id=d.get("track_id", -1)))
        return out


class ScoreSpike(Trigger):
    id = "score_spike"
    needs = "standard level"
    defaults: ClassVar[dict[str, Any]] = {"delta": 0.3, "min_score": None, "gt_dist": 2.0}

    def reset(self) -> None:
        super().reset()
        self.prev_scores: list | None = None
        self.prev_by_track: dict[int, float] = {}

    def evaluate(self, ctx):
        delta, thr = float(self.params["delta"]), self.params["min_score"]
        thr = ctx.thr if thr is None else float(thr)
        out = []
        if ctx.slot_score is not None:
            scores, tids = ctx.slot_score, ctx.slot_track_id or [-1] * len(ctx.slot_score)
            centers, cls = ctx.slot_center, ctx.slot_cls
            for s, sc in enumerate(scores):
                if sc < thr:
                    continue
                prev = None
                ms, sel = ctx.memory_start, ctx.memory_selected_prev
                if ms is not None and sel and self.prev_scores is not None and ms <= s < ms + len(sel):
                    src = int(sel[s - ms])
                    if 0 <= src < len(self.prev_scores):
                        prev = self.prev_scores[src]
                elif int(tids[s]) >= 0 and int(tids[s]) in self.prev_by_track:
                    prev = self.prev_by_track[int(tids[s])]
                if prev is None or sc - prev < delta:
                    continue
                c = centers[s] if centers is not None else None
                if ctx.has_gt and c is not None and near_gt(c, cls[s] if cls is not None else None, ctx.gt,
                                                            float(self.params["gt_dist"])):
                    continue
                out.append(_event(sc - prev, delta, f"slot score {prev:.2f} -> {sc:.2f} "
                                  f"{'without GT' if not ctx.has_gt else 'without a matching GT'}",
                                  slot=s, track_id=tids[s]))
            self.prev_scores = list(scores)
            self.prev_by_track = {int(t): scores[i] for i, t in enumerate(tids) if int(t) >= 0}
        else:  # minimal level: per track id from the detections
            cur = {}
            for d in ctx.detections:
                tid = int(d.get("track_id", -1))
                if tid < 0:
                    continue
                cur[tid] = float(d["score"])
                prev = self.prev_by_track.get(tid)
                if prev is not None and cur[tid] >= thr and cur[tid] - prev >= delta and not (
                        ctx.has_gt and near_gt(d["center"], d.get("cls"), ctx.gt, float(self.params["gt_dist"]))):
                    out.append(_event(cur[tid] - prev, delta, f"track score {prev:.2f} -> {cur[tid]:.2f}",
                                      slot=d.get("query"), track_id=tid))
            self.prev_by_track = cur
        return out


class SensorDisagreement(Trigger):
    id = "sensor_disagreement"
    needs = "detailed level (sensor_norm) or explain_contrib, plus sensor points"
    defaults: ClassVar[dict[str, Any]] = {"share": 0.8, "min_points": 3, "min_score": None, "margin": 0.5}

    def evaluate(self, ctx):
        shares_src = ctx.contrib if ctx.contrib is not None else ctx.sensor_norm
        if shares_src is None or not ctx.feature_maps:
            return self.mark_unavailable("needs q.layer.contrib (explain_contrib) or q.layer.sensor_norm (detailed)")
        if not ctx.points:
            return self.mark_unavailable("no sensor points in this capture")
        groups = [map_group(fm) for fm in ctx.feature_maps]
        point_groups = {}
        for sid, kind in ctx.sensor_kinds.items():
            if sid in ctx.points:
                point_groups.setdefault(kind, []).append(sid)
        thr = self.params["min_score"]
        thr = ctx.thr if thr is None else float(thr)
        out = []
        for d in ctx.detections:
            if float(d["score"]) < thr:
                continue
            s = int(d.get("query", -1))
            if not 0 <= s < len(shares_src):
                continue
            row = shares_src[s]
            if row and isinstance(row[0], (list, tuple)):  # [P][M]: sum over sampling points
                row = [sum(p[m] for p in row) for m in range(len(row[0]))]
            per: dict[str, float] = {}
            for g, v in zip(groups, row, strict=False):
                per[g] = per.get(g, 0.0) + max(0.0, float(v))
            tot = sum(per.values())
            if tot <= 0:
                continue
            dom = max(per, key=per.get)
            share = per[dom] / tot
            if share < float(self.params["share"]):
                continue
            others = {g: sids for g, sids in point_groups.items() if g != dom}
            if not others:
                continue
            counts = {sid: n for sids in others.values() for sid, n in
                      count_in_box(ctx.points, d, float(self.params["margin"]), sids).items()}
            if all(n < int(self.params["min_points"]) for n in counts.values()):
                out.append(_event(share, float(self.params["share"]),
                                  f"{dom} share {share:.2f} while {counts} points in the box", slot=s,
                                  track_id=d.get("track_id", -1)))
        return out


class KeptByBoostFP(Trigger):
    id = "kept_by_boost_fp"
    needs = "explain_topk (mem.kept_by_boost)"
    defaults: ClassVar[dict[str, Any]] = {"k": 3, "score": None, "gt_dist": 2.0}
    default_cooldown = 10

    def reset(self) -> None:
        super().reset()
        self.streak: dict[Any, int] = {}

    def evaluate(self, ctx):
        kb = ctx.kept_by_boost
        if kb is None:
            return self.mark_unavailable("needs mem.kept_by_boost (--explain-logits or --level explain)")
        thr = self.p("score", ctx)
        tids = ctx.slot_track_id or [-1] * len(kb)
        out, streak = [], {}
        for s, flag in enumerate(kb):
            if not flag:
                continue
            key = int(tids[s]) if int(tids[s]) >= 0 else ("slot", s)
            sc = ctx.slot_score[s] if ctx.slot_score is not None else None
            if ctx.has_gt and ctx.slot_center is not None:
                cls = ctx.slot_cls[s] if ctx.slot_cls is not None else None
                if not near_gt(ctx.slot_center[s], cls, ctx.gt, float(self.params["gt_dist"])):
                    out.append(_event(sc if sc is not None else 1.0, None,
                                      "kept in memory only by the active-track boost, no matching GT", slot=s,
                                      track_id=tids[s], key=key))
            elif sc is not None and sc < thr:
                streak[key] = self.streak.get(key, 0) + 1
                if streak[key] == int(self.params["k"]):
                    out.append(_event(streak[key], int(self.params["k"]),
                                      f"kept by boost while below score {thr:g} for {streak[key]} frames", slot=s,
                                      track_id=tids[s], key=key))
        self.streak = streak
        return out


class EgoYawSpike(Trigger):
    id = "ego_yaw_spike"
    needs = "ego motion (Loomy odometry) or the relative ego pose"
    defaults: ClassVar[dict[str, Any]] = {"deg_s": 15.0}
    default_cooldown = 5

    def evaluate(self, ctx):
        from ..egomotion import yaw_rate_from_rel

        w = (ctx.ego_motion or {}).get("yaw_rate")
        src = "loomy_odometry"
        if w is None:
            w, src = yaw_rate_from_rel(ctx.rel_ego), "rel_ego"
        if w is None:
            return []
        deg = math.degrees(float(w))
        if abs(deg) >= float(self.params["deg_s"]):
            return [_event(abs(deg), float(self.params["deg_s"]), f"ego yaw rate {deg:+.1f} deg/s ({src})",
                           key="ego")]
        return []


class TrackFlicker(Trigger):
    id = "track_flicker"
    needs = "standard level (track ids)"
    defaults: ClassVar[dict[str, Any]] = {"n": 3, "w": 10, "w_s": None, "score": None}

    def reset(self) -> None:
        super().reset()
        self.visible: set[int] = set()
        self.hist: dict[int, list[tuple[int, int]]] = {}

    def evaluate(self, ctx):
        thr = self.p("score", ctx)
        cur = {int(d.get("track_id", -1)) for d in ctx.detections if float(d["score"]) >= thr} - {-1}
        for tid in cur ^ self.visible:
            self.hist.setdefault(tid, []).append((ctx.index, ctx.timestamp_ns))
        self.visible = cur
        w, w_s = int(self.params["w"]), self.params.get("w_s")
        out = []
        for tid in list(self.hist):
            if w_s is not None and ctx.timestamp_ns:
                h = [(i, t) for i, t in self.hist[tid] if ctx.timestamp_ns - t <= float(w_s) * 1e9]
            else:
                h = [(i, t) for i, t in self.hist[tid] if ctx.index - i < w]
            if not h:
                del self.hist[tid]
                continue
            self.hist[tid] = h
            if len(h) >= int(self.params["n"]):
                out.append(_event(len(h), int(self.params["n"]), f"track {tid} appeared/disappeared {len(h)} times "
                                  f"within {w_s if w_s is not None else w} {'s' if w_s is not None else 'frames'}",
                                  track_id=tid, key=tid))
                self.hist[tid] = []
        return out


class FPBurst(Trigger):
    id = "fp_burst"
    needs = "standard level"
    defaults: ClassVar[dict[str, Any]] = {"thr": 5, "score": None, "gt_dist": 2.0}

    def reset(self) -> None:
        super().reset()
        self.births = BirthTracker()

    def evaluate(self, ctx):
        score = self.p("score", ctx)
        born = self.births.births(ctx, score)  # keep the tracker current in both modes
        if ctx.has_gt:
            tp = match_detections(ctx.detections, ctx.gt, float(self.params["gt_dist"]), score)
            n = sum(1 for d, t in zip(ctx.detections, tp, strict=True) if float(d["score"]) >= score and not t)
            what = "FPs"
        else:
            n, what = len(born), "new tracks (no GT)"
        if n >= int(self.params["thr"]):
            return [_event(n, int(self.params["thr"]), f"{n} {what} above score {score:g}", key="frame")]
        return []


class CustomTrigger(Trigger):
    id = "custom"
    needs = "a Python predicate (import path)"
    defaults: ClassVar[dict[str, Any]] = {"path": None}
    MAX_ERRORS = 3

    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        path = self.params.get("path")
        if not path or ":" not in str(path):
            raise ValueError("custom trigger needs path=package.module:function")
        mod, _, fn = str(path).partition(":")
        self.fn: Callable = getattr(importlib.import_module(mod), fn)
        self.errors = 0

    def evaluate(self, ctx):
        if self.errors >= self.MAX_ERRORS:
            return []
        try:
            r = self.fn(ctx, {k: v for k, v in self.params.items() if k not in ("path", "cooldown", "max_events")})
        except Exception as e:
            self.errors += 1
            if self.errors >= self.MAX_ERRORS:
                self.unavailable = f"disabled after {self.errors} errors (last: {type(e).__name__}: {e})"
            return []
        if not r:
            return []
        if r is True:
            return [_event(1.0, None, f"custom {self.params['path']}", key="frame")]
        if isinstance(r, (int, float)):
            return [_event(float(r), None, f"custom {self.params['path']}", key="frame")]
        items = [r] if isinstance(r, dict) else list(r)
        out = []
        for it in items:
            e = _event(float(it.get("value", 1.0)), it.get("threshold"),
                       str(it.get("summary") or f"custom {self.params['path']}"), slot=it.get("slot"),
                       track_id=it.get("track_id"))
            out.append(e)
        return out


TRIGGERS: dict[str, type[Trigger]] = {t.id: t for t in (UnsupportedBirth, ScoreSpike, SensorDisagreement, KeptByBoostFP,
                                                       EgoYawSpike, TrackFlicker, FPBurst, CustomTrigger)}
DEFAULT_TRIGGERS = [t for t in TRIGGERS if t != "custom"]
# Opt-in triggers (never in the default set, imported on first use so that a broken one cannot affect the others).
OPTIONAL_TRIGGERS: dict[str, str] = {"aeb_activation": "aeb_trigger:AebActivation"}


def _trigger_class(tid: str) -> type[Trigger] | None:
    cls = TRIGGERS.get(tid)
    if cls is None and tid in OPTIONAL_TRIGGERS:
        mod, _, name = OPTIONAL_TRIGGERS[tid].partition(":")
        cls = getattr(importlib.import_module(f".{mod}", __package__), name)
    return cls


# Per capture-profile defaults (profiles.toml names): they replace the built-in default of a parameter, never a value
# given on the command line / in the trigger config. The lidar GT profile keeps the built-ins (all point sensors).
# PROVISIONAL (online_1v5r): without lidar the born-track support is counted on radar points only; min_points = 3 is
# the GT value carried over, NOT calibrated on 1v5r data (radar is sparser than lidar) -> calibrate on the A6000 run
# (docs/runbooks/GPU_VALIDATION.md, backlog W37) before trusting the event rate.
PROFILE_TRIGGER_DEFAULTS: dict[str, dict[str, dict[str, Any]]] = {
    "online_1v5r": {"unsupported_birth": {"sensors": "radar", "min_points": 3}},
}


def profile_defaults(profile: str | None) -> dict[str, dict[str, Any]]:
    return {t: dict(p) for t, p in PROFILE_TRIGGER_DEFAULTS.get(profile or "", {}).items()}


def build_triggers(specs: Sequence[tuple[str, dict]], profile: str | None = None) -> list[Trigger]:
    """Instances for ``[(id, params)]``; an empty list means every built-in trigger except ``custom``.

    ``profile`` (a capture profile name, e.g. ``online_1v5r``) supplies per-profile parameter defaults
    (``PROFILE_TRIGGER_DEFAULTS``); explicit parameters always win."""
    specs = list(specs) or [(t, {}) for t in DEFAULT_TRIGGERS]
    pdef = profile_defaults(profile)
    out = []
    for tid, params in specs:
        cls = _trigger_class(tid)
        if cls is None:
            raise ValueError(f"unknown trigger {tid!r}; known: {sorted([*TRIGGERS, *OPTIONAL_TRIGGERS])}")
        out.append(cls({**pdef.get(tid, {}), **params}))
    return out


__all__ = ["DEFAULT_TRIGGERS", "OPTIONAL_TRIGGERS", "PROFILE_TRIGGER_DEFAULTS", "TRIGGERS", "Trigger", "TriggerContext", "build_triggers", "context_from_capture",
           "map_group", "match_detections"]
