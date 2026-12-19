"""Ring buffer, windows and in-order persistence of the flight recorder (schema 1.4). Pure stdlib.

Decision rule (frames are emitted strictly in push order):

- a trigger at frame ``j`` opens the window ``[j - pre, j + post]`` (start clipped to the oldest buffered frame of the
  sequence); a trigger whose unclipped start ``j - pre <= open.end + 1`` merges into the open window,
- the oldest buffered frame ``f`` is emitted **full** as soon as it lies in the open window, and as **background**
  (or dropped) as soon as no future trigger can reach it (``f <= current - pre``),
- when the buffered payload exceeds ``max_mb`` the oldest undecided frames are emitted as background early
  (``pre_truncated`` counts them; the effective pre-window is then shorter),
- at the end of a sequence everything left is decided (window frames full, the rest background).

Frame indices keep the capture's per-sequence counter, so a recorder bundle has gaps when background frames are
dropped. ``frame.recorder.events`` lists the events fired *at* that frame.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import RecorderConfig
from .triggers import Trigger, TriggerContext

# tensors kept for background frames (standard level of schemas/README.md)
STANDARD_TENSORS = ("q.slot_type", "q.track_id", "q.num_misses", "q.ref_point", "q.layer.score", "q.layer.cls",
                    "q.layer.center", "q.layer.size", "q.layer.yaw")
PY_ITEM_BYTES = 32  # in-memory estimate per python scalar inside nested lists (object + pointer)


def estimate_nbytes(obj: Any) -> int:
    """In-memory size estimate of a frame payload: array ``nbytes``, 32 B per python scalar, JSON-ish dicts."""
    if obj is None:
        return 0
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int):
        return nb
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, str):
        return len(obj) + 49
    if isinstance(obj, dict):
        return 64 + sum(estimate_nbytes(k) + estimate_nbytes(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        if obj and all(isinstance(v, (int, float)) for v in (obj[0], obj[-1])):  # numeric leaf list
            return 56 + PY_ITEM_BYTES * len(obj)
        return 56 + sum(estimate_nbytes(v) for v in obj)
    return PY_ITEM_BYTES


def _event_window(ev: dict) -> dict:
    """The own {"pre", "post"} frame window of an event (aeb_activation), else {}."""
    w = ev.get("window")
    return w if isinstance(w, dict) else {}


def background_tensors(tensors: dict | None) -> dict:
    return {k: v for k, v in (tensors or {}).items() if k in STANDARD_TENSORS}


def background_frame(frame: dict) -> dict:
    f = dict(frame)
    chk = dict(f.get("capture_checks") or {})
    chk.pop("explain", None)
    if chk or "capture_checks" in f:
        f["capture_checks"] = chk
    return f


@dataclass
class _Entry:
    seq_id: str
    index: int
    timestamp_ns: int
    frame: dict
    tensors: dict | None
    nbytes: int
    events: list = field(default_factory=list)


Sink = Callable[..., Any]  # sink(seq_id, index, *, timestamp_ns, frame, tensors)


class FlightRecorder:
    """Feed frames with :meth:`push` (in capture order); call :meth:`finish` once at the end."""

    def __init__(self, cfg: RecorderConfig, triggers: Sequence[Trigger], sink: Sink,
                 event_sink: Callable[[dict], Any] | None = None) -> None:
        self.cfg = cfg
        self.triggers = list(triggers)
        self.sink = sink
        self.event_sink = event_sink
        self.cap_bytes = int(cfg.max_mb * 2**20)
        self.keep = max([cfg.pre, *(int(getattr(t, "retain_frames", 0)) for t in self.triggers)])  # ring-buffer frames
        self.buf: deque[_Entry] = deque()
        self.bytes = 0
        self.seq: str | None = None
        self.open: dict | None = None
        self.windows: list[dict] = []
        self.events: list[dict] = []
        self.counts = {"frames_seen": 0, "frames_full": 0, "frames_background": 0, "dropped_frames": 0,
                       "pre_truncated": 0, "max_buffer_bytes": 0, "max_buffer_frames": 0}
        self._next_event = 0
        self._current = -1

    # -- feeding ---------------------------------------------------------------------------------------------------
    def ring_budget_warning(self, points_per_frame: int, columns: int) -> str | None:
        """A warning when a ring of ``self.keep`` frames of point clouds held as python lists (``columns`` values per point,
        ``PY_ITEM_BYTES`` each) would exceed ``max_mb`` (the recorder would then emit undecided frames early: ``pre_truncated``);
        None when it fits. Called by the capture before the first frame when point clouds go through the recorder."""
        per_frame = int(points_per_frame) * int(columns) * PY_ITEM_BYTES
        ring = per_frame * max(1, self.keep)
        if ring <= self.cap_bytes:
            return None
        return (f"recorder ring: {self.keep} frames x about {per_frame / 2**20:.0f} MB of point clouds "
                f"({points_per_frame} points x {columns} columns as python lists) = about {ring / 2**20:.0f} MB exceeds "
                f"max_mb {self.cap_bytes / 2**20:.0f}: the oldest frames would be emitted early (pre_truncated) and the pre-window "
                f"of the clips shortened. Switch the radar debug fields off or raise --recorder-max-mb (packed arrays would fix this).")

    def push(self, ctx: TriggerContext, frame: dict, tensors: dict | None, *, timestamp_ns: int = 0) -> list[dict]:
        """Evaluate triggers on ``ctx`` (same seq_id / index as the frame), buffer the payload, emit what is decided.
        Returns the events fired at this frame."""
        if self.seq is not None and ctx.seq_id != self.seq:
            self.end_sequence()
        if self.seq is None:
            self.seq = ctx.seq_id
            for t in self.triggers:
                t.reset()
        self._current = ctx.index
        self.counts["frames_seen"] += 1
        fired = []
        for t in self.triggers:
            for e in t.run(ctx):
                ev = {"event_id": f"ev{self._next_event:06d}", "trigger": t.id, "seq_id": ctx.seq_id,
                      "index": ctx.index, **e}
                ev.setdefault("summary", t.id)
                ev.setdefault("threshold", None)
                self._next_event += 1
                fired.append(ev)
        if fired:
            wins = [_event_window(e) for e in fired]  # an event may carry its own {"pre", "post"} frames (aeb_activation)
            self._window_for(ctx.index, [e["event_id"] for e in fired],
                             max(int(w.get("pre", self.cfg.pre)) for w in wins), max(int(w.get("post", self.cfg.post)) for w in wins))
        entry = _Entry(ctx.seq_id, ctx.index, int(timestamp_ns), frame, tensors,
                       estimate_nbytes(frame) + estimate_nbytes(tensors), [e["event_id"] for e in fired])
        for ev in fired:  # events before the frame: a reader that sees the frame can resolve its event ids
            self.events.append(ev)
            if self.event_sink is not None:
                self.event_sink(ev)
        self.buf.append(entry)
        self.bytes += entry.nbytes
        self.counts["max_buffer_bytes"] = max(self.counts["max_buffer_bytes"], self.bytes)
        self.counts["max_buffer_frames"] = max(self.counts["max_buffer_frames"], len(self.buf))
        self._drain()
        return fired

    def _window_for(self, index: int, event_ids: list[str], pre: int, post: int) -> None:
        start = index - pre
        oldest = self.buf[0].index if self.buf else index
        # merge unless frames between the open window and this one were already emitted as background (memory cap)
        if self.open is not None and start <= self.open["end"] + 1 and oldest <= self.open["end"] + 1:
            self.open["end"] = max(self.open["end"], index + post)
            self.open["events"].extend(event_ids)
            return
        self._close_window()
        self.open = {"seq_id": self.seq, "start": max(start, oldest, 0), "end": index + post,
                     "events": list(event_ids)}

    def _close_window(self, last_index: int | None = None) -> None:
        if self.open is None:
            return
        if last_index is not None:
            self.open["end"] = min(self.open["end"], last_index)
        self.windows.append(self.open)
        self.open = None

    def _in_open(self, idx: int) -> bool:
        return self.open is not None and self.open["start"] <= idx <= self.open["end"]

    def _drain(self, final: bool = False) -> None:
        while self.buf:
            f = self.buf[0]
            if self._in_open(f.index):
                self._emit(self.buf.popleft(), True)
            elif final or f.index <= self._current - self.keep:
                self._emit(self.buf.popleft(), False)
            elif self.bytes > self.cap_bytes:
                self.counts["pre_truncated"] += 1
                self._emit(self.buf.popleft(), False)
            else:
                break

    def _emit(self, e: _Entry, full: bool) -> None:
        self.bytes -= e.nbytes
        if full:
            frame = dict(e.frame, recorder={"level": "full", "events": list(e.events)})
            self.sink(e.seq_id, e.index, timestamp_ns=e.timestamp_ns, frame=frame, tensors=e.tensors)
            self.counts["frames_full"] += 1
        elif self.cfg.background == "standard":
            frame = dict(background_frame(e.frame), recorder={"level": "background", "events": list(e.events)})
            self.sink(e.seq_id, e.index, timestamp_ns=e.timestamp_ns, frame=frame,
                      tensors=background_tensors(e.tensors) or None)
            self.counts["frames_background"] += 1
        else:
            self.counts["dropped_frames"] += 1

    def end_sequence(self) -> None:
        last = self.buf[-1].index if self.buf else self._current
        self._drain(final=True)
        self._close_window(last)
        self.seq = None

    def finish(self) -> dict:
        """Flush and return ``manifest.source.recorder``."""
        if self.seq is not None:
            self.end_sequence()
        return self.manifest_block()

    def manifest_block(self) -> dict:
        wins = list(self.windows) + ([self.open] if self.open is not None else [])
        unavailable = {t.id: t.unavailable for t in self.triggers if t.unavailable}
        return {**self.cfg.manifest_params(), "triggers": [t.describe() for t in self.triggers],
                "dropped_frames": self.counts["dropped_frames"],
                "windows": [{"seq_id": w["seq_id"], "start": w["start"], "end": w["end"], "events": list(w["events"])}
                            for w in wins],
                "num_events": len(self.events), "stats": dict(self.counts), "unavailable_triggers": unavailable,
                "events_file": "events.jsonl", "event_frame_semantics": "frame.recorder.events = events fired at it"}


__all__ = ["STANDARD_TENSORS", "FlightRecorder", "background_frame", "background_tensors", "estimate_nbytes"]
