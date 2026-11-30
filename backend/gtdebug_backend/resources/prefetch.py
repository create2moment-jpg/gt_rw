"""Background read-ahead of the frames around the one being viewed (W24 §3).

``Prefetcher.focus(context, frame, n_frames, items_of)`` is called when the user looks at a frame of a context
(a run / sequence). It plans frames ``frame+1 .. frame+ahead`` and ``frame-1 .. frame-behind`` (nearest first,
forward before backward at equal distance) and queues one task per frame; ``items_of(frame)`` returns the work items
(callables taking a ``cancelled()`` check) for that frame.

- **Cancellable on jumps:** each focus bumps the context's generation; queued tasks of an older generation are
  dropped when popped and running ones stop between items (``cancelled()``), unless the new window still contains
  their frame (then they are kept: stepping forward does not throw away useful work).
- **Foreground never blocked:** workers are separate daemon threads; foreground code only enqueues (O(window)) and
  can mark itself busy with ``foreground()`` so workers yield between items while a foreground request runs.
- **Bounded queue:** at most ``queue_max`` tasks; when full, the farthest task is dropped (counted).
- **Stats:** queued / running / done / cancelled / dropped / errors / items / per-context focus.
"""
from __future__ import annotations

import contextlib
import heapq
import itertools
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

Item = Callable[[Callable[[], bool]], Any]

# Memory / hang guard (gtdebug_backend.guard) caps, applied to every Prefetcher: ``ahead_cap`` limits the read-ahead
# depth (min(configured, cap); None = configured), ``paused`` stops new read-ahead. set_pressure() restores exactly
# the configured depth when called with None / False.
_PRESSURE: dict[str, Any] = {"ahead_cap": None, "paused": False}
_INSTANCES: weakref.WeakSet = weakref.WeakSet()


def set_pressure(ahead_cap: int | None = None, paused: bool = False) -> None:
    _PRESSURE["ahead_cap"] = None if ahead_cap is None else max(0, int(ahead_cap))
    _PRESSURE["paused"] = bool(paused)
    if paused:
        for p in list(_INSTANCES):
            p.cancel(None)


def clear_all() -> None:
    for p in list(_INSTANCES):
        p.clear()


JOB_DEADLINE_S = 60.0


def _guard_job(label: str) -> Any:
    """Deadline + hang attribution of one read-ahead task (memory / hang guard); a no-op when unavailable."""
    try:
        from ..guard import background_job
        return background_job("prefetch", JOB_DEADLINE_S, label)
    except Exception:
        return contextlib.nullcontext()


def _guard_token() -> Any:
    try:
        from ..guard import current
        return current()
    except Exception:
        return None


def hardware_defaults() -> dict:
    """Prefetcher keyword arguments from the hardware policy (W29) for a caller without explicit limits.

    Read-only: ``Prefetcher(**hardware_defaults())``. The Settings registry's hardware layer feeds the same values
    into config limits (resources.prefetch.*), which win whenever they are set.
    """
    out = {"frames_ahead": 3, "frames_behind": 1, "workers": 2}
    try:
        from .. import hardware as H
        out["frames_ahead"] = int(H.effective("resources.prefetch.frames_ahead", default=3))
        out["frames_behind"] = int(H.effective("resources.prefetch.frames_behind", default=1))
        out["workers"] = int(H.effective("resources.prefetch.workers", default=2))
    except Exception:
        pass
    return out


def window(frame: int, n_frames: int, ahead: int, behind: int) -> list[int]:
    """Frames to prefetch around ``frame`` in priority order (nearest first, forward wins ties)."""
    out: list[int] = []
    for d in range(1, max(ahead, behind) + 1):
        if d <= ahead and frame + d < n_frames:
            out.append(frame + d)
        if d <= behind and frame - d >= 0:
            out.append(frame - d)
    return out


@dataclass(order=True)
class _Task:
    prio: tuple
    seq: int
    context: str = field(compare=False)
    frame: int = field(compare=False)
    gen: int = field(compare=False)
    items_of: Callable[[int], list[Any]] = field(compare=False)


class Prefetcher:
    def __init__(self, *, frames_ahead: int = 3, frames_behind: int = 1, workers: int = 2, queue_max: int = 64,
                 enabled: bool = True) -> None:
        self.ahead, self.behind = frames_ahead, frames_behind
        self.queue_max = queue_max
        self.enabled = enabled
        self._heap: list[_Task] = []
        self._cv = threading.Condition()
        self._seq = itertools.count()
        self._gen: dict[str, int] = {}
        self._window: dict[str, set[int]] = {}
        self._focus: dict[str, dict] = {}
        self._running: dict[int, tuple[str, int, int]] = {}
        self._fg = 0
        self._closed = False
        self.counters = {"focus": 0, "queued": 0, "done": 0, "cancelled": 0, "dropped": 0, "errors": 0, "items": 0,
                         "items_fetched": 0, "yielded_to_foreground": 0}
        self.last_error: str | None = None
        self._threads: list[threading.Thread] = []
        self._surplus = 0
        self._want_workers = 1
        self.set_workers(workers)
        _INSTANCES.add(self)

    # ------------------------------------------------------------------ config
    def set_workers(self, n: int) -> None:
        with self._cv:
            alive = [t for t in self._threads if t.is_alive()]
            self._threads = alive
            self._want_workers = max(1, int(n))
            self._surplus = max(0, len(self._threads) - self._want_workers)
            while len(self._threads) < self._want_workers:
                t = threading.Thread(target=self._worker, name=f"gtwb-prefetch-{len(self._threads)}", daemon=True)
                self._threads.append(t)
                t.start()
            self._cv.notify_all()

    def configure(self, *, frames_ahead: int | None = None, frames_behind: int | None = None,
                  workers: int | None = None, queue_max: int | None = None, enabled: bool | None = None) -> None:
        if frames_ahead is not None:
            self.ahead = frames_ahead
        if frames_behind is not None:
            self.behind = frames_behind
        if queue_max is not None:
            self.queue_max = queue_max
        if enabled is not None:
            self.enabled = enabled
        if workers is not None:
            self.set_workers(workers)

    # ------------------------------------------------------------------ foreground
    @contextlib.contextmanager
    def foreground(self) -> Iterator[None]:
        """Mark a foreground request: workers finish their current item, then wait until it ends."""
        with self._cv:
            self._fg += 1
        try:
            yield
        finally:
            with self._cv:
                self._fg -= 1
                self._cv.notify_all()

    # ------------------------------------------------------------------ planning
    def focus(self, context: str, frame: int, n_frames: int, items_of: Callable[[int], list[Any]]) -> dict:
        """Queue read-ahead around ``frame``; cancels the context's previous window (except overlapping frames)."""
        cap = _PRESSURE["ahead_cap"]
        ahead = self.ahead if cap is None else min(self.ahead, cap)
        behind = self.behind if cap is None else min(self.behind, cap)
        frames = window(frame, n_frames, ahead, behind) if self.enabled and not _PRESSURE["paused"] else []
        with self._cv:
            self.counters["focus"] += 1
            gen = self._gen.get(context, 0) + 1
            self._gen[context] = gen
            keep = set(frames)
            # queued tasks of this context: keep only frames still wanted (re-prioritised below), drop others
            kept_heap = []
            already = set()
            for t in self._heap:
                if t.context != context:
                    kept_heap.append(t)
                elif t.frame in keep and t.frame not in already:
                    already.add(t.frame)
                else:
                    self.counters["cancelled"] += 1
            self._heap = [t for t in kept_heap]
            heapq.heapify(self._heap)
            running_frames = {f for (c, f, _g) in self._running.values() if c == context}
            self._window[context] = keep
            for rank, f in enumerate(frames):
                if f in running_frames:
                    continue
                self._push(_Task((rank, time.monotonic()), next(self._seq), context, f, gen, items_of))
            self._focus[context] = {"frame": frame, "n_frames": n_frames, "window": frames, "gen": gen,
                                    "t": time.time()}
            self._cv.notify_all()
        return {"context": context, "frame": frame, "window": frames, "generation": gen,
                **({"guard": dict(_PRESSURE)} if _PRESSURE["paused"] or cap is not None else {})}

    def _push(self, task: _Task) -> None:
        heapq.heappush(self._heap, task)
        self.counters["queued"] += 1
        while len(self._heap) > self.queue_max:
            far = max(self._heap)
            self._heap.remove(far)
            heapq.heapify(self._heap)
            self.counters["dropped"] += 1

    def cancel(self, context: str | None = None) -> int:
        with self._cv:
            n = 0
            keep = []
            for t in self._heap:
                if context is None or t.context == context:
                    n += 1
                else:
                    keep.append(t)
            self._heap = keep
            heapq.heapify(self._heap)
            for c in [c for c in self._gen if context is None or c == context]:
                self._gen[c] += 1
                self._window[c] = set()
            self.counters["cancelled"] += n
            self._cv.notify_all()
            return n

    def clear(self) -> dict:
        """Drop every queued task and stop running ones (Resources tab 'clear RAM' includes this)."""
        return {"cancelled": self.cancel(None)}

    # ------------------------------------------------------------------ workers
    def _is_stale(self, t: _Task) -> bool:
        return self._closed or (self._gen.get(t.context) != t.gen and t.frame not in self._window.get(t.context, set()))

    def _worker(self) -> None:
        ident = threading.get_ident()
        while True:
            with self._cv:
                while not self._closed and (not self._heap or self._fg > 0):
                    if self._fg > 0 and self._heap:
                        self.counters["yielded_to_foreground"] += 1
                    self._cv.wait(timeout=0.5)
                if self._closed:
                    return
                if self._surplus > 0:  # set_workers lowered the count: this worker retires
                    self._surplus -= 1
                    self._threads = [x for x in self._threads if x is not threading.current_thread()]
                    return
                t = heapq.heappop(self._heap)
                if self._is_stale(t):
                    self.counters["cancelled"] += 1
                    continue
                self._running[ident] = (t.context, t.frame, t.gen)

            def cancelled(t: _Task = t) -> bool:
                if _PRESSURE["paused"]:
                    return True
                tok = _guard_token()
                if tok is not None and (tok.cancelled is not None or tok.expired()):
                    return True
                with self._cv:
                    return self._is_stale(t)

            try:
                with _guard_job(f"prefetch {t.context}#{t.frame}"):
                    self._run_task(t, cancelled)
            except Exception as e:  # a failing item never kills the worker
                with self._cv:
                    self.counters["errors"] += 1
                    self.last_error = f"{type(e).__name__}: {e}"
            finally:
                with self._cv:
                    self._running.pop(ident, None)
                    self._cv.notify_all()

    def _run_task(self, t: _Task, cancelled: Callable[[], bool]) -> None:
        for it in t.items_of(t.frame):
            if cancelled():
                with self._cv:
                    self.counters["cancelled"] += 1
                break
            with self._cv:  # yield to foreground requests between items
                while self._fg > 0 and not self._closed and not cancelled():
                    self.counters["yielded_to_foreground"] += 1
                    self._cv.wait(timeout=0.05)
            fetched = it(cancelled)
            with self._cv:
                self.counters["items"] += 1
                if fetched:
                    self.counters["items_fetched"] += 1
        else:
            with self._cv:
                self.counters["done"] += 1

    def wait_idle(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._cv:
            while self._heap or self._running:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(timeout=min(left, 0.05))
        return True

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._heap.clear()
            self._cv.notify_all()

    def stats(self) -> dict:
        with self._cv:
            return {"enabled": self.enabled, "frames_ahead": self.ahead, "frames_behind": self.behind,
                    "workers": self._want_workers, "queue_max": self.queue_max, "queue_len": len(self._heap),
                    "queue": [{"context": t.context, "frame": t.frame} for t in sorted(self._heap)[:20]],
                    "running": [{"context": c, "frame": f} for (c, f, _g) in self._running.values()],
                    "foreground_active": self._fg, "contexts": dict(self._focus), "last_error": self.last_error,
                    "guard": dict(_PRESSURE), **self.counters}
