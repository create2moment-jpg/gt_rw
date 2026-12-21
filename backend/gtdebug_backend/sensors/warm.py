"""Server-side read-ahead for the sensor player: after frame i's points are served, the frame contexts of the
neighbouring frames (i+1 first, then i-1) are built in one background thread, with the same columns, so stepping
finds them warm.

- At most one job runs at a time; pending jobs are replaced when the user moves on (latest request wins).
- A job waits while foreground player requests are in flight (``foreground()``), so read-ahead never competes
  with the frame on screen for the GIL; it gives up after ``IDLE_WAIT_S`` and retries on the next request.
- Disable with ``GTWB_PLAYER_WARM=0`` (tests that count computations do).

The W24 Prefetcher (resources/prefetch.py, another module) may call ``warm_frame`` directly for its own L2 stage.
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from collections import deque
from typing import Any, cast

from ..api.protocols import Warmer
from ..resources import hooks

IDLE_WAIT_S = 3.0
_lock = threading.Condition()
_pending: deque = deque(maxlen=12)
_busy = 0                     # foreground player requests in flight
_thread: threading.Thread | None = None
stats: dict[str, Any] = {"scheduled": 0, "warmed": 0, "skipped_cached": 0, "dropped": 0, "errors": 0, "last_error": None}


_PRESSURE: dict[str, Any] = {"depth_cap": None, "paused": False}   # set by the memory / hang guard
_depth_memo: dict[str, Any] = {"t": -1e9, "v": 1}
JOB_DEADLINE_S = 30.0


def enabled() -> bool:
    return os.environ.get("GTWB_PLAYER_WARM", "1") not in ("0", "false", "no") and not _PRESSURE["paused"]


def set_pressure(depth_cap: int | None = None, paused: bool = False) -> None:
    """Guard hook: cap the warm-up depth (None = configured) or pause it; restoring passes None / False."""
    _PRESSURE["depth_cap"] = None if depth_cap is None else max(0, int(depth_cap))
    _PRESSURE["paused"] = bool(paused)
    if paused:
        with _lock:
            stats["dropped"] += len(_pending)
            _pending.clear()


def configured_depth() -> int:
    """+-N frames: env GTWB_PLAYER_WARM_DEPTH, else the hardware policy (``player.warm.depth``), else 1."""
    env = os.environ.get("GTWB_PLAYER_WARM_DEPTH")
    if env and env.isdigit():
        return int(env)
    now = time.monotonic()
    if now - _depth_memo["t"] > 60:
        v = 1
        try:
            from .. import hardware as H
            if H.enabled():
                v = int(H.effective("player.warm.depth", default=1))
        except Exception:
            v = 1
        _depth_memo.update(t=now, v=max(0, min(8, v)))
    return int(_depth_memo["v"])


def depth() -> int:
    d = configured_depth()
    cap = _PRESSURE["depth_cap"]
    return d if cap is None else min(d, cap)


@contextlib.contextmanager
def foreground():
    """Mark a foreground request (the read-ahead thread waits while any is running)."""
    global _busy
    with _lock:
        _busy += 1
    try:
        yield
    finally:
        with _lock:
            _busy -= 1
            _lock.notify_all()


def foreground_count() -> int:
    """Foreground player requests in flight (the derived-tier writer yields to them, resources/persist.py)."""
    return _busy


def warm_frame(run, seq: str, index: int, sid: str | None = None, fields: list[str] | None = None) -> bool:
    """Build (or touch) the frame context of one frame and the given columns. Returns False when it was cached."""
    from . import vec
    from .derived import FRAME_CTX_CACHE, frame_context

    key = (*run.cache_key, seq, index, vec.enabled())
    cached = key in FRAME_CTX_CACHE
    fc = frame_context(run, seq, index)
    if sid and sid in fc.clouds:
        for name in fields or []:
            fc.column(sid, name)
    return not cached


def schedule_neighbours(run, seq: str, index: int, sid: str, fields: list[str]) -> None:
    if not enabled():
        return
    jobs = []
    d = depth()
    if d <= 0:
        return
    # i+1 first, then i-1, then i+2 ... i+d (forward d frames, backward 1: stepping is mostly forward)
    nxt: int | None = index
    order: list = []
    for k in range(d):
        nxt = run.next_index(seq, nxt) if nxt is not None else None
        order.append(nxt)
        if k == 0:
            order.append(run.prev_index(seq, index))
    for j in order:
        if j is not None:
            jobs.append((run, seq, j, sid, list(fields)))
    if not jobs:
        return
    global _thread
    with _lock:
        stats["dropped"] += sum(1 for p in _pending if (p[0].key, p[1], p[2], p[3]) not in
                                {(r.key, s, i, d) for r, s, i, d, _ in jobs})
        _pending.clear()
        _pending.extend(jobs)
        stats["scheduled"] += len(jobs)
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_worker, name="player-warm", daemon=True)
            _thread.start()
        _lock.notify_all()


def _worker() -> None:
    while True:
        with _lock:
            while not _pending:
                if not _lock.wait(timeout=30.0):
                    return          # idle: let the thread end, the next schedule starts a new one
            t0 = time.monotonic()
            while _busy > 0 and time.monotonic() - t0 < IDLE_WAIT_S:
                _lock.wait(timeout=0.05)
            if _busy > 0 or not _pending:
                continue
            job = _pending.popleft()
        try:
            from ..guard import background_job, feature_allowed
            if not feature_allowed("warm"):
                stats["dropped"] += 1
                continue
            with background_job("warm", JOB_DEADLINE_S, f"warm {job[1]}#{job[2]}"):
                warmed = warm_frame(*job)
            if warmed:
                stats["warmed"] += 1
            else:
                stats["skipped_cached"] += 1
        except Exception as e:
            stats["errors"] += 1
            stats["last_error"] = f"{type(e).__name__}: {e}"


def status() -> dict:
    with _lock:
        return {**stats, "pending": len(_pending), "foreground_in_flight": _busy, "enabled": enabled(),
                "depth": depth(), "guard": dict(_PRESSURE)}


# the module itself is the Warmer (its functions satisfy the Protocol); the kernel dispatches pressure / foreground here
hooks.register_warmer("sensors.warm", cast("Warmer", sys.modules[__name__]))
