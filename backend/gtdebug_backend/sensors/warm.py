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
import threading
import time
from collections import deque
from typing import Any

IDLE_WAIT_S = 3.0
_lock = threading.Condition()
_pending: deque = deque(maxlen=4)
_busy = 0                     # foreground player requests in flight
_thread: threading.Thread | None = None
stats: dict[str, Any] = {"scheduled": 0, "warmed": 0, "skipped_cached": 0, "dropped": 0, "errors": 0, "last_error": None}


def enabled() -> bool:
    return os.environ.get("GTWB_PLAYER_WARM", "1") not in ("0", "false", "no")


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
    nxt = run.next_index(seq, index)
    prv = run.prev_index(seq, index)
    for j in (nxt, prv):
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
            if warm_frame(*job):
                stats["warmed"] += 1
            else:
                stats["skipped_cached"] += 1
        except Exception as e:
            stats["errors"] += 1
            stats["last_error"] = f"{type(e).__name__}: {e}"


def status() -> dict:
    with _lock:
        return {**stats, "pending": len(_pending), "foreground_in_flight": _busy, "enabled": enabled()}
