"""Memory and hang guard with an adaptive controller (owner requirement 2026-11-30: "the system must not crash or
hang"). Guide: features/hardware_profiles.md and features/resource_management.md ("Memory guard").

Pieces (all stdlib):
  core.Guard         levels ok / soft / high / shed, controller, advisor, hang watchdog (``tick()`` every 1-2 s)
  control            knobs + controller (advise | auto (default) | auto_aggressive), hysteresis, LIFO restore
  advisor            trend predictors, advisories that resolve themselves
  admission          per-class slots + memory headroom, bounded queue, 503 memory_pressure / busy
  deadline           tokens, ``checkpoint()``, 504 deadline_exceeded
  singleflight, pool bounded waits, bounded worker pool for CPU-heavy work
  actions            POST /api/guard/actions/{id}
  http               the server hook (``serve``), /api/health fast path, /api/guard routes

API for other modules (cheap, safe to call anywhere):
    from gtdebug_backend import guard
    guard.checkpoint(frames=i)              # in long loops: stop on deadline / cancel / client disconnect
    guard.chunked(frames, every=1)          # iterate with checkpoints
    with guard.admit("aggregate", est_bytes): ...   # declare a peak estimate (503 when it does not fit)
    guard.feature_allowed("background")     # False while paused (pressure, user, hangs)
    guard.pace(frames=i)                    # loops of batch work: checkpoint + wait while a background job is paused
    guard.points_cap(requested) -> (max, decimated)
    guard.run_heavy(fn, *args)              # on the bounded worker pool, with the caller's deadline
"""
from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from .deadline import (
    AsyncDeadline,
    Busy,
    DeadlineExceeded,
    GuardError,
    MemoryPressure,
    checkpoint,
    chunked,
    current,
    scope,
)

_lock = threading.Lock()
_guard: Any = None
_app_ref: Any = None


def get() -> Any:
    """The process-wide Guard (created on first use, watchdog thread not started)."""
    global _guard
    if _guard is None:
        with _lock:
            if _guard is None:
                _guard = _build()
    return _guard


def set_guard(g: Any) -> Any:
    """Tests: install a Guard built with fakes (None = rebuild on next use). Returns the previous one."""
    global _guard
    prev, _guard = _guard, g
    return prev


def _build() -> Any:
    from ..resources import hooks as WH
    from ..resources import prefetch as PF
    from ..resources.registry import registry
    from . import actions as A
    from .core import Guard

    last = {"replay_batch": object()}

    def push_replay(v: Any) -> None:
        if v != last["replay_batch"] and A.live_url():
            last["replay_batch"] = v
            A.live_post({"replay_batch_cap": v}, timeout=1.0)

    g = Guard(registry=registry, hooks={"prefetch": PF.set_pressure, "prefetch_clear": PF.clear_all,
                                        "warm": WH.set_pressure, "replay_batch": push_replay})
    try:
        from .. import hardware as H
        from .pool import WorkerPool
        workers = int(H.effective("server.workers", default=2))
    except Exception:
        from .pool import WorkerPool
        workers = 2
    g.pool = WorkerPool(workers)
    return g


def start(app: Any = None) -> Any:
    """Start the watchdog thread (server main only; env GTWB_GUARD=0 disables it)."""
    global _app_ref
    g = get()
    if app is not None:
        _app_ref = app
    if os.environ.get("GTWB_GUARD", "1").lower() not in ("0", "false", "no", "off"):
        g.start()
    return g


def admit(cls: str, est_bytes: int | None = None, label: str = "") -> contextlib.AbstractContextManager:
    return get().admission.admit(cls, est_bytes, label)


def feature_allowed(feature: str) -> bool:
    g = _guard
    return True if g is None else g.feature_allowed(feature)


def pace(feature: str = "background", max_wait_s: float = 600.0, **progress: Any) -> None:
    """Between frames / chunks of batch work (studies, evidence, summary, explain, trainprobe): ``checkpoint()``
    (deadline, cancel, disconnect) and, inside a background *job* (``background_job`` / pool worker units), wait
    while ``feature`` is paused by the guard (pressure, user pause, hangs), checking the deadline every 0.25 s.
    Foreground requests are never paused (the user is waiting for them); the deadline still bounds every wait."""
    checkpoint(**progress)
    g = _guard
    if g is None:
        return
    tok = current()
    if tok is None or tok.kind != "job":
        return
    feat = tok.feature or feature
    t0 = time.monotonic()
    while not g.feature_allowed(feat) and time.monotonic() - t0 < max_wait_s:
        tok.progress["paused"] = feat
        time.sleep(0.25)
        checkpoint()
    tok.progress.pop("paused", None)


def points_cap(requested: int | None) -> tuple[int | None, bool]:
    g = _guard
    return (requested, False) if g is None else g.points_cap(requested)


def run_heavy(fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
    return get().pool.run(fn, *a, **kw)


@contextlib.contextmanager
def background_job(feature: str, deadline_s: float, label: str = "") -> Iterator[Any]:
    """A background job (prefetch item, warm-up, study) under a deadline, attributed to ``feature`` for hang counts."""
    with scope(feature, deadline_s, label, kind="job", feature=feature) as tok:
        yield tok


__all__ = ["AsyncDeadline", "Busy", "DeadlineExceeded", "GuardError", "MemoryPressure", "admit", "background_job",
           "checkpoint", "chunked", "current", "feature_allowed", "get", "pace", "points_cap", "run_heavy", "scope",
           "set_guard", "start"]
