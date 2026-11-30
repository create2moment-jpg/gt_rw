"""Bounded worker pool for CPU-heavy work, sized by the hardware policy (``server.workers``). Stdlib only.

``run(fn, ...)`` executes ``fn`` on a pool thread with the caller's cancellation token, so the HTTP thread only waits
(bounded by the token's deadline) and accept / health / interactive routes keep their threads. Pure-Python loops in
``fn`` should still call ``guard.checkpoint()`` between chunks: under the GIL a pool thread competes with the HTTP
threads, the checkpoints are the yield points. A full pool queues at most ``queue_max`` jobs, then 503 ``busy``.
"""
from __future__ import annotations

import concurrent.futures as cf
import threading
import time
from collections.abc import Callable
from typing import Any

from .. import stages as ST
from . import deadline as DL


class WorkerPool:
    def __init__(self, workers: int, queue_max: int | None = None, name: str = "gtwb-heavy") -> None:
        self.workers = max(1, int(workers))
        self.queue_max = int(queue_max if queue_max is not None else self.workers * 4)
        self._ex = cf.ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix=name)
        self._lock = threading.Lock()
        self.busy = 0
        self.queued = 0
        self.saturated_since: float | None = None
        self.stats = {"submitted": 0, "completed": 0, "timeouts": 0, "rejected": 0, "errors": 0}

    def _enter(self) -> None:
        with self._lock:
            self.queued -= 1
            self.busy += 1
            if self.busy >= self.workers and self.saturated_since is None:
                self.saturated_since = time.monotonic()

    def _leave(self) -> None:
        with self._lock:
            self.busy -= 1
            if self.busy < self.workers:
                self.saturated_since = None

    def run(self, fn: Callable[..., Any], *a: Any, timeout_s: float | None = None, **kw: Any) -> Any:
        tok = DL.current()
        with self._lock:
            if self.queued >= self.queue_max:
                self.stats["rejected"] += 1
                raise DL.Busy(f"worker pool full ({self.workers} busy, {self.queued} queued)",
                              {"workers": self.workers, "queued": self.queued}, {"Retry-After": "5"})
            self.queued += 1
            self.stats["submitted"] += 1

        t_sub = time.perf_counter()

        def job() -> Any:
            ST.add_stage("queue_wait", (time.perf_counter() - t_sub) * 1000.0, "worker pool")
            self._enter()
            if tok is not None:
                tok.thread_ident = threading.get_ident()    # the watchdog cancels the thread doing the work
                tok.thread_name = threading.current_thread().name
            try:
                return DL.run_with_token(tok, fn, *a, **kw)
            finally:
                self._leave()

        fut = ST.submit(self._ex, job)    # the request's stage recorder follows the job onto the pool thread
        limit = timeout_s
        if tok is not None and tok.deadline is not None:
            left = max(0.0, tok.deadline - tok.clock())
            limit = left if limit is None else min(limit, left)
        t0 = time.monotonic()
        while True:
            step = 0.25 if limit is None else max(0.0, min(0.25, limit - (time.monotonic() - t0)))
            try:
                res = fut.result(timeout=step)
                self.stats["completed"] += 1
                return res
            except cf.TimeoutError:
                if tok is not None and tok.cancelled is not None:
                    self.stats["timeouts"] += 1
                    raise DL.DeadlineExceeded(f"{tok.cls}: {tok.cancelled}", {"done": dict(tok.progress)}) from None
                if limit is not None and time.monotonic() - t0 >= limit:
                    self.stats["timeouts"] += 1
                    if tok is not None:
                        tok.cancel("deadline exceeded in the worker pool")
                    raise DL.DeadlineExceeded(f"worker pool job exceeded {limit:.1f} s",
                                              {"done": dict(tok.progress) if tok else {}}) from None
            except DL.GuardError:
                raise
            except Exception:
                self.stats["errors"] += 1
                raise

    def status(self) -> dict:
        with self._lock:
            sat = None if self.saturated_since is None else round(time.monotonic() - self.saturated_since, 1)
            return {"workers": self.workers, "busy": self.busy, "queued": self.queued, "saturated_s": sat,
                    **self.stats}

    def shutdown(self) -> None:
        self._ex.shutdown(wait=False, cancel_futures=True)
