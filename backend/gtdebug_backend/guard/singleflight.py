"""Single-flight with bounded waits (hang guard). Drop-in pattern for store.LRU.get (another module).

Concurrent callers of ``do(key, fn)`` share one computation. A waiter never waits forever: it polls in short steps,
stops when its own deadline passes (``checkpoint``), when ``timeout_s`` elapses (:class:`~.deadline.Busy`) or when the
computing thread died (then the waiter computes itself). The entry is always released when the owner raises.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from .deadline import Busy, checkpoint


class _Flight:
    __slots__ = ("done", "error", "owner", "started", "value")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None
        self.owner = threading.current_thread()
        self.started = time.monotonic()


class SingleFlight:
    def __init__(self, timeout_s: float = 60.0, poll_s: float = 0.1) -> None:
        self.timeout_s, self.poll_s = float(timeout_s), float(poll_s)
        self._lock = threading.Lock()
        self._flights: dict[Any, _Flight] = {}
        self.stats = {"computed": 0, "shared": 0, "timeouts": 0, "dead_owner": 0, "errors": 0}

    def do(self, key: Any, fn: Callable[[], Any]) -> Any:
        with self._lock:
            f = self._flights.get(key)
            owner = f is None
            if owner:
                f = self._flights[key] = _Flight()
        assert f is not None
        if owner:
            try:
                f.value = fn()
                self.stats["computed"] += 1
                return f.value
            except BaseException as e:
                f.error = e
                self.stats["errors"] += 1
                raise
            finally:
                with self._lock:
                    if self._flights.get(key) is f:
                        del self._flights[key]
                f.done.set()
        t0 = time.monotonic()
        while not f.done.wait(self.poll_s):
            checkpoint()   # the waiter's own deadline / cancellation
            if not f.owner.is_alive():
                self.stats["dead_owner"] += 1
                with self._lock:
                    if self._flights.get(key) is f:
                        del self._flights[key]
                return self.do(key, fn)
            if time.monotonic() - t0 > self.timeout_s:
                self.stats["timeouts"] += 1
                raise Busy(f"waited {self.timeout_s:g} s for a shared computation of {key!r} that has not finished",
                           {"key": repr(key)[:200], "running_s": round(time.monotonic() - f.started, 1)},
                           {"Retry-After": "5"})
        if f.error is not None:
            return self.do(key, fn)    # the owner failed: compute ourselves (its exception was its own)
        self.stats["shared"] += 1
        return f.value

    def inflight(self) -> int:
        with self._lock:
            return len(self._flights)
