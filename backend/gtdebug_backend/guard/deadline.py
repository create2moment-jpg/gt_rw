"""Deadlines and cancellation tokens (hang guard). Stdlib only.

Every guarded request / background job runs inside ``scope(...)``: a :class:`Token` with a deadline is installed on
the current thread and registered in the active set the watchdog scans. Long loops call :func:`checkpoint` between
frames / chunks; it raises :class:`DeadlineExceeded` (HTTP 504 ``deadline_exceeded``) when the deadline passed, the
job was cancelled (watchdog, ``cancel_job`` action, shed level) or the client disconnected.
"""
from __future__ import annotations

import contextlib
import itertools
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..api.errors import StoreError


class GuardError(StoreError):
    status = 503
    code = "guard_error"

    def __init__(self, message: str, details: Any = None, headers: dict | None = None):
        super().__init__(message, details)
        self.headers = dict(headers or {})


class MemoryPressure(GuardError):
    status = 503
    code = "memory_pressure"


class Busy(GuardError):
    status = 503
    code = "busy"


class DeadlineExceeded(GuardError):
    status = 504
    code = "deadline_exceeded"

    def __init__(self, message: str = "deadline exceeded (cancelled by the hang watchdog)", details: Any = None,
                 headers: dict | None = None):
        super().__init__(message, details, headers)


class AsyncDeadline(DeadlineExceeded):
    """Raised asynchronously inside a hung thread by the watchdog (no-arg constructor required)."""


_ids = itertools.count(1)
_local = threading.local()
_active_lock = threading.Lock()
_active: dict[int, Token] = {}


class Token:
    def __init__(self, cls: str, deadline_s: float | None, label: str = "", *, kind: str = "request",
                 feature: str | None = None, clock: Callable[[], float] = time.monotonic,
                 disconnected: Callable[[], bool] | None = None) -> None:
        self.id = next(_ids)
        self.cls, self.label, self.kind, self.feature = cls, label, kind, feature
        self.clock = clock
        self.started = clock()
        self.deadline = None if deadline_s is None else self.started + float(deadline_s)
        self.deadline_s = deadline_s
        self.cancelled: str | None = None
        self.thread_ident = threading.get_ident()
        self.thread_name = threading.current_thread().name
        self.progress: dict[str, Any] = {}
        self.disconnected = disconnected
        self._last_disc = 0.0
        self.hang_reported = False
        self.warned: set[float] = set()

    def elapsed(self) -> float:
        return self.clock() - self.started

    def fraction(self) -> float | None:
        if not self.deadline_s:
            return None
        return self.elapsed() / float(self.deadline_s)

    def expired(self) -> bool:
        return self.deadline is not None and self.clock() >= self.deadline

    def cancel(self, reason: str) -> None:
        if self.cancelled is None:
            self.cancelled = reason

    def check(self, **progress: Any) -> None:
        if progress:
            self.progress.update(progress)
        if self.cancelled is None and self.disconnected is not None:
            now = self.clock()
            if now - self._last_disc >= 0.5:
                self._last_disc = now
                with contextlib.suppress(Exception):
                    if self.disconnected():
                        self.cancel("client disconnected")
        if self.cancelled is None and self.expired():
            self.cancel(f"deadline {self.deadline_s:g} s exceeded")
        if self.cancelled is not None:
            raise DeadlineExceeded(f"{self.cls} {self.label}: {self.cancelled}",
                                   {"class": self.cls, "elapsed_s": round(self.elapsed(), 2),
                                    "deadline_s": self.deadline_s, "done": dict(self.progress),
                                    "reason": self.cancelled})

    def public(self) -> dict:
        return {"id": self.id, "class": self.cls, "label": self.label[:200], "kind": self.kind,
                "feature": self.feature, "elapsed_s": round(self.elapsed(), 2), "deadline_s": self.deadline_s,
                "fraction": None if self.fraction() is None else round(self.fraction() or 0.0, 3),
                "cancelled": self.cancelled, "thread": self.thread_name, "progress": dict(self.progress)}


def current() -> Token | None:
    return getattr(_local, "token", None)


def checkpoint(**progress: Any) -> None:
    """Call between frames / chunks of long work: raises DeadlineExceeded when the current job must stop."""
    t = current()
    if t is not None:
        t.check(**progress)


def chunked(items: Iterable[Any], every: int = 1, what: str = "items") -> Iterator[Any]:
    """Iterate with a checkpoint every ``every`` items (progress = count done)."""
    for n, x in enumerate(items):
        if n % max(1, every) == 0:
            checkpoint(**{what: n})
        yield x


def active() -> list[Token]:
    with _active_lock:
        return list(_active.values())


def find(token_id: int) -> Token | None:
    with _active_lock:
        return _active.get(int(token_id))


@contextlib.contextmanager
def scope(cls: str, deadline_s: float | None, label: str = "", *, kind: str = "request", feature: str | None = None,
          clock: Callable[[], float] = time.monotonic, disconnected: Callable[[], bool] | None = None
          ) -> Iterator[Token]:
    tok = Token(cls, deadline_s, label, kind=kind, feature=feature, clock=clock, disconnected=disconnected)
    prev = current()
    _local.token = tok
    with _active_lock:
        _active[tok.id] = tok
    try:
        yield tok
    finally:
        with _active_lock:
            _active.pop(tok.id, None)
        _local.token = prev


def run_with_token(tok: Token | None, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
    """Run ``fn`` on this thread with ``tok`` installed (worker-pool propagation)."""
    prev = current()
    _local.token = tok
    try:
        return fn(*a, **kw)
    finally:
        _local.token = prev
