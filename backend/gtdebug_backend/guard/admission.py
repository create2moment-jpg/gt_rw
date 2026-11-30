"""Admission control for heavy requests (memory guard). Stdlib only.

Each request class has ``slots`` concurrent executions and a default peak-memory estimate; a request may declare its
own estimate (points x fields x bytes, frames in range). A request is admitted when a slot is free AND its estimate
fits in the memory headroom (``headroom()`` = bytes the guard allows to be in flight now). Otherwise it waits, at most
``queue_timeout_s`` and only if fewer than ``4 x slots`` requests already wait for that class; else HTTP 503
``memory_pressure`` / ``busy`` with the size estimate and Retry-After. No wait is unbounded.
"""
from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

from ..stages import add_stage
from .deadline import Busy, MemoryPressure

MB = 1024 ** 2


class Admission:
    def __init__(self, classes: dict[str, dict], *, headroom: Callable[[], int | None] = lambda: None,
                 shed: Callable[[], bool] = lambda: False, queue_timeout_s: float = 10.0, retry_after_s: int = 5,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.classes = {k: dict(v) for k, v in classes.items()}
        self.headroom = headroom
        self.shed = shed
        self.queue_timeout_s = float(queue_timeout_s)
        self.retry_after_s = int(retry_after_s)
        self.clock = clock
        self.slot_scale = 1.0         # controller knob: < 1 halves the concurrent heavy requests
        self._cv = threading.Condition()
        self.running: dict[str, int] = {}
        self.waiting: dict[str, int] = {}
        self.inflight_bytes = 0
        self.busy_since: dict[str, float | None] = {}
        self.stats: dict[str, Any] = {"admitted": 0, "rejected_memory": 0, "rejected_busy": 0, "rejected_shed": 0,
                                      "waits": 0, "wait_s_total": 0.0, "last_wait_s": 0.0, "last_rejection": None}

    def slots(self, cls: str) -> int:
        base = int((self.classes.get(cls) or {}).get("slots", 4))
        return max(1, int(base * self.slot_scale))

    def estimate(self, cls: str, est_bytes: int | None) -> int:
        if est_bytes is not None:
            return int(est_bytes)
        return int(float((self.classes.get(cls) or {}).get("est_mb", 64)) * MB)

    def _fits(self, cls: str, need: int) -> tuple[bool, str]:
        if self.running.get(cls, 0) >= self.slots(cls):
            return False, "busy"
        room = self.headroom()
        if room is not None and self.inflight_bytes + need > room and self.inflight_bytes > 0:
            return False, "memory"
        if room is not None and need > room:
            return False, "memory"
        return True, ""

    def _reject(self, kind: str, cls: str, need: int, msg: str) -> None:
        self.stats["rejected_" + kind] += 1
        room = self.headroom()
        details = {"class": cls, "estimate_mb": round(need / MB, 1),
                   "headroom_mb": None if room is None else round(room / MB, 1),
                   "inflight_mb": round(self.inflight_bytes / MB, 1), "running": self.running.get(cls, 0),
                   "slots": self.slots(cls), "retry_after_s": self.retry_after_s}
        self.stats["last_rejection"] = {"kind": kind, **details, "at": time.time()}
        err = (Busy if kind == "busy" else MemoryPressure)(msg, details, {"Retry-After": str(self.retry_after_s)})
        raise err

    @contextlib.contextmanager
    def admit(self, cls: str, est_bytes: int | None = None, label: str = "") -> Iterator[int]:
        need = self.estimate(cls, est_bytes)
        t_in = time.perf_counter()
        with self._cv:
            if self.shed():
                self._reject("shed", cls, need, f"memory pressure: the server is shedding load; {cls} request "
                             f"({need / MB:.0f} MB estimated) refused, retry in {self.retry_after_s} s")
            ok, why = self._fits(cls, need)
            if not ok:
                if self.waiting.get(cls, 0) >= 4 * self.slots(cls):
                    self._reject("busy" if why == "busy" else "memory", cls, need,
                                 f"too many queued {cls} requests; retry in {self.retry_after_s} s")
                self.waiting[cls] = self.waiting.get(cls, 0) + 1
                self.stats["waits"] += 1
                t0 = self.clock()
                try:
                    while True:
                        left = self.queue_timeout_s - (self.clock() - t0)
                        if left <= 0:
                            break
                        self._cv.wait(timeout=min(left, 0.25))
                        if self.shed():
                            break
                        ok, why = self._fits(cls, need)
                        if ok:
                            break
                finally:
                    self.waiting[cls] -= 1
                    w = self.clock() - t0
                    self.stats["wait_s_total"] += w
                    self.stats["last_wait_s"] = round(w, 3)
                if not ok or self.shed():
                    if self.shed():
                        self._reject("shed", cls, need, "memory pressure: shedding load")
                    if why == "busy":
                        self._reject("busy", cls, need, f"all {self.slots(cls)} {cls} slots busy for "
                                     f"{self.queue_timeout_s:g} s; retry in {self.retry_after_s} s")
                    room = self.headroom()
                    self._reject("memory", cls, need, f"not enough memory for this {cls} request: needs ~"
                                 f"{need / MB:.0f} MB, {0 if room is None else room / MB:.0f} MB available to "
                                 f"requests now; retry in {self.retry_after_s} s or reduce the range / density")
            self.running[cls] = self.running.get(cls, 0) + 1
            self.inflight_bytes += need
            self.stats["admitted"] += 1
            if self.running[cls] >= self.slots(cls) and self.busy_since.get(cls) is None:
                self.busy_since[cls] = self.clock()
        # W31: admission wait of this request (0 when a slot was free) -> Server-Timing queue_wait
        add_stage("queue_wait", (time.perf_counter() - t_in) * 1000.0, f"admission {cls}")
        try:
            yield need
        finally:
            with self._cv:
                self.running[cls] -= 1
                self.inflight_bytes = max(0, self.inflight_bytes - need)
                if self.running[cls] < self.slots(cls):
                    self.busy_since[cls] = None
                self._cv.notify_all()

    def saturated_for(self, now: float | None = None) -> dict[str, float]:
        now = self.clock() if now is None else now
        with self._cv:
            return {c: now - t for c, t in self.busy_since.items() if t is not None}

    def status(self) -> dict:
        with self._cv:
            return {"running": dict(self.running), "waiting": dict(self.waiting),
                    "queue_depth": sum(self.waiting.values()), "inflight_mb": round(self.inflight_bytes / MB, 1),
                    "slot_scale": self.slot_scale, "slots": {c: self.slots(c) for c in self.classes},
                    **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.stats.items()}}
