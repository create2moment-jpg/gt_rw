"""One time limit for the whole page. After it the running database queries of the watched runs are stopped, again and again: a single stop is lost when it
comes while Python works between two queries."""

from __future__ import annotations

import threading
import time
from types import TracebackType

from sensor_state.metrics.rows import Run

EVERY_S = 0.2


class OutOfTime(Exception):
    """The time was over before this part began."""


class Deadline:
    """``with Deadline(800) as d``: ``d.watch(run)``, ``d.check()`` before a part, ``d.passed()`` after a failure. None or 0: no limit."""

    def __init__(self, limit_s: float | None) -> None:
        self.limit_s = float(limit_s) if limit_s and limit_s > 0 else None
        self._end = None if self.limit_s is None else time.monotonic() + self.limit_s
        self._runs: list[Run] = []
        self._done = threading.Event()

    @property
    def text(self) -> str:
        return f"not enough time (limit {self.limit_s or 0:g} s); make the report again with a higher time limit"

    def passed(self) -> bool:
        return self._end is not None and time.monotonic() >= self._end

    def check(self) -> None:
        if self.passed():
            raise OutOfTime(self.text)

    def watch(self, run: Run) -> Run:
        self._runs.append(run)
        return run

    def _stop_queries(self) -> None:
        if self._done.wait(self.limit_s):
            return
        while not self._done.wait(EVERY_S):
            for run in list(self._runs):
                run.con.interrupt()

    def __enter__(self) -> Deadline:
        if self.limit_s is not None:
            threading.Thread(target=self._stop_queries, daemon=True, name="report-deadline").start()
        return self

    def __exit__(self, kind: type[BaseException] | None, exc: BaseException | None, trace: TracebackType | None) -> None:
        self._done.set()
