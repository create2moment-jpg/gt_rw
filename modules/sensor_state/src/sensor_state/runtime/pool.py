"""Worker processes that can be ended one by one (DR-26). Standard library only.

``concurrent.futures.ProcessPoolExecutor`` cannot end a task that hangs and breaks as a whole when one worker dies. Here
every worker is a ``multiprocessing`` process with its own pipe and gets one task at a time from the coordinator, so

* a task that runs longer than ``timeout_s`` or kills its worker ends only that worker (``kill``), the others go on;
* such a task is tried once more, alone on a fresh worker, after the others are done; if it fails again it is reported;
* at most ``workers`` tasks are in flight, the rest are only keys in a list (the queue is bounded by construction);
* a worker is replaced after ``recycle_after`` tasks (memory that a library does not give back);
* Ctrl+C, an error or a normal end: every worker is killed and joined, none stays behind. A worker also ends by itself
  when its coordinator is gone (it watches the process sentinel of its parent), and it ignores SIGINT, so the
  coordinator alone decides.

The processes are started with the ``spawn`` method on every system: the same behaviour on Windows and Linux and no
fork of a process that has threads (pyarrow, DuckDB).
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from typing import Any

from sensor_state.core.redact import safe_error
from sensor_state.runtime import resources

START_GRACE_S = 120.0  # a worker that has not said "started" after this long (plus the timeout) is ended
JOIN_S = 5.0
_ENV_LOCK = threading.Lock()


@dataclass(frozen=True)
class Failure:
    code: str  # WORKER_DIED, WORKER_TIMEOUT, WORKER_ERROR
    text: str


Target = Callable[[Any, str], Any]
OnResult = Callable[[str, Any, Failure | None], None]


def _watch_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    parent.join()  # returns when the coordinator has gone
    os._exit(1)


def _worker_main(conn: Connection, target: Target, init: Any, threads: int) -> None:
    with contextlib.suppress(ValueError, OSError):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    threading.Thread(target=_watch_parent, daemon=True).start()
    resources.limit_library_threads(threads)
    while True:
        try:
            key = conn.recv()
        except (EOFError, OSError):
            return
        if key is None:
            return
        try:
            conn.send(("start", None, None))
            reply = ("ok", target(init, key), resources.peak_memory_mb())
        except BaseException as exc:
            reply = ("error", safe_error(exc), None)
        try:
            conn.send(reply)
        except (OSError, ValueError, TypeError) as exc:  # a result that cannot be sent (too big, not picklable)
            try:
                conn.send(("error", safe_error(exc), None))
            except OSError:
                return


@dataclass
class _Slot:
    proc: Any = None
    conn: Connection | None = None
    key: str | None = None
    assigned: float = 0.0
    started: float | None = None
    done: int = 0


class WorkerPool:
    def __init__(self, target: Target, init: Any, *, workers: int, timeout_s: float = 0.0, recycle_after: int = 0,
                 threads: int | None = None, env: Mapping[str, str] | None = None) -> None:
        self.target, self.init = target, init
        self.workers = max(1, workers)
        self.timeout_s, self.recycle_after = timeout_s, recycle_after
        self.threads = resources.thread_budget(self.workers) if threads is None else threads
        self.env = dict(resources.thread_environment(self.workers) if env is None else env)
        self.ctx = multiprocessing.get_context("spawn")
        self.peak_mb = 0.0
        self._slots: list[_Slot] = []

    # -- processes ---------------------------------------------------------------------------------------------
    def _spawn(self, slot: _Slot) -> None:
        parent, child = self.ctx.Pipe()
        with _ENV_LOCK:  # the thread limits must be in the environment before numpy is imported in the child
            saved = {k: os.environ.get(k) for k in self.env}
            os.environ.update(self.env)
            try:
                proc = self.ctx.Process(target=_worker_main, args=(child, self.target, self.init, self.threads), daemon=True)
                proc.start()
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        child.close()
        slot.proc, slot.conn, slot.done = proc, parent, 0  # type: ignore[assignment]  # PipeConnection on Windows

    @staticmethod
    def _end(slot: _Slot, polite: bool) -> None:
        proc, conn = slot.proc, slot.conn
        slot.proc, slot.conn, slot.key, slot.started = None, None, None, None
        if proc is None:
            return
        if polite and conn is not None:
            with contextlib.suppress(OSError):
                conn.send(None)
            proc.join(JOIN_S)
        if proc.is_alive():
            proc.kill()
        proc.join(JOIN_S)
        if conn is not None:
            conn.close()

    # -- running -----------------------------------------------------------------------------------------------
    def run(self, keys: Iterable[str], on_result: OnResult) -> None:
        """Run ``target(init, key)`` for every key; ``on_result(key, value, failure)`` is called in the coordinator for
        each finished key (``failure`` is None on success). Retries come after the first pass."""
        pending = deque(keys)
        retry: list[str] = []
        try:
            self._pass(pending, min(self.workers, max(1, len(pending))), retry, on_result, final=False)
            for s in self._slots:  # the first workers are done before the retries start
                self._end(s, polite=True)
            self._pass(deque(retry), 1, [], on_result, final=True)  # alone on a fresh worker
        finally:
            for s in self._slots:
                self._end(s, polite=False)

    def _pass(self, pending: deque[str], n: int, retry: list[str], on_result: OnResult, final: bool) -> None:
        self._slots = [_Slot() for _ in range(n)]
        busy: dict[int, _Slot] = {}
        while pending or busy:
            for i, s in enumerate(self._slots):
                if pending and i not in busy and self._start(s, pending.popleft(), retry, on_result, final):
                    busy[i] = s
            waiting: list[Any] = [x for s in busy.values() for x in (s.conn, s.proc.sentinel)]
            wait(waiting, self._next_wakeup(busy.values()))
            for i, s in list(busy.items()):
                self._service(i, s, busy, retry, on_result, final)

    def _start(self, s: _Slot, key: str, retry: list[str], on_result: OnResult, final: bool) -> bool:
        """Give ``key`` to the worker of ``s``. A worker that died while it was idle (killed for memory, a crash in a library thread)
        is replaced, once more if the fresh one cannot be reached either; then the key is a WORKER_DIED like any other."""
        for fresh in (False, True):
            if fresh or s.proc is None or not s.proc.is_alive():
                self._end(s, polite=False)
                self._spawn(s)
            s.key, s.assigned, s.started = key, time.monotonic(), None
            assert s.conn is not None
            try:
                s.conn.send(key)
                return True
            except OSError:
                continue
        self._end(s, polite=False)
        failure = Failure("WORKER_DIED", "the worker process could not be reached (it ended before it got the task)")
        if final:
            on_result(key, None, failure)
        else:
            retry.append(key)
        return False

    def _next_wakeup(self, slots: Iterable[_Slot]) -> float | None:
        if self.timeout_s <= 0:
            return 1.0  # also wakes up to look at the clock for workers that never started
        now = time.monotonic()
        return max(0.05, min(self._deadline(s) - now for s in slots)) if slots else None

    def _deadline(self, s: _Slot) -> float:
        return (s.started + self.timeout_s) if s.started is not None else s.assigned + START_GRACE_S + max(self.timeout_s, 0.0)

    def _service(self, i: int, s: _Slot, busy: dict[int, _Slot], retry: list[str], on_result: OnResult, final: bool) -> None:
        assert s.conn is not None and s.proc is not None and s.key is not None
        key = s.key
        broken = False
        while True:
            try:
                if not s.conn.poll():
                    break
                kind, value, peak = s.conn.recv()
            except (EOFError, OSError):  # the other end is gone: the worker died
                broken = True
                break
            if kind == "start":
                s.started = time.monotonic()
                continue
            del busy[i]
            s.done += 1
            if peak:
                self.peak_mb = max(self.peak_mb, peak)
            if kind == "ok":
                on_result(key, value, None)
            else:
                self._end(s, polite=False)  # an error of the task itself is not tried again
                on_result(key, None, Failure("WORKER_ERROR", str(value)))
                return
            if self.recycle_after and s.done >= self.recycle_after:
                self._end(s, polite=True)
            else:
                s.key = None
            return
        failure: Failure | None = None
        if broken or not s.proc.is_alive():
            s.proc.join(JOIN_S)
            failure = Failure("WORKER_DIED", f"the worker process ended without a result (exit code {s.proc.exitcode})")
        elif (self.timeout_s > 0 or s.started is None) and time.monotonic() > self._deadline(s):
            failure = Failure("WORKER_TIMEOUT", f"no result after {self.timeout_s:g} s: the worker was ended")
        if failure is None:
            return
        del busy[i]
        self._end(s, polite=False)
        if final:
            on_result(key, None, failure)
        else:
            retry.append(key)
