"""One calculation of the module at a time, as its own process with a time limit; it can be cancelled, and the last answers are kept."""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from .. import procrun
from ..api.errors import BadRequest, StoreError
from ..resources.registry import MappingCache
from . import metrics_cli as CLI

KEEP = 50
WAIT_S = 30.0          # how long a request waits for the calculation of somebody else


class Busy(StoreError):
    status = 409
    code = "busy"


class Cancelled(StoreError):
    status = 409
    code = "cancelled"


class TooSlow(StoreError):
    status = 504
    code = "timeout"


class AnswerCache:
    """The last ``KEEP`` answers (small JSON documents), registered with the memory budget of the workbench."""

    def __init__(self) -> None:
        self._answers: OrderedDict[tuple, Any] = OrderedDict()
        self.registered = MappingCache("sensor_state.metrics", self._answers, max_items=KEEP)

    def get(self, key: tuple) -> Any | None:
        c = self.registered
        with c.lock:
            hit = self._answers.get(key)
            c.touch(hit is not None)
            if hit is not None:
                self._answers.move_to_end(key)
        return hit

    def put(self, key: tuple, value: Any) -> None:
        c = self.registered
        with c.lock:
            self._answers[key] = value
        c.added(key)


class _Ticket:
    def __init__(self, client: str) -> None:
        self.client = client
        self.cancelled = False
        self.proc: procrun.Popen | None = None

    def cancel(self) -> None:
        self.cancelled = True
        if self.proc is not None:
            self.proc.kill()             # a no-op when it has ended


class Runner:
    """The single slot. A new request of a browser tab replaces the one that tab still has (it asked for something else since);
    requests of different tabs wait for each other, at most ``WAIT_S``."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._busy: _Ticket | None = None
        self._latest: dict[str, _Ticket] = {}

    def cancel(self, client: str) -> bool:
        with self._cv:
            t = self._latest.get(client)
            if t is not None:
                t.cancel()
                self._cv.notify_all()
            return t is not None

    def run(self, client: str, argv: list[str], timeout: float, done: Callable[[], Any | None] = lambda: None) -> Any:
        """The JSON the command prints. ``done``: asked again when the slot is free (somebody may have calculated the same)."""
        env = CLI.environment()
        t = _Ticket(client)
        with self._cv:
            old = self._latest.get(client)
            if old is not None:
                old.cancel()
                self._cv.notify_all()
            self._latest[client] = t
            until = time.monotonic() + WAIT_S
            while self._busy is not None and not t.cancelled:
                left = until - time.monotonic()
                if left <= 0:
                    self._forget(t)
                    raise Busy("Another calculation is still running. Try again in a moment, or cancel it where it was started.")
                self._cv.wait(left)
            if t.cancelled:
                self._forget(t)
                raise Cancelled("cancelled")
            self._busy = t
        try:
            have = done()
            return have if have is not None else self._start(t, argv, env, timeout)
        finally:
            with self._cv:
                self._busy = None
                self._forget(t)
                self._cv.notify_all()

    def _forget(self, t: _Ticket) -> None:
        if self._latest.get(t.client) is t:
            del self._latest[t.client]

    def _start(self, t: _Ticket, argv: list[str], env: dict[str, str], timeout: float) -> Any:
        proc = procrun.start(argv, env=env, stdout=procrun.PIPE, stderr=procrun.PIPE)
        with self._cv:                                # a cancel that came while the process started
            t.proc = proc
            if t.cancelled:
                proc.kill()
        try:
            out, err = proc.communicate(timeout=timeout)
        except procrun.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise TooSlow(f"Stopped after {timeout:g} s without an answer. Narrow the selection (for example one recording), or raise "
                          "the time limit of the metrics in the settings (sensor_state.metrics_timeout_s).") from None
        if t.cancelled:
            raise Cancelled("cancelled")
        return parse(proc.returncode, out, err)


def parse(code: int, out: bytes, err: bytes) -> Any:
    """The answer of a finished command, out of the envelope the module's main command line puts around it; else its message for people."""
    try:
        doc = json.loads(out)
    except ValueError:
        doc = None
    envelope = doc if isinstance(doc, dict) and "exit_code" in doc and "result" in doc else None
    if code == 0:
        if doc is None:
            raise StoreError("The sensor_state module gave no readable answer. Is its version older than the workbench?")
        return envelope["result"] if envelope else doc
    lines = [x for x in err.decode("utf-8", "replace").splitlines() if x.strip()]
    said = [str(p.get("text", "")) for p in envelope.get("problems") or [] if isinstance(p, dict)] if envelope else [x[7:] for x in lines if x.startswith("error: ")]
    msg = " ".join(x for x in said if x)
    if msg and code == 2:
        raise BadRequest(msg)
    raise StoreError(msg or f"The sensor_state module stopped with an error (code {code}): {(lines or ['no message'])[-1][:300]}")
