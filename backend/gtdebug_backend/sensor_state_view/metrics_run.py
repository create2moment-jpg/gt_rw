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
WAIT_S = 20.0          # how long a request waits for the calculation of somebody else; below the 30 s after which the guard of the server reports a hang


class Busy(StoreError):
    status = 409
    code = "busy"


class Cancelled(StoreError):
    status = 409
    code = "cancelled"


class TooSlow(StoreError):
    status = 504
    code = "timeout"


class RangesDiffer(StoreError):
    """Two runs were matched within different evaluation ranges. ``details``: as the module gives them (``range``, ``range_text``, ``ranges``, ``match``)."""
    status = 409
    code = "ranges_differ"


class AreasDiffer(StoreError):
    """One of two runs was matched before ignore areas counted nowhere. ``details``: ``match``, the match sets to make again."""
    status = 409
    code = "areas_differ"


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
    def __init__(self, client: str, busy: str, long: bool) -> None:
        self.client = client
        self.busy, self.long = busy, long
        self.cancelled = False
        self.proc: procrun.Popen | None = None

    def cancel(self) -> None:
        self.cancelled = True
        if self.proc is not None:
            self.proc.kill()             # a no-op when it has ended


class Runner:
    """The single slot. A new request of a browser tab replaces the one that tab still has (it asked for something else since);
    requests of different tabs wait for each other, at most ``WAIT_S``, and not at all for a ``long`` one."""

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

    def run(self, client: str, argv: list[str], timeout: float, done: Callable[[], Any | None] = lambda: None,
            read: Callable[[int, bytes, bytes], Any] | None = None,
            busy: str = "Another calculation is still running. Try again in a moment, or cancel it where it was started.",
            long: bool = False, wait_s: float | None = None) -> Any:
        """The JSON the command prints. ``done``: asked again when the slot is free (somebody may have calculated the same). ``read``: how the
        finished command is understood (``parse``). ``busy``: what somebody who waited in vain for this one is told. ``long``:
        it takes minutes, so the others are told at once. ``wait_s``: how long this one waits itself, instead of ``WAIT_S``; for work no request waits for."""
        env = CLI.environment()
        t = _Ticket(client, busy, long)
        with self._cv:
            old = self._latest.get(client)
            if old is not None:
                old.cancel()
                self._cv.notify_all()
            self._latest[client] = t
            until = time.monotonic() + (WAIT_S if wait_s is None else wait_s)
            while self._busy is not None and not t.cancelled:
                left = 0.0 if self._busy.long else until - time.monotonic()
                if left <= 0:
                    self._forget(t)
                    raise Busy(self._busy.busy)
                self._cv.wait(left)
            if t.cancelled:
                self._forget(t)
                raise Cancelled("cancelled")
            self._busy = t
        try:
            have = done()
            return have if have is not None else self._start(t, argv, env, timeout, read or parse)
        finally:
            with self._cv:
                self._busy = None
                self._forget(t)
                self._cv.notify_all()

    def _forget(self, t: _Ticket) -> None:
        if self._latest.get(t.client) is t:
            del self._latest[t.client]

    def _start(self, t: _Ticket, argv: list[str], env: dict[str, str], timeout: float, read: Callable[[int, bytes, bytes], Any]) -> Any:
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
        return read(proc.returncode, out, err)


def parse_match(code: int, out: bytes, err: bytes) -> dict[str, Any]:
    """The answer of ``match``. It ends with 1 when some recordings had a problem (they are not in the scene facts, or failed), but it has written the
    match set of the others: that is a result, with what the module said as ``note``."""
    if code == 1:
        try:
            doc = json.loads(out)
        except ValueError:
            doc = None
        result = doc.get("result") if isinstance(doc, dict) else None
        if isinstance(doc, dict) and isinstance(result, dict) and result.get("match_set_id"):
            said = [str(p.get("text", "")) for p in doc.get("problems") or [] if isinstance(p, dict)]
            more = f" (and {len(said) - 3} more)" if len(said) > 3 else ""
            return {**result, "note": " ".join(x for x in said[:3] if x) + more}
    return parse(code, out, err)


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
    if envelope and any(isinstance(p, dict) and p.get("code") == "RANGES_DIFFER" for p in envelope.get("problems") or []):
        raise RangesDiffer(msg, envelope["result"])
    if envelope and any(isinstance(p, dict) and p.get("code") == "AREAS_DIFFER" for p in envelope.get("problems") or []):
        raise AreasDiffer(msg, envelope["result"])
    if msg and code == 2:
        raise BadRequest(msg)
    raise StoreError(msg or f"The sensor_state module stopped with an error (code {code}): {(lines or ['no message'])[-1][:300]}")
