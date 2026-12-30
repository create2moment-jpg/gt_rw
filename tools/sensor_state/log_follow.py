"""The output of a program that writes to its own log, passed on as DEBUG lines of the run log, a few at a time.

    f = Follower(Path("chunks/night_c000/log.txt"), "evaluator", print)
    f.poll()   # every few seconds: "DEBUG evaluator | Restoring the checkpoint"

Bounded, because Run Control loads only the end of a long log: ``BURST`` lines at once (a start-up), then about one a minute, always the newest. How many were
left out is said. Standard library only.
"""

from __future__ import annotations

import contextlib
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

BURST = 40
POLL_S = 5.0
REFILL_S = 60.0
LINE_MAX = 200
READ_MAX = 1_000_000  # bytes of one poll; of more only the end is read
_COLOUR = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class Follower:
    """``start``: position in the log to begin at, for a log that earlier runs wrote to as well. ``say`` gets each line without its time."""

    def __init__(self, log: Path, name: str, say: Callable[[str], None], *, start: int = 0, clock: Callable[[], float] = time.monotonic) -> None:
        self.log, self.name, self.say, self.clock = log, name, say, clock
        self.at = start
        self.rest = b""  # a line without its end yet
        self.tokens, self.since = float(BURST), clock()
        self.waiting, self.skipped = "", 0  # the newest line that was not passed on, and how many before it
        self.told = False

    def _new_lines(self) -> list[str]:
        try:
            size = self.log.stat().st_size
            if size < self.at:  # begun anew: the part is tried again
                self.at, self.rest = 0, b""
            if size == self.at:
                return []
            with self.log.open("rb") as fh:
                if size - self.at > READ_MAX:
                    self.at, self.rest = size - READ_MAX, b""
                fh.seek(self.at)
                data = fh.read(READ_MAX)
        except OSError:
            return []
        self.at += len(data)
        *whole, self.rest = (self.rest + data).split(b"\n")
        self.rest = self.rest[-READ_MAX:]
        out = []
        for raw in whole:
            # of a progress bar only its last state; "+ " is the command itself
            line = _COLOUR.sub("", raw.decode("utf-8", errors="replace")).rstrip().rsplit("\r", 1)[-1].rstrip()
            if line.strip() and not line.startswith("+ "):
                out.append(line if len(line) <= LINE_MAX else line[: LINE_MAX - 1] + "…")
        return out

    def _pass_on(self, line: str) -> None:
        self.tokens -= 1
        left, self.waiting, self.skipped = self.skipped, "", 0
        self.say(f"DEBUG {self.name} | {f'({left} lines left out) ' if left else ''}{line}")

    def poll(self) -> None:
        """Pass on what is new. Never raises for a log that is missing or cannot be read."""
        now = self.clock()
        self.tokens = min(float(BURST), self.tokens + (now - self.since) / REFILL_S)
        self.since = now
        for line in self._new_lines():
            if self.tokens >= 1 and not self.waiting:
                self._pass_on(line)
                continue
            if not self.told:
                self.told = True
                self.say(f"DEBUG {self.name} | ... from here on about one line a minute; full log: {self.log}")
            self.skipped += bool(self.waiting)
            self.waiting = line
        if self.waiting and self.tokens >= 1:
            self._pass_on(self.waiting)


@contextlib.contextmanager
def following(follower: Follower, every_s: float = POLL_S) -> Iterator[None]:
    """Polls beside the work in the block, and once more at its end, so that the last lines come before what the run says about them."""
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(every_s):
            follower.poll()

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stop.set()
        watcher.join(timeout=10)
        if not watcher.is_alive():
            follower.poll()
