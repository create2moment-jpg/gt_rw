"""Why a program of the night failed, in words: from its exit code and the end of its log, so that nobody has to look up what "exit 2" is.

    f = explain(Path("chunks/night_c000/log.txt"), 2)
    f.text  # "the program did not accept its options: argument --run_mode: invalid RunMode value: 'LONG' (exit 2)"
    f.tail  # the last lines of the log, for when the reason is not enough

In a terminal: ``python failure.py <log> [<log> ...]`` prints the reasons of these logs, counted (used by commands/debug/01_why_did_it_fail.sh).
Standard library only, nothing is written. Plan and reasons: worklog/evaluator_failures.md.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TAIL_LINES = 12
LINE_MAX = 300
READ_BYTES = 200_000
_PY_ERROR = re.compile(r"^(?:[A-Za-z_][\w.]*\.)?[A-Z]\w*(?:Error|Exception|Interrupt)\b.*$", re.M)
_REFUSED = re.compile(r"^[^\s:]+: error: (.+)$", re.M)  # argparse: "evaluate.py: error: unrecognized arguments: --x"
_NO_SCRIPT = re.compile(r"can't open file '?([^'\n]+)'?: \[Errno \d+\] (.+)$", re.M)
_LOGGED = re.compile(r"\[\d+\]\[[^\]\n]*\] (?:ERROR|CRITICAL|FATAL) +(\S.*)$", re.M)  # the project's own log lines: "... loomy.dataset[123][MainThread] ERROR text"
_COLOUR = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SIGNALS = {
    2: "it was interrupted",
    6: "it aborted itself (a native library found an error)",
    7: "it crashed with a bus error, often because the shared memory (/dev/shm) is full: fewer loader workers need less",
    9: "it was killed from outside, most often because the machine ran out of memory (RAM): fewer loader workers need less",
    11: "it crashed inside a native library (segmentation fault)",
    15: "it was asked to end from outside",
}
CODES = {
    1: "it ended with an error",
    2: "it did not accept its options, or its script was not found",
    126: "the program may not be executed",
    127: "the program was not found",
}


@dataclass(frozen=True)
class Failure:
    text: str  # one sentence with the reason and the exit code
    tail: tuple[str, ...]  # the last lines of the log that say something
    known: bool  # False: the log names no reason, ``text`` says only what the exit code means
    refused: bool = False  # its options or its script: the same for every part


def last_error(text: str) -> str:
    """The last Python error line ("KeyError: 'x'"), else the last line the program itself logged as an error, shortened; "" = none."""
    hits = _PY_ERROR.findall(text) or _LOGGED.findall(text)
    return hits[-1].strip()[:LINE_MAX].rstrip(".") if hits else ""


def read_end(log: Path) -> str:
    """The end of a log without colours; "" when it cannot be read. Of a progress bar only its last state is kept."""
    try:
        with log.open("rb") as fh:
            fh.seek(max(0, log.stat().st_size - READ_BYTES))
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(line.rstrip("\r").rsplit("\r", 1)[-1] for line in _COLOUR.sub("", raw).split("\n"))


def tail_of(text: str) -> tuple[str, ...]:
    # "+ " starts the line with the command itself: it is long and no output
    lines = [x.rstrip() for x in text.split("\n") if x.strip() and not x.startswith("+ ")]
    return tuple(x if len(x) <= LINE_MAX else x[: LINE_MAX - 1] + "…" for x in lines[-TAIL_LINES:])


def signal_of(code: int) -> int:
    """The signal that ended a program, 0 = none: Python gives -9, a shell in between 137."""
    return -code if code < 0 else code - 128 if 128 < code <= 128 + 64 else 0


def explain(log: Path, code: int | None, reason: str = "", limit_s: int = 0) -> Failure:
    """``code``: None = not known, only the log is there. ``reason``: what the driver itself did ("timeout" | "stopped" | ""); then the exit code is only the way it ended."""
    text = read_end(log)
    tail, error = tail_of(text), last_error(text)
    if reason == "stopped":
        return Failure("it was stopped", tail, True)
    if reason == "timeout":
        return Failure("it took longer than allowed" + (f" ({limit_s // 60} min)" if limit_s else "") + " and was ended", tail, True)
    ended = f" (exit {code})" if code is not None else ""
    if sig := signal_of(code or 0):
        said = SIGNALS.get(sig, f"it was ended by signal {sig}")
        return Failure(f"{said} (exit {code})" + (f"; the last error in its log: {error}" if error else ""), tail, sig in SIGNALS)
    if code in (2, None) and (m := _NO_SCRIPT.findall(text)):
        return Failure(f"its script could not be opened: {m[-1][0]}: {m[-1][1].strip()}{ended}", tail, True, True)
    if code in (2, None) and (r := _REFUSED.findall(text)):
        return Failure(f"it did not accept its options: {r[-1].strip()[:LINE_MAX]}{ended}", tail, True, True)
    if error:
        return Failure(f"{error}{ended}", tail, True)
    if code is None:
        return Failure("its log names no reason", tail, False)
    return Failure(f"{CODES.get(code, 'it ended with an error')} (exit {code}); its log names no reason", tail, False)


def kind(text: str) -> str:
    """The reason without what differs from part to part (paths, hashes, numbers): the same kind = the same cause."""
    return re.sub(r"\d+", "#", re.sub(r"[0-9a-f]{12,}", "#", re.sub(r"(?:[A-Za-z]:)?[\\/][^\s'\",;:]+", "PATH", text)))


def main(logs: list[str]) -> int:
    said: dict[str, str] = {}
    count = Counter[str]()
    for name in logs:
        text = explain(Path(name), None).text
        said.setdefault(kind(text), text)
        count[kind(text)] += 1
    for k, n in count.most_common():
        print(f"{n} of {len(logs)} logs: {said[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
