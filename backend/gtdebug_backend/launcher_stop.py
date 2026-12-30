"""What is left of a run after its process group has ended (Run Control, Stop).

A script may start a program in a process group of its own (the overnight job does, so that it can end one evaluation without ending itself).
When the script is killed first, that program would go on, with the GPU. So the processes below a run are noted while it is alive, and what is
still there after the stop is ended too. Only processes that were seen below the run are touched: a number that was given to another process
meanwhile has another start time. Linux only (``/proc``); elsewhere nothing is found.
"""

from __future__ import annotations

import contextlib
import os
import signal
import time

_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)

Seen = dict[int, str]  # process number -> its start time


def _stat(proc: str, pid: str) -> tuple[int, str, str] | None:
    """(parent, start time, state) of a process; None = gone or not readable."""
    try:
        with open(os.path.join(proc, pid, "stat"), encoding="utf-8", errors="replace") as f:
            rest = f.read().rpartition(")")[2].split()  # the name in brackets may hold spaces and brackets
        return int(rest[1]), rest[19], rest[0]
    except (OSError, ValueError, IndexError):
        return None


def below(pgid: int, proc: str = "/proc") -> Seen:
    """Every process below the leader of the group ``pgid``, in whatever group it is; without the leader."""
    try:
        pids = [p for p in os.listdir(proc) if p.isdigit()]
    except OSError:
        return {}
    children: dict[int, list[tuple[int, str]]] = {}
    for p in pids:
        if st := _stat(proc, p):
            children.setdefault(st[0], []).append((int(p), st[1]))
    out: Seen = {}
    todo = [pgid]
    while todo:
        for pid, started in children.get(todo.pop(), []):
            if pid not in out:
                out[pid] = started
                todo.append(pid)
    return out


def alive(seen: Seen, proc: str = "/proc") -> list[int]:
    """Those of ``seen`` that still run (a zombie has ended)."""
    return [pid for pid, started in seen.items() if (st := _stat(proc, str(pid))) and st[1] == started and st[2] not in "ZX"]


def end_leftovers(seen: Seen, proc: str = "/proc", wait_s: float = 3.0) -> int:
    """End what is left of ``seen``: SIGTERM, then SIGKILL. Returns how many there were."""
    seen = {pid: started for pid, started in seen.items() if pid > 1 and pid != os.getpid()}
    first = len(alive(seen, proc))
    for sig in (signal.SIGTERM, _SIGKILL):
        left = alive(seen, proc)
        if not left:
            break
        for pid in left:
            with contextlib.suppress(OSError):
                os.kill(pid, sig)
        end = time.monotonic() + wait_s
        while alive(seen, proc) and time.monotonic() < end:
            time.sleep(0.1)
    return first
