"""N captures at once on one GPU (W33): each reads only its own share of the recordings (``--shard i/N``).

    python -B -m gtdebug_capture.run_parallel --parallel 4 -- <run_capture options> [--run_id X] [--sequences 8]

* process i gets ``--shard i/N`` and ``--run_id <X>_p<i>`` (one bundle each; the workbench lists them all);
* a total ``--sequences K`` (a number) is split over the processes (ceil(K / N) each); sequence names are kept as
  given (each process only finds the ones in its shard);
* every output line is prefixed ``[p<i>]``; Ctrl-C / SIGTERM reach every process; the exit code is the worst one;
* why processes and not batch N: the capture and its hooks are written for batch size 1 (one temporal memory slot);
  a model uses ~1 GB on the A6000 (48 GB), so 4-16 processes fit, and the data reading runs in parallel too.
"""
from __future__ import annotations

import argparse
import contextlib
import math
import os
import signal
import subprocess
import sys
import threading
import time


def split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def option(argv: list[str], *names: str) -> str | None:
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(n + "="):
                return a.split("=", 1)[1]
    return None


def without(argv: list[str], *names: str) -> list[str]:
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in names:
            skip = True
            continue
        if any(a.startswith(n + "=") for n in names):
            continue
        out.append(a)
    return out


def child_argvs(capture_argv: list[str], n: int) -> list[list[str]]:
    """The run_capture argv of each of the n processes."""
    if option(capture_argv, "--shard"):
        raise SystemExit("run_parallel sets --shard itself; leave it out")
    run_id = option(capture_argv, "--run_id") or time.strftime("%Y%m%dT%H%M%S") + "_parallel"
    seq = option(capture_argv, "--sequences")
    base = without(capture_argv, "--run_id", "--shard")
    if seq is not None and seq.isdigit():
        base = [*without(base, "--sequences"), "--sequences", str(max(1, math.ceil(int(seq) / n)))]
    return [[*base, "--shard", f"{i}/{n}", "--run_id", f"{run_id}_p{i}"] for i in range(n)]


def main(argv: list[str] | None = None) -> int:
    own, cap = split_argv(list(sys.argv[1:] if argv is None else argv))
    ap = argparse.ArgumentParser(prog="gtdebug_capture.run_parallel", description=__doc__.split("\n")[0])
    ap.add_argument("--parallel", type=int, required=True, help="number of capture processes (1-32)")
    a = ap.parse_args(own)
    n = a.parallel
    if not 1 <= n <= 32:
        raise SystemExit("--parallel must be 1..32")
    argvs = child_argvs(cap, n)
    procs: list[subprocess.Popen] = []
    lock = threading.Lock()

    def pump(i: int, p: subprocess.Popen) -> None:
        assert p.stdout is not None
        for raw in p.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            with lock:
                print(f"[p{i}] {line}", flush=True)

    print(f"[parallel] {n} captures, shards 0..{n - 1}: " + "; ".join(
        f"p{i} run {option(x, '--run_id')}" for i, x in enumerate(argvs)), flush=True)
    for x in argvs:
        child = os.environ.get("GTDEBUG_PARALLEL_CHILD") or "gtdebug_capture.run_capture"   # tests: a stand-in
        p = subprocess.Popen([sys.executable, "-B", "-m", child, *x], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=dict(os.environ))
        procs.append(p)
    pumps = [threading.Thread(target=pump, args=(i, p), daemon=True) for i, p in enumerate(procs)]
    for t in pumps:
        t.start()

    def send(sig: int) -> None:
        for p in procs:
            if p.poll() is None:
                with contextlib.suppress(OSError):
                    p.send_signal(sig)

    def forward(sig: int, _frame: object) -> None:
        # Ctrl-C in a terminal already reached every child (same process group): forward SIGINT only if a child is
        # still running a moment later (e.g. only this process was signalled); SIGTERM is forwarded right away
        if sig == signal.SIGINT:
            threading.Timer(3.0, lambda: send(signal.SIGINT)).start()
        else:
            send(sig)

    old = {s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        rcs = [p.wait() for p in procs]
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    for t in pumps:
        t.join(timeout=5)
    for i, (x, rc) in enumerate(zip(argvs, rcs, strict=True)):
        print(f"[parallel] p{i} exit {rc}: bundle artifacts/runs/{option(x, '--run_id')}", flush=True)
    codes = [128 - rc if rc < 0 else rc for rc in rcs]   # killed by signal s -> 128 + s, like a shell
    bad = [c for c in codes if c != 0]
    return max(bad) if bad else 0


if __name__ == "__main__":
    sys.exit(main())
