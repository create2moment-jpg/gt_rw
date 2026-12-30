"""N captures at once on one GPU (W33): each reads only its own share of the recordings (``--shard i/N``).

    python -B -m gtdebug_capture.run_parallel --parallel 4|auto -- <run_capture options> [--run_id X] [--sequences 8]

* ``--parallel auto`` (2026-12-04): as many captures as the config's eval ``batch_size_val`` (the reference runs that
  many sequences side by side), lowered to the free GPU memory, available RAM and the sequences asked for
  (``parallel_plan.auto_parallel``; the eval batch comes from a quick config-only probe of run_capture);
* when all processes finish, the part bundles ``<X>_p0 .. _pN-1`` are merged into one bundle ``<X>``
  (``parallel_plan.merge_parts``; ``--no-merge`` keeps the parts); a failed process keeps all parts;

* process i gets ``--shard i/N`` and ``--run_id <X>_p<i>`` (one bundle each; the workbench lists them all);
* a total ``--sequences K`` (a number) is split over the processes (ceil(K / N) each); sequence names are kept as
  given (each process only finds the ones in its shard);
* every output line is prefixed ``[p<i>]``; Ctrl-C / SIGTERM reach every process; the exit code is the worst one;
* model batch first (2026-12-06, owner: "use the batch inside the model"): when the capture can run several frames
  per forward (``run_capture.batch_blockers``: levels minimal..full, no explain / recorder / patches / head inputs),
  N is the model batch of ONE capture (``run_capture --batch N``: one sequence per batch slot, as the reference
  evaluates); otherwise (explain, ...) N processes as above. ``--mode model|processes`` forces one way.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import perf_gate
from .parallel_plan import (
    RAM_PER_CAPTURE_MB,
    VRAM_PER_CAPTURE_MB,
    auto_parallel,
    machine_free,
    merge_parts,
    take_profile,
)

PROBE_TAG = "GTDEBUG_EVAL_BATCH "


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
    run_id = option(capture_argv, "--run_id") or time.strftime("%Y_%m_%d_%H%M%S") + "_parallel"
    seq = option(capture_argv, "--sequences")
    base = without(capture_argv, "--run_id", "--shard")
    if seq is not None and seq.isdigit():
        base = [*without(base, "--sequences"), "--sequences", str(max(1, math.ceil(int(seq) / n)))]
    return [[*base, "--shard", f"{i}/{n}", "--run_id", f"{run_id}_p{i}"] for i in range(n)]


def runs_root() -> Path:
    """Where run_capture writes bundles (``<workspace>/artifacts/runs``; ``GTDEBUG_RUNS_ROOT`` for tests)."""
    env = os.environ.get("GTDEBUG_RUNS_ROOT")
    if env:
        return Path(env)
    from .safety import resolve_layout

    return Path(resolve_layout().output_root) / "artifacts" / "runs"


def probe_eval_batch(capture_argv: list[str]) -> int | None:
    """The config's eval batch_size_val (run_capture --print-eval-batch: builds the config only, no model)."""
    child = os.environ.get("GTDEBUG_PARALLEL_CHILD") or "gtdebug_capture.run_capture"
    out = tempfile.mkdtemp(prefix="eval_batch_probe_", dir=str(runs_root().parent))
    try:
        argv = [*without(capture_argv, "--run_id", "--out"), "--print-eval-batch", "--out", out]
        r = subprocess.run([sys.executable, "-B", "-m", child, *argv], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=900, env=dict(os.environ))
    except (OSError, subprocess.SubprocessError) as e:
        print(f"[parallel] eval batch probe failed: {e}", flush=True)
        return None
    finally:
        shutil.rmtree(out, ignore_errors=True)
    for line in r.stdout.splitlines():
        if line.startswith(PROBE_TAG):
            with contextlib.suppress(ValueError, TypeError):
                return int(json.loads(line[len(PROBE_TAG):]).get("batch_size_val"))
    tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
    print(f"[parallel] eval batch probe gave no answer (exit {r.returncode}): {' | '.join(tail)}", flush=True)
    return None


def resolve_parallel(value: str, capture_argv: list[str], vram_per_mb: float, ram_per_mb: float) -> int:
    if value != "auto":
        try:
            return int(value)
        except ValueError:
            raise SystemExit("--parallel must be a number or auto") from None
    seq = option(capture_argv, "--sequences")
    batch = probe_eval_batch(capture_argv)
    vram, ram = machine_free()
    n, why = auto_parallel(batch, sequences=int(seq) if seq and seq.isdigit() else None, free_vram_mb=vram,
                           vram_per_mb=vram_per_mb, avail_ram_mb=ram, ram_per_mb=ram_per_mb)
    print(f"[parallel] auto: {n} capture(s): " + "; ".join(why), flush=True)
    return n


def model_batch_blockers(capture_argv: list[str]) -> list[str]:
    """Why this capture cannot use the model batch (run_capture.batch_blockers on its options)."""
    from .run_capture import batch_blockers, parse_args

    try:
        return batch_blockers(parse_args([*capture_argv]))
    except SystemExit:
        return ["the capture options could not be read"]


def sequence_count(capture_argv: list[str]) -> int | None:
    """The number of sequences asked for (--sequences N or names), None = all."""
    seq = option(capture_argv, "--sequences")
    if not seq:
        return None
    if seq.isdigit():
        return int(seq)
    return len([s for s in seq.split(",") if s.strip()]) or None


def resolve_model_batch(value: str, capture_argv: list[str]) -> int:
    """Frames per forward: a number as given, auto = the config's eval batch_size_val; never more than the
    sequences asked for (a slot without a sequence only carries dummy frames)."""
    if value == "auto":
        batch = probe_eval_batch(capture_argv)
        n = batch or 1
        why = [f"config eval batch_size_val = {batch}" if batch else "config eval batch unknown: 1"]
    else:
        try:
            n = int(value)
        except ValueError:
            raise SystemExit("--parallel must be a number or auto") from None
        why = [f"asked for {n}"]
    k = sequence_count(capture_argv)
    if k is not None and n > k:
        n = k
        why.append(f"{k} sequence(s) asked for")
    n = max(1, min(n, 32))
    print(f"[parallel] model batch: {n} sequence(s) per forward in one capture: " + "; ".join(why), flush=True)
    return n


def main(argv: list[str] | None = None) -> int:
    own, cap = split_argv(list(sys.argv[1:] if argv is None else argv))
    ap = argparse.ArgumentParser(prog="gtdebug_capture.run_parallel", description=__doc__.split("\n")[0])
    ap.add_argument("--parallel", required=True, help="number of capture processes (1-32) or auto")
    ap.add_argument("--vram-per-capture-mb", dest="vram_per", type=float, default=VRAM_PER_CAPTURE_MB)
    ap.add_argument("--ram-per-capture-mb", dest="ram_per", type=float, default=RAM_PER_CAPTURE_MB)
    ap.add_argument("--no-merge", dest="merge", action="store_false", help="keep the part bundles <run>_p<i>")
    ap.add_argument("--mode", choices=("auto", "model", "processes"), default="auto",
                    help="auto = the model batch when the capture allows it, else processes; model / processes force")
    a = ap.parse_args(own)
    t_par0 = time.monotonic()
    try:   # profiling mode (decision 0009): children inherit it through the environment; the parent reports after the merge
        prof_mode, prof_origin = perf_gate.resolve_mode(option(cap, "--profile"), os.environ)
    except perf_gate.PerfModeError as e:
        raise SystemExit(str(e)) from e
    if prof_mode != "off":
        os.environ[perf_gate.ENV_MODE] = prof_mode
    value = str(a.parallel).strip().lower()
    if option(cap, "--source") == "scene" and value != "1":
        raise SystemExit("--source scene runs one capture (one temporal stream, one reader worker): use --parallel 1")
    if a.mode != "processes" and value != "1":
        why = model_batch_blockers(cap)
        if not why:
            nb = resolve_model_batch(value, cap)
            child = os.environ.get("GTDEBUG_PARALLEL_CHILD") or "gtdebug_capture.run_capture"
            return subprocess.call([sys.executable, "-B", "-m", child, *cap, "--batch", str(nb)], env=dict(os.environ))
        print(f"[parallel] no model batch for this capture ({'; '.join(why)}): captures side by side instead",
              flush=True)
        if a.mode == "model":
            raise SystemExit("--mode model: " + "; ".join(why))
    n = resolve_parallel(value, cap, a.vram_per, a.ram_per)
    if not 1 <= n <= 32:
        raise SystemExit("--parallel must be 1..32")
    if n > 1 and option(cap, "--out"):
        raise SystemExit("--out names one bundle folder; leave it out with several captures (--run_id names them)")
    if n == 1:   # one process: the plain capture, its bundle is the run itself
        child = os.environ.get("GTDEBUG_PARALLEL_CHILD") or "gtdebug_capture.run_capture"
        return subprocess.call([sys.executable, "-B", "-m", child, *cap], env=dict(os.environ))
    if not option(cap, "--run_id"):
        cap = [*cap, "--run_id", time.strftime("%Y_%m_%d_%H%M%S") + "_parallel"]
    run_id = str(option(cap, "--run_id"))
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
    if not a.merge:
        return max(bad) if bad else 0
    root = runs_root()
    parts = [root / str(option(x, "--run_id")) for x in argvs]
    failed = [p for p, c in zip(parts, codes, strict=True) if c != 0]
    ok_parts = [p for p, c in zip(parts, codes, strict=True) if c == 0]
    if failed:
        print(f"[parallel] {len(failed)} of {n} capture(s) failed: " + ", ".join(p.name for p in failed)
              + " (their folders stay for their logs)", flush=True)
    if not any((p / "manifest.json").is_file() for p in ok_parts):
        print("[parallel] nothing to merge: no capture finished", flush=True)
        return max(bad) if bad else 1
    try:   # what finished is merged into one run (marked failed when a part failed)
        ok_idx = [i for i, c in enumerate(codes) if c == 0]
        res = merge_parts(ok_parts, root / run_id, run_id, labels=ok_idx)
    except (OSError, ValueError) as e:
        print(f"[parallel] merge failed ({type(e).__name__}: {e}); the part bundles stay as they are", flush=True)
        return 1
    if failed:
        _mark_failed(root / run_id, [p.name for p in failed])
    if prof_mode != "off":
        from .perf.merged import build_merged

        with contextlib.suppress(OSError):   # a failed part's profile (or a stub saying it left none) joins the merged run
            for i, (p, c) in enumerate(zip(parts, codes, strict=True)):
                if c != 0:
                    take_profile(p, root / run_id, i, "failed")

        build_merged(root / run_id, run_id=run_id, mode=prof_mode, origin=prof_origin,
                     elapsed_s=time.monotonic() - t_par0)
    print(f"[parallel] merged {res['parts']} parts into artifacts/runs/{run_id}: {res['sequences']} sequences, "
          f"{res['frames']} frames" + (" (incomplete: a capture failed)" if failed else ""), flush=True)
    return max(bad) if bad else 0


def _mark_failed(run_dir: Path, failed: list[str]) -> None:
    """A merged run with a failed part: progress state failed (never reused as a finished export) + a note."""
    with contextlib.suppress(OSError, ValueError):
        pj = run_dir / "progress.json"
        prog = json.loads(pj.read_text(encoding="utf-8")) if pj.is_file() else {}
        prog.update(state="failed", failed_parts=failed)
        pj.write_text(json.dumps(prog), encoding="utf-8")
        mf = run_dir / "manifest.json"
        man = json.loads(mf.read_text(encoding="utf-8"))
        man.setdefault("model", {}).setdefault("notes", []).insert(0, {
            "id": "PARALLEL-FAILED", "level": "warn",
            "text": "Incomplete: failed parallel captures " + ", ".join(failed) + " (their logs: same folders)."})
        mf.write_text(json.dumps(man, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
