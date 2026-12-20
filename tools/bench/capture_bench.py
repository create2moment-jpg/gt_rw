"""Batch-size bench of the model capture: runs a matrix of captures (batch x workers x level x profile) as
subprocesses, reads each run's L0 profile, and writes one table, the cost and time per stage and a recommendation.

    sh commands/28_capture_bench.sh                       # the A6000 way (BENCH_* variables)
    python tools/bench/capture_bench.py --random_weights --device cpu --batch 1,2 --workers 0 --max_frames 12

The capture is started like ``commands/_common.sh capture()`` does it (``python -B -m gtdebug_capture.run_capture``,
the reference's source folders on PYTHONPATH, GTDEBUG_REFERENCE_PATH); the wrapper script passes the PYTHONPATH it
builds with ``capture_pythonpath``. Aggregation and the report are in ``adapters/perfkit/perfkit/bench*.py`` (stdlib).
Output (default ``artifacts/bench/<tag>/``, git-ignored): ``results/capture_<tag>.json``, ``bench.md``, ``bench.html``
and ``cells/<cell>/r<n>/{manifest.json,profile/}`` (the bundle's heavy data is deleted after every run;
``--keep-bundles`` keeps it). Arguments after ``--`` go to every capture unchanged.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import itertools
import json
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

WS = Path(__file__).resolve().parents[2]
for _d in ("perfkit", "capture"):
    if str(WS / "adapters" / _d) not in sys.path:
        sys.path.insert(0, str(WS / "adapters" / _d))
B = importlib.import_module("perfkit.bench")             # stdlib-only aggregation and rendering
BR = importlib.import_module("perfkit.bench_render")

LEVELS = ("minimal", "standard", "detailed", "full", "explain")
PROFILES = ("off", "L0")
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")      # the launcher's "name" kind
MAX_CELLS = 64
MAX_RUNS = 400
SECONDS_PER_FRAME_BOUND = 15.0     # for the default timeout: a run of N frames may take 60 s + 15 s x N
WORKER_CAP_PER_CPU = 2
KEEP = ("profile", "manifest.json")        # what stays of a bundle
PROBE = ("import json, sys\n"
         "from gtdebug_capture.run_capture import batch_blockers, parse_args\n"
         "print('BLOCKERS:' + json.dumps(batch_blockers(parse_args(sys.argv[1:]))))\n")
MATRIX_KEYS = {"batch", "workers", "level", "profile", "config", "checkpoint", "random_weights", "sequences",
               "max_frames", "split", "device", "warmup", "repeats", "timeout", "keep_bundles", "tag", "out", "force",
               "allow_underfilled", "capture_arg"}


class BenchError(Exception):
    """A usage error: reported on stderr, exit code 2."""


def _ints(text: str, name: str, minimum: int) -> list[int]:
    try:
        vals = [int(x) for x in str(text).split(",") if x.strip()]
    except ValueError as e:
        raise BenchError(f"--{name}: not a comma-separated list of integers: {text!r}") from e
    if not vals or any(v < minimum for v in vals):
        raise BenchError(f"--{name}: need at least one integer >= {minimum}, got {text!r}")
    return list(dict.fromkeys(vals))


def _choices(text: str, name: str, allowed: Sequence[str]) -> list[str]:
    vals = [x.strip() for x in str(text).split(",") if x.strip()]
    bad = [v for v in vals if v not in allowed]
    if not vals or bad:
        raise BenchError(f"--{name}: {bad or text!r} not in {', '.join(allowed)}")
    return list(dict.fromkeys(vals))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrix", help="TOML file with the same names as these options (lists for the axes); the "
                                    "command line wins")
    g = p.add_argument_group("axes (comma-separated)")
    g.add_argument("--batch", default="1,2,4,8", help="frames per model forward (default 1,2,4,8)")
    g.add_argument("--workers", default="0,6", help="DataLoader workers (default 0,6)")
    g.add_argument("--level", default="minimal", help="capture level(s) (default minimal; explain cannot batch)")
    g.add_argument("--profile", default="L0", help="off and/or L0 (default L0; off cells give only process time)")
    f = p.add_argument_group("fixed inputs")
    f.add_argument("--config", help="config name (default: the capture's own default)")
    f.add_argument("--checkpoint", help="checkpoint file")
    f.add_argument("--random_weights", action="store_true", help="no checkpoint (plumbing / laptop runs)")
    f.add_argument("--sequences", help="a number (the first N) or comma-separated names. Each batch slot is one sequence "
                                       "stream, so give at least as many as the largest batch (default: the largest "
                                       "batch); a run processes sequences x max_frames frames")
    f.add_argument("--allow-underfilled", dest="allow_underfilled", action="store_true",
                   help="allow fewer sequences than the largest batch (those cells have a low slot fill and are "
                        "flagged, never recommended)")
    f.add_argument("--max_frames", type=int, default=40, help="frames PER SEQUENCE (default 40)")
    f.add_argument("--split", help="the capture's --split")
    f.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    r = p.add_argument_group("repetition and limits")
    r.add_argument("--warmup", type=int, default=3, help="forwards left out of the statistics (default 3)")
    r.add_argument("--repeats", type=int, default=3, help="runs per cell (default 3)")
    r.add_argument("--timeout", type=float, default=None,
                   help="seconds per run before it is killed (default: 60 + 15 x sequences x max_frames, at least 1800)")
    o = p.add_argument_group("output and environment")
    o.add_argument("--tag", help="name of this bench (default bench_<time>)")
    o.add_argument("--out", help="output folder (default <workspace>/artifacts/bench/<tag>); must be empty or new")
    o.add_argument("--force", action="store_true", help="use an output folder that is not empty")
    o.add_argument("--keep-bundles", dest="keep_bundles", action="store_true",
                   help="keep the bundles' heavy data (default: only profile/ and manifest.json stay)")
    o.add_argument("--python", default=sys.executable, help="python of the model environment (default: this one)")
    o.add_argument("--pythonpath", help="PYTHONPATH of the capture (default: the environment's + the workspace "
                                        "adapters; commands/28_capture_bench.sh adds the reference's sources)")
    o.add_argument("--skip-stage", dest="skip_stage", choices=("auto", "yes", "no"), default="auto",
                   help="does the capture record the skip stage (time reading frames that are not kept)? auto asks the "
                        "capture's profiler; a missing stage then counts as 0. no: older capture, data outliers are noted")
    o.add_argument("--reference", help="reference checkout (GTDEBUG_REFERENCE_PATH of the capture)")
    o.add_argument("--dry-run", dest="dry_run", action="store_true", help="print the cells and what is skipped; run nothing")
    p.add_argument("--capture-arg", dest="capture_arg", action="append", default=[],
                   help="one option for every capture, e.g. --capture-arg=--data_root --capture-arg=/data "
                        "(the same as the arguments after --)")
    p.add_argument("--capture-cmd", dest="capture_cmd", help=argparse.SUPPRESS)   # tests: replaces python -B -m ...run_capture
    return p


def load_matrix(path: str) -> dict[str, Any]:
    """Defaults for the parser from a matrix TOML (lists become comma-separated text)."""
    try:
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise BenchError(f"--matrix {path}: {e}") from e
    flat: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, dict):    # [axes] / [fixed] tables are allowed, only for readability
            flat.update(v)
        else:
            flat[k] = v
    bad = sorted(set(flat) - MATRIX_KEYS)
    if bad:
        raise BenchError(f"--matrix {path}: unknown key(s) {', '.join(bad)}; allowed: {', '.join(sorted(MATRIX_KEYS))}")
    return {k: (",".join(str(x) for x in v) if isinstance(v, list) else v) for k, v in flat.items()}


def parse(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    argv = list(argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    parser = build_parser()
    pre, _ = parser.parse_known_args(argv)
    if pre.matrix:
        parser.set_defaults(**load_matrix(pre.matrix))
    args = parser.parse_args(argv)
    if not (args.checkpoint or args.random_weights or args.capture_cmd):
        raise BenchError("give --checkpoint or --random_weights")
    if args.checkpoint and args.random_weights:
        raise BenchError("--checkpoint and --random_weights exclude each other")
    if args.repeats < 1 or args.warmup < 0 or (args.timeout is not None and args.timeout <= 0) or args.max_frames < 1:
        raise BenchError("--repeats >= 1, --warmup >= 0, --timeout > 0, --max_frames >= 1")
    args.batches = _ints(args.batch, "batch", 1)
    args.worker_counts = _ints(args.workers, "workers", 0)
    cap = WORKER_CAP_PER_CPU * (os.cpu_count() or 1)
    if max(args.worker_counts) > cap:
        raise BenchError(f"--workers {max(args.worker_counts)}: more than {WORKER_CAP_PER_CPU} x the {os.cpu_count()} CPUs")
    extra = [*args.capture_arg, *extra]
    args.n_sequences = check_sequences(args)
    args.levels = _choices(args.level, "level", LEVELS)
    args.profiles = _choices(args.profile, "profile", PROFILES)
    args.timeout = args.timeout if args.timeout is not None else max(
        1800.0, 60.0 + SECONDS_PER_FRAME_BOUND * args.n_sequences * args.max_frames)
    args.tag = args.tag or datetime.now().strftime("bench_%Y%m%dT%H%M%S")
    if not TAG_RE.match(args.tag):
        raise BenchError(f"--tag {args.tag!r}: letters, digits, _ . - only (at most 64)")
    args.out_dir = Path(args.out) if args.out else WS / "artifacts" / "bench" / args.tag
    n_cells = len(args.batches) * len(args.worker_counts) * len(args.levels) * len(args.profiles)
    if n_cells > MAX_CELLS or n_cells * args.repeats > MAX_RUNS:
        raise BenchError(f"{n_cells} cells x {args.repeats} repeats: at most {MAX_CELLS} cells and {MAX_RUNS} runs")
    return args, extra


def check_sequences(args: argparse.Namespace) -> int:
    """Number of sequences a run reads (default: the largest batch). Fewer than the largest batch leave batch slots
    without a kept frame: refused, or allowed with --allow-underfilled (the cells are then flagged)."""
    top = max(args.batches)
    if not args.sequences:
        args.sequences = str(top)
        return top
    seq = args.sequences.strip()
    n = int(seq) if seq.isdigit() else len([x for x in seq.split(",") if x.strip()])
    if n < top and not args.allow_underfilled:
        raise BenchError(f"--sequences {seq}: {n} sequence(s) cannot fill a batch of {top} (each slot is one sequence "
                         f"stream; unused slots still run through the model). Use at least {top}, or "
                         f"--allow-underfilled to measure those cells anyway (they are flagged, never recommended)")
    return max(n, 1)


def guard_out(out_dir: Path, reference: str | None, force: bool) -> None:
    """The output folder: not inside (or around) the read-only reference, empty or new unless --force."""
    ref = reference or os.environ.get("GTDEBUG_REFERENCE_PATH")
    if ref:
        safety = importlib.import_module("gtdebug_capture.safety")
        try:
            safety.assert_output_allowed(out_dir, reference=ref, require_inside_workspace=False)
        except safety.SafetyError as e:
            raise BenchError(str(e)) from e
    if out_dir.is_symlink():
        raise BenchError(f"--out {out_dir} is a symbolic link")
    if out_dir.exists() and not out_dir.is_dir():
        raise BenchError(f"--out {out_dir} is not a folder")
    if (out_dir / "cells").is_symlink():
        raise BenchError(f"{out_dir / 'cells'} is a symbolic link")
    if out_dir.is_dir() and any(out_dir.iterdir()) and not force:
        raise BenchError(f"--out {out_dir} is not empty (the bench deletes inside cells/): use a new folder or --force")


def cell_id(batch: int, workers: int, level: str, profile: str) -> str:
    return f"b{batch}_w{workers}_{level}_{profile}"


def capture_args(args: argparse.Namespace, extra: Sequence[str], cell: dict[str, Any], bundle: Path | None) -> list[str]:
    """The run_capture options of one cell (without the command). ``bundle`` None = for the blocker probe only."""
    out: list[str] = []
    if args.config:
        out += ["--config_name", args.config]
    out += ["--random_weights"] if args.random_weights else (["--checkpoint", args.checkpoint] if args.checkpoint else [])
    out += ["--level", cell["level"], "--batch", str(cell["batch"]), "--num_workers", str(cell["workers"]),
            "--max_frames", str(args.max_frames), "--device", args.device]
    if args.sequences:
        out += ["--sequences", args.sequences]
    if args.split:
        out += ["--split", args.split]
    if bundle is not None:
        out += ["--out", str(bundle), "--run_id", bundle.name, "--profile", cell["profile"]]
    return out + list(extra)


def base_command(args: argparse.Namespace) -> list[str]:
    if args.capture_cmd:
        toks = shlex.split(args.capture_cmd, posix=(os.name != "nt"))
        return [t[1:-1] if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'" else t for t in toks]   # non-posix keeps quotes
    return [args.python, "-B", "-m", "gtdebug_capture.run_capture"]


def capture_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    paths = [args.pythonpath] if args.pythonpath else [env["PYTHONPATH"]] if env.get("PYTHONPATH") else []
    if not args.pythonpath:
        paths += [str(WS / "adapters" / d) for d in ("capture", "live", "perfkit")]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if args.reference:
        env["GTDEBUG_REFERENCE_PATH"] = args.reference
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def batch_blockers(args: argparse.Namespace, extra: Sequence[str], cell: dict[str, Any], env: dict[str, str],
                   cache: dict[str, list[str]]) -> list[str]:
    """Why a cell with batch > 1 cannot run (the capture's own ``batch_blockers``, asked in the capture's python). An
    answer that cannot be obtained is not a skip: the cell runs and the capture says what it thinks."""
    if cell["batch"] <= 1:
        return []
    key = cell["level"]
    if key not in cache:
        cmd = [args.python, "-B", "-c", PROBE, *capture_args(args, extra, cell, None)]
        try:
            res = subprocess.run(cmd, env=env, cwd=WS, capture_output=True, text=True, timeout=120, check=False)
            line = next((x for x in res.stdout.splitlines() if x.startswith("BLOCKERS:")), "")
            cache[key] = json.loads(line[len("BLOCKERS:"):]) if line else []
            if not line:
                print(f"note: could not ask the capture for batch blockers ({(res.stderr or '').strip()[-160:]}); "
                      f"running the batch cells", file=sys.stderr)
        except (OSError, subprocess.TimeoutExpired, ValueError) as e:
            print(f"note: batch blocker probe failed ({e}); running the batch cells", file=sys.stderr)
            cache[key] = []
    return cache[key]


SKIP_PROBE = ("from gtdebug_capture.perf.profiler import Profiler\nprint('SKIPSTAGE:' + ('1' if hasattr(Profiler, 'skip') else '0'))\n")


def detect_skip_stage(args: argparse.Namespace, env: dict[str, str]) -> bool:
    """Whether the capture's profiler has ``skip()`` (asked in the capture's python; unknown counts as no)."""
    if args.skip_stage != "auto":
        return args.skip_stage == "yes"
    try:
        res = subprocess.run([args.python, "-B", "-c", SKIP_PROBE], env=env, cwd=WS, capture_output=True, text=True,
                             timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "SKIPSTAGE:1" in res.stdout


def make_cells(args: argparse.Namespace, extra: Sequence[str], env: dict[str, str]) -> list[dict[str, Any]]:
    cells, cache = [], {}
    for level, prof, batch, workers in itertools.product(args.levels, args.profiles, args.batches, args.worker_counts):
        cell: dict[str, Any] = {"id": cell_id(batch, workers, level, prof), "batch": batch, "workers": workers,
                                "level": level, "profile": prof, "n_sequences": args.n_sequences, "status": "pending", "reason": "", "repeats": [],
                                "agg": {}}
        why = batch_blockers(args, extra, cell, env, cache)
        if why:
            cell.update(status="skipped", reason="; ".join(why))
        cells.append(cell)
    return cells


def _kill_tree(proc: subprocess.Popen[bytes]) -> None:
    with contextlib.suppress(OSError, ProcessLookupError):
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()


def run_process(cmd: Sequence[str], env: dict[str, str], timeout: float, log: Path) -> tuple[int | None, float]:
    """Run to the end or kill the whole process tree after ``timeout`` seconds. Returns (exit code | None when
    killed, elapsed seconds). Output goes to ``log``."""
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with open(log, "wb") as fh:
        proc = subprocess.Popen(list(cmd), env=env, cwd=WS, stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=(os.name != "nt"))
        try:
            rc: int | None = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.wait()
            rc = None
        except BaseException:        # Ctrl-C, SIGTERM (SystemExit), anything: never leave the capture (and its GPU) behind
            _kill_tree(proc)
            with contextlib.suppress(Exception):
                proc.wait(10)
            raise
    return rc, time.monotonic() - t0


def prune_bundle(bundle: Path) -> None:
    """Keep only profile/ and manifest.json of a bundle (its frames, tensors and images are the heavy part). A bundle
    that is a symbolic link is never touched."""
    if bundle.is_symlink() or not bundle.is_dir():
        return
    for child in bundle.iterdir():
        if child.name in KEEP:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            with contextlib.suppress(OSError):
                child.unlink()


def log_tail(log: Path, n: int = 4) -> str:
    try:
        lines = [x for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    except OSError:
        return ""
    return " / ".join(x.strip()[:160] for x in lines[-n:])


def run_repeat(args: argparse.Namespace, extra: Sequence[str], env: dict[str, str], cell: dict[str, Any], rep: int) -> dict[str, Any]:
    cell_dir = args.out_dir / "cells" / cell["id"]
    bundle = cell_dir / f"r{rep}"
    log = cell_dir / f"r{rep}.log"
    for d in (args.out_dir / "cells", cell_dir, bundle):
        if d.is_symlink() or (d.exists() and not d.resolve().is_relative_to(args.out_dir.resolve())):
            return {"rep": rep, "elapsed_s": 0.0, "returncode": None, "status": "failed",
                    "error": f"{d} is a symbolic link: refusing to delete inside it"}
    if bundle.exists():
        shutil.rmtree(bundle, ignore_errors=True)
    cmd = [*base_command(args), *capture_args(args, extra, cell, bundle)]
    try:
        rc, elapsed = run_process(cmd, env, args.timeout, log)
    except OSError as e:
        return {"rep": rep, "elapsed_s": 0.0, "returncode": None, "status": "failed", "error": f"cannot start {cmd[0]}: {e}"}
    out: dict[str, Any] = {"rep": rep, "elapsed_s": round(elapsed, 3), "returncode": rc, "status": "ok", "error": ""}
    if rc is None:
        out.update(status="failed", error=f"timeout after {args.timeout:g} s (killed)")
    elif rc != 0:
        out.update(status="failed", error=f"exit code {rc}: {log_tail(log)}")
    pdir = bundle / "profile"
    if out["status"] == "ok" and cell["profile"] != "off":
        try:
            out["metrics"] = B.run_metrics(pdir, args.warmup, cell["batch"], args.has_skip_stage)
        except (OSError, ValueError, KeyError) as e:
            out.update(status="failed", error=f"no usable profile: {e}")
    if (pdir / "report.html").is_file():
        out["report"] = (pdir / "report.html").relative_to(args.out_dir).as_posix()
    if not args.keep_bundles:
        prune_bundle(bundle)
    return out


def git_facts() -> dict[str, str]:
    def git(*a: str) -> str:
        try:
            r = subprocess.run(["git", "-C", str(WS), *a], capture_output=True, text=True, timeout=30, check=False)
            return r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""
    head = git("rev-parse", "--short", "HEAD")
    if not head:
        return {}
    return {"git_commit": head + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")}


def environment(args: argparse.Namespace) -> dict[str, Any]:
    return {"cpu_count": os.cpu_count(), "python": platform.python_version(), "platform": platform.platform(),
            "device": args.device, **git_facts()}


def write_outputs(args: argparse.Namespace, cells: list[dict[str, Any]], env: dict[str, Any], settings: dict[str, Any]) -> None:
    res = B.build_result(args.tag, cells, env, settings, datetime.now().astimezone().isoformat(timespec="seconds"))
    out = args.out_dir
    (out / "results").mkdir(parents=True, exist_ok=True)
    for path, text in ((out / "results" / f"capture_{args.tag}.json", json.dumps(res, indent=1)),
                       (out / "bench.md", BR.render_md(res)), (out / "bench.html", BR.render_html(res))):
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args, extra = parse(sys.argv[1:] if argv is None else argv)
    except BenchError as e:
        print(f"capture_bench: {e}", file=sys.stderr)
        return 2
    env = capture_env(args)
    args.has_skip_stage = detect_skip_stage(args, env)
    cells = make_cells(args, extra, env)
    runnable = [c for c in cells if c["status"] != "skipped"]
    print(f"bench {args.tag}: {len(runnable)} cell(s) x {args.repeats} repeat(s), {len(cells) - len(runnable)} skipped; "
          f"output {args.out_dir}")
    for c in cells:
        if c["status"] == "skipped":
            print(f"  skip {c['id']}: {c['reason']}")
    print(f"  each run reads {args.n_sequences} sequence(s) x {args.max_frames} frames = "
          f"{args.n_sequences * args.max_frames} frames; timeout {args.timeout:g} s per run, so at most "
          f"{len(runnable) * args.repeats * args.timeout / 3600:.1f} h (the typical run is far shorter; a failed cell is "
          f"not repeated)")
    if args.dry_run:
        for c in runnable:
            print("  cell " + c["id"] + ": " + " ".join(capture_args(args, extra, c, args.out_dir / "cells" / c["id"] / "r1")))
        return 0
    try:
        guard_out(args.out_dir, args.reference, args.force)
    except BenchError as e:
        print(f"capture_bench: {e}", file=sys.stderr)
        return 2
    with sigterm_exits():
        return run_matrix(args, extra, env, cells, runnable)


@contextlib.contextmanager
def sigterm_exits() -> Iterator[None]:
    """SIGTERM (a stop from Run Control) ends the bench like Ctrl-C: run_process then kills the capture's process
    group instead of leaving it, and the GPU, running. The previous handler is restored."""
    prev = None
    if os.name == "posix":
        with contextlib.suppress(ValueError):          # only the main thread can install handlers
            prev = signal.signal(signal.SIGTERM, lambda _n, _f: sys.exit(143))
    try:
        yield
    finally:
        if prev is not None:
            signal.signal(signal.SIGTERM, prev)


def run_matrix(args: argparse.Namespace, extra: Sequence[str], env: dict[str, str], cells: list[dict[str, Any]],
               runnable: list[dict[str, Any]]) -> int:
    settings = {"config": args.config, "checkpoint": Path(args.checkpoint).name if args.checkpoint else
                ("random weights" if args.random_weights else ""), "sequences": args.sequences,
                "frames_per_run": args.n_sequences * args.max_frames, "skip_stage": args.has_skip_stage, "max_frames": args.max_frames, "warmup": args.warmup, "repeats": args.repeats, "timeout_s": args.timeout,
                "device": args.device, "levels": args.levels, "extra_args": list(extra),
                "inject": os.environ.get("GTDEBUG_PERF_INJECT", "")}
    facts = environment(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    total = len(runnable) * args.repeats
    for rep in range(1, args.repeats + 1):       # round robin over the cells: drift hits every cell alike
        for cell in runnable:
            if rep > 1 and cell["repeats"] and cell["repeats"][0]["status"] != "ok":
                if rep == 2:
                    total -= args.repeats - 1    # a cell that failed at once is not tried again
                continue
            r = run_repeat(args, extra, env, cell, rep)
            cell["repeats"].append(r)
            done += 1
            m = r.get("metrics")
            print(f"[{done}/{total}] {cell['id']} r{rep}: {r['status']} {r['elapsed_s']:.1f} s"
                  + (f", {m['fps']:.2f} fps" if m else "") + (f"  ({r['error']})" if r["error"] else ""), flush=True)
        write_outputs(args, cells, facts, settings)
    write_outputs(args, cells, facts, settings)
    print(f"wrote {args.out_dir / 'bench.md'}, bench.html and results/capture_{args.tag}.json")
    ok = [c for c in cells if c["status"] in ("ok", "partial")]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
