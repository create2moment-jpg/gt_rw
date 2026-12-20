"""Surrogate AEB report right after an eval capture (``commands/25_eval_capture.sh``, ``EVAL_AEB_REPORT``, default on).

    python tools/aeb/aeb_after_capture.py <run id or bundle folder> [--runs-dir artifacts/runs] [--out artifacts/aeb]

The same as ``sh commands/57_aeb_report.sh <run id>`` with its defaults (``AEB_PROFILE``, ``AEB_EXPECT``, ``AEB_GT``,
``AEB_SIDECAR`` are read from the environment), with three differences that make it safe to run after every capture:
- it NEVER fails: whatever happens it prints one line saying so and exits 0, so the eval's exit code is the capture's;
- it skips runs the report makes no sense for (a sensor export has no detections; a run without ego motion cannot
  be simulated) and says why in one line;
- it prints where the report is, how to open the run in the workbench, and what the step cost (seconds).
The report goes to ``artifacts/aeb/<run>/<profile>_<key8>/`` (never into the run bundle). The workbench AEB tab does not read
those files: it computes the same deterministic report from the run on demand; the files are the command-line copy
(report.md / report.html / events.csv). No torch, no GPU, no server; stdlib + the backend package.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True

NO_DETECTION_SOURCES = ("sensor_export", "loomy_direct")   # bundles without model detections
SAMPLE_FRAMES = 5


REPORT_SCRIPT = os.path.join(HERE, "aeb_report.py")   # the report CLI of 57_aeb_report.sh, run as a child with a time limit
DEFAULT_TIMEOUT_S = 300.0   # EVAL_AEB_TIMEOUT_S


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check_applicable(bundle: str) -> str:
    """'' when the report makes sense for this bundle, else the one-line reason to skip it. Reads the manifest and at most
    SAMPLE_FRAMES frame files per sequence."""
    try:
        m = _read_json(os.path.join(bundle, "manifest.json"))
    except (OSError, ValueError) as e:
        return f"no readable manifest ({type(e).__name__})"
    kind = (m.get("source") or {}).get("kind")
    if kind in NO_DETECTION_SOURCES:
        return f"no detections in this run (source {kind}: sensors only, no model)"
    has_det = has_ego = False
    for seq in m.get("sequences") or []:
        for fi in (seq.get("frames") or [])[:SAMPLE_FRAMES]:
            try:
                fr = _read_json(os.path.join(bundle, "frames", str(seq["id"]), f"{int(fi['index']):06d}.json"))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            has_det = has_det or bool(fr.get("detections"))
            has_ego = has_ego or bool(fr.get("ego_motion"))
    if not has_det:
        return "no detections in the first frames of this run"
    if not has_ego:
        return "no ego motion in this run (the surrogate needs the ego speed)"
    return ""


def report_argv(run: str, env: dict[str, str], runs_dir: str, out: str) -> list[str]:
    """The aeb_report.py command line of 57_aeb_report.sh for one run."""
    argv = [run, "--runs-dir", runs_dir, "--out", out, "--profile", env.get("AEB_PROFILE") or "default",
            "--gt", env.get("AEB_GT") or "auto"]
    if env.get("AEB_EXPECT"):
        argv += ["--expect", env["AEB_EXPECT"]]
    if env.get("AEB_SIDECAR"):
        argv += ["--sidecar", env["AEB_SIDECAR"]]
    return argv


def run_step(run: str, env: dict[str, str] | None = None, *, runs_dir: str | None = None, out: str | None = None) -> str:
    """Run the report; returns the lines to print. Never raises."""
    t0 = time.monotonic()
    env = dict(os.environ) if env is None else env
    runs_dir = runs_dir or os.path.join(WS, "artifacts", "runs")
    out = out or os.path.join(WS, "artifacts", "aeb")
    try:
        bundle = run if os.path.isfile(os.path.join(run, "manifest.json")) else os.path.join(runs_dir, run)
        why = check_applicable(bundle)
        if why:
            return f"AEB report: skipped, {why}"
        try:
            limit = float(env.get("EVAL_AEB_TIMEOUT_S") or DEFAULT_TIMEOUT_S)
        except ValueError:
            limit = DEFAULT_TIMEOUT_S
        try:
            cp = subprocess.run([sys.executable, "-I", "-B", REPORT_SCRIPT, *report_argv(run, env, runs_dir, out)],
                                capture_output=True, text=True, timeout=limit if limit > 0 else None, check=False,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        except subprocess.TimeoutExpired:
            return (f"AEB report: stopped after the time limit of {limit:g} s (EVAL_AEB_TIMEOUT_S); the eval is unaffected. "
                    f"Run it alone: sh commands/57_aeb_report.sh {run}")
        info = None
        for line in cp.stdout.splitlines():
            if line.startswith("GTDEBUG_AEB_REPORT "):
                info = json.loads(line[len("GTDEBUG_AEB_REPORT "):])
        if cp.returncode not in (0, 1) or info is None:
            tail = (cp.stderr.strip().splitlines() or ["no output"])[-1]
            return f"AEB report: failed ({tail}); the eval is unaffected"
        cost = time.monotonic() - t0
        v = info.get("verdicts")
        return (f"AEB report (surrogate, not the production AEB): {info.get('events')} event(s), verdicts {v}; profile "
                f"{info.get('profile')}; cost {cost:.1f} s\n"
                f"  report: {info.get('report')}\n"
                f"  open it: sh commands/60_workbench.sh, tab AEB, run {info.get('run')} (the tab computes the same report "
                f"from the run; the files above are the command-line copy). Review clips: EVAL_AEB_CLIPS=1 (separate, opt-in)")
    except Exception as e:   # never fail the eval (Ctrl-C still stops it)
        return f"AEB report: failed ({type(e).__name__}: {e}); the eval is unaffected"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: aeb_after_capture.py <run id or bundle folder> [--runs-dir D] [--out D]", file=sys.stderr)
        return 0
    runs_dir = out = None
    for flag in ("--runs-dir", "--out"):
        if flag in args:
            i = args.index(flag)
            val = args[i + 1] if i + 1 < len(args) else None
            args[i:i + 2] = []
            if flag == "--runs-dir":
                runs_dir = val
            else:
                out = val
    print(run_step(args[0], runs_dir=runs_dir, out=out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
