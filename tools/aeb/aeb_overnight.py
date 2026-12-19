"""Overnight AEB screening: capture + AEB report + review store for a LIST of recordings, resumable, one failure never stops the rest.

    python tools/aeb/aeb_overnight.py <list> [<list> ...] [--batch NAME] [--night YYYY-MM-DD] [--profile default]
        [--expect none|unknown] [--frames 3000] [--sec-per-frame 0.5] [--timeout-min auto] [--dry-run] [--redo]
        [--capture-cmd "sh commands/25_eval_capture.sh"] [--runs-dir artifacts/runs] [--out artifacts/aeb]
        [--pre-s 4.0] [--post-s 1.5] [--stage fcw]

``<list>`` is one of: a folder (every ``*.scene`` inside, sorted), a ``*.scene`` file, a YAML scene list (``*.yaml`` / ``*.yml``,
ONE recording unit: the reference's scene-list format with several scenes captures them in one run), or a text file with one
entry per line (``#`` comments): a path as above, or ``env:K=V,K=V`` for a Loomy run (the environment variables of
``commands/25_eval_capture.sh``: ``env:EVAL_DATA=local,EVAL_SPLIT=TEST,EVAL_SEQUENCES=5``; optional ``name=`` key). Only ``EVAL_*`` and
``SPLIT_SHA`` / ``LOCAL_DATA_ROOT`` / ``MIRROR_DIR`` / ``MIRROR_ROOT`` are accepted (never PATH, PYTHONPATH, LD_PRELOAD, ...). A list that
includes itself (directly or through another list) is refused.

Per recording: (1) ``--capture-cmd`` (default ``sh commands/25_eval_capture.sh``) with ``EVAL_AEB_CLIPS=1`` and the recording's
environment (a ``.scene`` file: ``EVAL_DATA=scene EVAL_SCENE=<path>``), run id ``aeb_<batch>_<name>``; (2) ``tools/aeb/aeb_report.py
--review`` on the bundle (report, clips, review store). A recording is DONE when its marker ``<out>/overnight/<batch>/state/<name>.done``
exists: a second call skips done recordings (``--redo`` ignores the markers) and retries the failed ones. A failure (non-zero exit,
timeout, missing bundle, report error) is logged, recorded as failed in the review store and the next recording starts. The
log is ``<out>/overnight/<batch>/progress.log`` (+ one log per step). Before the first capture the run time is estimated
(recordings x frames x seconds per frame; measured from earlier batches' markers when there are any, else ``--sec-per-frame``).
Each step runs in its own process group and a timeout kills the whole group (the capture's python is a grandchild of ``sh``); the default
timeout of a capture is 3 x its estimate, at least 30 minutes (``--timeout-min 0`` = no limit). Steps are resumable separately: marker
``<name>.captured`` means the capture is complete, so a retry after a report failure re-runs only the report; a capture without that marker
leaves a partial bundle, which is removed before the retry (``25_eval_capture.sh`` refuses an existing bundle dir; the run id
``aeb_<batch>_<name>`` is this tool's own). At the end the morning report is written: ``<out>/batches/<batch>/batch.html``. Exit 0 = all done, 1 = some failed, 2 = bad input.

Stdlib only; runs commands as argument lists (no shell). The commands run on the machine that has the GPU; this script does not.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field

ENV_PREFIX = "EVAL_"
ENV_ALLOWED = frozenset({"SPLIT_SHA", "LOCAL_DATA_ROOT", "MIRROR_DIR", "MIRROR_ROOT"})    # besides EVAL_*: data selection of 25_eval_capture.sh
MIN_TIMEOUT_S = 30 * 60
TIMEOUT_FACTOR = 3.0

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True


@dataclass
class Recording:
    name: str
    env: dict[str, str] = field(default_factory=dict)
    source: str = ""


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_.")[:60] or "rec"


def _scene_env(path: str) -> dict[str, str]:
    """A raw recording is the PRIMARY AEB screening source (15 Hz, absolute ego from the odometry): every frame is used (``every_n=1``).
    A YAML scene list keeps the window of its own entries."""
    env = {"EVAL_DATA": "scene", "EVAL_SCENE": path}
    if not path.lower().endswith((".yaml", ".yml")):
        env["EVAL_SCENE_EVERY_N"] = "1"
    return env


def _from_path(p: str, out: list[Recording], stack: tuple[str, ...] = ()) -> None:
    ap = os.path.abspath(p)
    if os.path.isdir(ap):
        scenes = sorted(f for f in os.listdir(ap) if f.lower().endswith(".scene"))
        if not scenes:
            raise ValueError(f"{p}: no .scene files in the folder")
        for f in scenes:
            out.append(Recording(safe(os.path.splitext(f)[0]), _scene_env(os.path.join(ap, f)), os.path.join(ap, f)))
    elif os.path.isfile(ap):
        low = ap.lower()
        if low.endswith((".scene", ".yaml", ".yml")):
            out.append(Recording(safe(os.path.splitext(os.path.basename(ap))[0]), _scene_env(ap), ap))
        else:
            _from_list(ap, out, stack)
    else:
        raise ValueError(f"{p}: not a file or folder")


def _from_list(path: str, out: list[Recording], stack: tuple[str, ...] = ()) -> None:
    here = os.path.normcase(os.path.realpath(path))
    if here in stack:
        raise ValueError(f"{path}: the list includes itself ({' -> '.join([*stack, here])})")
    stack = (*stack, here)
    with open(path, encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh]
    base = os.path.dirname(os.path.abspath(path))
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("env:"):
            env = {}
            for kv in ln[4:].split(","):
                k, eq, v = kv.partition("=")
                k = k.strip()
                if not eq or not (k == "name" or (re.fullmatch(r"[A-Z][A-Z0-9_]*", k) and (k.startswith(ENV_PREFIX) or k in ENV_ALLOWED))):
                    raise ValueError(f"{path}: env entry {kv!r} not allowed (expected EVAL_*=VALUE, one of {sorted(ENV_ALLOWED)}, or name=<label>)")
                env[k] = v.strip()
            name = env.pop("name", "") or f"loomy_{safe('_'.join(env.get(k, '') for k in ('EVAL_CONFIG', 'EVAL_SPLIT', 'EVAL_SEQUENCES')))}"
            out.append(Recording(safe(name), env, ln))
        else:
            _from_path(ln if os.path.isabs(ln) else os.path.join(base, ln), out, stack)


def load_recordings(lists: list[str]) -> list[Recording]:
    out: list[Recording] = []
    for p in lists:
        _from_path(p, out)
    seen: dict[str, int] = {}
    for r in out:                                     # unique names (two folders with the same file name)
        n = seen.get(r.name, 0)
        seen[r.name] = n + 1
        if n:
            r.name = f"{r.name}_{n + 1}"
    return out


def _read_marker(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        return m if isinstance(m, dict) else None
    except (OSError, ValueError):
        return None


def measured_sec_per_frame(out: str, batch: str) -> float | None:
    """Median seconds per frame of the done recordings of EARLIER batches (their markers), None when there are none."""
    vals: list[float] = []
    root = os.path.join(out, "overnight")
    for b in os.listdir(root) if os.path.isdir(root) else []:
        d = os.path.join(root, b, "state")
        for f in os.listdir(d) if b != batch and os.path.isdir(d) else []:
            try:
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    m = json.load(fh)
                if m.get("status") == "done" and m.get("sec_per_frame"):
                    vals.append(float(m["sec_per_frame"]))
            except (OSError, ValueError):
                continue
    return statistics.median(vals) if vals else None


def split_cmd(cmd: str) -> list[str]:
    """Argument list of a command line (no shell). On Windows quotes are kept by shlex(posix=False): strip them."""
    toks = shlex.split(cmd, posix=os.name != "nt")
    return [t[1:-1] if os.name == "nt" and len(t) > 1 and t[0] == t[-1] and t[0] in "\"'" else t for t in toks]


def fmt_dur(s: float) -> str:
    s = round(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


class Log:
    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill the step AND its descendants (the GPU capture is a grandchild of ``sh``): the whole process group / tree."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=10)
            os.killpg(proc.pid, signal.SIGKILL)       # also what survived the TERM (a no-op error when the group is gone)
        except (ProcessLookupError, PermissionError):
            pass
    with contextlib.suppress(OSError):
        proc.kill()


def run_step(argv: list[str], env: dict[str, str], logfile: str, timeout_s: float | None) -> tuple[int, str]:
    """(exit code, note). Output goes to ``logfile``. -9 = timeout (the whole process tree is killed), -1 = could not start."""
    kw: dict = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    with open(logfile, "ab") as fh:
        fh.write(f"$ {' '.join(argv)}\n".encode())
        try:
            proc = subprocess.Popen(argv, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=WS, **kw)
        except OSError as e:
            return -1, f"cannot start {argv[0]!r}: {e}"
        try:
            return proc.wait(timeout=timeout_s), ""
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            proc.wait()
            return -9, f"timeout after {timeout_s:.0f} s (process tree killed)"
        except BaseException:                          # Ctrl-C of the batch: never leave the capture running
            kill_tree(proc)
            raise


def capture_timeout_s(timeout_min: float | None, frames: int, spf: float) -> float | None:
    """None = no limit (--timeout-min 0); default 3 x the estimate of one recording, at least 30 minutes."""
    if timeout_min is not None:
        return timeout_min * 60 or None
    return max(MIN_TIMEOUT_S, TIMEOUT_FACTOR * frames * spf)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="aeb_overnight", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("lists", nargs="+", help="folder of .scene files, .scene / YAML file, or a text list (see the module doc)")
    ap.add_argument("--batch", default="", help="batch name (default night_<date>)")
    ap.add_argument("--night", default="", help="YYYY-MM-DD of the night (default today)")
    ap.add_argument("--profile", default="default")
    ap.add_argument("--expect", default="none", help="expectation of every recording: none (known-negative drive, default) | unknown")
    ap.add_argument("--frames", type=int, default=3000, help="max frames per recording (EVAL_FRAMES; default 3000)")
    ap.add_argument("--sec-per-frame", type=float, default=0.5, help="configured seconds per frame for the estimate (measured value wins)")
    ap.add_argument("--timeout-min", type=float, default=None, help="kill a capture (and its process tree) after this many minutes "
                    "(default: 3 x the estimate of a recording, at least 30; 0 = no limit)")
    ap.add_argument("--capture-cmd", default="sh commands/25_eval_capture.sh", help="the capture command (arguments, no shell)")
    ap.add_argument("--runs-dir", default=os.path.join(WS, "artifacts", "runs"))
    ap.add_argument("--out", default=os.path.join(WS, "artifacts", "aeb"))
    ap.add_argument("--pre-s", type=float, default=4.0)
    ap.add_argument("--post-s", type=float, default=1.5)
    ap.add_argument("--stage", default="fcw", choices=("fcw", "partial", "full"), help="stage that opens a camera window (default fcw)")
    ap.add_argument("--redo", action="store_true", help="ignore the done markers")
    ap.add_argument("--dry-run", action="store_true", help="list the recordings and the estimate, run nothing")
    a = ap.parse_args(argv)
    try:
        recs = load_recordings(a.lists)
    except (ValueError, OSError) as e:
        print(f"aeb_overnight: {e}", file=sys.stderr)
        return 2
    if not recs:
        print("aeb_overnight: no recordings", file=sys.stderr)
        return 2
    day = a.night or time.strftime("%Y-%m-%d")
    batch = safe(a.batch or f"night_{day}")
    work = os.path.join(a.out, "overnight", batch)
    state = os.path.join(work, "state")
    os.makedirs(state, exist_ok=True)
    log = Log(os.path.join(work, "progress.log"))
    todo = [r for r in recs if a.redo or not os.path.isfile(os.path.join(state, r.name + ".done"))]
    meas = measured_sec_per_frame(a.out, batch)
    spf = meas if meas is not None else a.sec_per_frame
    est = len(todo) * a.frames * spf
    log(f"batch {batch}, night {day}: {len(recs)} recording(s), {len(recs) - len(todo)} already done, {len(todo)} to run")
    log(f"estimate: {len(todo)} x {a.frames} frames x {spf:.2f} s/frame ({'measured on earlier batches' if meas is not None else 'configured'}) "
        f"= {fmt_dur(est)} at most (shorter recordings finish earlier), ready by about {time.strftime('%H:%M', time.localtime(time.time() + est))}")
    if a.dry_run:
        for r in todo:
            log(f"  would run {r.name}: {r.source or r.env}")
        return 0
    cap = split_cmd(a.capture_cmd) if a.capture_cmd else []
    py = [sys.executable, "-I", "-B"]
    failed = 0
    t_start = time.time()
    for i, r in enumerate(todo, 1):
        run_id = safe(f"aeb_{batch}_{r.name}")[:100]
        logs = os.path.join(work, "logs")
        os.makedirs(logs, exist_ok=True)
        env = {**os.environ, **r.env, "EVAL_RUN_ID": run_id, "EVAL_AEB_CLIPS": "1", "EVAL_FRAMES": str(a.frames), "EVAL_AEB_PRE_S": str(a.pre_s),
               "EVAL_AEB_POST_S": str(a.post_s), "EVAL_AEB_STAGE": a.stage}
        t0 = time.time()
        bundle = os.path.join(a.runs_dir, run_id)
        cmark = os.path.join(state, r.name + ".captured")
        err = ""
        t_cap = 0.0
        prior = _read_marker(cmark) if not a.redo else None
        if prior and prior.get("run") == run_id and os.path.isfile(os.path.join(bundle, "manifest.json")):
            log(f"[{i}/{len(todo)}] {r.name}: capture already complete (marker), only the report is re-run")
            t_cap = float(prior.get("capture_seconds") or 0.0)
        else:
            if os.path.isdir(bundle):                  # a partial bundle of an earlier failed / timed-out try: the capture refuses it
                log(f"[{i}/{len(todo)}] {r.name}: removing the partial bundle {bundle} of an earlier try")
                shutil.rmtree(bundle, ignore_errors=True)
            if os.path.isfile(cmark):
                os.remove(cmark)
            log(f"[{i}/{len(todo)}] {r.name}: capture -> run {run_id}")
            rc, note = run_step(cap, env, os.path.join(logs, r.name + ".capture.log"), capture_timeout_s(a.timeout_min, a.frames, spf))
            t_cap = time.time() - t0
            if rc != 0:
                err = note or f"capture exited with {rc} (see logs/{r.name}.capture.log)"
            elif not os.path.isfile(os.path.join(bundle, "manifest.json")):
                err = f"capture finished but {bundle} has no manifest.json"
            else:
                with open(cmark, "w", encoding="utf-8") as fh:
                    json.dump({"run": run_id, "capture_seconds": round(t_cap, 1)}, fh)
        frames = 0
        if not err:
            log(f"[{i}/{len(todo)}] {r.name}: report + clips")
            rep = [*py, os.path.join(HERE, "aeb_report.py"), os.path.join(a.runs_dir, run_id), "--review", "--batch", batch, "--night", day,
                   "--recording", r.name, "--profile", a.profile, "--out", a.out, "--runs-dir", a.runs_dir]
            if a.expect:
                rep += ["--expect", a.expect]
            rc, note = run_step(rep, dict(os.environ), os.path.join(logs, r.name + ".report.log"), None)
            if rc != 0:
                err = note or f"report exited with {rc} (see logs/{r.name}.report.log)"
            else:
                try:
                    with open(os.path.join(a.runs_dir, run_id, "manifest.json"), encoding="utf-8") as fh:
                        frames = sum(len(s.get("frames", [])) for s in json.load(fh).get("sequences", []))
                except (OSError, ValueError):
                    frames = 0
        if err:
            failed += 1
            log(f"[{i}/{len(todo)}] {r.name}: FAILED: {err}")
            run_step([*py, os.path.join(HERE, "aeb_batch.py"), "--out", a.out, "mark-failed", "--batch", batch, "--night", day,
                      "--recording", r.name, "--run", run_id, "--error", err], dict(os.environ), os.path.join(logs, "bookkeeping.log"), 60)
            marker = {"status": "failed", "error": err}
            with open(os.path.join(state, r.name + ".failed"), "w", encoding="utf-8") as fh:
                json.dump(marker, fh)
            continue
        with open(os.path.join(state, r.name + ".done"), "w", encoding="utf-8") as fh:
            json.dump({"status": "done", "run": run_id, "frames": frames, "seconds": round(time.time() - t0, 1),
                       "sec_per_frame": round(t_cap / frames, 4) if frames else None, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, fh)
        for stale in (".failed", ".captured"):          # a done recording needs neither the failure nor the "capture complete" marker
            if os.path.isfile(os.path.join(state, r.name + stale)):
                os.remove(os.path.join(state, r.name + stale))
        el = time.time() - t_start
        log(f"[{i}/{len(todo)}] {r.name}: done in {fmt_dur(time.time() - t0)}; elapsed {fmt_dur(el)}, about {fmt_dur(el / i * (len(todo) - i))} left")
    rc, note = run_step([*py, os.path.join(HERE, "aeb_batch.py"), "--out", a.out, "report", "--batch", batch], dict(os.environ),
                        os.path.join(work, "logs", "batch_report.log"), 300)
    rep_path = os.path.join(a.out, "batches", batch, "batch.html")
    log(f"morning report: {rep_path}" if rc == 0 else f"morning report NOT written ({note or f'exit {rc}'}); see logs/batch_report.log")
    log(f"finished: {len(todo) - failed} done, {failed} failed")
    print("GTDEBUG_AEB_OVERNIGHT " + json.dumps({"batch": batch, "night": day, "done": len(todo) - failed, "failed": failed,
                                                  "skipped": len(recs) - len(todo), "report": rep_path if rc == 0 else ""}), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
