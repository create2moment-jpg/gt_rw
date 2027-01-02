"""The overnight job: facts, evaluation in chunks, run import, matching, export (``commands/63_overnight.sh`` starts it).

Standard library only (a saver folder is checked with pyarrow when the sensor_state python has it, which it always does).
All settings are environment variables ``NIGHT_*`` (see ``docs/runbooks/OVERNIGHT_A6000.md``); the script sets the paths.
It writes only below NIGHT_STORE and its work folder, never into the dataset or the reference project, and sends nothing.

Steps: check -> facts (CPU) -> evaluation chunk by chunk (GPU) -> add-run per chunk -> match -> compact -> export.
With NIGHT_BASE the scene facts are only read from that store: NIGHT_STORE is a results folder linked to it (this model's boxes, matches, tables
and work files), and nothing is built, compacted or written in the base.
Resumable: ``state.json`` in the work folder; a finished chunk is never repeated. A failed chunk is logged, retried once at the
end and named in the summary; the night never stops for it.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I leaves the folder of the script out
import closing as CL  # pyrefly: ignore[missing-import]
import debug_text as DT  # pyrefly: ignore[missing-import]
import eval_range  # pyrefly: ignore[missing-import]
import failure as FL  # pyrefly: ignore[missing-import]
import lean_run as LR  # pyrefly: ignore[missing-import]
import left_out as LO  # pyrefly: ignore[missing-import]
import load_meter as LM  # pyrefly: ignore[missing-import]
import log_follow as LF  # pyrefly: ignore[missing-import]
import night_progress as NP  # pyrefly: ignore[missing-import]
import night_tuning as NT  # pyrefly: ignore[missing-import]
import part_timing as PT  # pyrefly: ignore[missing-import]
import performance as PF  # pyrefly: ignore[missing-import]
import profile_run as PR  # pyrefly: ignore[missing-import]
import project_ap as PA  # pyrefly: ignore[missing-import]
import project_code as PC  # pyrefly: ignore[missing-import]
import read_ahead as RA  # pyrefly: ignore[missing-import]
import run_folder as RF  # pyrefly: ignore[missing-import]

WS = Path(__file__).resolve().parents[2]
SS_SRC = WS / "modules" / "sensor_state" / "src"
SAMPLER = WS / "tools" / "profiling" / "sampler.py"
LOOMY_SRC = WS / "modules" / "sensor_state_loomy" / "src"
# what the reader left out or changed, per sequence: the sequence is complete, so these are not failures
NOTES = {"LABELS_LEFT_OUT": "some labels have no position or size and were left out", "LABEL_SIZE_RAISED": "some labels have a side of almost zero, which was set to the minimum",
         "LABEL_TWICE": "some labels are there twice, exactly alike, and count once", "LABEL_ID_SHARED": "some labels share an id; both are kept"}
DEFAULT_LABELS = "label_dyo_ground_truth"  # the reader's default label stream (sensor_state_loomy.Params.label_stream)
HASH = re.compile(r"^[0-9a-f]{64}$")
SEQ_HASH = re.compile(r"^([0-9a-f]{64})(?:_.*)?$", re.IGNORECASE)
EVALUATE_REL = "xtorch_usecases/src/xtorch_usecases/multimodal/evaluate.py"
RUN_MODE = "long"  # the command line of evaluate.py takes the VALUE of its enum (RunMode.LONG = "long"), its overrides take the NAME (run_mode=LONG)
OOM_TEXT = ("out of memory", "outofmemoryerror", "cuda error: out of memory")
CHECK_OK = "EVALUATOR CHECK: options and config are accepted"  # as in evaluator_check.py
SPLIT_FOLDERS = {"TEST": "test", "VALIDATION": "val", "TRAINING": "train", "TINY_VAL": "tiny_val", "TINY_TEST": "tiny_test",
                 "VAL": "val", "TRAIN": "train"}  # the last two are the names of the Run Control forms
START_CHECK_S = 600  # the check of the evaluator's options may take so long (its imports take half a minute)
SAME_FAILURES = 3  # so many parts in a row that fail for the same reason, none ever gave a frame: the rest would fail too
TERM_WAIT_S = 8  # a child gets so long to end by itself
FACTS_LOOK_S = 10.0  # so often the finished recordings of the scene facts are counted for the progress bar
ENOUGH_S = 2.0  # so often a look at a running evaluator: are the predictions complete, how busy is it
QUIET_S = 900  # no new facts for so long: the progress line says so
STOP = threading.Event()


# ------------------------------------------------------------------------------------------------ settings
@dataclass
class Settings:
    data: str = ""
    config: str = "sparse_detection_temporal_1v5r_loomy_trifocal"
    checkpoints: list[tuple[str, str]] = field(default_factory=list)  # (name, path)
    training_run: str = ""  # the id of the training run the checkpoint is from; "" = not said
    store: str = ""
    base: str = ""  # the store with the scene facts, only read; "" = the store builds and holds its own
    work: str = ""
    measured: str = ""  # the work folder of the rehearsal, where ``measure.json`` is
    dataset_name: str = "dyo_ground_truth"
    dataset_version: str = "14"
    split: str = "TEST"
    reader_split: str = ""
    chunk: int = 25
    batch: int = 8
    auto: tuple[str, ...] = ()  # which of the two are "auto": a run that goes on keeps its own (``as_begun``), a new one takes what Tune found (``use_tuning``)
    workers: str = "auto"
    read_ahead: str = "auto"  # files of the next part into the free memory: auto (when Tune found that the disk is the limit) | 0 | 1. Speed only
    slow_disk: bool = False  # from the saved tuning
    lean: bool = True  # less work in the main process of the evaluator (lean_run.py). Speed only
    copy_ahead: str = "auto"  # copy batches to the GPU ahead: auto (as the project does it) | 0 | 1
    tuned_workers: int = 0  # from the saved tuning (``use_tuning``), 0 = none. Speed only: neither is part of ``signature`` or ``asked_key``
    tuning: str = ""  # what the log says about the saved tuning
    run_name: str = "night"
    runs: str = ""  # one folder per run (run_folder.py): resume | new; "" = NIGHT_STORE is the folder itself
    dated: bool = False  # ``store`` is such a folder, chosen by ``own_folder``
    parallel: bool = False
    chunk_timeout_s: int = 7200
    progress_s: int = 60  # seconds between the progress lines while the facts are built
    score_min: float = 0.05
    max_boxes: int = 224
    eval_range: list[str] = field(default_factory=list)  # how far the model is judged, by hand; empty = as the evaluator's settings say
    short_pct: float = 2.0  # a recording with more labelled frames missing than this (or any at its end) is caught up with batch 1
    environment: str = "AZURE"
    runtime: str = "LOCAL"
    input_folder: str = ""
    eval_data: str = ""
    extra: list[str] = field(default_factory=list)
    profile_s: int = 0  # RUN_PROFILER=short: the profiler ends after so many seconds, the part goes on without it; 0 = it stays for the whole part
    profiler: bool = False  # RUN_PROFILER: note which stage of the evaluator costs the time, in the first part of this start (profile_run.py)
    project_metrics: bool = False  # let the evaluator calculate its own metrics after the predictions: minutes on the CPU for every part, and nothing here reads them
    count: int = 0  # NIGHT_COUNT, a rehearsal: how many recordings; 0 = as many as one batch
    ap_check: bool = False  # NIGHT_AP_CHECK: a rehearsal that ends with our AP beside the project's mAP (project_ap.py)
    plugin: str = "sensor_state_loomy"
    reader: str = "loomy"
    profile: str = "loomy"
    labels: str = "auto"  # which labels count: auto, or the name of a label stream of the dataset
    label_stream: str = ""  # found in the dataset by ``doctor_keys``; "" = the default of the reader
    label_order: list[str] = field(default_factory=list)  # the recordings with labelled objects, by time (as the player lists them)
    groups: list[str] = field(default_factory=list)  # fact groups to build (the engine adds what they need); empty = all (the night always builds all)
    cameras: str = "fc1"  # cameras the as-built totals count (answers use the sensor set of the run instead). Comma separated; "all" = every calibrated camera
    ss_python: str = sys.executable
    eval_python: str = ""
    eval_pythonpath: str = ""
    reference: str = ""
    evaluator: str = ""  # test hook: a script that stands in for evaluate.py
    rehearse: bool = False
    given: bool = False  # the run name was given (NIGHT_RUN_NAME), not the default or the name of a folder
    queries: str = str(WS / "commands" / "queries")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be a whole number (got '{raw}')") from None


AUTO_CHUNK = 100  # recordings per evaluator run: a start takes 1 to 2 minutes, as long as 25 recordings


def _auto_int(name: str, default: int) -> tuple[int, bool]:
    """(the number, True when it was left to the program)"""
    return (default, True) if _env(name, "auto").lower() in ("", "auto") else (_int(name, default), False)


def profiling() -> str:
    """How much is measured: basic | short | full. The switch of the other commands (0 / 1) is understood too."""
    level = _env("RUN_PROFILER", "basic").lower()
    level = {"": "basic", "0": "basic", "no": "basic", "off": "basic", "1": "full", "yes": "full", "on": "full"}.get(level, level)
    if level not in ("basic", "short", "full"):
        raise SystemExit(f"RUN_PROFILER={level}: use basic, short or full")
    return level


def settings_from_env(rehearse: bool) -> Settings:
    s = Settings()
    s.data = _env("NIGHT_DATA")
    s.config = _env("NIGHT_CONFIG", s.config)
    s.store = _env("NIGHT_STORE")
    s.base = _env("NIGHT_BASE")
    s.training_run = _env("NIGHT_TRAINING_RUN")
    s.dataset_name = _env("NIGHT_DATASET_NAME", s.dataset_name)
    s.dataset_version = _env("NIGHT_DATASET_VERSION", s.dataset_version)
    s.labels = _env("NIGHT_LABELS", s.labels) or "auto"
    s.split = _env("NIGHT_SPLIT", s.split).upper()
    s.split = {"VAL": "VALIDATION", "TRAIN": "TRAINING"}.get(s.split, s.split)  # the forms' names -> the names of the evaluator's Usage
    s.reader_split = _env("NIGHT_READER_SPLIT") or SPLIT_FOLDERS.get(s.split, s.split.lower())
    s.chunk, auto_chunk = _auto_int("NIGHT_CHUNK", AUTO_CHUNK)
    s.batch, auto_batch = _auto_int("NIGHT_BATCH", s.batch)
    s.auto = (*(("batch",) if auto_batch else ()), *(("chunk",) if auto_chunk else ()))
    s.workers = _env("NIGHT_WORKERS", "auto") or "auto"
    s.copy_ahead = _env("NIGHT_COPY_AHEAD", "auto") or "auto"
    if s.copy_ahead not in ("auto", "0", "1"):
        raise SystemExit("NIGHT_COPY_AHEAD must be auto, 0 or 1")
    s.read_ahead = _env("NIGHT_READ_AHEAD", "auto") or "auto"
    if s.read_ahead not in ("auto", "0", "1"):
        raise SystemExit("NIGHT_READ_AHEAD must be auto, 0 or 1")
    s.lean = _env("NIGHT_LEAN", "1") in ("1", "yes", "on")
    s.run_name = _env("NIGHT_RUN_NAME", s.run_name)
    s.runs = _env("NIGHT_RUNS")
    if s.runs not in ("", "resume", "new"):
        raise SystemExit("NIGHT_RUNS must be resume, new or empty")
    s.parallel = _env("NIGHT_PARALLEL", "0") in ("1", "yes", "on")
    s.chunk_timeout_s = _int("NIGHT_CHUNK_TIMEOUT_S", s.chunk_timeout_s)
    s.progress_s = max(1, _int("NIGHT_PROGRESS_S", s.progress_s))
    s.max_boxes = _int("NIGHT_MAX_BOXES", s.max_boxes)
    try:
        s.eval_range = eval_range.by_hand(_env("NIGHT_EVAL_RANGE"))
    except ValueError as exc:
        raise SystemExit(f"NIGHT_EVAL_RANGE: {exc}") from None
    try:
        s.score_min = float(_env("NIGHT_SCORE_MIN", str(s.score_min)))
    except ValueError:
        raise SystemExit("NIGHT_SCORE_MIN must be a number") from None
    try:
        s.short_pct = float(_env("NIGHT_SHORT_PCT", str(s.short_pct)))
    except ValueError:
        raise SystemExit("NIGHT_SHORT_PCT must be a number") from None
    s.environment = _env("NIGHT_ENVIRONMENT", s.environment)
    s.runtime = _env("NIGHT_RUNTIME", s.runtime)
    s.input_folder = _env("NIGHT_INPUT")
    s.eval_data = _env("NIGHT_EVAL_DATA") or s.data
    s.extra = [x.strip() for x in _env("NIGHT_OVERRIDES").split(";") if x.strip()]
    s.project_metrics = _env("NIGHT_PROJECT_METRICS", "0") in ("1", "yes", "on")
    s.count = _int("NIGHT_COUNT", 0)
    if s.count < 0:
        raise SystemExit("NIGHT_COUNT must be 1 or more")
    s.ap_check = rehearse and _env("NIGHT_AP_CHECK", "0") in ("1", "yes", "on")
    s.profile = _env("NIGHT_PROFILE", s.profile)
    s.profiler, s.profile_s = profiling() != "basic", PR.SHORT_S if profiling() == "short" else 0
    s.cameras = _env("NIGHT_CAMERAS", s.cameras)
    s.ss_python = _env("NIGHT_SS_PYTHON", sys.executable)
    s.eval_python = _env("NIGHT_EVAL_PYTHON", s.ss_python)
    s.eval_pythonpath = _env("NIGHT_EVAL_PYTHONPATH")
    s.reference = _env("NIGHT_REFERENCE")
    s.evaluator = _env("NIGHT_EVALUATOR")
    s.rehearse = rehearse
    s.given = s.run_name != Settings.run_name
    named = "" if s.run_name == Settings.run_name else "_" + _slug(s.run_name)  # every run name has its own work folder; the store is shared
    if s.base and not named and s.store:  # the results folder names the model: one field to fill, not two
        s.run_name = _slug(Path(s.store).name)
    cks = _env("NIGHT_CHECKPOINTS")
    one = _env("NIGHT_CHECKPOINT")
    if cks:
        for part in cks.split(";"):
            part = part.strip()
            if not part:
                continue
            name, sep, path = part.partition("=")
            if not sep:
                name, path = Path(part).stem, part
            s.checkpoints.append((_slug(name), path.strip()))
    elif one:
        s.checkpoints.append((_slug(s.run_name), one))
    base = Path(s.store) if s.store else Path("night_store")
    suffix = "_rehearsal" if rehearse else ""
    if s.base:  # a results folder belongs to one model and holds its work files too: deleting the folder deletes all of the model
        s.store = str(base) + suffix
        own = _env("NIGHT_WORK")
        s.work = own + suffix if own else str(Path(s.store) / ("night" + named))
        s.measured = own + "_rehearsal" if own else str(Path(str(base) + "_rehearsal") / ("night" + named))
        return s
    s.store = str(base) + (named + suffix if rehearse else "")
    s.work = _env("NIGHT_WORK") or (str(base) + ".night" + named)
    s.measured = s.work + "_rehearsal"
    s.work = s.work + suffix
    return s


def use_tuning(s: Settings) -> None:
    """Loader processes and batch on "auto": take what the tuning (``tune.py``) found for this machine, config and dataset. Nothing saved: nothing changes."""
    if not s.data or (s.workers != "auto" and s.read_ahead != "auto" and "batch" not in s.auto):
        return
    found, note = NT.load(s.config, s.data)
    s.slow_disk = found is not None and found.slow_disk
    if s.workers != "auto" and "batch" not in s.auto:
        return
    s.tuning = note
    if found is None:
        return
    used = []
    if "batch" in s.auto:
        s.batch = found.batch
        used.append(f"batch {found.batch}")
    if s.workers == "auto":
        s.tuned_workers = found.workers
        used.append(f"{found.workers} loader processes" + (f" (measured with batch {found.batch}, this run has {s.batch})" if found.batch != s.batch else ""))
    s.tuning = f"settings from the tuning of {found.date}: {', '.join(used)}"


def as_begun(s: Settings, sig: dict[str, Any]) -> str:
    """A run that goes on keeps the batch and the part size it began with, where they are on "auto". Returns what the log says, "" = nothing to say."""
    before = s.batch, s.chunk
    if "batch" in s.auto:
        s.batch = int(sig.get("batch", s.batch))
    if "chunk" in s.auto:
        s.chunk = int(sig.get("chunk", s.chunk))
    return "" if (s.batch, s.chunk) == before else f"it keeps what it began with: batch {s.batch}, {s.chunk} recordings per evaluator run. A new run would take batch {before[0]} and {before[1]}"


def version_text() -> str:
    """Which version of the workbench runs ("v5.319 (7f87487)", as codeversion.version_of), for the first lines of a log; "unknown" without git."""
    def git(*args: str) -> str:
        r = subprocess.run(["git", "-C", str(WS), *args], capture_output=True, text=True, timeout=10, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""

    try:
        sha, count, major = git("rev-parse", "--short", "HEAD"), git("rev-list", "--count", "HEAD"), (WS / "VERSION").read_text(encoding="utf-8").strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"v{major}.{count} ({sha})" if sha and count else "unknown"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._") or "model"


# ------------------------------------------------------------------------------------------------ small helpers
class Night:
    def __init__(self, s: Settings) -> None:
        self.s = s
        self.work = Path(s.work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.log = self.work / "night.log"
        self.state_file = self.work / "state.json"
        self.state: dict[str, Any] = {}
        self.warnings: list[str] = []  # what still holds: each makes the exit code 1
        self.solved: list[str] = []  # warnings the run dealt with itself
        self.finished = False  # it came to its end
        self.t0 = time.time()
        self.gpu_peak_mb = 0
        self.gpu_now_mb = 0
        self.ended: dict[str, tuple[int, str, int]] = {}  # how each command of the module ended: exit code, reason, time limit
        self.start_checked = False  # the evaluator's options were tried already
        self.shared_logs: set[str] = set()  # kinds of failure whose log is in the run folder of Run Control
        self.child: subprocess.Popen[Any] | None = None
        self.debug_lines = _env("RUN_LOG_LEVEL", "debug").lower() != "info"  # also the output of the evaluator and of the facts build
        self.frame_times: dict[str, list[int]] | None = None
        self.facts_thread: threading.Thread | None = None  # builds the scene facts beside the GPU (NIGHT_PARALLEL)
        self.facts_note = ""  # what the summary says about the scene facts of NIGHT_BASE
        self.looked_at = ""  # the part this start looked into with the profiler
        self.temporary = False  # the work folder is removed at the end of the checks
        self.checked: tuple[list[str], list[str]] | None = None  # result of ``run_check``, when ``own_folder`` did it
        self.progress = NP.Progress(Path(_env("RUN_DIR")) if _env("RUN_DIR") else None)
        self.version = ""  # the version of the scene facts to use, when it is known already
        self.shas: dict[str, str] = {}
        self.same_name = ""  # another checkpoint with the same training run id and file name has results

    # -- output
    def say(self, text: str, warn: bool = False) -> None:
        line = f"{time.strftime('%H:%M:%S')} {'WARNING ' if warn else ''}{text}"
        show(line)
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if warn:
            self.warnings.append(text)

    def solve(self, *starts: str) -> None:
        """The warnings that begin like this hold no longer: a later try was good."""
        self.solved += [w for w in self.warnings if w.startswith(starts)]
        self.warnings[:] = [w for w in self.warnings if not w.startswith(starts)]

    def debug(self, lines: Sequence[str]) -> None:
        """Lines for "Debug" in Run Control: only there when its log level is on."""
        for x in lines if self.debug_lines else ():
            self.say("DEBUG " + x)

    def pass_on(self, line: str) -> None:
        """A line of another program (log_follow.py): only printed, ``night.log`` holds what the run says and the program has its own log."""
        if self.debug_lines:
            show(f"{time.strftime('%H:%M:%S')} {line}")

    def status(self, text: str) -> None:
        (self.work / "status.txt").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n", encoding="utf-8")
        self.say("STATUS " + text)

    # -- state
    def load(self) -> None:
        if self.state_file.is_file():
            try:
                self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
            except ValueError:
                self.state = {}

    def save(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.state_file)

    # -- processes
    def env_for_ss(self) -> dict[str, str]:
        env = dict(os.environ)
        pp = os.pathsep.join([str(SS_SRC), str(LOOMY_SRC)])
        env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def run_proc(self, cmd: list[str], log_path: Path, *, env: dict[str, str], cwd: Path, timeout_s: int = 0,
                 watch: Callable[[int], None] | None = None, enough: Callable[[], bool] | None = None) -> tuple[int, str]:
        """Run ``cmd`` with its output in ``log_path``; returns (exit code, reason). Reason: '' | 'timeout' | 'stopped' | 'enough' (``enough`` said that all
        that is wanted from it is there: it was ended). ``watch(pid)`` is called every ``ENOUGH_S`` while it runs."""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as out:
            out.write(("+ " + " ".join(cmd) + "\n").encode())
            out.flush()
            kw: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=str(cwd), **kw)
            self.child = proc
            start = time.time()
            last_look = 0.0
            reason = ""
            while proc.poll() is None:
                if STOP.is_set():
                    reason = "stopped"
                    break
                if timeout_s and time.time() - start > timeout_s:
                    reason = "timeout"
                    break
                if time.time() - last_look > ENOUGH_S:
                    last_look = time.time()
                    if watch:
                        watch(proc.pid)
                    if enough and enough():
                        reason = "enough"
                        break
                time.sleep(0.2)
            if reason:
                terminate(proc)
            self.child = None
            return (proc.returncode if proc.returncode is not None else -1), reason

    def ss(self, name: str, args: list[str], *, timeout_s: int = 0) -> tuple[int, dict[str, Any] | None]:
        """One ``python -m sensor_state`` command; returns (exit code, the result envelope or None). In a results folder every command gets the base."""
        if self.s.base and "--store" in args and "--base" not in args:
            args = [*args, "--base", self.s.base]
        res_file = self.work / f"ss_{name}.json"
        res_file.unlink(missing_ok=True)
        cmd = ["-m", "sensor_state", *args, "--result-file", str(res_file)]
        profile = facts_profile() if name == "build" else None
        if profile:
            cmd = [str(SAMPLER), "--out", str(profile), "--", *cmd]
        rc, why = self.run_proc([self.s.ss_python, "-B", *cmd], self.work / "logs" / f"{name}.log", env=self.env_for_ss(), cwd=WS, timeout_s=timeout_s)
        if profile and (said := RF.read_json(profile / "profile.json").get("sentence")):
            self.say(f"facts: profile: {said}; report: report/{profile.name}/profile.txt")
        doc = None
        if res_file.is_file():
            try:
                doc = json.loads(res_file.read_text(encoding="utf-8"))
            except ValueError:
                doc = None
        self.ended[name] = (rc, why, timeout_s)
        if why:
            rc = 4
        return rc, doc

    def why(self, name: str, doc: dict[str, Any] | None) -> str:
        """Why the command ``name`` of the module (see ``ss``) failed: what it reports itself, else what its log says."""
        said = "; ".join(str(p.get("text")) for p in (doc or {}).get("problems") or [] if isinstance(p, dict) and p.get("text"))
        rc, reason, limit = self.ended.get(name, (1, "", 0))
        log = self.work / "logs" / f"{name}.log"
        return f"{said[:500]} (exit {rc})" if said and not reason else f"{FL.explain(log, rc, reason, limit).text}; log: {log}"


def facts_profile() -> Path | None:
    """The folder for the profile of the facts build (tools/profiling/sampler.py), with the reports of the run in Run Control; None = not asked for."""
    folder = _env("RUN_DIR")
    if not folder or profiling() != "full":
        return None
    out = Path(folder) / "report" / "facts"
    (out / "profile.json").unlink(missing_ok=True)  # of a first try
    return out


def utf8_output() -> None:
    """The lines of other programs hold any character: the output takes them all, whatever the language of the machine."""
    with contextlib.suppress(AttributeError, OSError, ValueError):  # not a real stream (a test)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]


def show(text: str) -> None:
    """Print. A stop ends the reader of the output first; from then on only the files (night.log, summary.txt) get the text."""
    try:
        print(text, flush=True)
    except OSError:
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, sys.stdout.fileno())
        os.close(null)


def terminate(proc: subprocess.Popen[Any]) -> None:
    """End a child and everything in its group (data loader workers too), sooner than Run Control kills this driver (STOP_GRACE_S, 20 s)."""
    def end(sig: int, kill: bool) -> None:
        with contextlib.suppress(OSError):
            if os.name == "posix":
                os.killpg(proc.pid, sig)
            elif kill:
                proc.kill()
            else:
                proc.terminate()

    end(signal.SIGTERM, False)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=TERM_WAIT_S)
    end(getattr(signal, "SIGKILL", signal.SIGTERM), True)  # also when the child itself is gone: a worker of it may not be
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=20)


def gpu_now() -> tuple[int, int | None]:
    """(memory used in MB, per cent of the last moment in which the GPU computed; None = not known), of the busiest GPU."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0, None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0, None
    rows = [[int(v) if v.strip().isdigit() else None for v in line.split(",")] for line in out.splitlines() if line.count(",") == 1]
    return max((m for m, _u in rows if m is not None), default=0), max((u for _m, u in rows if u is not None), default=None)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fmt_s(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def free_gb(path: str) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


# ------------------------------------------------------------------------------------------------ the evaluate command
FILL = "loomy_data_config.drop_last=false"
FILL_NAME = "dummyrecording_"  # the recording name of the fill frames


def usage_dict(split: str, value: str) -> str:
    return "{Usage." + split + ": " + value + "}"


def evaluate_overrides(s: Settings, hashes: list[str], dump_dir: str, ckpt: str, batch: int, workers: int, fill: bool = True) -> list[str]:
    """The dotted overrides of one chunk (reasons: docs/runbooks/OVERNIGHT_A6000.md and the report of the build)."""
    quoted = ", ".join(f'"{h}"' for h in hashes)
    saver = "task_configs.sparse_detection.prediction_saver_callback_config"
    # The predict step always runs as Usage.TEST and looks the recordings up under it; predict_usage names the split of the data
    # (loomy/data_module.py: build_predict_dataset, get_frame_generator). Every config has predict_usage=TEST already.
    split = [] if s.split == "TEST" else [f"loomy_data_config.predict_usage={s.split}"]
    out = [
        "run_mode=LONG",
        f"runtime_environment={s.runtime}",
        "loomy_data_config.use_local_dataset=True",
        f"loomy_data_config.local_dataset_basepath={s.eval_data}",
        f"loomy_data_config.local_dataset_name={s.dataset_name}",
        f"loomy_data_config.local_dataset_version={usage_dict(s.split, s.dataset_version)}",
        f"loomy_data_config.recordings={usage_dict('TEST', '[' + quoted + ']')}",
        *split,
        f"loomy_data_config.batch_size_val={batch}",
        f"loomy_data_config.num_workers_val={workers}",
        f"eval_config.checkpoint={ckpt}",
        "eval_config.try_find_best_ckpt=False",
        f"ckpt_name={Path(ckpt).name}",
        "trainer.devices=1",
        "visualization_config.enable_writer=False",
        "eval_config.eval_run_info_databricks_sync=False",
        "eval_config.enable_databricks_views=False",
        "task_configs.occupancy=null",  # a release config: its second data stream would mix other frames of the same drives into the boxes
        "enable_debug_data_logging=false",  # it uploads at the end
        # The loader hands out batch x workers frames at a time and drops the last, incomplete set: with it the ends of recordings. With batch 1 it can fill
        # up instead: a batch of fill frames alone ends the stream before the model (LoomyIterator._is_invalid_batch). Larger batches would mix them in.
        *([FILL] if batch == 1 and fill else []),
        f"{saver}.enabled=true",
        f"{saver}.confidence_threshold={s.score_min}",
        f"{saver}.dump_dir={dump_dir}",
        f"{saver}.dump_ground_truth=false",
        *s.extra,
    ]
    return out


COPY_AHEAD = "loomy_data_config.transfer_to_gpu"  # xtorch_extensions/datasets/loomy/dataset.py: a stream of its own copies the next batch


def copy_override(s: Settings) -> list[str]:
    """Beside ``evaluate_overrides``, because it changes the speed and not what is asked. An override given by hand wins."""
    return [] if s.copy_ahead == "auto" or any(x.startswith(COPY_AHEAD + "=") for x in s.extra) else [f"{COPY_AHEAD}={'true' if s.copy_ahead == '1' else 'false'}"]


def evaluate_command(s: Settings, hashes: list[str], out_dir: str, dump_dir: str, ckpt: str, batch: int, workers: int, fill: bool = True) -> list[str]:
    if s.evaluator:
        head = [s.eval_python, "-B", s.evaluator]
    else:
        head = [s.eval_python, "-B", str(Path(s.reference) / EVALUATE_REL)]
    cmd = [*head, "--config_name", s.config, "--run_mode", RUN_MODE, "--environment", s.environment, "--output_folder", out_dir]
    if s.input_folder:
        cmd += ["--input_folder", s.input_folder]
    return [*cmd, "--overrides", *evaluate_overrides(s, hashes, dump_dir, ckpt, batch, workers, fill), *copy_override(s)]


def lean(s: Settings, cmd: list[str], env: dict[str, str]) -> list[str]:
    """The command with less work in the main process (``Settings.lean``)."""
    if not s.lean:
        return cmd
    env[LR.ENV] = LR.BOXES if s.project_metrics else f"{LR.BOXES},{LR.METRICS}"
    return [*cmd[:2], str(Path(LR.__file__).resolve()), *cmd[2:]]


def eval_env(s: Settings) -> dict[str, str]:
    """Environment of the evaluator: nothing for the cloud, nothing sent anywhere."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MLFLOW_", "AZUREML_", "WANDB_", "DATABRICKS_"))}
    env.update(PYTHONDONTWRITEBYTECODE="1", WANDB_MODE="disabled", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    if s.eval_pythonpath:
        env["PYTHONPATH"] = s.eval_pythonpath
    if s.reference:
        env["GTDEBUG_REFERENCE_PATH"] = s.reference
    return env


def resolved_geometry(composed: Path) -> list[str]:
    """Lines of the evaluator's composed_config.yaml that tell the geometry (no yaml library: plain line scan)."""
    if not composed.is_file():
        return ["composed_config.yaml not found"]
    want = re.compile(r"^\s*(runtime_environment|run_mode|x_min|x_max|y_min|y_max|x_res|y_res|batch_size_val|num_workers_val|"
                      r"use_local_dataset|bev_layout|local_dataset_version|detection_range\w*|point_cloud_range\w*)\s*:")
    hits: list[str] = []
    for line in composed.read_text(encoding="utf-8", errors="replace").splitlines():
        if want.match(line):
            hits.append(line.strip())
        if len(hits) >= 40:
            break
    return hits or ["(no geometry lines found)"]


# ------------------------------------------------------------------------------------------------ checks
def saver_finished(dump: Path) -> bool:
    """Did the saver come to its end? It writes the manifest last, with the number of boxes and frames."""
    try:
        import pyarrow.parquet as pq

        doc = json.loads((dump / "dataset_manifest.json").read_text(encoding="utf-8"))
        rows = [pq.ParquetFile(dump / name).metadata.num_rows for name in ("predictions.parquet", "frames.parquet")]
    except (ImportError, OSError, ValueError):  # a cut parquet file is a ValueError
        return False
    return isinstance(doc, dict) and [doc.get("total_predictions"), doc.get("total_frames")] == rows


def doubled_boxes(dump: Path) -> set[str]:
    """Sequences with a frame in which every box is there at least twice (two equal boxes alone prove nothing)."""
    import pyarrow.parquet as pq

    frame = ["sequence_id", "frame_id"]
    columns = [*frame, "class_id", "confidence", "x", "y", "z"]
    same = pq.read_table(dump / "predictions.parquet", columns=columns).group_by(columns).aggregate([([], "count_all")])
    least = same.group_by(frame).aggregate([("count_all", "min")])
    return {str(q) for q, k in zip(least.column("sequence_id").to_pylist(), least.column("count_all_min").to_pylist(), strict=True) if k > 1}


def mixed_note(several: set[str], repeated: set[str], doubled: set[str], total: int) -> str:
    """Why a folder with the same data twice is not used, and what to set; "" = nothing is there twice."""
    bad = several | repeated | doubled
    if not bad:
        return ""
    how = [f"{len(x)} {text}" for x, text in ((several, "as several sequences"), (repeated, "with repeated frames"), (doubled, "with doubled boxes")) if x]
    return (f"the model run holds {len(bad)} of {total} recordings twice ({', '.join(how)}), so its boxes would count as false; they are not used. Most likely another "
            'task of the config ran on the same drives: switch it off with NIGHT_OVERRIDES="task_configs.<task>=null" and start again. '
            "If the config has no other task, the dataset lists a recording twice: repair it and start again with a new NIGHT_RUN_NAME")


def check_saver_folder(dump: Path, expected: list[str]) -> dict[str, Any]:
    """Did the saver write frames for every expected recording, each once? Its errors are only logged, so this is the real test.
    ``mixed``: the same data is there twice; such a folder must not be imported and another try gives the same."""
    res: dict[str, Any] = {"ok": False, "mixed": False, "missing": list(expected), "foreign": 0, "frames": 0, "boxes": 0, "per_recording": {}, "note": ""}
    if not (dump / "frames.parquet").is_file() or not (dump / "predictions.parquet").is_file():
        res["note"] = "the saver folder has no frames.parquet / predictions.parquet (the saver writes only at the end; its errors are only logged)"
        return res
    try:
        import pyarrow.parquet as pq
    except ImportError:
        res["note"] = "pyarrow is missing: the saver folder could not be checked"
        res["ok"] = True
        res["missing"] = []
        return res
    table = pq.read_table(dump / "frames.parquet", columns=["sequence_id", "frame_id"])
    boxes = pq.ParquetFile(dump / "predictions.parquet").metadata.num_rows
    counts: dict[str, int] = {}
    names: dict[str, set[str]] = {}
    times: dict[str, set[int]] = {}
    foreign = 0
    for seq, ts in zip(table.column("sequence_id").to_pylist(), table.column("frame_id").to_pylist(), strict=True):
        m = SEQ_HASH.match(str(seq))
        key = m.group(1).lower() if m else ""
        if key in expected:
            counts[key] = counts.get(key, 0) + 1
            names.setdefault(key, set()).add(str(seq))
            times.setdefault(str(seq), set()).add(int(ts))
        elif not str(seq).startswith(FILL_NAME):
            foreign += 1
    res.update(frames=sum(counts.values()), boxes=boxes, foreign=foreign, per_recording=counts,
               missing=[h for h in expected if counts.get(h, 0) == 0])
    res["ok"] = not res["missing"] and boxes > 0
    if boxes == 0:
        res["note"] = "the saver wrote no box at all"
    twice = doubled_boxes(dump) if boxes else set()
    note = mixed_note({k for k, v in names.items() if len(v) > 1}, {k for k, v in names.items() if sum(len(times[q]) for q in v) < counts[k]},
                      {k for k, v in names.items() if v & twice}, len(expected))
    if note:
        res.update(ok=False, mixed=True, missing=list(expected), note=note)
    return res


LEFT_OUT_REASON = "likely reason: the project leaves a recording out when it has no detection task or lacks a sensor stream the config needs; the ground truth config also leaves out automatic labels"
_KEYS_LINE = re.compile(r"(?:Missing|Misshaped|Mistyped) key\(s\) in state_dict: (.*)")  # xtorch/training/checkpoint/loading.py
_SHAPE_LINE = re.compile(r"size mismatch for (\S+): copying a param")  # torch, when shapes are checked strictly: the evaluator stops
_NO_WEIGHT = re.compile(r"^(_loss_fn|_metrics)\.|\.num_batches_tracked$")  # not used by the model at evaluation, so no alarm


def weights_not_loaded(log: Path) -> list[str]:
    """Model weights the checkpoint did not fill (missing, or of another shape or type), from the evaluator's log. A checkpoint of the same
    model gives none; what the checkpoint has too much ("Unexpected key(s)", e.g. the head of a task that is switched off) does not matter."""
    names: list[str] = []
    with contextlib.suppress(OSError), log.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _KEYS_LINE.search(line)
            names += re.findall(r'"([^"]+)"', m.group(1)) if m else _SHAPE_LINE.findall(line)
    return [x for x in dict.fromkeys(names) if not _NO_WEIGHT.search(x)]


def weights_text(rec: dict[str, Any]) -> str:
    """What is wrong with the checkpoint of a chunk, "" = nothing."""
    w = rec.get("weights") or {}
    if not w.get("n"):
        return ""
    return (f"the checkpoint does not fit the config: {w['n']} weights were not loaded (first: {', '.join(w['first'])}). "
            "The results are not those of the trained model: choose the checkpoint that belongs to this config")


def weights_by_model(chunks: dict[str, Any]) -> dict[str, str]:
    """Model -> ``weights_text`` of its worst chunk, only the models with a problem."""
    worst: dict[str, dict[str, Any]] = {}
    for c in chunks.values():
        if weights_text(c) and c["weights"]["n"] > (worst.get(str(c.get("model"))) or {"weights": {"n": 0}})["weights"]["n"]:
            worst[str(c.get("model"))] = c
    return {k: weights_text(v) for k, v in worst.items()}


def saver_times(dump: Path, expected: list[str]) -> dict[str, list[int]]:
    """Frame times (ns) the saver wrote, per expected recording."""
    import pyarrow.parquet as pq

    tab = pq.read_table(dump / "frames.parquet", columns=["sequence_id", "frame_id"])
    out: dict[str, list[int]] = {}
    for seq, ts in zip(tab.column("sequence_id").to_pylist(), tab.column("frame_id").to_pylist(), strict=True):
        m = SEQ_HASH.match(str(seq))
        if m and m.group(1).lower() in expected:
            out.setdefault(m.group(1).lower(), []).append(int(ts))
    return {k: sorted(v) for k, v in out.items()}


def missing_frames(expected: list[int], got: list[int], tol_ns: int = 50_000_000) -> tuple[int, bool]:
    """Labelled frames (times) with no saver frame within the window, and whether the LAST labelled frame is one of them."""
    import bisect

    def has(t: int) -> bool:
        i = bisect.bisect_left(got, t)
        return any(0 <= j < len(got) and abs(got[j] - t) <= tol_ns for j in (i - 1, i))

    flags = [not has(t) for t in expected]
    return sum(flags), bool(flags and flags[-1])


FRAME_TIMES_CODE = (
    "import json,sys,sensor_state\n"
    "t=sensor_state.read_table(sys.argv[1],'frame',base=sys.argv[3] or None).select(['recording_key','frame_time_ns','labelled']).to_pylist()\n"
    "o={}\n"
    "for r in t:\n"
    "    if r['labelled']: o.setdefault(r['recording_key'],[]).append(int(r['frame_time_ns']))\n"
    "json.dump({k:sorted(v) for k,v in o.items()},open(sys.argv[2],'w'))\n")


def load_frame_times(n: Night) -> dict[str, list[int]] | None:
    """Labelled frame times per recording from the facts of the store (None: could not be read)."""
    if n.frame_times is not None:
        return n.frame_times
    out = n.work / "frame_times.json"
    out.unlink(missing_ok=True)
    rc, _ = n.run_proc([n.s.ss_python, "-B", "-c", FRAME_TIMES_CODE, n.s.store, str(out), n.s.base], n.work / "logs" / "frame_times.log",
                       env=n.env_for_ss(), cwd=WS)
    if rc != 0 or not out.is_file():
        n.say("the labelled frames could not be read from the facts: completeness of the recordings is NOT checked", warn=True)
        return None
    n.frame_times = {k: list(v) for k, v in json.loads(out.read_text(encoding="utf-8")).items()}
    return n.frame_times


def classify_chunk(n: Night, cid: str, c: dict[str, Any], accept_short: bool) -> tuple[list[str], dict[str, int]]:
    """(recordings to add now, recordings that lack frames -> {hash: frames missing}) of a finished chunk."""
    dump = n.work / "chunks" / cid / "dump"
    hashes = [h for h in c.get("hashes", []) if h not in c.get("missing", [])]
    ft = load_frame_times(n)
    if ft is None:
        return hashes, {}
    got = saver_times(dump, hashes)
    complete: list[str] = []
    short: dict[str, int] = {}
    for h in hashes:
        exp = ft.get(h, [])
        miss, tail = missing_frames(exp, got.get(h, []))
        is_short = bool(exp) and (tail or miss / len(exp) * 100 > n.s.short_pct)
        if is_short and not accept_short:
            short[h] = miss
        else:
            complete.append(h)
            if miss:
                short[h] = miss  # accepted as it is
    return complete, short


def doctor_args(s: Settings) -> list[str]:
    """Arguments of ``sensor_state doctor`` that list the recordings of a dataset (shared by the night and ``scene_facts.py``)."""
    args = ["doctor", "--plugin", s.plugin, "--reader", s.reader, "--data", s.data, "--profile", s.profile, "--recordings", "--json",
            "--set", f"reader.{s.reader}.split={s.reader_split}", "--set", f"reader.{s.reader}.catalog_name={s.dataset_name}"]
    if s.dataset_version.isdigit():
        args += ["--set", f"reader.{s.reader}.catalog_version={s.dataset_version}"]
    return args


def doctor_keys(s: Settings, n: Night) -> tuple[list[str], str]:
    args = doctor_args(s)
    _rc, doc = n.ss("doctor", args)
    if doc is None:
        return [], f"doctor did not answer: {n.why('doctor', doc)}"
    keys = list((doc.get("result", {}).get("data") or {}).get("recording_keys") or [])
    bad = [f"{p['where']}: {p['text']}" for p in doc.get("problems", [])]
    keys = list(dict.fromkeys(k for k in keys if HASH.match(str(k))))  # a multi-task dataset lists a drive once per task
    labelled = (doc.get("result", {}).get("data") or {}).get("labelled")
    if isinstance(labelled, dict) and keys:
        keys, note = use_labels(s, keys, labelled)
        n.say(note, warn=not keys)
        if not keys:
            bad.append(note)
    return keys, "; ".join(bad)


def use_labels(s: Settings, keys: list[str], labelled: dict[str, list[str]]) -> tuple[list[str], str]:
    """The recordings with labelled objects and a line about them; sets ``s.label_stream`` when the dataset does not use the reader's
    default (which wins when both are there). A multi-task dataset (release_multitask) also holds recordings labelled for other tasks only.
    ``s.labels`` names one stream instead: then only that one counts, and a dataset without it is an error, not a silent switch."""
    there = [name for name, k in labelled.items() if k]
    if s.labels != "auto" and s.labels not in there:
        return [], f"this dataset has no objects with the labels '{s.labels}'" + (f"; it has: {', '.join(there)}. Choose Labels = Automatic or one of these" if there else "")
    stream = s.labels if s.labels != "auto" else next((name for name in sorted(labelled, key=lambda x: (x != DEFAULT_LABELS, x)) if labelled[name]), "")
    if not stream:
        return [], f"no sequence of this dataset has labelled objects (looked for: {', '.join(labelled)})"
    s.label_stream = "" if stream == DEFAULT_LABELS else stream
    s.label_order = list(labelled[stream])
    has = set(s.label_order)
    use = [k for k in keys if k in has]
    left = len(keys) - len(use)
    return use, f"labels: {stream}{'' if s.labels == 'auto' else ' (chosen)'}, {len(use)} sequences have labelled objects" + (f" ({left} are labelled for other tasks only and are left out)" if left else "")


def eval_python_report(s: Settings, n: Night) -> tuple[bool, str]:
    """GPU visible and torch version in the evaluator's python (not with the test hook)."""
    if s.evaluator:
        return True, "test evaluator (no GPU check)"
    code = "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), " \
           "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
    try:
        r = subprocess.run([s.eval_python, "-c", code], capture_output=True, text=True, timeout=180, env=eval_env(s), check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"cannot start the model python: {exc}"
    if r.returncode != 0:
        return False, "the model python cannot import torch: " + r.stderr.strip()[-200:]
    parts = r.stdout.strip().split(None, 3)
    ok = len(parts) >= 3 and parts[1] == "True"
    return ok, f"torch {parts[0]}, GPU visible: {parts[1]}, devices {parts[2]}" + (f", {parts[3]}" if len(parts) > 3 else "")


# ------------------------------------------------------------------------------------------------ the scene facts of another store (NIGHT_BASE)
BASE_LABEL = "Sensor state, read-only (NIGHT_BASE)"
_DATASET_ENTRY = re.compile(r"^\d{8}T\d{6}\d*Z-dataset-([0-9a-f]{32})\.json$")


def is_below(path: str, folder: str) -> bool:
    """Is ``path`` this folder or inside it? Links are followed, and a folder with two names (two mounts) is recognised."""
    at, root = Path(path).resolve(), Path(folder).resolve()
    for p in (at, *at.parents):
        with contextlib.suppress(OSError):  # not there (yet)
            if os.path.samefile(p, root):
                return True
    return root == at or root in at.parents


def link_into(folder: str, base: str) -> str:
    """The first entry below ``folder`` that is a link into ``base``; "" = none. The night, and the module it calls, write into many folders of the
    results (night, export, catalog, runs, matches, ...): all of them are looked at, so no list of names can miss one. Links are not followed further."""
    for here, dirs, files in os.walk(folder):
        real = os.path.realpath(here)
        for name in (*dirs, *files):
            p = os.path.join(here, name)
            if (os.path.islink(p) or (name in dirs and os.path.realpath(p) != os.path.join(real, name))) and is_below(p, base):  # second: a Windows junction
                return p
    return ""


def place_problem(s: Settings) -> str:
    """Why nothing may be written with these folders; "" = fine. Asked before the first file is written."""
    if not s.base:
        return ""
    if not s.store or s.store in (".", "/"):
        return "set NIGHT_STORE (the results folder of this model)"
    night = s.store.removesuffix("_rehearsal") if s.rehearse else s.store  # a rehearsal says it too, not only the night after it
    if any(is_below(x, s.base) for x in (night, s.store, s.work)) or any(is_below(s.base, x) for x in (night, night + "_rehearsal")):
        return ("the results folder of the model and the scene facts must be apart, not one inside the other: choose another Results folder "
                f"(NIGHT_STORE), for example {Path(s.base).resolve()}_results/<run name>")
    if link := next((x for folder in dict.fromkeys((night, s.store, s.work)) if (x := link_into(folder, s.base))), ""):
        return f"{link} is a link into the scene facts, and the night would write there: remove this link, or choose another Results folder (NIGHT_STORE)"
    return ""


def base_versions(base: str) -> list[str]:
    """Ids of the finished dataset versions of a store, newest first."""
    found = [m.group(1) for f in sorted((Path(base) / "catalog").glob("*.json"), key=lambda f: f.name) if (m := _DATASET_ENTRY.match(f.name))]
    return list(dict.fromkeys(reversed(found)))


def linked_version(store: str) -> str:
    """The dataset version a results folder works on; "" = it is not linked (or the link is damaged, which ``link`` repairs)."""
    try:
        pin = json.loads((Path(store) / "link.json").read_text(encoding="utf-8"))["base"]["dataset_version"]
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    return pin if isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{32}", pin) else ""


def _number(value: Any) -> str:
    """A dataset version as text: 14, "14" and "014" are the same; "" = not said."""
    text = "" if value is None else str(value).strip()
    return str(int(text)) if text.isdecimal() else text


def night_groups(n: Night, hashes: list[str]) -> tuple[list[str], str]:
    """(the fact groups a night without NIGHT_BASE would build, problem). Asked from the module: the plan of that build for one sequence, nothing is written."""
    one = n.work / "one_recording.txt"
    one.write_text(hashes[0] + "\n", encoding="utf-8")
    rc, doc = n.ss("groups", [*facts_build_args(replace(n.s, store=n.s.base), one, "1"), "--dry-run"])
    names = [str(g["name"]) for g in ((doc or {}).get("result") or {}).get("groups") or []]
    return names, "" if names else f"the fact groups that are needed could not be listed (exit {rc}); see {n.work / 'logs' / 'groups.log'}"


FAILED_SHARE = 0.05  # so many recordings of a fact group may have failed in the build; more is a fault of the build, not of a recording


def accepted_failures(entry: dict[str, Any]) -> set[str]:
    """The recordings a fact group tried and could not build, when they are few: a broken recording must not stop every night. They have no result."""
    failed = set(entry.get("failed_recordings") or ())
    return failed if len(failed) <= FAILED_SHARE * (len(failed) + len(entry["recordings"])) else set()


def lack_text(lack: dict[str, int], failed: set[str], total: int) -> str:
    """Which fact groups are missing, for how many sequences."""
    shown = [f"{g} (for {k} of {total} sequences{', it failed when they were built' if g in failed else ''})" for g, k in list(lack.items())[:4]]
    return ", ".join(shown) + (f" and {len(lack) - 4} more" if len(lack) > 4 else "")


def pick_version(s: Settings, hashes: list[str], groups: Sequence[str] = ()) -> tuple[str, str, str]:
    """(dataset version of the base to use, problem, note). Only versions of the same dataset, dataset version and labels count, and of these only
    complete ones: every sequence in ``frame`` and in every one of ``groups``; a few that failed in the build are accepted and named. The one the
    results folder works on stays, else the one with the fewest failed, else the newest."""
    stream, need = s.label_stream or DEFAULT_LABELS, list(dict.fromkeys(("frame", *groups)))
    want = (s.dataset_name.strip(), _number(s.dataset_version))
    pin, labels_there, data_there = linked_version(s.store), set(), []
    have: dict[str, dict[str, int]] = {}  # version -> group -> how many sequences it lacks; newest first
    failed: dict[str, set[str]] = {}
    without: dict[str, set[str]] = {}  # version -> sequences accepted although they failed in the build
    unsaid: set[str] = set()  # versions whose dataset cannot be compared
    for vid in base_versions(s.base):
        try:
            m = json.loads((Path(s.base) / "datasets" / vid / "manifest.json").read_text(encoding="utf-8"))
            labels, files = str(m["label_set"]).split(":")[0], m["files"]
            params = (m.get("base") or {}).get("reader_params") or {}
            given = (str(params.get("catalog_name") or "").strip(), _number(params.get("catalog_version")))
            there = {g: set(files[g]["recordings"]) if g in files else set() for g in need}
            few = {g: (accepted_failures(files[g]) & set(hashes)) - there[g] if g in files else set() for g in need}
            broken = {g for g in need if g in files and set(files[g].get("failed_recordings") or ()) & set(hashes)}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if any(a and b and a != b for a, b in zip(want, given, strict=True)):
            data_there.append(f"{given[0] or want[0]} version {given[1] or '(not said)'}")
            continue
        if labels != stream:
            labels_there.add(labels)
            continue
        if not all((*want, *given)):
            unsaid.add(vid)
        have[vid] = {g: k for g in need if (k := sum(1 for h in hashes if h not in there[g] and h not in few[g]))}
        failed[vid] = broken
        without[vid] = set().union(*few.values())
    full = [v for v, lack in have.items() if not lack]
    full = [v for v in full if v not in unsaid] or full
    if not full:
        if not have and labels_there:
            return "", f"the scene facts of {s.base} use the labels {', '.join(sorted(labels_there))}, this run uses {stream}: choose the same Labels, or build the scene facts with these labels", ""
        if not have and data_there:
            return "", (f"the scene facts are of {', '.join(dict.fromkeys(data_there))}, this run uses {want[0]} version {want[1]}: build the scene facts for it, or correct "
                        "Dataset version (or Dataset name)"), ""
        best = min(have, key=lambda v: (have[v].get("frame", 0), len(have[v]), sum(have[v].values())), default="")
        lack = have[best] if best else {"frame": len(hashes)}
        if "frame" in lack:
            return "", (f"{lack['frame']} of {len(hashes)} sequences have no scene facts in {s.base}. Build the scene facts first (Run Control > Build scene facts, same data and "
                        "store), then start this again"), ""
        return "", (f"the scene facts in {s.base} are not complete, missing: {lack_text(lack, failed[best], len(hashes))}. Build the scene facts first (Run Control > Build scene "
                    "facts, same data and store, Fact groups empty = all; only what is missing is computed), then start this again"), ""
    best_there = min(len(without[v]) for v in full)
    use = pin if pin in full and len(without[pin]) == best_there else next(v for v in full if len(without[v]) == best_there)
    notes = []
    if pin and use != pin:
        notes.append(f"this results folder moves from version {pin[:8]} of the scene facts to {use[:8]}, which has {'more' if without[use] else 'all'} sequences; the results are matched again")
    elif pin and use != next(iter(have)):
        notes.append(f"the base has newer scene facts; this results folder stays on version {use[:8]}, which has the same sequences")
    if without[use]:
        notes.append(f"{len(without[use])} of {len(hashes)} sequences failed when the scene facts were built ({', '.join(sorted(h[:8] for h in without[use])[:5])}"
                     f"{' ...' if len(without[use]) > 5 else ''}): they are missing from some or all numbers; Build scene facts tries them again")
    if use in unsaid:
        notes.append(f"version {use[:8]} is used; whether it is of {want[0] or 'this dataset'} version {want[1] or '(not set)'} could not be checked, because "
                     f"{'the scene facts do not say it' if all(want) else 'Dataset name or Dataset version is empty'}")
    return use, "", "; ".join(notes)


def base_problems(s: Settings) -> list[str]:
    """What is wrong with the folders of NIGHT_BASE and NIGHT_STORE, before the dataset is read."""
    store = Path(s.store)
    if not s.base:
        if s.store and (store / "link.json").exists():
            return [f"{s.store} is a results folder of one model: fill the field {BASE_LABEL} with the store of its scene facts"]
        return []
    bad: list[str] = []
    if not (Path(s.base) / "store.json").is_file():
        bad.append(f"no scene facts in {s.base}: choose the store of a finished 'Build scene facts' in the field {BASE_LABEL}")
    elif (Path(s.base) / "link.json").exists():
        bad.append(f"{s.base} is a results folder of another model: choose the store with the scene facts in the field {BASE_LABEL}")
    if base_versions(s.store):
        bad.append(f"{s.store} has scene facts of its own: choose a new Results folder (NIGHT_STORE) for this model")
    return bad


def link_base(n: Night, version: str) -> bool:
    """Make NIGHT_STORE a results folder of the base on this dataset version. False: it was refused, and why was said."""
    rc, doc = n.ss("link", ["link", "--store", n.s.store, "--base", n.s.base, "--dataset-version", version])
    if doc is not None and rc == 0:
        n.say(f"scene facts: read from {n.s.base}, version {version[:8]}; the results of this model go into {n.s.store}")
        return True
    why = "; ".join(str(p.get("text")) for p in (doc or {}).get("problems", []) if isinstance(p, dict))
    n.say(f"the results folder cannot use these scene facts: {why or f'exit {rc}, see logs/link.log'}", warn=True)
    return False


# the same rules as the command ``label`` of the module
_TRAINING_RUN = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_.-]{0,63}:)?[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_CHECKPOINT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.=+-]{0,191}")


def training_problems(s: Settings) -> list[str]:
    if not s.training_run:
        return []
    if not _TRAINING_RUN.fullmatch(s.training_run):
        return ["Training run id: letters, digits, _ . - only (optionally <workspace>:<run id>)"]
    if len(s.checkpoints) > 1:
        return ["a training run id belongs to one checkpoint: use NIGHT_CHECKPOINT, or empty NIGHT_TRAINING_RUN"]
    names = [Path(path).name for _name, path in s.checkpoints]
    return [f"the checkpoint file '{x}' has a name that cannot be noted: letters, digits, _ . = + - only" for x in names if not _CHECKPOINT_NAME.fullmatch(x)]


def other_files(s: Settings, file_name: str, sha: str) -> dict[str, str]:
    """Hash -> folder of results of another file with the same training run id and file name (a training that went on writes ``last.ckpt`` again).
    Looked at: this results folder, the folders beside it, and the store with the scene facts."""
    folders = [Path(s.store)]
    if s.base:
        with contextlib.suppress(OSError):
            folders += sorted(p.parent for p in Path(s.store).parent.glob("*/link.json"))
        folders.append(Path(s.base))
    found: dict[str, str] = {}
    for folder in dict.fromkeys(folders):
        for f in sorted(folder.glob("catalog/*-label-*.json")):
            try:
                e = json.loads(f.read_text(encoding="utf-8"))
                if (str(e.get("training_run")).rpartition(":")[2], e.get("checkpoint_name")) != (s.training_run.rpartition(":")[2], file_name):
                    continue
                m = json.loads((folder / "runs" / str(e["run_id"]) / "manifest.json").read_text(encoding="utf-8"))
                if m.get("checkpoint_sha256") and m["checkpoint_sha256"] != sha:
                    found.setdefault(str(m["checkpoint_sha256"]), folder.name)
            except (OSError, ValueError, KeyError, AttributeError):
                continue
    return found


def same_name_text(s: Settings, shas: dict[str, str]) -> str:
    """"" or: which other file with this training run id and file name has results already."""
    if not s.training_run:
        return ""
    name, path = s.checkpoints[0]
    file_name = Path(path).name
    others = other_files(s, file_name, shas[name])
    return (f"another {file_name} of this training run was evaluated before ({', '.join(f'{sha[:12]} in {folder}' for sha, folder in others.items())}); "
            f"this one is {shas[name][:12]}") if others else ""


class CheckpointChanged(Exception):
    """The checkpoint file is not the one this night began with."""


def same_checkpoint(s: Settings, path: str, sha: str, cid: str) -> None:
    """Raises ``CheckpointChanged`` when the file has other bytes now: the results are stored under ``sha`` and must be of that file."""
    try:
        now = sha256_file(path)
    except OSError:
        now = ""
    if now == sha:
        return
    other = "a new Results folder (NIGHT_STORE)" if s.base else "a new run name (NIGHT_RUN_NAME)"
    raise CheckpointChanged(
        f"the checkpoint file {Path(path).name} is another one now: the night began with {sha[:12]}, {f'now it is {now[:12]}' if now else 'now it cannot be read'}. "
        f"{cid} was not imported; the parts finished before are valid and kept. Next: put the file {sha[:12]} back and start again, only what is missing is evaluated. "
        f"To evaluate the new file, choose {other}. A training that is still going writes last.ckpt again: copy the file first")


def label_model(n: Night, mdl: dict[str, Any]) -> None:
    """Note the training run id and the file name with the results (command ``label``). A failure costs the note, not the night."""
    s = n.s
    if not s.training_run or not mdl.get("run_id"):
        return
    path = next((p for name, p in s.checkpoints if name == mdl.get("name")), "")
    args = ["label", "--store", s.store, "--run", mdl["run_id"], "--training-run", s.training_run, "--checkpoint-name", Path(path).name]
    if n.same_name:
        args += ["--remark", n.same_name[:300]]
    rc, _doc = n.ss(f"label_{mdl['run_name']}", args)
    if rc:
        n.say(f"{mdl['run_name']}: the training run id could not be noted (exit {rc}); see logs. Start the night again: only what is missing is done", warn=True)


def run_check(n: Night) -> tuple[list[str], list[str]]:
    """Returns (problems, hashes). Problems stop the night; warnings are only said."""
    s = n.s
    bad: list[str] = []
    if not s.data or not Path(s.data).is_dir():
        bad.append("NIGHT_DATA is not a folder")
    if not s.checkpoints:
        bad.append("set NIGHT_CHECKPOINT (or NIGHT_CHECKPOINTS=name=path;name=path)")
    for name, path in s.checkpoints:
        if not Path(path).is_file():
            bad.append(f"checkpoint '{name}': not a file")
    bad += training_problems(s)
    if not s.store or s.store in (".", "/"):
        bad.append("set NIGHT_STORE (a new folder for the results)")
    bad += base_problems(s)
    if not s.dataset_version.isdigit():
        bad.append("NIGHT_DATASET_VERSION must be a number (a 'latest' would ask Azure ML for the version: evaluate.py "
                   "-> pipeline_info_helpers.py:75-78 -> general.py:186-190)")
    if s.batch < 1:
        bad.append("NIGHT_BATCH must be at least 1")
    if not s.evaluator:
        ev = Path(s.reference) / EVALUATE_REL if s.reference else None
        if ev is None or not ev.is_file():
            tried = str(Path(s.reference) / EVALUATE_REL) if s.reference else "no folder is set"
            bad.append(f"the reference project (evaluate.py) was not found (tried: {tried}): set it in Settings > Paths & variables > Model project")
    for p in (s.data, s.store):
        if p and Path(p).resolve() in (WS, Path(s.reference).resolve() if s.reference else WS):
            bad.append("the store must be its own new folder")
    if s.reference and s.store and str(Path(s.store).resolve()).startswith(str(Path(s.reference).resolve())):
        bad.append("NIGHT_STORE is inside the reference project, which must stay unchanged")
    ok, text = eval_python_report(s, n)
    n.say(f"check model python: {text}", warn=not ok)
    if not ok:
        bad.append("no GPU visible to the model python" if "torch" in text and "False" in text else text)
    for label, path in (("store", s.store), ("work folder", s.work)):
        if n.temporary and path == s.work:
            continue
        n.say(f"check free disk at the {label}: {free_gb(path):.0f} GB")
    if s.tuning:
        n.say(s.tuning)
    check_range(n)
    hashes: list[str] = []
    if s.data and Path(s.data).is_dir():
        hashes, why = doctor_keys(s, n)
        if not hashes:
            bad.append("the dataset cannot be read by the sensor_state reader or has no recordings" + (f": {why}" if why else ""))
        else:
            n.say(f"check dataset: {len(hashes)} recordings with split hash found" + (f" ({why})" if why else ""))
    est = Path(s.measured or s.work.removesuffix("_rehearsal") + "_rehearsal") / "measure.json"
    m = RF.read_json(est)
    slower = " (measured with the profiler on, so rather too long)" if m.get("profiled") else ""
    if m.get("frames") and hashes and m.get("project_metrics", True) != s.project_metrics:
        n.say("estimate: the last rehearsal was made " + ("without" if s.project_metrics else "with") + " the project's own metrics, so its time does not count here; run the rehearsal once more")
    elif m.get("frames") and hashes:  # a rehearsal that evaluated nothing says nothing about the time
        n.say(f"estimate from the rehearsal: evaluation at most about {fmt_s(m['eval_s_per_recording'] * len(hashes) * len(s.checkpoints))}, "
              f"facts about {fmt_s(m['facts_s_per_recording'] * len(hashes))}, disk about {m['mb_per_recording'] * len(hashes) / 1000:.1f} GB{slower}")
    elif hashes:
        n.say("estimate: none yet; run the rehearsal first (--rehearse) and it is printed here")
    return bad, hashes


# ------------------------------------------------------------------------------------------------ the steps
def shown_name(s: Settings, name: str) -> str:
    """The name the results carry: a given name says what kind of run it was. Folders keep ``run_name``: a night finds the times of its rehearsal by it."""
    own = f"{s.run_name}_{name}" if len(s.checkpoints) > 1 else s.run_name
    return f"{'rehearse' if s.rehearse else 'nightly'}_{own}" if s.given else own


def stored_results(s: Settings, sha: str) -> tuple[set[str], str]:
    """Recordings the store already holds for this model (checkpoint, config, box limit) and its newest run ("" = none).
    ``add-run`` refuses a second, different result of the same recording and model, so these are kept and not evaluated again."""
    recs: set[str] = set()
    newest = ("", "")
    for f in Path(s.store).glob("runs/*/manifest.json"):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
            if (m.get("checkpoint_sha256"), m.get("config_name"), int((m.get("limits") or {}).get("max_boxes") or 0)) != (sha, s.config, int(s.max_boxes)):
                continue
            recs |= set(m["files"]["prediction"]["recordings"])
            newest = max(newest, (str(m.get("created_utc", "")), str(m["run_id"])))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return recs, newest[1]


def clear_rehearsal(n: Night) -> None:
    """A rehearsal with other settings (batch, checkpoint) starts clean. Only folders this driver made itself are removed."""
    work, store = Path(n.s.work), Path(n.s.store)
    inside = work.parent == store  # a results folder: the log and the measured times stay
    if not (n.s.rehearse and (inside or work.name.endswith("_rehearsal")) and store.name.endswith("_rehearsal") and n.state.get("sig")):
        return
    if (store / "store.json").is_file() and not store.is_symlink():
        for x in store.iterdir() if inside else ():
            if x.is_symlink() or not x.is_dir():
                x.unlink()
            elif x != work:
                shutil.rmtree(x)
        if not inside:
            shutil.rmtree(store)
    for sub in ("chunks", "logs"):
        shutil.rmtree(work / sub, ignore_errors=True)
    n.state = {}


def plan_chunks(hashes: list[str], batch: int, chunk: int) -> list[list[str]]:
    size = max(batch, round(chunk / batch) * batch) if chunk > 0 else batch * 5
    out = [hashes[i:i + size] for i in range(0, len(hashes), size)]
    if len(out) > 1 and len(out[-1]) < max(1, batch // 2):  # a tiny rest would waste a start-up: join it to the chunk before
        out[-2] += out.pop()
    return out


def write_recordings_file(n: Night, hashes: list[str]) -> Path:
    p = n.work / "recordings.txt"
    p.write_text("\n".join(hashes) + "\n", encoding="utf-8")
    return p


def facts_build_args(s: Settings, recordings_file: Path | str, workers: str) -> list[str]:
    """Arguments of ``sensor_state build`` for the scene facts. ONE function for the night and for ``scene_facts.py``: the same
    settings give the same arguments, so a store built by one is found by the other and nothing is computed twice.
    ``workers`` and the recordings file do not change a fact; the cameras and the fact groups do."""
    args = ["build", "--plugin", s.plugin, "--reader", s.reader, "--profile", s.profile, "--data", s.data, "--out", s.store,
            "--recordings", str(recordings_file), "--workers", workers,
            "--set", f"reader.{s.reader}.split={s.reader_split}", "--set", f"reader.{s.reader}.catalog_name={s.dataset_name}",
            "--set", f"reader.{s.reader}.catalog_version={s.dataset_version}"]
    if s.label_stream:
        args += ["--set", f"reader.{s.reader}.label_stream={s.label_stream}"]
    if s.cameras.strip().lower() != "all":
        args += ["--set", "facts.object_camera.cameras=" + json.dumps([c.strip() for c in s.cameras.split(",") if c.strip()])]
    if s.groups:
        args += ["--set", "build.facts=" + json.dumps(list(s.groups))]
    return args


def facts_plan(n: Night, hashes: list[str]) -> dict[str, Any] | None:
    """The engine's dry run (writes nothing): per group how many sequences still have to be computed."""
    rec = write_recordings_file(n, hashes)
    rc, doc = n.ss("plan", [*facts_build_args(n.s, rec, "1"), "--dry-run"])
    if doc is None or rc not in (0, 1):
        return None
    return doc.get("result") or None


@contextlib.contextmanager
def facts_progress(n: Night, plan: dict[str, Any] | None, every_s: float) -> Iterator[None]:
    """Say what the build of the facts is doing: first how much is left, then a line every ``every_s`` seconds.

    Recordings and the slowest group come from ``logs/build.log`` (one line per finished recording, ``build --progress``), the share and
    the time to go from the files in the store (one per group and recording), so they also move while the first recordings are
    computed. When nothing was written for ``QUIET_S`` the line says so."""
    objects, log = Path(n.s.store) / "objects", n.work / "logs" / "build.log"
    counts = [int(g.get("recordings_to_compute", 0)) for g in (plan or {}).get("groups", [])]
    total = sum(counts)
    offset = log.stat().st_size if log.is_file() else 0
    if plan:
        n.say(f"facts: {max(counts, default=0)} recordings to compute, {total} files; one line per finished recording in {log}")

    def finished() -> tuple[str, str]:
        """Also tells the progress bar. (``12 of 340 recordings``, ``; most time: object_lidar 61%``) from the lines of this build."""
        of, seen, spent = 0, 0, dict[str, float]()
        with contextlib.suppress(OSError), log.open("rb") as fh:
            fh.seek(offset)
            for line in fh:
                with contextlib.suppress(ValueError, TypeError, AttributeError):
                    e = json.loads(line)
                    if e.get("event") == "recording":
                        seen, of = max(seen, int(e["index"])), int(e["of"])
                        for k, v in e.get("seconds", {}).items():
                            spent[k] = spent.get(k, 0.0) + float(v)
        if of:
            n.progress.facts(seen, of)
        top = max(spent, key=lambda k: spent[k], default="")
        return (f"{seen} of {of} recordings done, " if of else "no recording finished yet, ",
                f"; most time: {top} {100 * spent[top] / sum(spent.values()):.0f}%" if top and spent[top] > 0 else "")

    def files() -> int:
        return len(list(objects.glob("*.parquet"))) if objects.is_dir() else 0

    before, t0, stop = files(), time.time(), threading.Event()

    def watch() -> None:
        last, grown, said = 0, t0, t0
        while not stop.wait(min(every_s, FACTS_LOOK_S)):
            now = time.time()
            if now - said < 0.9 * every_s:
                finished()
                continue
            said = now
            done = max(0, files() - before)
            if done > last:
                last, grown = done, now
            frac = min(1.0, done / total) if total else 0.0
            text = f"about {100 * frac:.0f}% of the facts are written" if total else f"{done} files of the facts are written"
            eta = f", about {fmt_s((now - t0) / frac - (now - t0))} to go" if frac > 0.02 else ""
            quiet = f"; NOTHING new for {fmt_s(now - grown)}, see {n.work / 'logs' / 'build.log'}" if now - grown > QUIET_S else ""
            recordings, slow = finished()
            n.say(f"progress: {recordings}{text}, {fmt_s(now - t0)} so far{eta}{slow}{quiet}")

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        with LF.following(LF.Follower(log, "facts", n.pass_on, start=offset)):
            yield
    finally:
        stop.set()
        watcher.join(timeout=10)
        finished()  # the last recordings, for the progress bar


def build_facts(n: Night, hashes: list[str], workers: str) -> int:
    s = n.s
    rec = write_recordings_file(n, hashes)
    args = facts_build_args(s, rec, workers)
    rc, doc = n.ss("build", [*args, "--progress"])
    warn_if_no_camera(n)
    problems = [p for p in (doc or {}).get("problems", []) if isinstance(p, dict)]
    if rc == 1 and problems and all(p.get("code") in NOTES for p in problems):
        for code, text in NOTES.items():
            if k := sum(1 for p in problems if p.get("code") == code):
                n.say(f"note: in {k} recording(s) {text} (nothing to do)")
        return 0
    return rc if doc is not None or rc else 1


def warn_if_no_camera(n: Night) -> None:
    """A camera name the data does not have leaves the as-built camera totals empty: said aloud. The answers use the run's sensor set, not these."""
    docs = []
    for f in Path(n.s.store).glob("datasets/*/manifest.json"):
        with contextlib.suppress(OSError, ValueError):
            docs.append(json.loads(f.read_text(encoding="utf-8")))
    if not docs:
        return
    newest = max(docs, key=lambda m: str(m.get("created_utc", "")))
    share = ((newest.get("files") or {}).get("object_camera") or {}).get("unknown_share") or {}
    if isinstance(share, dict) and share.get("cameras_in_view") == 1:
        n.say(f"the as-built camera totals are empty: the data has no calibrated camera named '{n.s.cameras}' (NIGHT_CAMERAS). The answers do not use them, they use "
              "the sensor set of each run. If that set names the same camera, give the run a set with the right name: python -m sensor_state sets assign", warn=True)


def facts_workers(s: Settings) -> str:
    if s.workers != "auto":
        return s.workers
    cpus = os.cpu_count() or 2
    return str(max(1, min(8, cpus // (4 if s.parallel else 2))))


def loader_workers(s: Settings) -> int:
    if s.workers != "auto":
        return int(s.workers) if s.workers.isdigit() else 4
    return s.tuned_workers or max(1, min(12, (os.cpu_count() or 2) // 2))


def run_chunk(n: Night, mi: int, name: str, ckpt: str, cid: str, hashes: list[str], batch: int, workers: int = 0, fill: bool = True, profiled: bool = False) -> dict[str, Any]:
    """One evaluation of ``hashes`` into its own folders. Returns the chunk record fields."""
    s = n.s
    cdir = n.work / "chunks" / cid
    shutil.rmtree(cdir, ignore_errors=True)  # a half chunk of an earlier stop is thrown away, never mixed in
    out, dump = cdir / "out", cdir / "dump"
    out.mkdir(parents=True)
    dump.mkdir(parents=True)
    cmd = evaluate_command(s, hashes, str(out), str(dump), ckpt, batch, workers or loader_workers(s), fill)
    env = eval_env(s)
    cmd = lean(s, cmd, env)
    env[LR.ENV_LIVE] = str(cdir / NP.LIVE)
    if profiled:
        cmd = [*cmd[:2], str(Path(PR.__file__).resolve()), *cmd[2:]]
        env[PR.ENV_OUT] = str(cdir / "profile.json")
        env[PR.ENV_SKIP] = str(2 * (workers or loader_workers(s)))
        if s.profile_s:
            env[PR.ENV_SECONDS] = str(s.profile_s)
    n.gpu_peak_mb = 0
    last: list[tuple[int, int | None]] = [(0, None)]

    def gpu() -> tuple[int, int | None]:
        used, busy = gpu_now()
        n.gpu_now_mb, n.gpu_peak_mb = used, max(n.gpu_peak_mb, used)
        last[0] = used, busy
        return used, busy

    timing = PT.PartTiming(cdir / "log.txt", dump, gpu)
    meter = LM.Meter(lambda: last[0], time.time, LM.disk_of(Path(s.data)).device) if profiled else None

    def watch(pid: int) -> None:
        timing.tick(pid)
        n.progress.look(timing, cdir, last[0][1])
        if meter is not None:
            meter.tick(pid)

    t = time.time()
    rc, why = n.run_proc(cmd, cdir / "log.txt", env=env, cwd=cdir, timeout_s=s.chunk_timeout_s, watch=watch,
                         enough=None if s.project_metrics else lambda: saver_finished(dump))
    tail = ""
    with contextlib.suppress(OSError):
        tail = (cdir / "log.txt").read_text(encoding="utf-8", errors="replace")[-20000:].lower()
    no_memory = any(t_ in tail for t_ in OOM_TEXT)
    # ended by us before its own metrics, or its metrics failed before we looked: that is success, whatever its exit code
    cut = why == "enough" or (rc != 0 and not why and not s.project_metrics and not no_memory and not STOP.is_set() and saver_finished(dump))
    if cut:
        rc, why = 0, ""
    secs = time.time() - t
    rec: dict[str, Any] = {"seconds": round(secs, 1), "batch": batch, "exit": rc, "reason": why, "gpu_peak_mb": n.gpu_peak_mb,
                           "recordings": len(hashes), "metrics_skipped": cut, "timing": timing.result(), **({"profiled": True} if profiled else {})}
    if meter is not None and (seen := RF.read_json(cdir / "profile.json")):
        n.looked_at = cid
        PF.keep(cdir, PF.look_inside(seen, batch, data_from="not known", **meter.measured(seen)))
    rec["oom"] = no_memory and (rc != 0 or bool(why))
    # the project's own metrics run after the saver: when they fail, the predictions are complete (a stop can end the process before run_proc sees it)
    late = rc != 0 and not why and not rec["oom"] and not STOP.is_set() and saver_finished(dump)
    usable = rc == 0 or late
    chk = check_saver_folder(dump, hashes) if usable else {"ok": False, "mixed": False, "missing": list(hashes), "foreign": 0, "frames": 0, "boxes": 0, "note": ""}
    if usable and chk["missing"] and not chk["mixed"]:
        chk["note"] = "; ".join(x for x in (chk["note"], LEFT_OUT_REASON) if x)
    failure = FL.explain(cdir / "log.txt", rc, why, s.chunk_timeout_s)
    if not failure.known and s.lean and timing.start is not None and not (cdir / NP.LIVE).is_file() and LR.NOT_COUNTED not in tail:
        failure = replace(failure, text=f"it began to read the data, but not one frame reached the model (exit {rc}); its log names no reason")
    if (rc != 0 or why) and not chk["ok"]:
        chk["note"] = "; ".join(x for x in (failure.text, chk["note"]) if x)
    elif not chk["ok"] and not chk["note"]:
        chk["note"] = "it ended without an error but wrote no results (exit 0)"
    rec.update(frames=chk["frames"], boxes=chk["boxes"], foreign=chk["foreign"], missing=chk["missing"], note=chk["note"], mixed=chk["mixed"])
    rec["status"] = "stopped" if why == "stopped" else "timeout" if why == "timeout" else "failed" if chk["mixed"] else "done" if chk["ok"] and usable else \
        "incomplete" if usable and chk["frames"] else "failed"
    if rec["status"] not in ("done", "stopped"):
        rec.update(known=failure.known, tail=list(failure.tail), refused=failure.refused)
    rec["late_failure"] = late and rec["status"] in ("done", "incomplete")
    lost = weights_not_loaded(cdir / "log.txt")
    rec["weights"] = {"n": len(lost), "first": lost[:3]}
    rec["asked"] = asked_key(s)
    return rec


def asked_key(s: Settings) -> str:
    """Identifies what the evaluator is asked, apart from the recordings, batch and folders: with the same key a mixed chunk would be mixed again."""
    return hashlib.sha256("\n".join([s.config, *evaluate_overrides(s, [], "", "", 0, 0)]).encode()).hexdigest()[:16]


BOARD_FRAMES = 2000  # a night with fewer frames says little about the speed


def note_speed(n: Night, speed: NT.Speed) -> None:
    """For the table "Best speed of every config" of the page Performance."""
    best = NT.note_speed(speed, NT.key_of(n.s.config, n.s.data))
    n.say(f"speed of {n.s.config}: {speed.frames_s:.1f} frames/s" + (", the best so far on this machine" if best else ". The best so far is on the page Performance"))


def performance_report(n: Night) -> None:
    """The report of this run for the page "Performance" (``performance.py``). It never stops a night."""
    s = n.s
    try:
        inside = RF.read_json(n.work / "chunks" / n.looked_at / PF.INSIDE) if n.looked_at else None
        chunks = n.state.get("chunks", {})
        parts = PF.parts_of(chunks)
        limit = PT.limit_text(chunks, batch=s.batch, workers=loader_workers(s), cores=PT.cores_here(), rehearsal=s.rehearse)
        if parts or inside:
            settings = {"config": s.config, "batch": s.batch, "workers": loader_workers(s), "lean": s.lean, "chunk": s.chunk, "threads": PT.cores_here()}
            left_out = "" if inside else "off" if not s.profiler else "the profiler wrote nothing; the log of the part says why"
            d = PF.document("rehearsal" if s.rehearse else "night", version_text(), settings, inside=inside, parts=parts, said=limit and f"{limit[0].upper()}{limit[1:]}.", left_out=left_out)
            PF.save(d, _env("RUN_DIR"))
        speed = PF.speed_of(parts)
        if not s.rehearse and s.data and speed.get("frames", 0) >= BOARD_FRAMES:
            note_speed(n, NT.Speed("night", time.strftime("%Y-%m-%d"), version_text(), speed["frames_s"], s.batch, loader_workers(s), speed["gpu_pct"], speed["startup_s"], Path(_env("RUN_DIR")).name))
    except Exception as e:  # a picture of the run, never a reason to lose it
        n.say(f"no performance report: {type(e).__name__}: {e}")


def explain_left_out(n: Night) -> set[str]:
    """Which recordings without a result does the project leave out by its own rules (``left_out.py``)? They are noted with the reason and did not fail: a part
    that lacks only such recordings is done. Returns them. A check that is not possible changes nothing."""
    if not LO.sets_of(n.state)[0]:
        return set()
    out, log = n.work / "left_out.json", n.work / "logs" / "left_out.log"
    out.unlink(missing_ok=True)
    n.status("why recordings have no result")
    rc, _ = n.run_proc([n.s.ss_python, "-B", str(Path(LO.__file__).resolve()), "--work", str(n.work), "--json", str(out)], log, env=n.env_for_ss(), cwd=WS, timeout_s=1800)
    found = RF.read_json(out)
    if rc != 0 or not found:
        n.say(f"why recordings have no result could not be checked; log: {log}")
        return set()
    known = {h: str(why) for h, why in found.items() if why != LO.NOT_EXPLAINED}
    n.state["left_out"] = known
    for cid, c in n.state["chunks"].items():
        if c["status"] in ("failed", "incomplete") and c.get("missing") and not c.get("mixed") and known.keys() >= set(c["missing"]):
            c.update(status="done", note="")
            n.solve(f"{cid}: ")
    n.save()
    if known:
        n.say(f"{len(known)} recordings are left out by the rules of the project, not by an error:")
        for line in LO.lines_of(known):
            n.say("  " + line)
    if rest := len(found) - len(known):
        n.say(f"{rest} recordings have no result yet and the dataset does not explain it")
    return set(known)


def failed_line(n: Night, cid: str, rec: dict[str, Any]) -> str:
    """What the log says about a part that is not done: the reason first, then what is missing, then where to read more."""
    return (f"{cid}: {rec['status']}: {rec['note']}. {len(rec['missing'])} of {rec['recordings']} recordings missing. "
            f"Full log: {n.work / 'chunks' / cid / 'log.txt'}")


def profile_report(n: Night, cid: str) -> None:
    """The report of the profiler for a part, beside its log and with the reports of the run in Run Control, and its result in one line."""
    folder = n.work / "chunks" / cid
    doc = RF.read_json(folder / "profile.json")
    try:
        text, line = (PR.report(doc, cid), PR.headline(doc)) if doc else ("", "")
    except (KeyError, TypeError, ValueError):  # not a document of ours
        text = line = ""
    if not text:
        n.say(f"{cid}: profile: the profiler wrote nothing; its lines in the log of this part (PROFILER: ...) say why")
        return
    paths = [folder / "profile.txt"]
    if run_dir := _env("RUN_DIR"):
        paths.append(Path(run_dir) / "report" / f"profile_{_slug(cid)}.txt")
    for p in paths:
        with contextlib.suppress(OSError):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
    n.say(f"{cid}: profile: {line}; report: {paths[-1]}")


def show_failure(n: Night, name: str, kind: str, tail: Sequence[str], log: Path) -> None:
    """The first time a kind of failure is seen: the last lines of its log, and a copy for Run Control, which shows the files in ``report/`` of its run folder."""
    if kind in n.shared_logs:
        return
    n.shared_logs.add(kind)
    if tail:
        n.say("the last lines of that log:")
        for line in tail:
            n.say(f"  | {line}")
    if run_dir := _env("RUN_DIR"):
        with contextlib.suppress(OSError):
            (Path(run_dir) / "report").mkdir(parents=True, exist_ok=True)
            (Path(run_dir) / "report" / f"evaluator_{_slug(name)}.txt").write_text(FL.read_end(log), encoding="utf-8")


def start_problem(n: Night, hashes: list[str]) -> str:
    """Would the evaluator start with these options? Tried without the GPU, before the hour of scene facts (``evaluator_check.py``). "" = yes, or not known."""
    s = n.s
    if s.evaluator or n.start_checked:
        return ""
    n.start_checked = True
    n.say("check evaluator: trying its options and config, without the GPU (about half a minute)")
    log = n.work / "logs" / "evaluator_check.log"
    log.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="evaluator_check_", ignore_cleanup_errors=True) as tmp:
        cmd = evaluate_command(s, plan_chunks(hashes, s.batch, s.chunk)[0], str(Path(tmp) / "out"), str(Path(tmp) / "dump"), s.checkpoints[0][1], s.batch, loader_workers(s))
        t = time.time()
        rc, why = n.run_proc([*cmd[:2], str(Path(__file__).with_name("evaluator_check.py")), *cmd[2:]], log, env=eval_env(s), cwd=Path(tmp), timeout_s=START_CHECK_S)
    if why == "stopped":
        return "stopped during the checks"
    failure = FL.explain(log, rc, why, START_CHECK_S)
    if why:
        n.say(f"check evaluator: no answer, {failure.text}; the run goes on without this check", warn=True)
    elif rc:
        show_failure(n, "check", "check", failure.tail, log)
        return f"the evaluator does not start with these settings: {failure.text}"
    elif CHECK_OK in FL.read_end(log):
        n.say(f"check evaluator: options and config are accepted ({fmt_s(time.time() - t)})")
    else:
        n.say("check evaluator: this version of the project cannot be checked before the start; the run goes on")
    return ""


_STEP = re.compile(r"\bstep=(\d+)/(\d+)")  # xtorch/callbacks/progress_bar/plain_logging.py


@contextlib.contextmanager
def part_progress(n: Night, cid: str, number: int, total: int, every_s: float) -> Iterator[None]:
    """A line every ``every_s`` seconds while the evaluator works on one part: it writes its results only at the end."""
    log, stop, t0 = n.work / "chunks" / cid / "log.txt", threading.Event(), time.time()

    def watch() -> None:
        size, grown = -1, t0
        while not stop.wait(every_s):
            now = time.time()
            with contextlib.suppress(OSError):
                if log.stat().st_size != size:
                    size, grown = log.stat().st_size, now
            text = FL.read_end(log)
            steps, last = _STEP.findall(text), FL.tail_of(text)
            if (log.parent / "dump" / "dataset_manifest.json").is_file():  # the last file of the saver
                phase = ", the predictions are written; the project calculates its own metrics (CPU)" if n.s.project_metrics else ", the predictions are written"
            elif any(f.is_file() for f in (log.parent / "dump").rglob("*")):  # the saver writes at the end
                phase = ", writing the predictions"
            elif steps:
                phase = f", evaluating batch {steps[-1][0]} of {steps[-1][1]}"
            else:  # the project logs no batches when it has no numbers to show: its last line is all there is
                phase = ", loading or evaluating" if last else ", starting"
            took = [c["seconds"] for c in n.state["chunks"].values() if c.get("status") == "done" and c.get("frames")]
            left = f"; about {fmt_s(max(0.0, sum(took) / len(took) * (total - number + 1) - (now - t0)))} to go for all parts" if took and number else ""
            age = f"; its log is silent for {fmt_s(now - grown)}" if now - grown >= max(60, every_s) else ""
            quoted = f"; its last line: {last[-1].strip()[:160]}" if last and not steps else ""
            n.say(f"progress: {f'part {number} of {total}' if number else cid}, {fmt_s(now - t0)} so far{phase}, GPU memory {n.gpu_now_mb} MB{left}{age}{quoted}")

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stop.set()
        watcher.join(timeout=10)


def checkpoint_note(s: Any, mdl: dict[str, Any], code: str = "") -> str:
    """Change note of the run: the checkpoint file name (no folder) and the version of the project that evaluated it (``project_code.words``), so that night
    runs can be told apart. The night has no note of its own."""
    path = next((p for name, p in s.checkpoints if name == mdl.get("name")), "")
    base = re.split(r"[\\/]", path.strip())[-1] if path else ""
    return ", ".join(x for x in (f"checkpoint {base}" if base else "", code) if x)


def tell_code(n: Night, code: PC.Code, evaluates: bool) -> None:
    """Keep and tell which version of the project evaluates the open parts; ``evaluates`` False: nothing is open, so only what was noted before counts."""
    known = n.state.get(PC.KEY, [])
    if evaluates:
        n.say(f"xflow version: {code.text or f'not known ({code.why})'}")
        if PC.differs(known, code):
            text = f"note: this run began with xflow {known[-1]['text']} and goes on with {code.text}, so its results are from two versions. For a clean comparison start a new run"
            n.say(text)
            n.state["notes"].append(text)
        n.state[PC.KEY] = known = PC.add(known, code)
    if known:
        n.state["notes"].append(PC.words(known))
    n.save()


def read_ahead_of(n: Night, parts: int) -> RA.ReadAhead | None:
    """The read-ahead for the parts still open, when it is wanted and possible."""
    s = n.s
    if s.read_ahead == "0" or (s.read_ahead == "auto" and not s.slow_disk) or parts < 2:
        return None
    if not hasattr(os, "posix_fadvise"):
        n.say("read ahead: off, it needs Linux")
        return None
    n.say("read ahead: on. While the GPU computes a part, the files of the next one are read into the free memory")
    return RA.ReadAhead(RA.command(s.ss_python, s.eval_data, s.reader_split, s.dataset_name, s.dataset_version), n.env_for_ss(), n.work / "logs", say=n.say, debug=n.debug)


def plan_block(n: Night, hashes: Sequence[str], parts: int) -> list[str]:
    """What this start does, for the debug lines: everything that decides the results or the speed."""
    s = n.s
    return DT.block("THIS RUN", [
        ("config", s.config), *(("checkpoint", Path(path).name, name if len(s.checkpoints) > 1 else "") for name, path in s.checkpoints), ("dataset", s.dataset_name, f"version {s.dataset_version}"),
        ("split", s.split), ("cameras", s.cameras), ("recordings", len(hashes)), ("parts", parts, "for each model"), ("batch", s.batch, "batch_size_val"),
        ("loader processes", loader_workers(s), "num_workers_val" + (", chosen automatically" if s.workers == "auto" else "")), ("copy ahead", {"1": "on", "0": "off"}.get(s.copy_ahead, "as config"), "transfer_to_gpu"),
        ("lighter main process", "on" if s.lean else "off", "boxes copied at once" + ("" if s.project_metrics else ", no metrics per batch")), ("read ahead", {"1": "on", "0": "off"}.get(s.read_ahead, "on, Tune found a slow disk" if s.slow_disk else "off, Tune did not find a slow disk"), "into free memory"), ("lowest score", s.score_min), ("own metrics", "on" if s.project_metrics else "off", "of the project, on the CPU"), ("overrides", " ".join(s.extra) or "none")], end=True)


def part_block(s: Settings, title: str, recordings: int, batch: int, workers: int, fill: bool) -> list[str]:
    """The settings of one evaluator run."""
    return DT.block(title, [("recordings", recordings), ("batch", batch, f"<- instead of {s.batch}" if batch != s.batch else ""), ("loader processes", workers),
                            ("last batch", "filled up" if batch == 1 and fill else "as config")])


def part_result(title: str, rec: dict[str, Any], took: Sequence[float], to_go: int) -> list[str]:
    """What one evaluator run gave. ``took``: seconds of the parts done so far; ``to_go``: parts after it."""
    t = rec["timing"]
    rate = round(rec["frames"] / t["predict_s"], 1) if rec["frames"] and (t.get("predict_s") or 0) >= 1 else None
    missing = len(rec.get("missing") or [])
    return DT.block(title, [
        ("state", rec["status"]), ("recordings", f"{rec['recordings'] - missing} of {rec['recordings']}", "have results"), ("frames", rec["frames"]), ("boxes", rec["boxes"]),
        ("speed", DT.of(rate, "frames/s")), ("GPU busy", DT.of(t.get("gpu_pct"), "%")), ("GPU memory", DT.of(rec["gpu_peak_mb"] or None, "MB at most")),
        ("processor", DT.of(t.get("cpu_cores"), "cores, the evaluator")), ("  main process", DT.of(t.get("main_cores"), "of these")), ("  all programs", DT.of(t.get("machine_cores"), "cores")),
        ("time", PT.seconds(rec["seconds"])), ("  start-up", PT.seconds(t.get("startup_s"))), ("  first batch", PT.seconds(t.get("warmup_s"))), ("  predictions", PT.seconds(t.get("predict_s"))),
        ("  writing", PT.seconds(t.get("write_s"))), ("  end", PT.seconds(t.get("rest_s"))),
        *([("still to do", f"{to_go} parts, about {fmt_s(sum(took) / len(took) * to_go)}")] if took and to_go else [])], end=True)


def judged_range(n: Night, mdl: dict[str, Any], cids: Sequence[str]) -> tuple[list[str], str]:
    """(values for ``--evaluation-range``, where they are from) for a model; ([], why) = not known. By hand (NIGHT_EVAL_RANGE) goes before the settings
    the evaluator resolved for these chunks."""
    return (n.s.eval_range, "set by hand") if n.s.eval_range else evaluator_range(n, cids)


def evaluator_range(n: Night, cids: Sequence[str]) -> tuple[list[str], str]:
    """All chunks are read: they are one model, so two different ranges are "not known", never a silent choice."""
    why, found = "no evaluator ran for it in this work folder", {}
    for cid in cids:
        options, reason = eval_range.from_config(n.work / "chunks" / cid / "outputs" / "composed_config.yaml")
        why = reason or why
        if options:
            found[cid] = options
    different = eval_range.distinct(found.values())
    if len(different) > 1:
        first = [next(c for c, o in found.items() if o == d) for d in different]
        return [], f"its chunks were evaluated with different ranges: {' and '.join(f'{eval_range.words(found[c])} ({c})' for c in first)}"
    return (different[0], "from the settings of the evaluator") if different else ([], why)


def evaluator_grid(n: Night, cids: Sequence[str]) -> tuple[list[str], str]:
    """(values for ``--evaluation-grid``, "") from the settings the evaluator resolved for these chunks, or ([], why it is not known)."""
    read = {cid: eval_range.grid_from_config(n.work / "chunks" / cid / "outputs" / "composed_config.yaml") for cid in cids}
    grids = {tuple(g): cid for cid, (g, _) in reversed(read.items()) if g}
    if len(grids) > 1:
        return [], f"its chunks were evaluated with different grids: {' and '.join(f'{chr(32).join(g)} ({c})' for g, c in sorted(grids.items(), key=lambda x: x[1]))}"
    return (list(next(iter(grids))), "") if grids else ([], next((why for _, why in read.values()), "no evaluator ran for it in this work folder"))


def grid_of_model(n: Night, mdl: dict[str, Any], judged: Sequence[str]) -> list[str]:
    """The grid to give with the matching: the evaluator's, when the store has none for the model. A grid alone is refused, so without a range there is none."""
    known = eval_range.in_store(Path(n.s.store), mdl["run_id"])
    return evaluator_grid(n, chunks_of(n, mdl))[0] if not known.grid and (judged or known.was_set or len(known.imported) == 1) else []


def chunks_of(n: Night, mdl: dict[str, Any]) -> list[str]:
    return sorted(c for c, v in n.state["chunks"].items() if v.get("model") == mdl.get("name"))


def range_args(options: Sequence[str], grid: Sequence[str] = ()) -> list[str]:
    return [*(x for o in options for x in ("--evaluation-range", o)), *(["--evaluation-grid", *grid] if grid else [])]


def range_of_model(n: Night, mdl: dict[str, Any]) -> tuple[list[str], str]:
    """As ``judged_range``, for the matching. ([], source): the store knows one already, and the module decides. A range somebody set for this model, also before
    the night went on, stays: only NIGHT_EVAL_RANGE replaces it."""
    if n.s.eval_range:
        return judged_range(n, mdl, [])
    known = eval_range.in_store(Path(n.s.store), mdl["run_id"])
    imported = known.imported
    if known.was_set:
        return [], "as noted for the run"
    own, source = evaluator_range(n, chunks_of(n, mdl))
    if len(imported) > 1:
        return [], f"its parts were imported with different ranges: {' and '.join(map(eval_range.words, imported))}"
    if imported:
        return [], source if own and not eval_range.differ(own, imported[0]) else "as imported with its boxes"
    return own, source


def say_range(n: Night, mdl: dict[str, Any], result: dict[str, Any], source: str) -> str:
    """Tell which evaluation range the numbers of a model follow, and warn when there is none. Returns the words for the summary."""
    doc = result.get("evaluation_range")
    if not isinstance(doc, dict):
        n.say(f"{mdl['run_name']}: evaluation range unknown ({source}): labels far away count as missed. Fill in 'Evaluation range (m)' (NIGHT_EVAL_RANGE) and start the "
              "same night again: finished chunks are not repeated, only the matching is done again, without the GPU", warn=True)
        return "unknown"
    options, grid = eval_range.from_doc(doc), eval_range.grid_of_doc(doc)
    text = eval_range.words(options) + eval_range.grid_words(grid, options)
    n.say(f"{mdl['run_name']}: judged within {text} of the car ({source}); what lies outside counts nowhere")
    if not grid:
        why = evaluator_grid(n, chunks_of(n, mdl))[1]
        n.say(f"{mdl['run_name']}: grid not known ({why}): labels far to the side count as missed when the model's project does not load them. Set it without the GPU: "
              f"`python -m sensor_state match --store {n.s.store} --run {mdl['run_id']} --evaluation-grid X_MIN X_MAX Y_MIN Y_MAX`", warn=True)
        text += ", grid not known"
    own = evaluator_range(n, chunks_of(n, mdl))[0] if n.s.eval_range else []  # the form remembers the field: a number left from another model must be seen
    if own and eval_range.differ(own, n.s.eval_range):
        fix = (f"fill {own[0]} into 'Evaluation range (m)' (NIGHT_EVAL_RANGE)" if len(own) == 1 else
               f"set NIGHT_EVAL_RANGE=\"{' '.join(own)}\" in env.local.sh, with the form field empty,")
        n.say(f"{mdl['run_name']}: the evaluator itself uses {eval_range.words(own)}, not the {eval_range.words(n.s.eval_range)} set by hand. If that is not wanted, "
              f"{fix} and start the same night again (no GPU)", warn=True)
    return f"{text}, {source}"


def check_range(n: Night) -> None:
    """The line of the check about the evaluation range: by hand, from an evaluation that is there (the rehearsal), or not known yet."""
    s = n.s
    rehearsal = Path(s.measured or s.work.removesuffix("_rehearsal") + "_rehearsal")
    seen = next((p for w in (n.work, rehearsal) for p in sorted(w.glob("chunks/*/outputs/composed_config.yaml"))), None)
    found, why = eval_range.from_config(seen) if seen else ([], "")
    grid, no_grid = eval_range.grid_from_config(seen) if seen else ([], "")
    beside = lambda options: eval_range.grid_words(grid, options) + (f"; grid not known ({no_grid})" if no_grid else "")  # noqa: E731
    if s.eval_range:
        n.say(f"check evaluation range: {eval_range.words(s.eval_range)}{beside(s.eval_range)}, set by hand"
              + (f"; note: the evaluator itself uses {eval_range.words(found)}" if found and eval_range.differ(found, s.eval_range) else ""))
    elif found:
        n.say(f"check evaluation range: {eval_range.words(found)}{beside(found)}, from the settings of the evaluator", warn=bool(no_grid))
    elif seen:
        n.say(f"check evaluation range: unknown ({why}), labels far away would count as missed. Fill in 'Evaluation range (m)' (NIGHT_EVAL_RANGE)", warn=True)
    else:
        n.say("check evaluation range: it is read from the evaluator's settings when the first recordings are done (the rehearsal shows it)")


def ingest_chunk(n: Night, mdl: dict[str, Any], cid: str, ckpt_sha: str, hashes: list[str], tag: str = "") -> bool:
    s = n.s
    dump = n.work / "chunks" / cid / "dump"
    if not hashes:
        return True
    rec_file = n.work / "chunks" / cid / f"add_run{tag}.txt"
    rec_file.write_text("\n".join(hashes) + "\n", encoding="utf-8")
    args = ["add-run", "--store", s.store, "--reader", "project_parquet", "--data", str(dump), "--run-name", mdl["run_name"],
            "--limit", f"max_boxes={s.max_boxes}", "--config-name", s.config, "--checkpoint-sha256", ckpt_sha, "--append", "latest", "--recordings", str(rec_file)]
    note = checkpoint_note(s, mdl, PC.words(n.state.get(PC.KEY, [])))
    if note:
        args += ["--change-note", note]
    judged = judged_range(n, mdl, [cid])[0]
    args += range_args(judged, evaluator_grid(n, [cid])[0] if judged else [])
    rc, doc = n.ss(f"addrun_{cid}{tag}", args)
    if doc is None or rc not in (0, 1):
        n.say(f"add-run of {cid} failed (exit {rc}); see logs/addrun_{cid}.log", warn=True)
        return False
    res = doc.get("result", {})
    mdl["run_id"] = res.get("run_id", mdl.get("run_id"))
    return True


def finish_model(n: Night, mdl: dict[str, Any], multi: bool) -> dict[str, Any]:
    """match, export for one model. Returns facts for the summary."""
    s = n.s
    info: dict[str, Any] = {"run_name": mdl["run_name"], **({"run_id": mdl["run_id"]} if mdl.get("run_id") else {})}  # kept results: the run has an older name
    if not mdl.get("run_id"):
        n.say(f"{mdl['run_name']}: no predictions were imported: no matching, export has facts only", warn=True)
        return info
    args = ["match", "--store", s.store, "--run", mdl["run_id"], "--workers", facts_workers(s) if s.workers == "auto" else s.workers]
    judged, source = range_of_model(n, mdl)
    args += range_args(judged, grid_of_model(n, mdl, judged))
    rc, doc = n.ss(f"match_{mdl['run_name']}", args)
    if doc is None or rc > 1:
        n.say(f"match of {mdl['run_name']} failed: {n.why('match_' + mdl['run_name'], doc)}", warn=True)
        info["match"] = "failed"
        return info
    r = doc.get("result", {})
    mdl["run_id"] = info["run_id"] = r.get("run_id") or mdl["run_id"]  # match continues a run from before the rule on subclasses with a corrected one
    info["evaluation_range"] = say_range(n, mdl, r, source)
    if r.get("status") == "nothing_to_do":  # a resume, or a model whose results were all kept: the match set is there, no counts are given
        info["match"] = "was already done"
        n.say(f"{mdl['run_name']}: matching was already done")
        return info
    linked, unlinked = int(r.get("frames_linked", 0)), int(r.get("frames_not_linked", 0))
    info.update(frames_linked=linked, frames_not_linked=unlinked, labelled_not_evaluated=r.get("labelled_frames_not_evaluated"),
                recordings_without_predictions=r.get("dataset_recordings_without_predictions"))
    if linked + unlinked and unlinked / (linked + unlinked) > 0.02:
        n.say(f"{mdl['run_name']}: {unlinked} of {linked + unlinked} evaluated frames do NOT link to a fact frame by time; "
              "the numbers of this run cover fewer frames than evaluated. Check the clock offset (match --link-max-offset-ms)", warn=True)
    if not linked:
        n.say(f"{mdl['run_name']}: NO frame links to the facts: predictions and facts do not belong together", warn=True)
    return info


def compact_and_export(n: Night, models: list[dict[str, Any]]) -> dict[str, Any]:
    s = n.s
    out: dict[str, Any] = {}
    if not s.base:  # the read-optimised copy is one of the scene facts: it belongs to the base
        rc, _ = n.ss("compact", ["compact", "--store", s.store])
        if rc > 1:
            n.say("compact failed (the store works without it)", warn=True)
    export_root = Path(s.store) / "export"
    for mdl in models:
        target = export_root / mdl["run_name"] if len(models) > 1 or s.run_name != Settings.run_name else export_root
        args = ["export", "--store", s.store, "--out", str(target), "--filters", s.queries]
        if mdl.get("run_id"):
            args += ["--run", mdl["run_id"]]
        rc, doc = n.ss(f"export_{mdl['run_name']}", args)
        out[mdl["run_name"]] = {"exit": rc, "folder": str(target)}
        if doc is None or rc > 1:
            n.say(f"export of {mdl['run_name']} failed: {n.why('export_' + mdl['run_name'], doc)}. Redo it with: sh commands/63_overnight.sh --export", warn=True)
        elif rc == 1:
            n.say(f"export of {mdl['run_name']}: some queries failed (see metrics.csv column error)", warn=True)
        if mdl.get("run_id"):
            n.status("weak spots")
            rc, doc = n.ss(f"weakspots_{mdl['run_name']}", ["weakspots", "--store", s.store, "--run", mdl["run_id"]])
            if doc is None or rc != 0:
                n.say(f"weak spots of {mdl['run_name']} failed: {n.why('weakspots_' + mdl['run_name'], doc)}. The rest is not affected", warn=True)
            else:
                write_weakspots(target / "weakspots.txt", doc.get("result", {}))
                for line in sensor_set_text(doc.get("result", {})):
                    n.say(f"{mdl['run_name']}: {line.strip()}")
    return out


WHY_COLUMNS = ("scope", "name", "condition", "kind", "total", "cause", "area", "n", "share", "share_all_same_class", "ratio", "recordings", "next", "sensor_set")
WHY_TOP = 10        # weak spots per kind that get their causes
WHY_BUDGET_S = 1800  # the whole step, one process per model: after this it is stopped and the night is still complete


def why_rows(scope: str, name: str, condition: str, answer: dict[str, Any]) -> list[dict[str, Any]]:
    """One line per cause of one answer (``{"misses": ..., "false": ...}``, an entry of ``answers`` or of ``slices`` of ``why``)."""
    rows: list[dict[str, Any]] = []
    for kind in ("misses", "false"):
        part = answer.get(kind) or {}
        for c in part.get("causes") or []:
            rows.append({"scope": scope, "name": name, "condition": condition, "kind": kind, "total": part["total"], "cause": c["id"], "area": c["area"], "n": c["n"],
                         "share": c["share"], "share_all_same_class": c["share_all_same_class"], "ratio": c["ratio"], "recordings": c["recordings"], "next": c["next"]})
    return rows


def export_target(n: Night, models: list[dict[str, Any]], mdl: dict[str, Any]) -> Path:
    export_root = Path(n.s.store) / "export"
    return export_root / mdl["run_name"] if len(models) > 1 or n.s.run_name != Settings.run_name else export_root


def sensor_set_text(res: dict[str, Any]) -> list[str]:
    """Which sensor set an answer of the module used and its notes, in lines (nothing for an answer without the field)."""
    d = res.get("sensor_set") or {}
    if not d:
        return []
    show = lambda v: v if isinstance(v, str) else ", ".join(str(x) for x in v or [])  # noqa: E731
    return [f"sensor set: {d.get('name')} ({str(d.get('source', '')).replace('_', ' ')}): cameras {show(d.get('cameras'))}; radars {show(d.get('radars'))}; "
            f"{'lidar' if d.get('lidar') else 'no lidar'}", *(f"  note: {x}" for x in d.get("notes") or [])]


def write_why(n: Night, mdl: dict[str, Any], weak: dict[str, Any], path: Path) -> None:
    """``export/why.csv``: why objects were missed and boxes are false, for everything, for each class and for the top weak spots. One process per model
    (``why --by-class --slices-file``: the objects are classified once), with a time limit. It never stops the night; the same numbers, with a click to the
    objects, are in the tab Query & Cohorts."""
    n.status("why")
    slices = [{"name": str(r.get("title")), "condition": r["condition"], "scope": f"weak_{kind}"} for kind in ("misses", "false")
              for r in ((weak.get(kind) or {}).get("rows") or [])[:WHY_TOP] if r.get("condition")]
    todo = n.work / f"why_slices_{mdl['run_name']}.json"
    try:
        todo.write_text(json.dumps([{"name": x["name"], "condition": x["condition"]} for x in slices]), encoding="utf-8")
        rc, doc = n.ss(f"why_{mdl['run_name']}", ["why", "--store", n.s.store, "--run", mdl["run_id"], "--by-class", "--slices-file", str(todo)], timeout_s=WHY_BUDGET_S)
        res = doc.get("result") if doc is not None and rc == 0 else None
        if res is None:
            n.say(f"why of {mdl['run_name']} failed: {n.why('why_' + mdl['run_name'], doc)}. The rest is not affected", warn=True)
            return
        rows = why_rows("all", "everything", "", (res.get("answers") or [{}])[0])
        named = res.get("slices") or []
        by_class = named[: len(named) - len(slices)]
        for sl in by_class:
            rows += why_rows("class", sl["name"], sl["condition"], sl)
        for sl, want in zip(named[len(by_class):], slices, strict=False):
            rows += why_rows(want["scope"], sl["name"], sl["condition"], sl)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=WHY_COLUMNS)
            w.writeheader()
            w.writerows({**r, "sensor_set": (res.get("sensor_set") or {}).get("name", "")} for r in rows)
    except Exception as err:                                           # a night is never lost to a table of reasons
        n.say(f"why of {mdl['run_name']} failed ({type(err).__name__}: {err}); the rest is not affected", warn=True)


def why_step(n: Night, models: list[dict[str, Any]]) -> None:
    """The last, optional step of the night (after the summary is written): ``why.csv`` per model, from the weak spots that were found."""
    for mdl in models:
        if not mdl.get("run_id"):
            continue
        weak: dict[str, Any] = {}
        f = n.work / f"ss_weakspots_{mdl['run_name']}.json"
        if f.is_file():
            with contextlib.suppress(ValueError, OSError):
                weak = json.loads(f.read_text(encoding="utf-8")).get("result", {})
        write_why(n, mdl, weak, export_target(n, models, mdl) / "why.csv")


BUDGET_COLUMNS = ("distance_m", "label_kind", "repair", "kind", "class", "band", "hits_added", "false_removed", "labels_left", "shared", "sequences", "tp", "fn", "fp",
                  "recall", "precision", "f1", "d_recall", "d_precision", "d_f1", "d_f1_low", "d_f1_high", "top2_share", "over_second_share", "under_half", "limit_best",
                  "limit_f1", "untouched_false", "reason", "sensor_set")
BUDGET_DISTANCES = ("1", "2")  # m
BUDGET_LIMIT_S = 1800  # per model and distance


def write_budget(n: Night, mdl: dict[str, Any], path: Path) -> None:
    """``export/budget.csv``: what one perfect repair would gain, at a match distance of 1 m and of 2 m. One process per distance, with a time limit; a distance
    that fails is said and costs only its lines. A file of an earlier export never stays as if it were new: without a complete new one it is kept as ``budget_old.csv``."""
    name = mdl["run_name"]
    rows: list[dict[str, Any]] = []
    done = 0
    for metres in BUDGET_DISTANCES:
        try:
            rc, doc = n.ss(f"budget_{name}_{metres}m", ["budget", "--store", n.s.store, "--run", mdl["run_id"], "--distance", metres], timeout_s=BUDGET_LIMIT_S)
            res = doc.get("result") if doc is not None and rc == 0 else None
            if res is None:
                n.say(f"error budget of {name} at {metres} m failed: {n.why(f'budget_{name}_{metres}m', doc)}. The rest is not affected", warn=True)
                continue
            more = {"distance_m": metres, "label_kind": res["settings"]["label_kind"], "sensor_set": (res.get("sensor_set") or {}).get("name", "")}
            rows += [{**r, **more} for r in res["rows"]]
            done += 1
        except Exception as err:                                       # a night is never lost to a table of gains
            n.say(f"error budget of {name} at {metres} m failed ({type(err).__name__}: {err}); the rest is not affected", warn=True)
    try:
        if path.is_file():
            path.replace(path.with_name("budget_old.csv"))
        if not rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=BUDGET_COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        if done == len(BUDGET_DISTANCES):
            path.with_name("budget_old.csv").unlink(missing_ok=True)
    except OSError as err:
        n.say(f"error budget of {name}: the file was not written ({type(err).__name__}: {err}); the rest is not affected", warn=True)


def budget_step(n: Night, models: list[dict[str, Any]]) -> None:
    """After the summary is written, optional like ``why_step``: ``budget.csv`` per model."""
    for mdl in models:
        if mdl.get("run_id"):
            n.status("error budget")
            write_budget(n, mdl, export_target(n, models, mdl) / "budget.csv")


REPORT_BUDGET_S = 900  # per model; the weak spots and causes of the night are used again
REPORT_SPARE_S = 120  # the command stops calculating this much earlier and writes the page with the parts that are ready


def report_step(n: Night, models: list[dict[str, Any]]) -> None:
    """The page for a colleague, ``report.html`` next to ``metrics.csv``, one per model. It is made last and never changes how the night ended: what goes
    wrong here is said in the log, not as a warning."""
    for mdl in models:
        if not mdl.get("run_id"):
            continue
        name = mdl["run_name"]
        try:
            n.status("report")
            target = export_target(n, models, mdl) / "report.html"
            args = ["report", "--store", n.s.store, "--run", mdl["run_id"], "--out", str(target), "--timeout", str(REPORT_BUDGET_S - REPORT_SPARE_S)]
            for flag, f in (("--weakspots-file", n.work / f"ss_weakspots_{name}.json"), ("--why-file", n.work / f"ss_why_{name}.json")):
                if f.is_file():
                    args += [flag, str(f)]
            rc, doc = n.ss(f"report_{name}", args, timeout_s=REPORT_BUDGET_S)
            if doc is None or rc not in (0, 1):
                n.say(f"{name}: the report was not written: {n.why(f'report_{name}', doc)}. The night is complete without it. Make it with: sh commands/63_overnight.sh --export")
            else:
                missing = ", ".join(str(p.get("where")) for p in doc.get("problems") or [])
                n.say(f"{name}: report written: {target.name} in the export folder" + (f"; not available in it: {missing}" if missing else ""))
        except Exception as err:                                       # a night is never lost to its report
            n.say(f"{name}: the report was not written ({type(err).__name__}); the night is complete without it")


def write_weakspots(path: Path, res: dict[str, Any]) -> None:
    """The ranked list in words; the same list with a click to the objects is in the tab Query & Cohorts, "Weak spots"."""
    lines = ["WEAK SPOTS: situations that cost the most, compared with similar objects (cost = misses or false boxes above them)", *sensor_set_text(res), ""]
    for kind, head in (("misses", "MISSED OBJECTS"), ("false", "FALSE BOXES")):
        rows = (res.get(kind) or {}).get("rows") or []
        lines += [head] + ([] if rows else ["  nothing to list"])
        for i, r in enumerate(rows, 1):
            mark = {True: "confirmed", False: "not confirmed: a guess"}.get(r.get("confirmed"), "too few recordings: only a hint")
            lines += [f"  {i:>2}. {r.get('title')}   cost +{r.get('cost')}   [{mark}]", f"      {r.get('condition')}"]
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def late_text(rec: dict[str, Any]) -> str:
    """The words for a chunk whose evaluator failed after the saver had finished."""
    return f"the evaluator failed (exit {rec['exit']}) after all predictions were written, probably in the project's own metrics; the predictions are used"


def signature(s: Settings, hashes: list[str], shas: dict[str, str]) -> dict[str, Any]:
    """The settings a run must keep when it goes on."""
    return {"data": s.data, "config": s.config, "hashes": hashlib.sha256("\n".join(hashes).encode()).hexdigest(), "batch": s.batch, "cameras": s.cameras,
            "chunk": s.chunk, "split": s.split, "version": s.dataset_version, "ckpts": [[name, shas[name]] for name, _path in s.checkpoints],
            **({"ap_check": s.score_min} if s.ap_check else {}),
            **({} if s.labels == "auto" else {"labels": s.labels}),  # only when chosen: a night started before this setting goes on
            **({"asked": asked_key(s), "environment": s.environment, "input": s.input_folder, "max_boxes": s.max_boxes} if s.runs else {})}


def nothing_evaluated(n: Night) -> str:
    """The reason when parts were tried and no model has any result, not even one kept from before; "" = there are results, or nothing was tried."""
    chunks = list(n.state.get("chunks", {}).values())
    failed = [c for c in chunks if c["status"] not in ("done", "stopped")]
    if not failed or any(c.get("frames") or c["status"] == "done" for c in chunks) or any(n.state.get("kept", {}).values()):
        return ""
    return str(failed[-1].get("note") or f"exit {failed[-1].get('exit')}")


def sequences_with_results(n: Night) -> tuple[int, int]:
    """(with a result, all), each once per model."""
    kept = sum(len(k) for k in n.state.get("kept", {}).values())
    return kept + NP.with_results(n.state.get("chunks", {}))[0], n.state.get("n_recordings", 0) * len(n.s.checkpoints)


def write_summary(n: Night, extra: dict[str, Any], ended: bool = True) -> None:
    """``ended`` False: a stopped run, what has no result yet did not fail."""
    st = n.state
    chunks = st.get("chunks", {})
    done = [c for c in chunks.values() if c["status"] == "done"]
    bad = {k: v for k, v in chunks.items() if v["status"] != "done"}
    failed = [c for c in bad.values() if c["status"] != "stopped"]
    said = nothing_evaluated(n)
    have, total = sequences_with_results(n)
    lines = [f"overnight summary ({'rehearsal' if n.s.rehearse else 'night'})  elapsed {fmt_s(time.time() - n.t0)}",
             *([f"{have} of {total} sequences have results"] if ended and have < total and not said else []),
             *([f"NOTHING WAS EVALUATED: {said}"] if said else [f"{len(failed)} of {len(chunks)} parts are not complete: {failed[0].get('note') or 'see below'}"] if failed else []),
             f"chunks: {len(done)} done, {len(bad)} not done of {len(chunks)}",
             f"frames evaluated: {sum(c.get('frames', 0) for c in chunks.values())}, boxes: {sum(c.get('boxes', 0) for c in chunks.values())}",
             *st.get("notes", [])]
    lines += [f"{name}: {len(kept)} recordings were already in the store for this checkpoint and were kept, not evaluated again"
              for name, kept in st.get("kept", {}).items() if kept]
    for k, v in sorted(bad.items()):
        lines.append(f"  NOT DONE {k}: {v['status']}: {v.get('note') or 'exit ' + str(v.get('exit'))}; missing {len(v.get('missing', []))} of {v.get('recordings')} recordings; "
                     f"log: chunks/{k}/log.txt")
    lines += [f"CHECKPOINT {model}: {text}" for model, text in sorted(weights_by_model(chunks).items())]
    for k, v in sorted(chunks.items()):
        if v.get("late_failure"):
            lines.append(f"  {k}: {late_text(v)}")
        if v.get("oom_retry"):
            lines.append(f"  {k}: ran out of GPU memory, retried with batch {v['batch']}")
        if v.get("foreign"):
            lines.append(f"  {k}: {v['foreign']} frames of recordings not asked for, ignored by the match")
    if "recs" in st or st.get("chunks"):
        ran = {str(c["model"]): {} for c in chunks.values() if c.get("model")}  # a model whose chunks all failed has no recs
        for model, recs in sorted({**ran, **st.get("recs", {})}.items()):
            cnt = {k: sum(1 for v in recs.values() if v["status"] == k) for k in ("complete", "caught_up", "fewer")}
            skipped = {h for c in chunks.values() if c.get("model") == model for h in c.get("missing", [])} & st.get("left_out", {}).keys()
            rest = max(0, st.get("n_recordings", len(recs)) - len(recs) - len(st.get("kept", {}).get(model, [])) - len(skipped))
            lost = sum(v["missing"] for v in recs.values() if v["status"] == "fewer")
            lines.append(f"RECORDINGS {model}: {cnt['complete']} complete, {cnt['caught_up']} caught up with batch 1, {cnt['fewer']} with fewer "
                         f"frames, {f'{len(skipped)} left out by the project, ' if skipped else ''}{rest} {'failed' if ended else 'not evaluated yet'}; labelled frames not evaluated: {lost}"
                         f" (plus those of the {'failed' if ended else 'other'} recordings)")
    lines += [f"LEFT OUT {x.strip()}" for x in LO.lines_of(st.get("left_out", {}))]
    lines.append(f"peak GPU memory: {max([c.get('gpu_peak_mb', 0) for c in chunks.values()] or [0])} MB")
    lines += PT.table(chunks)
    if limit := PT.limit_text(chunks, batch=n.s.batch, workers=loader_workers(n.s), cores=PT.cores_here(), rehearsal=n.s.rehearse):
        lines.append(f"WHAT LIMITS IT: {limit}")
    performance_report(n)
    for k, v in extra.items():
        lines.append(f"{k}: {json.dumps(v, sort_keys=True)}")
    for w in dict.fromkeys(n.warnings):
        lines.append("WARNING " + w)
    text = "\n".join(lines) + "\n"
    (n.work / "summary.txt").write_text(text, encoding="utf-8")
    show(text)


# ------------------------------------------------------------------------------------------------ the night
def main_run(n: Night, args: argparse.Namespace) -> int:
    s = n.s
    if n.checked is None:
        n.say(f"workbench version {version_text()}")
    problems, hashes = n.checked or run_check(n)
    version, todo = n.version, hashes[:s.count or max(2, s.batch)] if s.rehearse else hashes
    if s.base and hashes and not problems and not version:
        groups, why = night_groups(n, hashes)
        if not why:
            version, why, n.facts_note = pick_version(s, todo, groups)
        problems += [why] if why else []
        if n.facts_note:
            n.say(f"scene facts: {n.facts_note}")
        if s.rehearse and not why and (rest := pick_version(s, hashes, groups)[1]):
            n.say(f"note: enough for this rehearsal, but not for the night: {rest}")
    if problems:
        for p in problems:
            n.say("CHECK FAILED: " + p, warn=True)
        return 2
    shas = n.shas or ({name: sha256_file(path) for name, path in s.checkpoints} if s.training_run or not args.check else {})
    n.same_name = same_name_text(s, shas)
    if n.same_name:
        n.say("note: " + n.same_name)
    if s.training_run:
        n.say(f"training run {s.training_run}: the id is noted as given, it is not checked here that the checkpoint is from it")
    if args.check:
        if why := start_problem(n, todo):
            n.say("CHECK FAILED: " + why, warn=True)
            return 2
        n.say("check passed")
        return 0
    hashes = todo
    n.load()
    if n.state.get("sig") and not s.dated and not s.rehearse and (kept := as_begun(s, n.state["sig"])):
        n.say(kept)
    sig = n.state["sig"] if s.dated and n.state.get("sig") else signature(s if s.dated else replace(s, runs=""), hashes, shas)  # dated: compared before
    code = PC.read(s.reference)
    if s.rehearse and n.state.get("sig") and ((other := n.state["sig"] != sig) or PC.differs(n.state.get(PC.KEY, []), code)):
        n.say(f"{'the settings' if other else 'the xflow version'} changed since the last rehearsal: it starts clean")
        clear_rehearsal(n)
    if n.state.get("sig") and n.state["sig"] != sig:
        diff = sorted(k for k in {*sig, *n.state["sig"]} if n.state["sig"].get(k) != sig.get(k))
        if diff == ["hashes"]:  # new (or fewer) recordings, everything else the same: a new round; what the store has of this model is kept below
            n.say("the set of recordings changed since the last start: only recordings without results of this model are evaluated")
            n.state = {}
    if n.state.get("sig") and n.state["sig"] != sig:
        diff = sorted(k for k in {*sig, *n.state["sig"]} if n.state["sig"].get(k) != sig.get(k))
        if s.base:
            n.say(f"the results folder {s.store} belongs to another model or setting ({', '.join(diff)} differ from its first start). Choose a new Results folder "
                  "(NIGHT_STORE) for this one; the scene facts are shared, nothing is computed again", warn=True)
            return 2
        n.say(f"the work folder {n.work} belongs to another setting ({', '.join(diff)} differ from its first start). Give this run its own "
              "NIGHT_RUN_NAME and keep NIGHT_STORE: the models then lie side by side, and what a model has already finished is not evaluated again", warn=True)
        return 2
    if s.base and not link_base(n, version):
        return 2
    n.state.setdefault("sig", sig)
    n.state["n_recordings"] = len(hashes)
    n.state["notes"] = [*([f"scene facts: {n.facts_note}"] if n.facts_note else []),   # for the summary; of this start, not of an earlier one
                        *([f"training run {s.training_run}, checkpoint {Path(s.checkpoints[0][1]).name}"] if s.training_run and s.checkpoints else []),
                        *([f"note: {n.same_name}"] if n.same_name else [])]
    n.state.setdefault("chunks", {})
    n.state.setdefault("models", {})
    n.progress.begin(len(hashes) * len(s.checkpoints))
    plan = plan_chunks(hashes, s.batch, s.chunk)
    n.save()
    if args.export:
        compact_and_export(n, list(n.state["models"].values()))
        why_step(n, list(n.state["models"].values()))
        budget_step(n, list(n.state["models"].values()))
        report_step(n, list(n.state["models"].values()))
        return 0
    if "kept" not in n.state:  # decided once, at the first start: a resume must see the same plan
        n.state["kept"] = {}
        for name, _path in s.checkpoints:
            have, run_id = stored_results(s, shas[name])
            n.state["kept"][name] = sorted(have & set(hashes))
            if have:
                n.state["models"][name] = {"run_name": shown_name(s, name), "name": name, "run_id": run_id}
        n.save()
    for name, kept in n.state["kept"].items():
        if kept:
            n.say(f"{name}: {len(kept)} of {len(hashes)} recordings have results of this checkpoint in the store; they are kept, not evaluated again")
    n.say(f"plan: {len(hashes)} recordings, {len(plan)} chunk(s) of about {len(plan[0])} per model, batch {s.batch}, "
          f"{len(s.checkpoints)} model(s), facts {'from the read-only store' if s.base else 'parallel' if s.parallel else 'first'}")
    n.debug(plan_block(n, hashes, len(plan)))

    facts_proc: dict[str, Any] = {}
    fw = facts_workers(s)

    def facts_now() -> int:
        n.status("facts: building")
        if not s.parallel:
            n.progress.step("facts")
        n.say(f"facts: {fw} processes on the CPU, the GPU is not used yet; looking for what the store already has")
        t = time.time()
        with facts_progress(n, facts_plan(n, hashes), s.progress_s):
            rc = build_facts(n, hashes, fw)
        n.state["facts"] = {"exit": rc, "seconds": round(time.time() - t, 1), "done": rc in (0, 1)}
        n.save()
        if rc == 1:
            n.say("facts: some recordings or groups are incomplete (see logs/build.log); the night goes on", warn=True)
        elif rc:
            n.say(f"facts failed: {n.why('build', RF.read_json(n.work / 'ss_build.json'))}. One more try at the end", warn=True)
        if rc in (0, 1):
            n.solve("facts failed: ", "facts: the last try")
        return rc

    kept_n = sum(len(k) for k in n.state["kept"].values())
    n.progress.counted(n.state["chunks"], kept_n)
    jobs: list[tuple[int, str, str, str, list[str]]] = []
    for mi, (name, path) in enumerate(s.checkpoints):
        kept_now = set(n.state["kept"].get(name, []))
        for ci, hs in enumerate(plan_chunks([h for h in hashes if h not in kept_now], s.batch, s.chunk)):
            jobs.append((mi, name, path, f"{name}_c{ci:03d}", hs))

    def mixed_again(cid: str) -> bool:
        c = n.state["chunks"].get(cid, {})
        return bool(c.get("mixed")) and c.get("asked") == asked_key(s)

    # an incomplete chunk keeps what it has: only its missing recordings are tried again, once (below), never the whole chunk on every start
    # parts nobody tried come first: a start after a stop for repeated failures must not end at the same parts again
    open_jobs = sorted((j for j in jobs if n.state["chunks"].get(j[3], {}).get("status") not in ("done", "incomplete") and not mixed_again(j[3])),
                       key=lambda j: (j[0], j[3] in n.state["chunks"]))
    if open_jobs and (why := start_problem(n, open_jobs[0][4])):
        n.say("CHECK FAILED: " + why, warn=True)
        return 2
    tell_code(n, code, bool(open_jobs))
    if STOP.is_set():
        return stopped(n)

    if s.base:
        n.state["facts"] = {"exit": 0, "seconds": 0.0, "done": True}
    elif s.parallel:
        facts_proc["thread"] = n.facts_thread = threading.Thread(target=facts_now, daemon=True)
        facts_proc["thread"].start()
    elif not n.state.get("facts", {}).get("done"):
        facts_now()
    if STOP.is_set():
        return stopped(n)

    for name, _path in s.checkpoints:
        n.state["models"].setdefault(name, {"run_name": shown_name(s, name), "name": name})
    def facts_ready() -> bool:
        t = facts_proc.get("thread")
        return not (t and t.is_alive()) and bool(n.state.get("facts", {}).get("done"))

    def ingest_pending() -> None:
        if not facts_ready():
            return
        recs = n.state.setdefault("recs", {})
        for cid, c in n.state["chunks"].items():
            if c["status"] in ("done", "incomplete") and not c.get("ingested") and c.get("frames"):
                model = c["model"]
                mrec = recs.setdefault(model, {})
                catch = "_catch" in cid
                complete, short = classify_chunk(n, cid, c, accept_short=catch)
                for h in complete:
                    miss = short.get(h, 0)
                    if mrec.get(h, {}).get("status") in ("complete", "caught_up", "fewer"):
                        continue
                    mrec[h] = {"status": ("fewer" if miss else "caught_up") if catch else ("fewer" if miss else "complete"),
                               "missing": miss, "chunk": cid}
                for h, miss in short.items():
                    if h not in complete:
                        mrec[h] = {"status": "pending_catchup", "missing": miss, "chunk": cid}
                if again := sum(1 for h in short if h not in complete):  # the others lack a frame or two and are taken as they are
                    n.say(f"{cid}: {again} recording(s) lack frames (tail of the chunk?): "
                          "they are evaluated again with batch 1 at the end")
                c["ingested"] = ingest_chunk(n, n.state["models"][model], cid, shas[model], complete)
                n.save()

    profile_next = [True] if s.profiler else []  # only the first part of a start
    fill_ok: list[Any] = [True]  # [fill up the last batches?, how that is known]

    def do_job(job: tuple[int, str, str, str, list[str]], hs: list[str], retry: bool, batch_now: int = 0, workers: int = 0) -> None:
        mi, name, path, cid, _ = job
        batch = batch_now or s.batch
        if len(hs) < batch:  # the loader needs a recording for every place of the batch: with fewer it gives nothing at all
            n.say(f"{cid}: {len(hs)} recordings are fewer than the batch of {batch}: evaluated with batch 1")
            batch = 1

        profiled = profile_next.pop() if profile_next else False

        def evaluate(size: int, prof: bool = False) -> dict[str, Any]:
            same_checkpoint(s, path, shas[name], cid)
            number = next((i for i, j in enumerate(jobs, 1) if j[3] == cid), 0)
            n.debug(part_block(s, f"PART {number} of {len(jobs)}: {cid}" if number else f"PART {cid}", len(hs), size, (0 if fill_ok[0] else workers) or loader_workers(s), fill_ok[0]))
            follower = LF.Follower(n.work / "chunks" / cid / "log.txt", "evaluator", n.pass_on)
            n.progress.part(number, len(jobs), len(hs), second="_catch" in cid)
            with part_progress(n, cid, number, len(jobs), s.progress_s), LF.following(follower):
                got = run_chunk(n, mi, name, path, cid, hs, size, 0 if fill_ok[0] else workers, fill_ok[0], prof)
            n.progress.ended()
            same_checkpoint(s, path, shas[name], cid)  # replaced meanwhile: which of the two files was read is not known
            return got

        rec = evaluate(batch, profiled)
        if profiled and rec["status"] == "failed" and not (rec.get("refused") or rec["oom"] or rec["mixed"] or rec["reason"]) and rec["timing"]["predict_s"] is None and not STOP.is_set():
            n.say(failed_line(n, cid, rec), warn=True)
            n.say(f"{cid}: once more without the profiler")
            rec = evaluate(batch)
        if batch == 1 and fill_ok == [True] and rec["status"] == "failed" and not rec.get("refused") and not rec["mixed"] and rec["timing"]["startup_s"] is not None and not STOP.is_set():
            # filling has not worked here yet, and it was reading data when it failed: is it the filling? Tried once
            n.say(failed_line(n, cid, rec), warn=True)
            n.say(f"{cid}: once more without filling up the last batches ({FILL})")
            fill_ok[0] = False
            rec = evaluate(batch)
            fill_ok[:] = [rec["status"] == "failed", "tried"]  # failed too: then it was not the filling
        elif batch == 1 and rec["status"] == "done" and fill_ok == [True]:
            fill_ok.append("works")
        if rec["oom"] and batch > 1 and not STOP.is_set():
            batch = max(1, batch // 2)
            n.say(f"{cid}: GPU out of memory; once more with batch {batch}", warn=True)
            rec = evaluate(batch)
            rec["oom_retry"] = True
        old = n.state["chunks"].get(cid, {})
        if weights_text(rec) and weights_by_model(n.state["chunks"]).get(name) != weights_text(rec):  # said once per model, not per chunk
            n.say(f"{name}: {weights_text(rec)}", warn=True)
        rec.update(model=name, ingested=False, attempts=old.get("attempts", 0) + 1, hashes=hs)
        n.state["chunks"][cid] = rec
        n.save()
        n.progress.counted(n.state["chunks"], kept_n)
        if rec["status"] != "stopped":
            n.debug(part_result(f"RESULT {cid}", rec, [c["seconds"] for c in n.state["chunks"].values() if c.get("status") == "done" and c.get("frames")],
                                sum(n.state["chunks"].get(j[3], {}).get("status") not in ("done", "incomplete") for j in jobs)))
        if rec["status"] != "done":
            n.say(failed_line(n, cid, rec), warn=True)
            if rec["status"] != "stopped":
                show_failure(n, cid, FL.kind(rec["note"]), rec.get("tail", []), n.work / "chunks" / cid / "log.txt")
        else:
            n.solve(f"{cid}: ")  # failed or ran out of memory before, a later try was good
            n.say(f"{cid}: done in {fmt_s(rec['seconds'])}, {rec['frames']} frames, peak GPU {rec['gpu_peak_mb']} MB"
                  + ("; ended as soon as the predictions were written, without the project's own metrics" if rec.get("metrics_skipped") else ""))
            n.say(f"{cid}: {PT.part_line(rec['timing'], rec['frames'], PT.cores_here())}" + (" (with the profiler: a little slower)" if rec.get("profiled") else ""))
        if rec.get("profiled") and rec["status"] in ("done", "incomplete"):
            profile_report(n, cid)
        performance_report(n)
        if rec["late_failure"]:
            n.say(f"{cid}: {late_text(rec)}", warn=True)
        if rec.get("foreign"):
            n.say(f"{cid}: the saver wrote {rec['foreign']} frames of recordings that were not asked for (ignored)", warn=True)
        ingest_pending()

    for cid in [j[3] for j in jobs if mixed_again(j[3])]:
        n.say(f"{cid}: not evaluated again, the same settings give the same: {n.state['chunks'][cid]['note']}", warn=True)
    total = len(jobs)
    dead: set[str] = set()  # models whose evaluation does not work at all
    bad_now: set[str] = set()  # parts that failed since this start: an earlier start's failures are only work to do
    alike: list[str] = []  # the reasons of the last failures in a row, of one model
    ahead = read_ahead_of(n, len(open_jobs))
    n.progress.step("evaluate")
    try:
        while open_jobs:
            if STOP.is_set():
                return stopped(n)
            # the third try is a part from the far end: two neighbours can have the same bad recording, three such parts are no accident
            job = open_jobs.pop(-1 if len(alike) == SAME_FAILURES - 1 and open_jobs[-1][1] == open_jobs[0][1] else 0)
            name, cid = job[1], job[3]
            done = sum(1 for c in n.state["chunks"].values() if c["status"] == "done")
            n.status(f"evaluation: chunk {cid} ({done}/{total} done, {len(bad_now)} failed)")
            if ahead:
                follow = open_jobs[0] if open_jobs else None
                ahead.ask(cid, n.work / "chunks" / cid / "outputs" / "composed_config.yaml", job[4], follow[3] if follow else "", follow[4] if follow else [])
            do_job(job, job[4], retry=False)
            rec = n.state["chunks"][cid]
            if rec["status"] == "stopped":
                continue
            if rec["status"] != "done":
                bad_now.add(cid)
            works = bool(n.state["kept"].get(name)) or any(c.get("frames") for c in n.state["chunks"].values() if c.get("model") == name)
            reason = FL.kind(rec["note"])
            alike = [] if works or rec["status"] == "done" or (not rec["exit"] and not rec["reason"]) else [*(alike if alike and alike[-1] == reason else []), reason]
            if rec.get("refused") or len(alike) >= SAME_FAILURES:
                dead.add(name)
                left = sum(1 for j in open_jobs if j[1] == name)
                open_jobs = [j for j in open_jobs if j[1] != name]
                n.say(f"{name}: the evaluation stops here, {'these options are refused for every part' if rec.get('refused') else f'{len(alike)} parts in a row failed for the same reason'}"
                      f" and none gave a result; {left} part(s) were not tried. Reason: {rec['note']}", warn=True)
            if not open_jobs or open_jobs[0][1] != name:
                alike = []
    finally:
        if ahead:
            ahead.finish()
    explained = explain_left_out(n)
    # one more try for what failed, only the recordings that are missing
    for job in jobs:
        c = n.state["chunks"].get(job[3], {})
        if job[1] not in dead and c.get("status") in ("failed", "incomplete", "timeout") and c.get("attempts", 1) < 2 and not c.get("mixed") and not STOP.is_set():
            miss = [h for h in c.get("missing") or job[4] if h not in explained]
            n.status(f"retry of {job[3]} ({len(miss)} recordings)")
            n.progress.step("again")
            if c.get("status") == "incomplete":  # keep the first part: the retry gets its own chunk id
                rid = job[3] + "_retry"
                do_job((job[0], job[1], job[2], rid, miss), miss, retry=True)
                n.state["chunks"][rid]["attempts"] = 2
                c["attempts"] = 2
                if n.state["chunks"][rid]["status"] == "done":
                    c.update(missing_recovered=True, status="done", note="")
                    n.solve(f"{job[3]}: ")
                else:  # the same sequences: named once, with the newer reason
                    n.warnings[:] = [w for w in n.warnings if not w.startswith(f"{job[3]}: ")]
            else:
                do_job(job, job[4], retry=True)
                n.state["chunks"][job[3]]["attempts"] = 2
            n.save()
    if STOP.is_set():
        return stopped(n)
    t = facts_proc.get("thread")
    if t:
        n.status("waiting for the facts")
        while t.is_alive() and not STOP.is_set():
            t.join(timeout=5)
    if not n.state.get("facts", {}).get("done") and not STOP.is_set():
        n.say("facts: the last try", warn=True)
        facts_now()
    if why := nothing_evaluated(n):
        if s.rehearse:  # an estimate of an earlier rehearsal was made without this failure
            (n.work / "measure.json").unlink(missing_ok=True)
        n.save()
        write_summary(n, {}, ended=False)
        kept = " The scene facts are finished and are used again." if n.state.get("facts", {}).get("done") else ""
        n.status(f"stopped: NOTHING WAS EVALUATED: {why}.{kept} Correct the cause, then start it again")
        return 1
    ingest_pending()
    if open_ends := sum(v["status"] == "pending_catchup" for m in n.state.get("recs", {}).values() for v in m.values()):
        n.progress.again(open_ends)
    for name, path in s.checkpoints:
        pend = [h for h, v in n.state.get("recs", {}).get(name, {}).items() if v["status"] == "pending_catchup"]
        # a start after a stop finds only the recordings still open: their parts get new numbers, never those of parts that already have a result
        numbers = (i for i in itertools.count() if n.state["chunks"].get(f"{name}_catch{i:03d}", {}).get("status") not in ("done", "incomplete"))
        for hs, ci in zip(plan_chunks(pend, 1, s.chunk), numbers, strict=False):  # the numbers never end
            cid = f"{name}_catch{ci:03d}"
            if STOP.is_set():
                return stopped(n)
            n.status(f"catch-up with batch 1: {cid} ({len(hs)} recordings)")
            do_job((0, name, path, cid, hs), hs, retry=False, batch_now=1, workers=1)
    ingest_pending()
    # what is still not added (its catch-up failed): add the first result as it is, named as "fewer"
    for name, recs_m in n.state.get("recs", {}).items():
        by_chunk: dict[str, list[str]] = {}
        for h, v in recs_m.items():
            if v["status"] == "pending_catchup":
                by_chunk.setdefault(v["chunk"], []).append(h)
        for cid, hs in by_chunk.items():
            if ingest_chunk(n, n.state["models"][name], cid, shas[name], hs, tag="_asis"):
                for h in hs:
                    recs_m[h]["status"] = "fewer"
        n.save()
    for name, recs_m in n.state.get("recs", {}).items():
        if fewer := [v["missing"] for v in recs_m.values() if v["status"] == "fewer" and "_catch" in v["chunk"]]:
            n.say(f"{name}: {len(fewer)} recording(s) lack {sum(fewer)} labelled frames, also after the second try with batch 1: these frames count in no number", warn=True)
    n.status("matching")
    n.progress.step("match")
    extra: dict[str, Any] = {}
    for mdl in n.state["models"].values():
        label_model(n, mdl)
        extra[mdl["run_name"]] = finish_model(n, mdl, len(s.checkpoints) > 1)
    n.save()
    if s.ap_check:
        return ap_check_step(n, list(n.state["models"].values()), extra, len(hashes))
    n.status("export" if s.base else "compact and export")
    n.progress.step("export")
    extra["export"] = compact_and_export(n, list(n.state["models"].values()))
    if s.rehearse and any(c.get("frames") for c in n.state["chunks"].values()):
        write_measure(n, hashes)
    write_summary(n, extra)
    n.progress.step("report")
    why_step(n, list(n.state["models"].values()))
    budget_step(n, list(n.state["models"].values()))
    report_step(n, list(n.state["models"].values()))
    chunks = n.state["chunks"].values()
    unfit = weights_by_model(n.state["chunks"])
    n.status("finished" + ("" if all(c["status"] == "done" for c in chunks) and not unfit else " WITH PROBLEMS: see summary.txt")
             + "".join(f"; {model}: {text}" for model, text in sorted(unfit.items())))
    if s.rehearse:
        first = next(iter(n.state["chunks"].values()), {})
        n.say("resolved settings of the evaluator (compare with a cloud run: bev layout, ranges): ")
        for ln in resolved_geometry(n.work / "chunks" / sorted(n.state["chunks"])[0] / "outputs" / "composed_config.yaml"):
            n.say("   " + ln)
        del first
    n.finished = True
    return 0 if all(c["status"] == "done" for c in chunks) and not n.warnings and not unfit else 1


def compare_ap(n: Night, mdl: dict[str, Any], wanted: int) -> dict[str, Any]:
    """Our AP of one model beside the project's, over the ``wanted`` recordings. Returns the comparison; :class:`PA.NoNumbers` says why there is none."""
    parts = {cid: c for cid, c in n.state["chunks"].items() if c.get("model") == mdl.get("name")}
    done = [cid for cid, c in parts.items() if c["status"] == "done"]
    if not mdl.get("run_id") or not done:
        raise PA.NoNumbers("the evaluator gave no complete result, see its log above")
    if len(done) > 1:
        raise PA.NoNumbers(f"the recordings were evaluated in {len(done)} parts (one start failed and was repeated in smaller ones), and the project's mAP is one number per part. Start it again with fewer recordings")
    outputs = n.work / "chunks" / done[0] / "outputs"
    theirs = PA.read(outputs)
    areas, why = eval_range.ignore_areas(outputs / "composed_config.yaml")
    if why:
        raise PA.NoNumbers(why)
    name = f"ap_check_{mdl['run_name']}"
    rc, doc = n.ss(name, ["ap-check", "--store", n.s.store, "--run", mdl["run_id"], "--areas", areas, "--usual-score", str(PA.USUAL_SCORE), "--workers",
                          facts_workers(n.s) if n.s.workers == "auto" else n.s.workers])
    if doc is None or rc != 0:
        raise PA.NoNumbers(f"our AP could not be calculated: {n.why(name, doc)}")
    got = PA.compare(theirs, doc["result"], wanted)
    (n.work / "ap_check.json").write_text(json.dumps({"project_file": str(theirs.file), **PA.as_doc(got)}, indent=1), encoding="utf-8")
    return got


def ap_check_step(n: Night, models: list[dict[str, Any]], extra: dict[str, Any], wanted: int) -> int:
    """The end of commands/67_compare_ap.sh: no tables and pages, only the comparison, as the last thing in the log. 1 = there is none, or recordings are
    missing in it."""
    n.status("comparing with the project's mAP")
    texts, failed, missed = [], [], 0
    for mdl in models:
        try:
            got = compare_ap(n, mdl, wanted)
            missed += got["missed_recordings"]
            texts.append(PA.text(got))
        except PA.NoNumbers as exc:
            failed.append(f"no comparison: {exc}")
    for why in failed:
        n.say(why, warn=True)
    n.save()
    n.status("finished" + (" WITHOUT a comparison" if failed or not texts else f" WITH PROBLEMS: {missed} of {wanted} recordings are not in the comparison" if missed else ""))
    write_summary(n, extra)
    for body in texts:
        show("\n" + body)
        (n.work / "ap_check.txt").write_text(body + "\n", encoding="utf-8")
        if folder := _env("RUN_DIR"):  # Run Control shows the files in it
            with contextlib.suppress(OSError):
                (Path(folder) / "report").mkdir(parents=True, exist_ok=True)
                (Path(folder) / "report" / "ap_check.txt").write_text(body + "\n", encoding="utf-8")
    return 0 if texts and not failed and not missed else 1


def write_measure(n: Night, hashes: list[str]) -> None:
    chunks = list(n.state["chunks"].values())
    frames = sum(c.get("frames", 0) for c in chunks)
    secs = sum(c.get("seconds", 0) for c in chunks)
    size = sum(f.stat().st_size for f in Path(n.s.store).rglob("*") if f.is_file()) / 1e6
    fs = float(n.state.get("facts", {}).get("seconds", 0))
    m = {"recordings": len(hashes), "frames": frames, "eval_s_per_recording": secs / max(1, len(hashes)),
         "facts_s_per_recording": fs / max(1, len(hashes)), "mb_per_recording": size / max(1, len(hashes)),
         "project_metrics": n.s.project_metrics or any("metrics_skipped" not in c for c in chunks),  # a part of an older version had them
         "peak_gpu_mb": max([c.get("gpu_peak_mb", 0) for c in chunks] or [0]),
         "profiled": any(c.get("profiled") for c in chunks),
         "timing": PT.total_of([c["timing"] for c in chunks if c.get("timing")])}
    (n.work / "measure.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    fps = frames / secs if secs else 0
    n.say(f"rehearsal: {len(hashes)} recordings, {frames} frames in {fmt_s(secs)} ({fps:.2f} frames/s incl. start-up), peak GPU "
          f"{m['peak_gpu_mb']} MB, facts {fmt_s(fs)}. For 'the night' (all recordings) see the estimate printed by the next --check")


def stopped(n: Night) -> int:
    if n.facts_thread is not None:  # its build runs beside the GPU and would outlive this process
        n.facts_thread.join(timeout=60)
    n.status("stopped: run the same command again to continue")
    n.save()
    write_summary(n, {}, ended=False)
    return 130


def in_folder(s: Settings, folder: Path, facts: str) -> Settings:
    """The settings of the run in this run folder. It keeps the name it got at its first start; that is the name of the folder when none was given."""
    ckpts = RF.read_json(folder / "night" / "state.json").get("sig", {}).get("ckpts") or []
    out = replace(s, store=str(folder), base=facts, work=str(folder / "night"), dated=True, parallel=False)
    if s.run_name == Settings.run_name or s.run_name == _slug(Path(s.store).name):
        out.run_name = folder.name
    if len(s.checkpoints) == 1:
        out.run_name = str(ckpts[0][0]) if len(ckpts) == 1 else _slug(out.run_name)
        out.checkpoints = [(out.run_name, s.checkpoints[0][1])]
    return out


def shared_facts(n: Night, hashes: list[str], facts: str) -> int:
    """Compute what the shared store lacks of the scene facts of this run, and note the version to use. 0 = go on."""
    if n.state.get("facts_version"):
        n.version = n.state["facts_version"]
        return 0
    b = Night(replace(n.s, store=facts, base=""))
    b.warnings = n.warnings
    n.progress.begin(len(hashes) * len(n.s.checkpoints))
    b.progress = n.progress
    n.status("facts: building")
    workers = facts_workers(n.s)
    n.say(f"facts: shared by all runs, in {facts}; {workers} processes on the CPU, the GPU is not used yet; looking for what is there already")
    rc = 1
    for last in (False, True):
        with facts_progress(b, facts_plan(b, hashes), n.s.progress_s):
            rc = build_facts(b, hashes, workers)
        n.version = str((RF.read_json(n.work / "ss_build.json").get("result") or {}).get("dataset_version") or "")
        if STOP.is_set():
            return stopped(n)
        if rc in (0, 1) and n.version:
            n.solve("facts failed: ")
            break
        n.say(f"facts failed: {b.why('build', RF.read_json(n.work / 'ss_build.json'))}" + ("" if last else ". One more try"), warn=True)
    if rc not in (0, 1) or not n.version:
        n.status("stopped: the scene facts could not be built. Nothing was evaluated; start it again to continue")
        write_summary(n, {}, ended=False)
        return 1
    if rc == 1:
        n.say("facts: some recordings or groups are incomplete (see logs/build.log); the run goes on", warn=True)
    n.state["facts_version"] = n.version
    n.save()
    return 0


def tell_run_control(s: Settings) -> None:
    """Where this run writes, for the Runs table: the form only knows the folder above it."""
    if run_dir := _env("RUN_DIR"):
        with contextlib.suppress(OSError):
            (Path(run_dir) / "results_folder.json").write_text(json.dumps({"store": s.store, "base": s.base}), encoding="utf-8")


def own_folder(s: Settings, args: argparse.Namespace, track: Callable[[Night], None]) -> int:
    """The run in a folder of its own (NIGHT_RUNS): check, choose the folder, compute the shared facts, then the night as with NIGHT_BASE.
    Nothing is written before the checks passed. ``track`` is told which ``Night`` is at work."""
    p = RF.places(s.store, s.base)
    if not p.runs:  # the folder of one run was chosen itself
        n = Night(s)
        track(n)
        tell_run_control(s)
        return main_run(n, args)
    if args.export:
        found = RF.runs_of(p.runs)
        if not found:
            raise RF.FolderProblem(f"no run in {p.runs} yet")
        n = Night(in_folder(s, found[0][0], p.facts))
        track(n)
        n.version = linked_version(n.s.store)
        return main_run(n, args)
    with tempfile.TemporaryDirectory(prefix="overnight_check_") as tmp:
        c = Night(replace(s, work=tmp))
        c.temporary = True
        track(c)
        c.say(f"workbench version {version_text()}")
        problems, hashes = run_check(c)
        labels = {"label_stream": c.s.label_stream, "label_order": c.s.label_order}
        s = replace(s, **labels)
        version = note = ""
        shas = {} if problems else {name: sha256_file(path) for name, path in s.checkpoints}
        choice, old = RF.Choice(None, ""), False
        if not problems:
            sig = {k: v for k, v in signature(s, hashes, shas).items() if k not in s.auto}  # what is on "auto" is no reason for a new run
            old = s.runs == "resume" and not s.base and RF.old_run(s.work, sig, s.eval_range)
            choice = RF.choose(p, s.runs, sig, s.eval_range)
            if (begun := choice.folder / "night" if choice.folder else Path(s.work) if old else None) and (kept := as_begun(s, RF.read_json(begun / "state.json").get("sig") or {})):
                c.say(kept)
            c.s.batch, c.s.chunk = s.batch, s.chunk
            if s.base:
                groups, why = night_groups(c, hashes)
                if not why:
                    version, why, note = pick_version(replace(s, store=str(choice.folder or Path(p.runs) / "new")), hashes, groups)
                problems += [why] if why else []
        kept_run = choice.folder / "night" if choice.folder else Path(s.work) if old else None
        ended = kept_run is not None and RF.finished(kept_run, RF.read_json(kept_run / "state.json"))  # then it is only matched again: no evaluator
        if not problems and not ended and (why := start_problem(c, hashes)):
            problems = [why]
        if problems:
            for x in problems:
                c.say("CHECK FAILED: " + x, warn=True)
            return 2
        if old:
            c.say(f"goes on with the run started before there were run folders: facts and results together in {s.store}")
        elif choice.folder:
            c.say(f"goes on in {choice.folder} ({choice.done[0]} chunks done): {choice.reason}")
        else:
            c.say(f"a new folder in {p.runs}: {choice.reason}")
        if args.check:
            c.say("check passed")
            return 0
        said, warnings = c.log.read_text(encoding="utf-8"), c.warnings
    if old:
        n = Night(s)
    else:
        n = Night(in_folder(s, choice.folder or RF.create(p.runs), p.facts))
        n.version, n.facts_note = version, note
    track(n)
    with n.log.open("a", encoding="utf-8") as fh:
        fh.write(said)
    n.warnings, n.checked, n.start_checked = warnings, ([], hashes), True
    n.shas = {name: sha for (name, _), sha in zip(n.s.checkpoints, shas.values(), strict=True)}
    tell_run_control(n.s)
    if not old:
        n.load()
        n.state.setdefault("sig", signature(n.s, hashes, n.shas))
        n.state["checkpoint_path"] = s.checkpoints[0][1]  # for the forecast of the form
        n.save()  # from here on a stopped run finds its folder again
        n.say(f"results folder: {n.s.store}")
        if p.build and (rc := shared_facts(n, hashes, p.facts)):
            return rc
        if s.eval_range:
            n.state["range"] = s.eval_range
        n.save()
    return main_run(n, args)


def say_closing(n: Night, rc: int) -> None:
    """The last lines of the log, and the headline for the Runs table."""
    chunks = n.state.get("chunks", {})
    unfit = weights_by_model(chunks)
    end = CL.closing(rc, finished=n.finished, complete=all(c["status"] == "done" for c in chunks.values()) and not unfit, open_=n.warnings, solved=n.solved,
                     results=(0, 0) if unfit else sequences_with_results(n))
    for line in end.lines:
        show(line)
    if folder := _env("RUN_DIR"):
        with contextlib.suppress(OSError):
            (Path(folder) / "outcome.json").write_text(json.dumps({"kind": end.kind, "headline": end.headline}), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    utf8_output()
    ap = argparse.ArgumentParser(prog="overnight", description=__doc__.split("\n")[0])
    ap.add_argument("--rehearse", action="store_true", help="the same on a few recordings, into <store>_rehearsal")
    ap.add_argument("--check", action="store_true", help="only the checks")
    ap.add_argument("--export", action="store_true", help="only redo compact and export of the finished store")
    ap.add_argument("--status", action="store_true", help="print the status line and stop")
    a = ap.parse_args(argv)
    s = settings_from_env(a.rehearse)
    if a.status:
        if s.runs and (found := RF.runs_of(RF.places(s.store, s.base).runs or s.store)):
            s.work = str(found[0][1])
        f = Path(s.work) / "status.txt"
        print(f.read_text(encoding="utf-8").strip() if f.is_file() else "no status yet")
        return 0
    if not a.export:
        use_tuning(s)
    own = bool(s.runs and s.store and not s.rehearse)
    if own and s.base and Path(s.base).resolve() == (Path(s.store) / RF.FACTS).resolve():
        s.base = ""  # the facts this results folder has itself
    if why := place_problem(s):
        print("CHECK FAILED: " + why, flush=True)
        return 2
    try:
        n = None if own and RF.places(s.store, s.base).runs else Night(s)
    except RF.FolderProblem as exc:
        print(f"CHECK FAILED: {exc}", flush=True)
        return 2

    def track(now: Night) -> None:
        nonlocal n
        n = now

    def handler(signum: int, _frame: Any) -> None:
        STOP.set()  # ``run_proc`` sees it within a moment and ends its child; not here: a second signal would interrupt that

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
    rc = run_guarded(s, a, own, lambda: n, track)
    if n is not None and not a.check and not a.export:
        say_closing(n, rc)
    return rc


def run_guarded(s: Settings, a: argparse.Namespace, own: bool, now: Callable[[], Night | None], track: Callable[[Night], None]) -> int:
    """The run; what it raises becomes a line of the log and an exit code. ``now``: the night as it is, ``track`` notes a new one."""
    n = now()
    try:
        if own:
            return own_folder(s, a, track)
        assert n is not None
        return main_run(n, a)
    except RF.FolderProblem as exc:
        show(f"CHECK FAILED: {exc}")
        return 2
    except CheckpointChanged as exc:
        n = now()
        assert n is not None
        STOP.set()  # also ends a build of the scene facts beside it; the next start goes on with it
        if n.facts_thread is not None:
            n.facts_thread.join(timeout=60)
        n.say(str(exc), warn=True)
        n.status("stopped: the checkpoint file was replaced")
        n.save()
        write_summary(n, {}, ended=False)
        return 1
    except Exception as exc:  # the night never ends with a traceback that hides what was done
        n = now()
        if n is None or n.temporary:
            show(f"CHECK FAILED: unexpected error: {type(exc).__name__}: {exc}; nothing was evaluated")
            return 3
        n.say(f"unexpected error: {type(exc).__name__}: {exc}; finished work is kept, run again to continue", warn=True)
        n.save()
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
