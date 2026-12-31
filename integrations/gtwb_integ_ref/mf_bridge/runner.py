"""The download job of the Model Forensic bridge (decision 0010): ``<mf> download <run> --profile <p> --yes`` as a separate process.

Only this one sub-command is ever run, with an argument list (never a shell), cwd = the MF folder, stdin closed and the environment passed
through (so the user's Azure login works; its values are never logged or returned). Output is read line by line, secrets are masked, the kept
log is capped, a time limit and cancel stop the whole process tree. One download runs at a time (MF's own workers already parallelise the files).
MF prints no progress while it downloads: the job reports the step, the elapsed time and the log; its summary line and exit code decide the
result, and the files are checked in MF's cache afterwards.

No download outlives the backend: ``Runner.shutdown`` (an atexit hook of the extension) kills the running process tree, and a pid file in the
workspace (never in MF) lets the next backend find a download that a killed backend left behind, refuse a new one until it ends and kill it on request.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from . import export as X
from . import runs as R
from . import search as SR
from .discovery import Bridge
from .mask import mask, secret_values

MAX_LINE = 600
MAX_LOG_BYTES = 1_000_000
KEEP_LINES = 400
KEEP_JOBS = 32
TAIL_DEFAULT = 120
KILL_GRACE_S = 5.0
POLL_S = 0.25
FINAL = ("done", "failed", "cancelled", "timeout")
PID_FILE = "active_download.json"
DOCTOR_STEPS = ("doctor", "doctor_live")      # job steps that run ``mf doctor [--live]`` instead of a download
DOCTOR_TIMEOUT_S = 600
PLAN_STEP = "plan"                            # job step that runs ``mf download RUN --profile P --plan`` (lists files and bytes, downloads nothing)
PLAN_TIMEOUT_S = 300
LIST_STEP = "list"                            # ``mf download RUN --list --json``: the run's remote files (nothing is downloaded)
PATHS_STEP = "paths"                          # ``mf download RUN --path P ... --yes``: exactly these files, taken from the last list of that run
SYNC_STEP = "sync"                            # ``mf sync``: fill Model Forensic's run index from Azure ML (the run search reads it)
SYNC_TIMEOUT_S = 1800
EXPORT_STEP = "export"                        # no process: a checkpoint of the download folder is linked / copied into the checkpoint folder (export.py)
LIST_TIMEOUT_S = 600
MAX_PATHS = 50
MAX_PATH_LEN = 512
MAX_LISTED = 5000                             # files kept of one list (MF caps its answer at the same number)
MAX_CAPTURE = 8_000_000
KEEP_LISTINGS = 8
TEST_TIMEOUT_S = 30
TEST_OUTPUT_MAX = 6000
MAX_JSON_LINE = 2_000_000                     # MF's ``--json`` result is one line; longer is not read as JSON

_SUMMARY = re.compile(r"(\d+) files \((\d+) already cached, (\d+) failed\)")
_FOLDER = re.compile(r"^run folder:\s*(.+?)(?:\s{2,}\(.*)?$")
# ``mf download --plan`` prints "  <profile>  <n> files  <x> MB[ (+k unknown size)]  cached <c>" per profile (cli/runs.py)
_PLAN_LINE = re.compile(r"^(\S+)\s+(\d+) files\s+([\d.]+) MB(?: \(\+(\d+) unknown size\))?\s+cached (\d+)\s*$")
_MF_ERROR = re.compile(r"^error \[([\w.-]+)\]: (.*)$")

__all__ = ["Busy", "Job", "Runner", "child_env", "kill_pid", "kill_tree", "mask", "pid_alive", "process_identity", "run_once", "secret_values"]


class Busy(ValueError):
    """A download is already running (a conflict, 409)."""


def child_env(folder: str = "") -> dict[str, str]:
    """The environment of the process: ours (the Azure login lives in it or in the user's az / MF config), plus quiet-output settings and, when
    ``folder`` is a Model Forensic folder, its source first on PYTHONPATH: the code of that folder runs, whichever environment supplies the python
    (one may hold an older install, or none). The standard traceback keeps a crash from printing local variables (which could hold secrets)."""
    env = dict(os.environ)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1", "TERM": "dumb",
                "_TYPER_STANDARD_TRACEBACK": "1"})
    source = os.path.join(folder, "backend", "src")
    if folder and os.path.isdir(os.path.join(source, "model_forensic")):
        env["PYTHONPATH"] = os.pathsep.join(x for x in (source, env.get("PYTHONPATH", "")) if x)
    return env


def _popen(argv: list[str], cwd: str) -> subprocess.Popen:
    """The one place a process is started: argument list, no shell, stdin closed, output merged, its own session / process group (killable as a tree)."""
    kw: dict[str, Any] = {"start_new_session": True} if sys.platform != "win32" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return subprocess.Popen(argv, cwd=cwd, env=child_env(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, shell=False, **kw)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":      # os.kill(pid, 0) would terminate the process there
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"], capture_output=True, text=True, timeout=15, check=False).stdout
        except (OSError, subprocess.SubprocessError):
            return False
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                             # ended, but its parent has not collected it yet: a zombie runs nothing
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            return fh.read().rpartition(")")[2].split()[0] != "Z"
    except (OSError, IndexError):    # no /proc (macOS), or gone just now: the next check tells
        return True


def kill_pid(pid: int) -> None:
    """Stop a process and its children (TERM, then KILL after a grace period; ``taskkill /T`` on Windows). The download process is its own
    session / process-group leader, so the group id is its pid."""
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=15, check=False)
        else:
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            except OSError:
                os.kill(pid, signal.SIGTERM)
            t = time.monotonic()
            while time.monotonic() - t < KILL_GRACE_S and pid_alive(pid):
                time.sleep(0.1)
            if pid_alive(pid):
                with contextlib.suppress(OSError):
                    os.killpg(pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass


def kill_tree(proc: subprocess.Popen) -> None:
    kill_pid(proc.pid)
    try:
        proc.wait(timeout=KILL_GRACE_S + 5)
    except subprocess.TimeoutExpired:
        proc.kill()


def process_identity(pid: int) -> str | None:
    """A value that identifies one *instance* of a process (its start time), so a reused pid is told apart from the process we started; None
    when it cannot be read. Linux: /proc/<pid>/stat field 22; Windows: the creation time (GetProcessTimes); macOS / BSD: ``ps -o lstart``."""
    if pid <= 0:
        return None
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            h = k32.OpenProcess(0x1000, False, pid)         # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return None
            try:
                t = [wintypes.FILETIME() for _ in range(4)]
                if not k32.GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
                    return None
                return f"win:{(t[0].dwHighDateTime << 32) | t[0].dwLowDateTime}"
            finally:
                k32.CloseHandle(h)
        if os.path.isdir("/proc/self"):
            with open(f"/proc/{pid}/stat", "rb") as fh:
                rest = fh.read().decode("utf-8", "replace").rsplit(")", 1)[1].split()
            return f"proc:{rest[19]}"                          # field 22 = starttime (fields 1-2 are pid and comm)
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=10, check=False).stdout.strip()
        return f"ps:{out}" if out else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError, AttributeError):
        return None


class Job:
    def __init__(self, run: str, profile: str, steps: tuple[str, ...], timeout_s: int) -> None:
        self.id = "mf-" + uuid.uuid4().hex[:10]
        self.run, self.profile, self.steps, self.timeout_s = run, profile, steps, timeout_s
        self.state = "queued"
        self.step = 0
        self.t_start = time.time()
        self.t_end: float | None = None
        self.exit_code: int | None = None
        self.error = ""
        self.summary: dict[str, int] = {}
        self.run_folder = ""
        self.result: dict | None = None
        self.lines: deque[str] = deque(maxlen=KEEP_LINES)
        self.line_total = 0
        self.log_bytes = 0
        self.truncated = False
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.mf_error = ""
        self.proc: subprocess.Popen | None = None
        self.paths: list[str] = []                         # PATHS_STEP: the ``<run>::<path>`` addresses (already checked against the listing)
        self.capture: list[str] | None = None              # LIST_STEP: the raw output (the JSON answer is one long line, longer than the kept log)
        self.capture_bytes = 0
        self.export: dict[str, Any] | None = None          # EXPORT_STEP: {src, folder, name, on_conflict}
        self.plan_rows: list[dict[str, Any]] | None = None  # PLAN_STEP: the rows of ``--plan --json`` (None = read the text)
        self.json_result = False                            # MF answered with its ``--json`` result (the text summary is then not used)

    @property
    def finished(self) -> bool:
        return self.state in FINAL

    def add_line(self, raw: str, secrets: list[str] | None = None) -> None:
        text = mask(raw.strip(), secrets)[:MAX_LINE]      # mask the whole line first, then shorten it
        if not text:
            return
        with self.lock:
            m = None if self.json_result else _SUMMARY.search(text)
            if m:
                for k, v in zip(("files", "cached", "failed"), m.groups(), strict=True):
                    self.summary[k] = self.summary.get(k, 0) + int(v)
            f = None if self.json_result else _FOLDER.match(text)
            if f:
                self.run_folder = f.group(1)
            e = _MF_ERROR.match(text)
            if e:
                self.mf_error = f"{e.group(2)} [{e.group(1)}]"
            self.line_total += 1
            n = len(text.encode("utf-8")) + 1
            if self.log_bytes + n > MAX_LOG_BYTES:
                self.truncated = True
                return
            self.log_bytes += n
            self.lines.append(text)

    def take_json(self, raw: str, secrets: list[str] | None = None) -> bool:
        """MF's ``--json`` result (``mf download ... --json``, ``--plan --json``): one JSON object on one line. True = it was one and is taken
        (the log gets the same short lines the text output had); False = not a result, the caller logs the line as text. Never trusts the shape."""
        try:
            doc = json.loads(raw)
        except ValueError:
            return False
        if not isinstance(doc, dict):
            return False
        if isinstance(doc.get("plan"), list):
            rows = []
            for r in doc["plan"][:64]:
                if isinstance(r, dict) and isinstance(r.get("profile"), str) and r["profile"] and not r["profile"].startswith("-"):
                    rows.append({"profile": r["profile"][:64], **{k: _count(r.get(k)) for k in ("files", "bytes", "unknown_size", "cached")}})
            with self.lock:
                self.plan_rows = rows
            for r in rows:
                self.add_line(f"{r['profile']}: {r['files']} files, {int(r['bytes']) / 1e6:.1f} MB, cached {r['cached']}", secrets)
            return True
        if isinstance(doc.get("run_folder"), str) and isinstance(doc.get("files"), int):
            with self.lock:
                for k in ("files", "cached", "failed"):
                    self.summary[k] = self.summary.get(k, 0) + _count(doc.get(k))
                self.run_folder = doc["run_folder"][:4096]
                self.json_result = True
            c = {k: _count(doc.get(k)) for k in ("files", "cached", "failed")}
            self.add_line(f"{c['files']} files ({c['cached']} already cached, {c['failed']} failed) in {doc['run_folder']}", secrets)
            fails = doc.get("failures") if isinstance(doc.get("failures"), list) else []
            for f in fails[:20]:
                if isinstance(f, dict):
                    self.add_line(f"failed: {str(f.get('path', ''))[:300]}: {str(f.get('error', ''))[:300]}", secrets)
            return True
        return False

    def public(self, tail: int = TAIL_DEFAULT) -> dict[str, Any]:
        with self.lock:
            end = self.t_end if self.t_end is not None else time.time()
            return {"id": self.id, "run": self.run, "profile": self.profile, "steps": list(self.steps), "step": self.step, "state": self.state,
                    "finished": self.finished, "elapsed_s": round(end - self.t_start, 1), "timeout_s": self.timeout_s,
                    "exit_code": self.exit_code, "error": self.error, "paths": list(self.paths), "summary": dict(self.summary), "result": self.result,
                    "log": list(self.lines)[-max(0, tail):], "log_total": self.line_total, "log_truncated": self.truncated,
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.t_start))}


class Runner:
    """Starts and tracks the download jobs of one server. ``state_dir`` (inside the workspace) holds the pid file; None = no pid file."""

    def __init__(self, state_dir: str | None = None) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self.state_dir = state_dir
        self._unverified: dict | None = None
        self._testing = False                      # a "Test" (``run_once``) is running: it takes the same single slot as a job
        self._test_proc: subprocess.Popen | None = None
        self._search_lock = threading.Lock()       # one run search at a time; it does not take the job slot (a search during a download is fine)
        self._search_proc: subprocess.Popen | None = None
        self._listings: dict[str, dict] = {}       # run id -> {"files": [...], "refs": set, "total", "truncated"}: what "Download selected" may ask for
        self._caps: dict[str, tuple[str, bool]] = {}   # program -> (its identity, does its ``download`` take --list / --path): forgotten when the file changes
        self.last_folder = ""                      # the artifacts folder MF last reported writing to (<it>/runs/<workspace>/<run>)

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def snapshot(self) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.t_start, reverse=True)
        return [j.public(0) for j in jobs]

    def running(self) -> list[Job]:
        with self._lock:
            return [j for j in self._jobs.values() if not j.finished]

    # ------------------------------------------------------------------ the pid file (downloads of a backend that was killed)
    def _pid_path(self) -> str | None:
        return os.path.join(self.state_dir, PID_FILE) if self.state_dir else None

    def _write_pid(self, job: Job, pid: int) -> None:
        p = self._pid_path()
        if p is None:
            return
        with contextlib.suppress(OSError):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = f"{p}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"pid": pid, "run": job.run, "kind": job_kind(job), "job": job.id, "server_pid": os.getpid(), "started": time.time(), "identity": process_identity(pid)}, fh)
            os.replace(tmp, p)

    def _clear_pid(self) -> None:
        p = self._pid_path()
        if p:
            with contextlib.suppress(OSError):
                os.remove(p)

    def orphan(self) -> dict | None:
        """A download process of an earlier backend that is still alive and verified to be that process (same start time as recorded):
        ``{pid, run, started}``, else None. A reused pid (different start time) or a dead one is dropped silently. A live pid whose identity
        cannot be verified is neither reported as ours nor ever killed: the file is removed and ``unverified`` says to check it by hand."""
        p = self._pid_path()
        if p is None:
            return None
        try:
            with open(p, encoding="utf-8") as fh:
                rec = json.load(fh)
            pid, run, kind = int(rec["pid"]), str(rec.get("run", "")), str(rec.get("kind") or "download")
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if rec.get("server_pid") == os.getpid() and self.running():
            return None                                    # ours, tracked as a job
        if not pid_alive(pid):
            self._clear_pid()
            return None
        want, now = rec.get("identity"), process_identity(pid)
        if want and now and want == now:
            return {"pid": pid, "run": run, "kind": kind, "started": rec.get("started")}
        if want and now:                                   # a different process has the pid now
            self._clear_pid()
            return None
        self._unverified = {"pid": pid, "run": run, "kind": kind}        # cannot tell: do not block, do not kill
        self._clear_pid()
        return None

    @property
    def unverified(self) -> dict | None:
        """A process that may be a download of an earlier backend but could not be verified (see ``orphan``), while it is still alive."""
        u = self._unverified
        if u and not pid_alive(u["pid"]):
            self._unverified = u = None
        return u

    def kill_orphan(self) -> dict:
        rec = self.orphan()
        if rec is None:
            raise LookupError("no download of an earlier backend is running")
        kill_pid(rec["pid"])
        t = time.monotonic()
        while pid_alive(rec["pid"]) and time.monotonic() - t < KILL_GRACE_S + 5:
            time.sleep(0.1)
        if pid_alive(rec["pid"]):
            raise RuntimeError(f"process {rec['pid']} is still running; stop it by hand")
        self._clear_pid()
        return {"killed": rec}

    # ------------------------------------------------------------------ start / cancel / shutdown
    def start(self, bridge: Bridge, run: str, profile: str) -> Job:
        """Validate and start a download. Raises ValueError (a bad request) or Busy."""
        run = R.validate_run_id(run)
        if profile not in R.PROFILES:
            raise ValueError(f"profile: one of {', '.join(R.PROFILES)}")
        if not bridge.runnable or bridge.argv is None:
            raise ValueError(bridge.reason or "Model Forensic cannot be started")
        orphan = self.orphan()
        if orphan:
            raise Busy(f"{orphan_text(orphan)} from an earlier backend is still running: wait for it or kill it first")
        job = Job(run, profile, R.PROFILES[profile], bridge.timeout_s)
        with self._lock:
            running = [j for j in self._jobs.values() if not j.finished]
            if running:
                raise Busy(f"a download is already running ({running[0].run}, job {running[0].id}): wait for it or cancel it")
            if self._testing:
                raise Busy("a program test is running: wait a few seconds")
            self._jobs[job.id] = job
            for old in [j for j in sorted(self._jobs.values(), key=lambda x: x.t_start) if j.finished][:-KEEP_JOBS]:
                del self._jobs[old.id]
        threading.Thread(target=self._run, args=(job, bridge), name=f"mf-{job.id}", daemon=True).start()
        return job

    def start_doctor(self, bridge: Bridge, live: bool = True) -> Job:
        """``mf doctor [--live]`` as a job (log in the tab; ``--live`` calls Azure: it checks the sign-in). Same single slot as a download."""
        if not bridge.runnable or bridge.argv is None:
            raise ValueError(bridge.reason or "Model Forensic cannot be started")
        orphan = self.orphan()
        if orphan:
            raise Busy(f"{orphan_text(orphan)} from an earlier backend is still running, so no other program is started: "
                       "wait for it to end or press \"Kill it\" in the status card")
        job = Job("doctor", "doctor_live" if live else "doctor", ("doctor_live" if live else "doctor",), min(bridge.timeout_s, DOCTOR_TIMEOUT_S))
        with self._lock:
            running = [j for j in self._jobs.values() if not j.finished]
            if running:
                raise Busy(f"a job is already running ({running[0].run}, job {running[0].id}): wait for it or cancel it")
            if self._testing:
                raise Busy("a program test is running: wait a few seconds")
            self._jobs[job.id] = job
            for old in [j for j in sorted(self._jobs.values(), key=lambda x: x.t_start) if j.finished][:-KEEP_JOBS]:
                del self._jobs[old.id]
        threading.Thread(target=self._run, args=(job, bridge), name=f"mf-{job.id}", daemon=True).start()
        return job

    def start_plan(self, bridge: Bridge, run: str, profile: str) -> Job:
        """``mf download RUN --profile P --plan`` as a short job: what each profile would fetch (files, bytes), nothing is downloaded. Same single slot."""
        run = R.validate_run_id(run)
        if profile not in R.PROFILES:
            raise ValueError(f"profile: one of {', '.join(R.PROFILES)}")
        if not bridge.runnable or bridge.argv is None:
            raise ValueError(bridge.reason or "Model Forensic cannot be started")
        orphan = self.orphan()
        if orphan:
            raise Busy(f"{orphan_text(orphan)} from an earlier backend is still running, so no other program is started: "
                       "wait for it to end or press \"Kill it\" in the status card")
        job = Job(run, profile, (PLAN_STEP,), min(bridge.timeout_s, PLAN_TIMEOUT_S))
        with self._lock:
            running = [j for j in self._jobs.values() if not j.finished]
            if running:
                raise Busy(f"a job is already running ({running[0].run}, job {running[0].id}): wait for it or cancel it")
            if self._testing:
                raise Busy("a program test is running: wait a few seconds")
            self._jobs[job.id] = job
            for old in [j for j in sorted(self._jobs.values(), key=lambda x: x.t_start) if j.finished][:-KEEP_JOBS]:
                del self._jobs[old.id]
        threading.Thread(target=self._run, args=(job, bridge), name=f"mf-{job.id}", daemon=True).start()
        return job

    # ------------------------------------------------------------------ single files: list, then download the chosen ones
    def _launch(self, bridge: Bridge, job: Job) -> Job:
        orphan = self.orphan()
        if orphan:
            raise Busy(f"{orphan_text(orphan)} from an earlier backend is still running, so no other program is started: "
                       "wait for it to end or press \"Kill it\" in the status card")
        with self._lock:
            running = [j for j in self._jobs.values() if not j.finished]
            if running:
                raise Busy(f"a job is already running ({running[0].run}, job {running[0].id}): wait for it or cancel it")
            if self._testing:
                raise Busy("a program test is running: wait a few seconds")
            self._jobs[job.id] = job
            for old in [j for j in sorted(self._jobs.values(), key=lambda x: x.t_start) if j.finished][:-KEEP_JOBS]:
                del self._jobs[old.id]
        threading.Thread(target=self._run, args=(job, bridge), name=f"mf-{job.id}", daemon=True).start()
        return job

    def start_sync(self, bridge: Bridge) -> Job:
        """``mf sync`` as a job: Model Forensic indexes the runs of its configured Azure ML workspaces (the run search reads that index)."""
        if not bridge.runnable or bridge.argv is None:
            raise ValueError(bridge.reason or "Model Forensic cannot be started")
        return self._launch(bridge, Job("index", SYNC_STEP, (SYNC_STEP,), min(bridge.timeout_s, SYNC_TIMEOUT_S)))

    def search(self, bridge: Bridge, query: Any, limit: Any = None) -> dict[str, Any]:
        """Run ``mf search`` and return ``{runs, query, elapsed_s}``. Busy while another search runs; ValueError on a bad query or answer."""
        q, n = SR.check_query(query), SR.check_limit(limit)
        if not bridge.runnable or bridge.argv is None:
            raise ValueError(bridge.reason or "Model Forensic cannot be started")
        if not self._search_lock.acquire(blocking=False):
            raise Busy("a run search is already running: wait a moment")
        t0 = time.monotonic()
        try:
            try:
                proc = _popen(SR.argv_for(bridge.argv, q, n), bridge.path)
            except OSError as e:
                raise ValueError(f"could not start Model Forensic: {e.strerror or type(e).__name__}") from None
            self._search_proc = proc
            try:
                out, _ = proc.communicate(timeout=SR.SEARCH_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                kill_tree(proc)
                with contextlib.suppress(Exception):
                    proc.communicate(timeout=5)
                raise ValueError(f"the run search took longer than {SR.SEARCH_TIMEOUT_S} s") from None
            finally:
                self._search_proc = None
            text = (out or b"")[:SR.MAX_OUTPUT].decode("utf-8", errors="replace")
            if proc.returncode != 0:
                lines = [mask(x.strip())[:MAX_LINE] for x in text.splitlines() if x.strip()]
                err = next((f"{m.group(2)} [{m.group(1)}]" for x in lines if (m := _MF_ERROR.match(x))), "")
                raise ValueError(err or f"Model Forensic's search exited with code {proc.returncode}: {' / '.join(lines[-3:])[:600]}")
            return {"runs": SR.parse(text), "query": q, "limit": n, "elapsed_s": round(time.monotonic() - t0, 2)}
        finally:
            self._search_lock.release()

    def start_list(self, bridge: Bridge, run: str) -> Job:
        """``mf download RUN --list --json`` as a short job: the run's remote files, kept here for ``start_paths``. Nothing is downloaded."""
        run = R.validate_run_id(run)
        if not bridge.runnable or bridge.argv is None:
            raise ValueError(bridge.reason or "Model Forensic cannot be started")
        if self.single_file_support(bridge.argv[0]) is False:
            raise ValueError(NO_SINGLE_FILE)
        job = Job(run, LIST_STEP, (LIST_STEP,), min(bridge.timeout_s, LIST_TIMEOUT_S))
        job.capture = []
        return self._launch(bridge, job)

    def start_paths(self, bridge: Bridge, run: str, paths: Any) -> Job:
        """``mf download RUN --path P ... --yes``: only addresses that the last list of this run contained (at most MAX_PATHS)."""
        run = R.validate_run_id(run)
        if not bridge.runnable or bridge.argv is None:
            raise ValueError(bridge.reason or "Model Forensic cannot be started")
        if self.single_file_support(bridge.argv[0]) is False:
            raise ValueError(NO_SINGLE_FILE)
        job = Job(run, PATHS_STEP, (PATHS_STEP,), bridge.timeout_s)
        job.paths = self.check_paths(run, paths)
        return self._launch(bridge, job)

    def start_export(self, bridge: Bridge, run: str, src: str, folder: str, name: str, on_conflict: str, root: str | None = None) -> Job:
        """Place ``src`` (a checkpoint the caller proved to be inside the download folder) in ``folder`` as ``name``. Same single slot, cancellable;
        it starts no program. ``result.export`` says what happened (``placed`` / ``same`` / ``clash``)."""
        run = R.validate_run_id(run)
        if on_conflict not in X.ON_CONFLICT:
            raise ValueError(f"on_conflict: one of {', '.join(X.ON_CONFLICT)}")
        job = Job(run, EXPORT_STEP, (EXPORT_STEP,), bridge.timeout_s)
        job.export = {"src": src, "folder": folder, "name": name, "on_conflict": on_conflict, "root": root}
        return self._launch(bridge, job)

    def _export(self, job: Job) -> str:
        req = job.export or {}
        marks = {"next": 10}

        def progress(done: int, total: int) -> None:
            pct = 100 * done // max(1, total)
            if pct >= marks["next"]:
                marks["next"] = pct + 10
                job.add_line(f"copied {done / 1e6:.0f} of {total / 1e6:.0f} MB")

        try:
            res = X.place(req["src"], req["folder"], req["name"], req["on_conflict"], progress, job.cancel.is_set, req.get("root"))
        except X.Cancelled:
            job.error = "cancelled"
            return "cancelled"
        except (OSError, ValueError) as e:
            job.error = f"could not place the checkpoint: {e.strerror if isinstance(e, OSError) and e.strerror else e}"
            return "failed"
        job.result = {"export": res}
        job.add_line({"placed": f"placed {res.get('name')} ({res.get('how')})", "same": f"{res.get('name')} is already there", "clash": f"{res.get('name')} exists and differs"}[res["state"]])
        return "done"

    def check_paths(self, run: str, paths: Any) -> list[str]:
        """The addresses to download: a non-empty list of at most MAX_PATHS distinct texts (each at most MAX_PATH_LEN characters, no control
        characters, none starting with ``-``), every one of them in the last list of ``run``. ValueError otherwise."""
        if not isinstance(paths, list) or not paths:
            raise ValueError("paths: a list of the files to download")
        if len(paths) > MAX_PATHS:
            raise ValueError(f"paths: at most {MAX_PATHS} files at once")
        out: list[str] = []
        for p in paths:
            if not isinstance(p, str) or not p or len(p) > MAX_PATH_LEN or p.startswith("-") or any(ord(c) < 32 or ord(c) == 127 for c in p):
                raise ValueError("paths: each is text of at most 512 characters, without control characters, not starting with '-'")
            if p not in out:
                out.append(p)
        with self._lock:
            lst = self._listings.pop(run, None)
            if lst is not None:
                self._listings[run] = lst                   # used: the newest again (LRU)
        if lst is None:
            raise ValueError(f"list the files of {run} first (Choose files): only files from that list can be downloaded")
        bad = [p for p in out if p not in lst["refs"]]
        if bad:
            raise ValueError(f"not in the list of {run}: {bad[0][:120]}")
        return out

    def listing(self, run: str) -> dict | None:
        """The last list of ``run`` as ``{run, files, total, truncated}`` (the files as MF reported them, trimmed to known fields), or None."""
        with self._lock:
            lst = self._listings.get(run)
        return None if lst is None else {"run": run, "files": lst["files"], "total": lst["total"], "truncated": lst["truncated"]}

    def single_file_support(self, program: str) -> bool | None:
        """True / False once known for this program (the Test button's ``download --help``, or a list that failed with "No such option"), else None."""
        got = self._caps.get(program)
        if got is None:
            return None
        if got[0] != _program_id(program):                  # replaced / updated since: ask again
            self._caps.pop(program, None)
            return None
        return got[1]

    def set_single_file_support(self, program: str, ok: bool) -> None:
        self._caps[program] = (_program_id(program), ok)

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if job is not None and not job.finished:
            job.cancel.set()
        return job

    def begin_test(self) -> None:
        """Take the single slot for a Test: refused while a job or another test runs."""
        with self._lock:
            if self._testing or any(not j.finished for j in self._jobs.values()):
                raise Busy("a download, doctor run or test is already running: wait for it")
            self._testing = True

    def end_test(self) -> None:
        with self._lock:
            self._testing = False
            self._test_proc = None

    def cancel_all(self) -> int:
        """Ask every unfinished job to stop (its thread kills the process within a fraction of a second)."""
        jobs = self.running()
        for j in jobs:
            j.cancel.set()
        return len(jobs)

    def shutdown(self) -> None:
        """At backend exit: no download process outlives the backend."""
        for j in self.running():
            j.cancel.set()
            proc = j.proc
            if proc is not None and proc.poll() is None:
                kill_tree(proc)
        for t in (self._test_proc, self._search_proc):
            if t is not None and t.poll() is None:
                kill_tree(t)
        self._clear_pid()

    # ------------------------------------------------------------------ the thread
    def _run(self, job: Job, bridge: Bridge) -> None:
        deadline = time.monotonic() + job.timeout_s
        try:
            job.state = "running"
            outcome = "done"
            for i, profile in enumerate(job.steps, 1):
                job.step = i
                outcome = self._step(job, bridge, profile, deadline)
                if outcome != "done":
                    break
            if outcome == "done" and job.steps[0] == EXPORT_STEP:
                job.state = "done"
            elif outcome == "done" and job.steps[0] == LIST_STEP:
                self._finish_list(job, bridge)
            elif outcome == "done" and job.steps[0] == PLAN_STEP:
                job.result = {"plan": job.plan_rows if job.plan_rows is not None else parse_plan(list(job.lines))}
                job.state = "done"
            elif outcome == "done" and job.steps[0] in (*DOCTOR_STEPS, SYNC_STEP):
                job.state = "done"
            elif outcome == "done":
                self._verify(job, bridge)
            else:
                job.state = outcome
            if outcome == "failed" and bridge.argv and any("No such option" in x for x in job.lines) and job.steps[0] in (LIST_STEP, PATHS_STEP):
                self.set_single_file_support(bridge.argv[0], False)
                job.error = NO_SINGLE_FILE
        except Exception as e:      # a bug here must end the job, never the server
            job.error = f"internal error: {type(e).__name__}: {e!s:.200}"
            job.state = "failed"
        finally:
            job.t_end = time.time()
            self._note_folder(job)

    def _note_folder(self, job: Job) -> None:
        p = Path(job.run_folder) if job.run_folder else None
        if p is not None and len(p.parts) >= 4 and p.parent.parent.name == "runs":
            self.last_folder = str(p.parent.parent.parent)

    def _finish_list(self, job: Job, bridge: Bridge) -> None:
        """Parse the JSON answer of ``--list --json`` (the last line that starts with ``{``), keep it for the next download, never trust its shape."""
        text = "".join(job.capture or [])
        job.capture = None                          # the raw answer can be megabytes: nothing keeps it after this parse
        doc: Any = None
        for ln in reversed(text.splitlines()):
            if ln.startswith("{"):
                try:
                    doc = json.loads(ln)
                except ValueError:
                    doc = None
                break
        files = doc.get("files") if isinstance(doc, dict) else None
        repeated = 0
        if not isinstance(files, list):
            job.error = "Model Forensic's file list could not be read (see the log): is this Model Forensic new enough for \"download --list\"?"
            job.state = "failed"
            return
        by_ref: dict[str, dict] = {}                # one entry per address: MF joins two listings of a stage, and a file can be in both (once without its size)
        for f in files[:MAX_LISTED]:
            if not isinstance(f, dict):
                continue
            path, ref = f.get("path"), f.get("ref")
            if not (isinstance(path, str) and isinstance(ref, str) and path and 0 < len(ref) <= MAX_PATH_LEN and not ref.startswith("-")
                    and not any(ord(c) < 32 or ord(c) == 127 for c in ref + path)):
                continue
            size = f.get("size")
            row = {"path": path[:1024], "ref": ref, "stage": f.get("stage") if isinstance(f.get("stage"), str) else "",
                         "size": size if isinstance(size, int) and not isinstance(size, bool) and size >= 0 else None,
                         "kind": f.get("kind") if isinstance(f.get("kind"), str) else "other", "cached": f.get("cached") is True}
            seen = by_ref.setdefault(ref, row)
            if seen is not row:
                repeated += 1
                seen["size"] = row["size"] if seen["size"] is None else seen["size"]
                seen["cached"] = seen["cached"] or row["cached"]
        kept = list(by_ref.values())
        total = max(len(kept), doc["total"] - repeated) if isinstance(doc.get("total"), int) else len(kept)
        truncated = bool(doc.get("truncated")) or len(files) > MAX_LISTED
        with self._lock:
            self._listings[job.run] = {"files": kept, "refs": {f["ref"] for f in kept}, "total": total, "truncated": truncated}
            for old in list(self._listings)[:-KEEP_LISTINGS]:
                del self._listings[old]
        if bridge.argv:
            self.set_single_file_support(bridge.argv[0], True)
        job.result = {"listed": len(kept), "total": total, "truncated": truncated}
        job.state = "done"

    def _json_flag(self, bridge: Bridge) -> list[str]:
        """``--json`` when this MF is known to have it (``--json`` came with ``--list`` / ``--path``); an MF from before that would refuse it.
        An MF that has ``--json`` only for ``--list`` ignores it here and prints text, which is still read (the text fallback)."""
        return ["--json"] if bridge.argv and self.single_file_support(bridge.argv[0]) is True else []

    def _step(self, job: Job, bridge: Bridge, profile: str, deadline: float) -> str:
        """One ``download`` process. Returns done | failed | cancelled | timeout (job.error says why)."""
        if profile == EXPORT_STEP:
            return self._export(job)
        assert bridge.argv is not None
        if profile == SYNC_STEP:
            argv = [*bridge.argv, "sync"]
        elif profile in DOCTOR_STEPS:
            argv = [*bridge.argv, "doctor", *(["--live"] if profile == "doctor_live" else [])]
        elif profile == PLAN_STEP:
            argv = [*bridge.argv, "download", job.run, "--profile", R.PROFILES[job.profile][0], "--plan", *self._json_flag(bridge)]
        elif profile == LIST_STEP:
            argv = [*bridge.argv, "download", job.run, "--list", "--json"]
        elif profile == PATHS_STEP:
            argv = [*bridge.argv, "download", job.run, *_path_args(job.paths), "--yes", "--json"]
        else:
            argv = [*bridge.argv, "download", job.run, "--profile", profile, "--yes", *self._json_flag(bridge)]
        try:
            proc = _popen(argv, bridge.path)
        except OSError as e:
            job.error = f"could not start Model Forensic: {e.strerror or type(e).__name__}"
            return "failed"
        job.proc = proc
        self._write_pid(job, proc.pid)
        reader = threading.Thread(target=self._read, args=(job, proc), daemon=True)
        reader.start()
        verdict = ""
        try:
            while True:
                try:
                    rc = proc.wait(timeout=POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    if job.cancel.is_set():
                        verdict = "cancelled"
                    elif time.monotonic() > deadline:
                        verdict = "timeout"
                    if verdict:
                        kill_tree(proc)
                        rc = proc.wait()
                        break
            reader.join(timeout=10)
        finally:
            self._clear_pid()
            job.proc = None
        job.exit_code = rc
        if verdict == "timeout":
            job.error = f"stopped after the time limit of {job.timeout_s} s (setting mf.timeout_s)"
            return "timeout"
        if verdict == "cancelled":
            job.error = "cancelled"
            return "cancelled"
        if rc != 0:
            job.error = job.mf_error or f"Model Forensic exited with code {rc} (see the log)"
            return "failed"
        failed = job.summary.get("failed", 0)
        if failed:
            job.error = f"{failed} file(s) failed to download (see the log); run it again to retry them"
            return "failed"
        return "done"

    @staticmethod
    def _read(job: Job, proc: subprocess.Popen) -> None:
        stream = proc.stdout
        if stream is None:
            return
        secrets = secret_values()
        pending = b""                                   # a line that starts with "{" (MF's --json result) is read whole, up to MAX_JSON_LINE

        def take(data: bytes) -> None:
            text = data.decode("utf-8", errors="replace")
            if text.startswith("{") and job.capture is None and job.take_json(text.strip(), secrets):
                return
            for part in text.replace("\r", "\n").split("\n"):
                job.add_line(part, secrets)

        try:
            for raw in iter(lambda: stream.readline(4096), b""):
                if job.capture is not None and job.capture_bytes < MAX_CAPTURE:
                    job.capture_bytes += len(raw)
                    job.capture.append(raw.decode("utf-8", errors="replace"))
                if pending or raw.startswith(b"{"):
                    pending += raw
                    if not pending.endswith(b"\n") and len(pending) < MAX_JSON_LINE:
                        continue
                    raw, pending = pending, b""
                take(raw)
            if pending:
                take(pending)
        except (OSError, ValueError):
            pass

    @staticmethod
    def _verify(job: Job, bridge: Bridge) -> None:
        """Check the files in MF's cache: a zero exit code with nothing usable is a failure the user must see."""
        cache = bridge.cache_dir
        folder = job.run_folder
        if folder:
            p = Path(folder)
            # <artifacts>/runs/<workspace>/<run id>: the folder MF really used, when it is not where the bridge looks
            if len(p.parts) >= 4 and p.parent.parent.name == "runs" and R.contained(R.runs_root(cache), p) is None:
                where = str(p.parent.parent.parent)
                job.error = (f"Model Forensic wrote to {where}, but the download folder here is {cache}. "
                             + f"Use the button below to list that folder, or set mf.cache_dir to {where}")
                job.result = {"wrote_to": where}
                job.state = "failed"
                return
        key = job.run
        if folder and len(Path(folder).parts) >= 2 and ":" not in job.run:
            key = f"{Path(folder).parent.name}:{Path(folder).name}"
        try:
            res = R.resolve(cache, key)
        except (LookupError, ValueError) as e:
            job.error = f"the download finished but its files cannot be found: {e}"
            job.state = "failed"
            return
        job.result = res
        want_ckpt = "checkpoint_only" in job.steps or any(p.endswith(R.CKPT_SUFFIX) for p in job.paths)
        want_cfg = "configs" in job.steps or any(p.endswith(R.CONFIG_NAME) for p in job.paths)
        if want_ckpt and res["checkpoint"] is None:
            job.error = "the run has no checkpoint in Model Forensic's download (stage_output/checkpoints/*.ckpt): is the run finished and does it save one?"
            job.state = "failed"
        elif want_cfg and not res["configs"]:
            job.error = "the run has no composed_config.yaml in Model Forensic's download (summaries/*/composed_config.yaml)"
            job.state = "failed"
        else:
            job.state = "done"


def job_kind(job: Job) -> str:
    """``plan``, ``list``, ``doctor`` or ``download``: how an orphaned process is named to the user."""
    return "plan" if job.steps[0] == PLAN_STEP else "index update" if job.steps[0] == SYNC_STEP else "export" if job.steps[0] == EXPORT_STEP else "list" if job.steps[0] == LIST_STEP else "doctor" if job.steps[0] in DOCTOR_STEPS else "download"


def orphan_text(orphan: dict) -> str:
    return f"a {orphan.get('kind') or 'download'} of {orphan['run']!r} (process {orphan['pid']})"


NO_SINGLE_FILE = "This Model Forensic has no single-file download; update it (needs `mf download --path` and `--list`). Profiles keep working."


def _program_id(program: str) -> str:
    """``realpath|size|mtime_ns`` of the program file ('' when unreadable): a changed file is a different program."""
    try:
        real = os.path.realpath(program)
        st = os.stat(real)
    except OSError:
        return ""
    return f"{os.path.normcase(real)}|{st.st_size}|{st.st_mtime_ns}"


def _count(v: Any) -> int:
    """A count from MF's JSON: a non-negative int, else 0 (bools, floats, strings and negatives are not counts)."""
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


def _path_args(paths: list[str]) -> list[str]:
    return [x for p in paths for x in ("--path", p)]


def parse_plan(lines: list[str]) -> list[dict[str, Any]]:
    """The rows of ``mf download --plan``: ``{profile, files, bytes, unknown_size, cached}`` (bytes = MB shown by MF x 1e6, rounded)."""
    out = []
    for ln in lines:
        m = _PLAN_LINE.match(ln.strip())
        if m:
            out.append({"profile": m.group(1), "files": int(m.group(2)), "bytes": int(float(m.group(3)) * 1e6), "unknown_size": int(m.group(4) or 0),
                        "cached": int(m.group(5))})
    return out


def run_once(argv: list[str], cwd: str, timeout_s: float = TEST_TIMEOUT_S, runner: Runner | None = None) -> dict[str, Any]:
    """One short check (``<mf> --help``): argument list, no shell, stdin closed, output masked and capped, the process tree killed on the timeout.
    With a ``runner`` it takes the runner's single slot (Busy while a job runs) and is killed at shutdown like a download."""
    if runner is not None:
        runner.begin_test()
    try:
        return _once(argv, cwd, timeout_s, runner)
    finally:
        if runner is not None:
            runner.end_test()


def _once(argv: list[str], cwd: str, timeout_s: float, runner: Runner | None) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        proc = _popen(argv, cwd)
    except OSError as e:
        return {"ok": False, "exit_code": None, "timed_out": False, "elapsed_s": 0.0, "output": f"could not start: {e.strerror or type(e).__name__}"}
    if runner is not None:
        runner._test_proc = proc
    timed_out = False
    out: bytes | None = b""
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_tree(proc)
        with contextlib.suppress(Exception):
            out, _ = proc.communicate(timeout=5)
    text = mask((out or b"").decode("utf-8", errors="replace").replace("\r", "\n"))
    lines = [x.rstrip() for x in text.split("\n") if x.strip()]
    shown = "\n".join(lines)[:TEST_OUTPUT_MAX]
    return {"ok": proc.returncode == 0 and not timed_out, "exit_code": proc.returncode, "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - t0, 1), "output": shown}
