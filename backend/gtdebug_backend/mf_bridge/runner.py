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

from . import runs as R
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
TEST_TIMEOUT_S = 30
TEST_OUTPUT_MAX = 6000

_SUMMARY = re.compile(r"(\d+) files \((\d+) already cached, (\d+) failed\)")
_FOLDER = re.compile(r"^run folder:\s*(.+?)(?:\s{2,}\(.*)?$")
# ``mf download --plan`` prints "  <profile>  <n> files  <x> MB[ (+k unknown size)]  cached <c>" per profile (cli/runs.py)
_PLAN_LINE = re.compile(r"^(\S+)\s+(\d+) files\s+([\d.]+) MB(?: \(\+(\d+) unknown size\))?\s+cached (\d+)\s*$")
_MF_ERROR = re.compile(r"^error \[([\w.-]+)\]: (.*)$")

__all__ = ["Busy", "Job", "Runner", "child_env", "kill_pid", "kill_tree", "mask", "pid_alive", "process_identity", "run_once", "secret_values"]


class Busy(ValueError):
    """A download is already running (a conflict, 409)."""


def child_env() -> dict[str, str]:
    """The environment of the process: ours (the Azure login lives in it or in the user's az / MF config), plus quiet-output settings. The
    standard traceback keeps a crash from printing local variables (which could hold secrets)."""
    env = dict(os.environ)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1", "TERM": "dumb",
                "_TYPER_STANDARD_TRACEBACK": "1"})
    return env


def _popen(argv: list[str], cwd: str) -> subprocess.Popen:
    """The one place a process is started: argument list, no shell, stdin closed, output merged, its own session / process group (killable as a tree)."""
    kw: dict[str, Any] = {"start_new_session": True} if sys.platform != "win32" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return subprocess.Popen(argv, cwd=cwd, env=child_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, shell=False, **kw)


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

    @property
    def finished(self) -> bool:
        return self.state in FINAL

    def add_line(self, raw: str, secrets: list[str] | None = None) -> None:
        text = mask(raw.strip(), secrets)[:MAX_LINE]      # mask the whole line first, then shorten it
        if not text:
            return
        with self.lock:
            m = _SUMMARY.search(text)
            if m:
                for k, v in zip(("files", "cached", "failed"), m.groups(), strict=True):
                    self.summary[k] = self.summary.get(k, 0) + int(v)
            f = _FOLDER.match(text)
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

    def public(self, tail: int = TAIL_DEFAULT) -> dict[str, Any]:
        with self.lock:
            end = self.t_end if self.t_end is not None else time.time()
            return {"id": self.id, "run": self.run, "profile": self.profile, "steps": list(self.steps), "step": self.step, "state": self.state,
                    "finished": self.finished, "elapsed_s": round(end - self.t_start, 1), "timeout_s": self.timeout_s,
                    "exit_code": self.exit_code, "error": self.error, "summary": dict(self.summary), "result": self.result,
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
        t = self._test_proc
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
            if outcome == "done" and job.steps[0] == PLAN_STEP:
                job.result = {"plan": parse_plan(list(job.lines))}
                job.state = "done"
            elif outcome == "done" and job.steps[0] in DOCTOR_STEPS:
                job.state = "done"
            elif outcome == "done":
                self._verify(job, bridge)
            else:
                job.state = outcome
        except Exception as e:      # a bug here must end the job, never the server
            job.error = f"internal error: {type(e).__name__}: {e!s:.200}"
            job.state = "failed"
        finally:
            job.t_end = time.time()

    def _step(self, job: Job, bridge: Bridge, profile: str, deadline: float) -> str:
        """One ``download`` process. Returns done | failed | cancelled | timeout (job.error says why)."""
        assert bridge.argv is not None
        if profile in DOCTOR_STEPS:
            argv = [*bridge.argv, "doctor", *(["--live"] if profile == "doctor_live" else [])]
        elif profile == PLAN_STEP:
            argv = [*bridge.argv, "download", job.run, "--profile", R.PROFILES[job.profile][0], "--plan"]
        else:
            argv = [*bridge.argv, "download", job.run, "--profile", profile, "--yes"]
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
        try:
            for raw in iter(lambda: stream.readline(4096), b""):
                for part in raw.decode("utf-8", errors="replace").replace("\r", "\n").split("\n"):
                    job.add_line(part, secrets)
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
                job.error = (f"Model Forensic downloaded to {p.parent.parent.parent}, but the bridge looks in {cache}: "
                             f"set mf.cache_dir to {p.parent.parent.parent}")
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
        want_ckpt, want_cfg = "checkpoint_only" in job.steps, "configs" in job.steps
        if want_ckpt and res["checkpoint"] is None:
            job.error = "the run has no checkpoint in Model Forensic's download (stage_output/checkpoints/*.ckpt): is the run finished and does it save one?"
            job.state = "failed"
        elif want_cfg and not res["configs"]:
            job.error = "the run has no composed_config.yaml in Model Forensic's download (summaries/*/composed_config.yaml)"
            job.state = "failed"
        else:
            job.state = "done"


def job_kind(job: Job) -> str:
    """``plan``, ``doctor`` or ``download``: how an orphaned process is named to the user."""
    return "plan" if job.steps[0] == PLAN_STEP else "doctor" if job.steps[0] in DOCTOR_STEPS else "download"


def orphan_text(orphan: dict) -> str:
    return f"a {orphan.get('kind') or 'download'} of {orphan['run']!r} (process {orphan['pid']})"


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
