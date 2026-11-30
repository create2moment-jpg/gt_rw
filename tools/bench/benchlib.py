"""Shared helpers of the scale benchmark (tools/bench): workspace paths, backend instances, process-tree RSS,
an HTTP client that keeps connections alive and parses ``Server-Timing``, percentiles.

Stdlib only (the benchmark must run on the bare ``.venv`` of the workspace and of the WSL clone). Nothing here
imports the product (``backend/**``); the backend is driven over HTTP or in a child process.
"""
from __future__ import annotations

import contextlib
import ctypes
import http.client
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WS = os.path.dirname(os.path.dirname(HERE))
MB = 1024 ** 2
FORBIDDEN_PORT = 8765


# ------------------------------------------------------------------------------------------------ basics


def pct(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (same rule as tests/loomy_direct/perf_frame_switch.py)."""
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 1)


def dist(values: list[float]) -> dict:
    return {"n": len(values), "p50": pct(values, 0.5), "p95": pct(values, 0.95),
            "max": round(max(values), 1) if values else None,
            "mean": round(sum(values) / len(values), 1) if values else None}


def venv_python(ws: str) -> str:
    win = os.path.join(ws, ".venv", "Scripts", "python.exe")
    return win if os.name == "nt" else os.path.join(ws, ".venv", "bin", "python")


def machine() -> dict:
    """Short description of the machine the numbers come from."""
    info: dict[str, Any] = {"platform": platform.platform(), "python": sys.version.split()[0],
                            "cpus": os.cpu_count(), "machine": platform.machine()}
    with contextlib.suppress(OSError):
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo", encoding="utf-8") as f:
            info["ram_gb"] = round(int(f.readline().split()[1]) / 1024 ** 2, 1)
        with open("/proc/version", encoding="utf-8") as f:
            info["wsl"] = "microsoft" in f.read().lower()
    if os.name == "nt":
        info["cpu"] = platform.processor()

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                        ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # pyrefly: ignore
            info["ram_gb"] = round(ms.ullTotalPhys / 1024 ** 3, 1)
    return info


def dir_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(root, fn))
    return total


# ------------------------------------------------------------------------------------------------ process RSS


def _linux_tree(pid: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(name))
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def _linux_rss(pid: int) -> tuple[int, int]:
    rss = hwm = 0
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) * 1024
    except OSError:
        pass
    return rss, hwm


if os.name == "nt":
    from ctypes import wintypes

    class _PE32(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260)]

    class _PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    _k32 = ctypes.windll.kernel32  # pyrefly: ignore
    _k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    _k32.OpenProcess.restype = wintypes.HANDLE


def _win_tree(pid: int) -> list[int]:
    snap = _k32.CreateToolhelp32Snapshot(2, 0)
    kids: dict[int, list[int]] = {}
    try:
        e = _PE32()
        e.dwSize = ctypes.sizeof(_PE32)
        ok = _k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            kids.setdefault(int(e.th32ParentProcessID), []).append(int(e.th32ProcessID))
            ok = _k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        _k32.CloseHandle(snap)
    out, todo, seen = [], [pid], set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def _win_rss(pid: int) -> tuple[int, int]:
    h = _k32.OpenProcess(0x1000 | 0x0010, False, pid)
    if not h:
        return 0, 0
    try:
        c = _PMC()
        c.cb = ctypes.sizeof(_PMC)
        if not _k32.K32GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return 0, 0
        return int(c.WorkingSetSize), int(c.PeakWorkingSetSize)
    finally:
        _k32.CloseHandle(h)


def tree_rss(pid: int) -> tuple[int, int, int]:
    """(sum of current RSS over the process tree, sum of per-process peaks, process count)."""
    pids = _win_tree(pid) if os.name == "nt" else _linux_tree(pid)
    fn = _win_rss if os.name == "nt" else _linux_rss
    cur = peak = 0
    for p in pids:
        a, b = fn(p)
        cur += a
        peak += b
    return cur, peak, len(pids)


class RssSampler:
    """Samples the RSS of a process tree every ``interval`` s; ``window()`` gives the max since the last mark."""

    def __init__(self, pid: int, interval: float = 0.25) -> None:
        self.pid, self.interval = pid, interval
        self.max_total = 0
        self.max_window = 0
        self.max_procs = 0
        self.last = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                cur, _peak, n = tree_rss(self.pid)
            except Exception:
                cur, n = 0, 0
            self.last = cur
            self.max_total = max(self.max_total, cur)
            self.max_window = max(self.max_window, cur)
            self.max_procs = max(self.max_procs, n)
            self._stop.wait(self.interval)

    def mark(self) -> None:
        self.max_window = self.last

    def window_mb(self) -> float:
        return round(self.max_window / MB, 1)

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(2)
        return {"max_mb": round(self.max_total / MB, 1), "last_mb": round(self.last / MB, 1),
                "max_procs": self.max_procs}


# ------------------------------------------------------------------------------------------------ HTTP


def parse_server_timing(h: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not h:
        return out
    for part in _split_st(h):
        bits = [b.strip() for b in part.split(";")]
        name = bits[0]
        dur = 0.0
        for b in bits[1:]:
            if b.startswith("dur="):
                with contextlib.suppress(ValueError):
                    dur = float(b[4:])
        if name:
            out[name] = out.get(name, 0.0) + dur
    return out


def _split_st(h: str) -> list[str]:
    """Split a Server-Timing header on commas outside quoted descs."""
    parts, cur, q, esc = [], [], False, False
    for ch in h:
        if esc:
            cur.append(ch)
            esc = False
        elif ch == "\\":
            cur.append(ch)
            esc = True
        elif ch == '"':
            q = not q
            cur.append(ch)
        elif ch == "," and not q:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


class Client:
    """Keep-alive HTTP client (one connection per thread, like a browser's connection pool); records per-route
    latency, bytes, errors and the Server-Timing stages of every response."""

    def __init__(self, host: str, port: int, timeout: float = 900.0) -> None:
        if port == FORBIDDEN_PORT:
            raise SystemExit("refusing to use the shared 8765 backend")
        self.host, self.port, self.timeout = host, port, timeout
        self._tl = threading.local()
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.times: dict[str, list[float]] = {}
        self.stages: dict[str, dict[str, float]] = {}
        self.errors: list[str] = []
        self.status: dict[int, int] = {}
        self.bytes = 0

    def _conn(self) -> http.client.HTTPConnection:
        c = getattr(self._tl, "c", None)
        if c is None:
            c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            self._tl.c = c
        return c

    def request(self, route: str, path: str, method: str = "GET", body: Any = None) -> tuple[int, bytes | None, dict]:
        data = None if body is None else json.dumps(body).encode()
        hdrs = {"Content-Type": "application/json"} if data is not None else {}
        t0 = time.perf_counter()
        status, payload, st = 0, b"", {}
        for attempt in (0, 1):
            c = self._conn()
            try:
                c.request(method, path, body=data, headers=hdrs)
                r = c.getresponse()
                payload = r.read()
                st = parse_server_timing(r.getheader("Server-Timing"))
                status = r.status
                if r.getheader("Connection", "").lower() == "close":
                    c.close()
                    self._tl.c = None
                break
            except (http.client.HTTPException, OSError) as e:
                with contextlib.suppress(Exception):
                    c.close()
                self._tl.c = None
                if attempt:
                    with self._lock:
                        self.errors.append(f"{route}: {path}: {type(e).__name__}: {e}")
                    return 0, None, {}
        ms = (time.perf_counter() - t0) * 1000
        with self._lock:
            self.times.setdefault(route, []).append(ms)
            self.status[status] = self.status.get(status, 0) + 1
            self.bytes += len(payload)
            agg = self.stages.setdefault(route, {})
            for k, v in st.items():
                agg[k] = agg.get(k, 0.0) + v
            if status >= 400:
                self.errors.append(f"{route}: {path}: HTTP {status}: {payload[:200]!r}")
        return status, payload, st

    def get(self, route: str, path: str) -> bytes | None:
        status, payload, _ = self.request(route, path)
        return payload if 200 <= status < 300 else None

    def json(self, route: str, path: str, method: str = "GET", body: Any = None) -> Any:
        status, payload, _ = self.request(route, path, method, body)
        if not payload or status >= 400:
            return None
        try:
            return json.loads(payload)
        except ValueError:
            return None

    def report(self) -> dict:
        out = {}
        for k, v in sorted(self.times.items()):
            st = self.stages.get(k, {})
            n = len(v)
            out[k] = dict(dist(v), stages_mean_ms={s: round(d / n, 1) for s, d in sorted(st.items(), key=lambda x: -x[1])})
        return out


# ------------------------------------------------------------------------------------------------ backend instance


class Backend:
    """One backend process of the workspace on ``port`` (never 8765), with its own cache root and env."""

    def __init__(self, ws: str, port: int, runs_dir: str, cache_root: str, env: dict | None = None,
                 log: str | None = None) -> None:
        if port == FORBIDDEN_PORT:
            raise SystemExit("refusing to start on 8765")
        self.ws, self.port, self.runs_dir, self.cache_root = ws, port, runs_dir, cache_root
        self.extra_env = dict(env or {})
        self.log = log
        self.proc: subprocess.Popen | None = None
        self.sampler: RssSampler | None = None
        self.startup_s: float | None = None

    def start(self, timeout: float = 120.0) -> Backend:
        os.makedirs(self.cache_root, exist_ok=True)
        env = dict(os.environ)
        env.update({"GTWB_CACHE_ROOT": self.cache_root, "PYTHONUNBUFFERED": "1"})
        env.update({k: str(v) for k, v in self.extra_env.items()})
        cmd = [venv_python(self.ws), "-I", "-B", os.path.join(self.ws, "backend", "run_backend.py"),
               "--port", str(self.port), "--no-port-auto", "--runs-dir", self.runs_dir]
        out = open(self.log, "ab") if self.log else subprocess.DEVNULL  # noqa: SIM115
        kw: dict[str, Any] = {"creationflags": 0x00000200} if os.name == "nt" else {"start_new_session": True}
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, cwd=self.ws, env=env, stdout=out, stderr=subprocess.STDOUT, **kw)
        c = Client("127.0.0.1", self.port, timeout=5)
        while time.perf_counter() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"backend exited with {self.proc.returncode} (log {self.log})")
            if c.json("health", "/api/health"):
                self.startup_s = round(time.perf_counter() - t0, 2)
                self.sampler = RssSampler(self.proc.pid)
                return self
            time.sleep(0.2)
        self.stop()
        raise RuntimeError("backend did not answer /api/health")

    def guard(self) -> dict:
        h = Client("127.0.0.1", self.port, timeout=10).json("health", "/api/health") or {}
        g = h.get("guard") or {}
        return {"level": g.get("level"), "mode": g.get("mode")}

    def stop(self) -> dict:
        rss = self.sampler.stop() if self.sampler else {}
        if self.proc and self.proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True)
            else:
                import signal
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(15)
        return rss


@contextlib.contextmanager
def backend(*a: Any, **kw: Any) -> Iterator[Backend]:
    b = Backend(*a, **kw).start()
    try:
        yield b
    finally:
        b.stop()


def wipe(path: str) -> None:
    """Remove a benchmark-owned directory (only below a directory whose name contains 'bench')."""
    if os.path.isdir(path) and "bench" in os.path.basename(os.path.normpath(path)).lower() + os.path.dirname(path).lower():
        shutil.rmtree(path, ignore_errors=True)


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
