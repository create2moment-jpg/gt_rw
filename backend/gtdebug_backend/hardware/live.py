"""Live machine load for the top-bar meters (owner request 2026-12-05: "see the total GPU and CPU used in percent,
so I know whether I am overdoing it").

``usage()`` returns CPU %, RAM %, load average and, per NVIDIA GPU, compute busy %, memory, temperature and power,
plus a summary (``cpu_pct``, ``gpu_pct`` = the busiest GPU, ``vram_pct`` = memory used over all GPUs). Whole-machine
numbers, not only the workbench: a capture, a training job or anything else on the machine counts.

- CPU: the difference of two readings of ``/proc/stat`` (Linux) or ``GetSystemTimes`` (Windows); the first call
  measures over a short interval, later calls over the time since the previous call (at least 0.5 s apart).
- GPU: ``nvidia-smi --query-gpu`` (utilization.gpu, memory, temperature, power), at most every ``GPU_TTL_S``
  seconds, 3 s timeout; ``CUDA_VISIBLE_DEVICES`` is not applied (the meter shows the physical GPUs).
Stdlib only; never raises.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

from .. import procrun
from . import detect as D

GPU_TTL_S = 2.0
GPU_FIELDS = ("index", "name", "utilization.gpu", "memory.used", "memory.total", "temperature.gpu", "power.draw",
              "power.limit")
GPU_FALLBACK = ("index", "name", "utilization.gpu", "memory.used", "memory.total")
_lock = threading.Lock()
_cpu_last: dict[str, Any] = {"t": 0.0, "idle": None, "total": None, "pct": None}
_gpu_cache: dict[str, Any] = {"t": 0.0, "value": None}


# ------------------------------------------------------------------------------------------------ CPU
def parse_proc_stat(text: str) -> tuple[int, int] | None:
    """(idle, total) jiffies of the aggregate ``cpu`` line of /proc/stat."""
    for line in text.splitlines():
        if line.startswith("cpu "):
            vals = [int(x) for x in line.split()[1:] if x.isdigit()]
            if len(vals) < 4:
                return None
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)   # idle + iowait
            return idle, sum(vals[:8])                             # without guest (already in user)
    return None


def _windows_times() -> tuple[int, int] | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        k32: Any = ctypes.windll.kernel32   # Windows only (guarded above)
        if not k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None

        def v(ft: Any) -> int:
            return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)

        return v(idle), v(kernel) + v(user)   # kernel time includes idle time
    except (OSError, AttributeError, ValueError):
        return None


def _cpu_times() -> tuple[int, int] | None:
    if sys.platform == "win32":
        return _windows_times()
    try:
        with open("/proc/stat", encoding="ascii") as fh:
            return parse_proc_stat(fh.read())
    except OSError:
        return None


def cpu_pct_between(a: tuple[int, int], b: tuple[int, int]) -> float | None:
    d_idle, d_total = b[0] - a[0], b[1] - a[1]
    if d_total <= 0:
        return None
    return round(max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total))), 1)


def cpu_percent() -> float | None:
    now = time.monotonic()
    with _lock:
        last = dict(_cpu_last)
    if last["total"] is not None and now - float(last["t"]) < 0.5:
        return last["pct"]
    a = (last["idle"], last["total"]) if last["total"] is not None else None
    if a is None:
        a = _cpu_times()
        if a is None:
            return None
        time.sleep(0.25)
        now = time.monotonic()
    b = _cpu_times()
    if b is None:
        return None
    pct = cpu_pct_between(a, b)
    with _lock:
        _cpu_last.update(t=now, idle=b[0], total=b[1], pct=pct if pct is not None else last["pct"])
    return pct if pct is not None else last["pct"]


# ------------------------------------------------------------------------------------------------ RAM
def ram() -> dict:
    total = avail = None
    win = D._windows_memory()
    if win is not None:
        total, avail = win
    else:
        try:
            with open("/proc/meminfo", encoding="ascii") as fh:
                info = {ln.split(":")[0]: ln.split(":")[1] for ln in fh if ":" in ln}
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info.get("MemAvailable", info.get("MemFree", "0 kB")).split()[0]) * 1024
        except (OSError, KeyError, ValueError, IndexError):
            pass
    if not total:
        return {"total_mb": None, "used_mb": None, "pct": None}
    used = total - (avail or 0)
    return {"total_mb": round(total / D.MiB), "used_mb": round(used / D.MiB), "pct": round(100.0 * used / total, 1)}


# ------------------------------------------------------------------------------------------------ GPU
def parse_gpus(text: str, fields: tuple[str, ...]) -> list[dict]:
    out = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(fields):
            continue
        row = dict(zip(fields, parts, strict=True))
        idx = D._int(row["index"])
        total = D._num(row["memory.total"])
        if idx is None or not total:
            continue
        used = D._num(row["memory.used"]) or 0.0
        g = {"index": idx, "name": row["name"], "util_pct": D._num(row["utilization.gpu"]),
             "mem_used_mb": round(used), "mem_total_mb": round(total), "mem_pct": round(100.0 * used / total, 1),
             "temp_c": D._num(row["temperature.gpu"]) if "temperature.gpu" in row else None,
             "power_w": D._num(row["power.draw"]) if "power.draw" in row else None,
             "power_limit_w": D._num(row["power.limit"]) if "power.limit" in row else None}
        out.append(g)
    return out


def gpus() -> dict:
    now = time.monotonic()
    with _lock:
        if _gpu_cache["value"] is not None and now - float(_gpu_cache["t"]) < GPU_TTL_S:
            return _gpu_cache["value"]
    probe = D.Probe()
    exe = probe.which("nvidia-smi")
    value: dict[str, Any]
    if not exe:
        value = {"gpus": [], "error": "no NVIDIA GPU (nvidia-smi not found)"}
    else:
        value = {"gpus": [], "error": None}
        for fields in (GPU_FIELDS, GPU_FALLBACK):
            try:
                rc, so, se = probe.run([exe, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"], 3.0)
            except (OSError, procrun.SubprocessError) as e:
                value = {"gpus": [], "error": f"nvidia-smi failed: {e}"}
                break
            if rc == 0:
                value = {"gpus": parse_gpus(so, fields), "error": None}
                break
            msg = (se or so).strip().splitlines()
            value = {"gpus": [], "error": msg[-1] if msg else f"nvidia-smi exit {rc}"}
    with _lock:
        _gpu_cache.update(t=now, value=value)
    return value


# ------------------------------------------------------------------------------------------------ summary
def summary(cpu: float | None, mem: dict, gp: list[dict]) -> dict:
    """The three top-bar numbers: CPU %, the busiest GPU's %, GPU memory % over all GPUs."""
    total = sum(g["mem_total_mb"] for g in gp)
    used = sum(g["mem_used_mb"] for g in gp)
    busy = [g["util_pct"] for g in gp if g.get("util_pct") is not None]
    return {"cpu_pct": cpu, "ram_pct": mem.get("pct"), "gpu_pct": max(busy) if busy else None,
            "vram_pct": round(100.0 * used / total, 1) if total else None}


def usage() -> dict:
    cpu = cpu_percent()
    mem = ram()
    g = gpus()
    load = None
    getload = getattr(os, "getloadavg", None)
    if getload is not None:
        try:
            load = [round(x, 2) for x in getload()]
        except OSError:
            load = None
    return {"cpu": {"pct": cpu, "cores": os.cpu_count(), "load": load}, "ram": mem, "gpus": g["gpus"],
            "gpu_error": g["error"], "summary": summary(cpu, mem, g["gpus"]), "at": time.time()}
