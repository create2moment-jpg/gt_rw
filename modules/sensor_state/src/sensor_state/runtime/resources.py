"""What this machine has (cores, free memory) and how much of it a build may take (DR-26). Standard library only."""

from __future__ import annotations

import ctypes
import os
import sys

GIB = 1 << 30
WORKER_MEMORY_BYTES = 2 * GIB  # what one worker is assumed to need at most (the decoded-point cache is 256 MiB)
MAX_AUTO_WORKERS = 16
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS")


def cpu_count() -> int:
    """Cores this process may use (honours the CPU affinity where the system has it)."""
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return max(1, len(affinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                ("avail", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended", ctypes.c_ulonglong)]


def free_memory_bytes() -> int | None:
    """Memory that can be used without swapping now; None when the system does not tell."""
    try:
        if sys.platform == "win32":
            status = _MemoryStatus()
            status.length = ctypes.sizeof(_MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return int(status.avail)
            return None
        with open("/proc/meminfo", encoding="ascii") as f:  # Linux
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, AttributeError):
        pass
    return None


def auto_workers(cores: int | None = None, free_bytes: int | None = None, *, use_free: bool = True) -> int:
    """Conservative: one core is left to the system, one worker needs ``WORKER_MEMORY_BYTES`` of free memory, at most
    ``MAX_AUTO_WORKERS``. Unknown memory counts as enough for two workers."""
    cores = cpu_count() if cores is None else cores
    free = free_memory_bytes() if free_bytes is None and use_free else free_bytes
    by_memory = max(1, free // WORKER_MEMORY_BYTES) if free is not None else 2
    return max(1, min(cores - 1, by_memory, MAX_AUTO_WORKERS))


def thread_budget(workers: int, cores: int | None = None) -> int:
    """Threads each library (numpy, pyarrow) may use in one worker so that workers x threads stays within the cores."""
    return max(1, (cpu_count() if cores is None else cores) // max(1, workers))


def thread_environment(workers: int, cores: int | None = None) -> dict[str, str]:
    n = str(thread_budget(workers, cores))
    return {name: n for name in THREAD_VARIABLES}


def limit_library_threads(n: int) -> None:
    """In a worker: pyarrow's own pools (numpy reads the environment variables when it is imported)."""
    import pyarrow

    pyarrow.set_cpu_count(max(1, n))
    pyarrow.set_io_thread_count(max(1, n))


class _Counters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong), ("peak_working_set", ctypes.c_size_t),
                ("working_set", ctypes.c_size_t), ("q1", ctypes.c_size_t), ("q2", ctypes.c_size_t),
                ("q3", ctypes.c_size_t), ("q4", ctypes.c_size_t), ("pagefile", ctypes.c_size_t),
                ("peak_pagefile", ctypes.c_size_t)]


def peak_memory_mb() -> float | None:
    """Highest resident memory of this process so far, in MiB; None when the system does not tell."""
    try:
        if sys.platform == "win32":
            c = _Counters()
            c.cb = ctypes.sizeof(_Counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle), ctypes.byref(c), c.cb)  # type: ignore[attr-defined]
            return round(c.peak_working_set / (1 << 20), 1) if ok else None
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # pyrefly: ignore[missing-attribute]  # Linux/macOS only; KiB on Linux, bytes on macOS
        return round(peak / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)
    except (OSError, ImportError, AttributeError):
        return None
