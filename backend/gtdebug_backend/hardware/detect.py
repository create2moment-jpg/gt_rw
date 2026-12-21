"""Hardware detection (W29), pure stdlib: no torch, no psutil, no import of the rest of gtdebug_backend.

This module and ``policy.py`` are shared with the model server (adapters/live/gtdebug_live/hwprofile.py loads this
package by file path), so they must only import the stdlib and each other (relative imports inside the package).

What is detected (``detect()`` -> dict, JSON-serialisable):

  gpus     nvidia-smi ``--query-gpu=index,name,memory.total,memory.used,memory.free,compute_cap,utilization.gpu,
           driver_version,pcie.link.gen.current,pcie.link.width.current`` (MiB / %), filtered and ordered by
           ``CUDA_VISIBLE_DEVICES``. Absent binary, timeout or failure -> no GPU (``gpu_error`` says why). Old drivers
           that do not know ``compute_cap`` are retried without it; the compute capability is then inferred from the
           GPU name (``compute_cap_source = "name"``) or left unknown.
  cpu      logical / physical cores, model, cgroup CPU quota (``/sys/fs/cgroup/cpu.max``, v1 cfs quota), affinity
           (``os.sched_getaffinity``) and ``effective`` = min(logical, affinity, ceil(quota)).
  ram      total / available (``/proc/meminfo`` tightened by the cgroup ``memory.max`` / v1 limit; Windows
           ``GlobalMemoryStatusEx`` via ctypes).
  disk     free / total at the cache root (nearest existing parent) and a speed class: nvme | ssd | hdd | network |
           unknown (Linux ``/sys/dev/block/<maj:min>/queue/rotational``; WSL ``/mnt/<drive>`` = network-like 9p).
  os       platform, release, WSL, container.

All probes go through a :class:`Probe` (file reads, commands, env, platform, cpu counts, disk usage), so tests feed
captured outputs through a fake probe. ``detect()`` caches its result for ``ttl_s`` seconds.
"""
from __future__ import annotations

import math
import os
import platform
import posixpath
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

MiB = 1024 ** 2
GiB = 1024 ** 3
NVSMI_FIELDS = ("index", "name", "memory.total", "memory.used", "memory.free", "compute_cap", "utilization.gpu",
                "driver_version", "pcie.link.gen.current", "pcie.link.width.current")
NVSMI_FALLBACK_FIELDS = ("index", "name", "memory.total", "memory.used", "memory.free", "utilization.gpu",
                         "driver_version")
NVSMI_PATHS = ("/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi",
               r"C:\Windows\System32\nvidia-smi.exe", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
NETWORK_FS = ("nfs", "nfs4", "cifs", "smb3", "smbfs", "9p", "fuse.sshfs", "drvfs", "virtiofs", "fuse.blobfuse2",
              "fuse.rclone")
NA = {"", "n/a", "[n/a]", "[not supported]", "not supported", "[unknown error]", "unknown error", "[insufficient permissions]"}
DEFAULT_TTL_S = 10.0
DEFAULT_TIMEOUT_S = 5.0

# compute capability by GPU name when nvidia-smi is too old to report it (first match wins, lower-case substrings)
CC_BY_NAME: tuple[tuple[str, float], ...] = (
    ("h100", 9.0), ("h200", 9.0), ("gh200", 9.0), ("l40", 8.9), ("l4", 8.9), ("rtx 40", 8.9), ("rtx 6000 ada", 8.9),
    ("ada generation", 8.9), ("rtx 50", 12.0), ("a100", 8.0), ("a30", 8.0), ("a800", 8.0),
    ("rtx a", 8.6), ("a10", 8.6), ("a40", 8.6), ("a16", 8.6), ("a2", 8.6), ("rtx 30", 8.6),
    ("t4", 7.5), ("rtx 20", 7.5), ("gtx 16", 7.5), ("quadro rtx", 7.5), ("titan rtx", 7.5), ("rtx 5000", 7.5),
    ("rtx 4000", 7.5), ("rtx 3000", 7.5), ("v100", 7.0), ("titan v", 7.0),
    ("p100", 6.0), ("p40", 6.1), ("p4", 6.1), ("gtx 10", 6.1), ("titan xp", 6.1), ("quadro p", 6.1),
    ("m40", 5.2), ("m60", 5.2), ("m4", 5.2), ("gtx 9", 5.2), ("titan x", 5.2), ("quadro m", 5.2), ("gtx 750", 5.0),
    ("k80", 3.7), ("k40", 3.5), ("gtx 7", 3.5), ("gtx 6", 3.0),
)


# ---------------------------------------------------------------------------------------------------- probe


class Probe:
    """Real system access. Tests subclass / replace the methods (``FakeProbe`` in tests/backend/test_hardware.py)."""

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self._env = env

    @property
    def env(self) -> Mapping[str, str]:
        return os.environ if self._env is None else self._env

    @property
    def platform(self) -> str:
        return sys.platform

    def read(self, path: str) -> str | None:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def which(self, name: str) -> str | None:
        p = shutil.which(name)
        if p:
            return p
        for cand in NVSMI_PATHS if name == "nvidia-smi" else ():
            if os.path.isfile(cand):
                return cand
        return None

    def run(self, argv: list[str], timeout: float) -> tuple[int, str, str]:
        """(returncode, stdout, stderr); raises FileNotFoundError / subprocess.TimeoutExpired / OSError."""
        kw: dict[str, Any] = {}
        if sys.platform == "win32":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False,
                           stdin=subprocess.DEVNULL, **kw)
        return r.returncode, r.stdout or "", r.stderr or ""

    def cpu_count(self) -> int | None:
        return os.cpu_count()

    def affinity(self) -> int | None:
        fn = getattr(os, "sched_getaffinity", None)
        if fn is None:
            return None
        try:
            return len(fn(0))
        except OSError:
            return None

    def disk_usage(self, path: str) -> tuple[int, int] | None:
        """(total, free) bytes of the filesystem holding ``path`` (nearest existing parent)."""
        p = os.path.abspath(path)
        while p and not os.path.exists(p):
            parent = os.path.dirname(p)
            if parent == p:
                break
            p = parent
        try:
            u = shutil.disk_usage(p)
        except OSError:
            return None
        return int(u.total), int(u.free)

    def stat_dev(self, path: str) -> tuple[int, int] | None:
        """(major, minor) of the device holding ``path`` (POSIX only)."""
        p = os.path.abspath(path)
        while p and not os.path.exists(p):
            parent = os.path.dirname(p)
            if parent == p:
                break
            p = parent
        try:
            st = os.stat(p)
        except OSError:
            return None
        major, minor = getattr(os, "major", None), getattr(os, "minor", None)
        if major is None or minor is None:
            return None
        return int(major(st.st_dev)), int(minor(st.st_dev))

    def realpath(self, path: str) -> str:
        return os.path.realpath(path)

    def windows_memory(self) -> tuple[int, int] | None:
        return _windows_memory()

    def windows_physical_cores(self) -> int | None:
        return _windows_physical_cores()

    def windows_cpu_model(self) -> str | None:
        try:
            import winreg  # pyrefly: ignore
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,  # pyrefly: ignore
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()  # pyrefly: ignore
        except (ImportError, OSError):
            return None

    def release(self) -> str:
        return platform.release()


# ---------------------------------------------------------------------------------------------------- GPUs


def _na(s: str) -> bool:
    return s.strip().lower() in NA


def _num(s: str) -> float | None:
    s = s.strip()
    if _na(s):
        return None
    for suffix in (" MiB", "MiB", " %", "%"):
        if s.endswith(suffix):
            s = s[: -len(suffix)].strip()
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _int(s: str) -> int | None:
    v = _num(s)
    return None if v is None else int(v)


def cc_from_name(name: str) -> float | None:
    n = name.lower()
    for pat, cc in CC_BY_NAME:
        if pat in n:
            return cc
    return None


def parse_nvidia_smi(text: str, fields: tuple[str, ...] = NVSMI_FIELDS) -> tuple[list[dict], list[str]]:
    """Parse ``--format=csv,noheader,nounits`` output. Returns (gpus, problems); garbled lines are skipped.

    A name containing commas is re-joined (the fields after the name are fixed). Missing / "[N/A]" values -> None.
    """
    gpus: list[dict] = []
    problems: list[str] = []
    n = len(fields)
    i_name = fields.index("name")
    for lineno, raw in enumerate((text or "").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) > n:  # a comma inside the name
            extra = len(parts) - n
            parts = [*parts[:i_name], ", ".join(parts[i_name:i_name + extra + 1]), *parts[i_name + extra + 1:]]
        if len(parts) != n:
            problems.append(f"line {lineno}: expected {n} fields, got {len(parts)}: {line[:120]!r}")
            continue
        row = dict(zip(fields, parts, strict=True))
        idx = _int(row["index"])
        name = row["name"].strip()
        if idx is None or not name or _na(name):
            problems.append(f"line {lineno}: no GPU index / name: {line[:120]!r}")
            continue
        total = _int(row["memory.total"])
        if total is None or total <= 0:
            problems.append(f"line {lineno}: no memory.total: {line[:120]!r}")
            continue
        used = _int(row["memory.used"])
        free = _int(row["memory.free"])
        if free is None and used is not None:
            free = max(0, total - used)
        if used is None and free is not None:
            used = max(0, total - free)
        cc = _num(row["compute_cap"]) if "compute_cap" in row else None
        cc_src = "nvidia-smi" if cc is not None else None
        if cc is None:
            cc = cc_from_name(name)
            cc_src = "name" if cc is not None else None
        drv = row.get("driver_version", "")
        gpus.append({
            "index": idx, "name": name, "memory_total_mb": total, "memory_used_mb": used, "memory_free_mb": free,
            "compute_cap": cc, "compute_cap_source": cc_src,
            "utilization_pct": _int(row["utilization.gpu"]) if "utilization.gpu" in row else None,
            "driver_version": None if _na(drv) else drv.strip(),
            "pcie_gen": _int(row["pcie.link.gen.current"]) if "pcie.link.gen.current" in row else None,
            "pcie_width": _int(row["pcie.link.width.current"]) if "pcie.link.width.current" in row else None,
        })
    return gpus, problems


def apply_visible_devices(gpus: list[dict], cvd: str | None) -> tuple[list[dict], str | None]:
    """Filter / order by ``CUDA_VISIBLE_DEVICES`` (indices; UUID / MIG entries keep all GPUs with a note)."""
    if cvd is None:
        return gpus, None
    s = cvd.strip()
    if s == "" or s == "-1" or s.lower() == "none":
        return [], f"CUDA_VISIBLE_DEVICES={cvd!r} hides every GPU"
    out = []
    by_idx = {g["index"]: g for g in gpus}
    for tok in s.split(","):
        tok = tok.strip()
        if not tok.isdigit():
            return gpus, f"CUDA_VISIBLE_DEVICES={cvd!r} uses UUID / MIG names: all GPUs reported"
        g = by_idx.get(int(tok))
        if g is None:
            break  # CUDA stops at the first invalid index
        if g not in out:
            out.append(g)
    for k, g in enumerate(out):
        g["cuda_index"] = k   # index as torch sees it (cuda:k)
    return out, f"CUDA_VISIBLE_DEVICES={cvd!r}"


def detect_gpus(probe: Probe, timeout: float = DEFAULT_TIMEOUT_S) -> dict:
    exe = probe.which("nvidia-smi")
    out: dict[str, Any] = {"gpus": [], "gpu_source": None, "gpu_error": None, "gpu_problems": [],
                           "visible_devices": None}
    if not exe:
        out["gpu_error"] = "nvidia-smi not found (no NVIDIA GPU or driver)"
        return out
    gpus: list[dict] = []
    for fields in (NVSMI_FIELDS, NVSMI_FALLBACK_FIELDS):
        argv = [exe, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
        try:
            rc, so, se = probe.run(argv, timeout)
        except FileNotFoundError:
            out["gpu_error"] = f"{exe} not executable"
            return out
        except subprocess.TimeoutExpired:
            out["gpu_error"] = f"nvidia-smi timed out after {timeout:g} s"
            return out
        except OSError as e:
            out["gpu_error"] = f"nvidia-smi failed: {e}"
            return out
        if rc == 0:
            gpus, probs = parse_nvidia_smi(so, fields)
            out["gpu_problems"] = probs
            out["gpu_source"] = "nvidia-smi" + ("" if fields is NVSMI_FIELDS else " (fallback query, old driver)")
            if not gpus and so.strip() and fields is NVSMI_FIELDS:
                continue   # nothing parseable: maybe an old driver printing something odd; try the short query
            break
        msg = (se or so).strip().splitlines()
        out["gpu_error"] = f"nvidia-smi exit {rc}: {msg[0][:200] if msg else ''}"
        if "not a valid field" not in (se + so).lower():
            return out
    else:
        return out
    if gpus:
        out["gpu_error"] = None
    gpus, note = apply_visible_devices(gpus, probe.env.get("CUDA_VISIBLE_DEVICES"))
    out["gpus"] = gpus
    out["visible_devices"] = note
    return out


# ---------------------------------------------------------------------------------------------------- CPU


def _cgroup_cpu_quota(probe: Probe) -> float | None:
    """CPUs granted by the cgroup (v2 cpu.max, v1 cfs quota/period); None when unlimited / absent."""
    txt = probe.read("/sys/fs/cgroup/cpu.max")
    if txt is not None:
        parts = txt.split()
        if len(parts) >= 1 and parts[0] != "max":
            try:
                quota = float(parts[0])
                period = float(parts[1]) if len(parts) > 1 else 100000.0
                return quota / period if quota > 0 and period > 0 else None
            except ValueError:
                return None
        return None
    q = probe.read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") or probe.read("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us")
    p = probe.read("/sys/fs/cgroup/cpu/cpu.cfs_period_us") or probe.read("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us")
    try:
        if q is not None and p is not None and float(q) > 0 and float(p) > 0:
            return float(q) / float(p)
    except ValueError:
        return None
    return None


def _cpuinfo(probe: Probe) -> tuple[str | None, int | None]:
    txt = probe.read("/proc/cpuinfo")
    if not txt:
        return None, None
    model = None
    cores: set[tuple[str, str]] = set()
    phys = core = None
    per_socket_cores: dict[str, int] = {}
    for line in [*txt.splitlines(), ""]:
        if not line.strip():
            if core is not None:
                cores.add((phys or "0", core))
            phys = core = None
            continue
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k == "model name" and model is None:
            model = v
        elif k == "physical id":
            phys = v
        elif k == "core id":
            core = v
        elif k == "cpu cores" and phys is not None and v.isdigit():
            per_socket_cores[phys] = int(v)
    if cores:
        return model, len(cores)
    if per_socket_cores:
        return model, sum(per_socket_cores.values())
    return model, None


def detect_cpu(probe: Probe) -> dict:
    logical = probe.cpu_count() or 1
    aff = probe.affinity()
    quota = _cgroup_cpu_quota(probe) if probe.platform.startswith("linux") else None
    model: str | None = None
    physical: int | None = None
    if probe.platform.startswith("linux"):
        model, physical = _cpuinfo(probe)
    elif probe.platform == "win32":
        model = probe.windows_cpu_model()
        physical = probe.windows_physical_cores()
    eff = logical
    limits = []
    if aff:
        eff = min(eff, aff)
        if aff < logical:
            limits.append(f"affinity {aff}")
    if quota:
        eff = min(eff, max(1, math.ceil(quota - 1e-9)))
        limits.append(f"cgroup quota {quota:g} CPUs")
    return {"logical": logical, "physical": physical, "model": model or platform.processor() or None,
            "affinity": aff, "cgroup_quota": quota, "effective": max(1, eff), "limits": limits}


# ---------------------------------------------------------------------------------------------------- RAM


def _windows_memory() -> tuple[int, int] | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # pyrefly: ignore
            return None
        return int(st.ullTotalPhys), int(st.ullAvailPhys)
    except (OSError, AttributeError, ValueError):
        return None


def _windows_physical_cores() -> int | None:
    """Physical cores via GetLogicalProcessorInformationEx(RelationProcessorCore)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32  # pyrefly: ignore
        n = wintypes.DWORD(0)
        k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
        if not n.value:
            return None
        buf = (ctypes.c_byte * n.value)()
        if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
            return None
        raw = bytes(buf)
        off = cores = 0
        while off + 8 <= n.value:
            size = int.from_bytes(raw[off + 4: off + 8], "little")   # {DWORD Relationship; DWORD Size; ...}
            if size <= 0:
                break
            cores += 1
            off += size
        return cores or None
    except (OSError, AttributeError, ValueError):
        return None


def _cgroup_memory(probe: Probe) -> tuple[int, int] | None:
    for lim_p, use_p in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        lim = probe.read(lim_p)
        if lim is None:
            continue
        lim = lim.strip()
        if not lim.isdigit():
            return None
        limit = int(lim)
        if limit >= 1 << 60:
            return None
        use = (probe.read(use_p) or "0").strip()
        return limit, int(use) if use.isdigit() else 0
    return None


def detect_ram(probe: Probe) -> dict:
    out: dict[str, Any] = {"total_bytes": None, "available_bytes": None, "source": None, "cgroup_limit_bytes": None}
    if probe.platform.startswith("linux"):
        txt = probe.read("/proc/meminfo")
        vals: dict[str, int] = {}
        for line in (txt or "").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                vals[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total, avail = vals.get("MemTotal"), vals.get("MemAvailable", vals.get("MemFree"))
        if total is not None and avail is not None:
            out.update(total_bytes=total, available_bytes=avail, source="/proc/meminfo")
            cg = _cgroup_memory(probe)
            if cg is not None:
                limit, usage = cg
                out["cgroup_limit_bytes"] = limit
                out["total_bytes"] = min(total, limit)
                out["available_bytes"] = max(0, min(avail, limit - usage))
                out["source"] = "/proc/meminfo + cgroup"
    elif probe.platform == "win32":
        m = probe.windows_memory()
        if m is not None:
            out.update(total_bytes=m[0], available_bytes=m[1], source="GlobalMemoryStatusEx")
    return out


# ---------------------------------------------------------------------------------------------------- disk / OS


def default_cache_root(env: Mapping[str, str], plat: str) -> str:
    """Same rules as resources/config.default_cache_root (kept import-free here); GTWB_CACHE_ROOT wins."""
    if env.get("GTWB_CACHE_ROOT"):
        return env["GTWB_CACHE_ROOT"]
    home = os.path.expanduser("~")
    if plat.startswith("win"):
        return os.path.join(env.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local"), "gt_workbench", "cache")
    if plat == "darwin":
        return os.path.join(home, "Library", "Caches", "gt_workbench")
    xdg = env.get("XDG_CACHE_HOME")
    return os.path.join(xdg if xdg and os.path.isabs(xdg) else os.path.join(home, ".cache"), "gt_workbench")


def _disk_class(probe: Probe, path: str, wsl: bool) -> dict:
    """{speed_class, speed_reason, device?, rotational?, hw_sector_size?, transport?} of the disk holding ``path``."""
    out: dict[str, Any] = {"speed_class": "unknown", "speed_reason": "no block-device probe on this OS"}
    if not probe.platform.startswith("linux"):
        return out
    ap = posixpath.normpath(path) if path.startswith("/") else os.path.abspath(path).replace("\\", "/")
    if wsl and len(ap) >= 6 and ap.startswith("/mnt/") and ap[5].isalpha() and (len(ap) == 6 or ap[6] == "/"):
        out.update(speed_class="network", speed_reason=f"{ap[:6]} is a Windows drive mounted over 9p (WSL)")
        return out
    mounts = probe.read("/proc/mounts") or ""
    best = ("", "")
    for line in mounts.splitlines():
        f = line.split()
        if len(f) >= 3 and (ap == f[1] or ap.startswith(f[1].rstrip("/") + "/")) and len(f[1]) >= len(best[0]):
            best = (f[1], f[2])
    if best[1] in NETWORK_FS:
        out.update(speed_class="network", speed_reason=f"{best[0]} is {best[1]}")
        return out
    dev = probe.stat_dev(path)
    if dev is None:
        out["speed_reason"] = "device of the path unknown"
        return out
    base = f"/sys/dev/block/{dev[0]}:{dev[1]}"
    real = probe.realpath(base).rstrip("/")
    name = real.rsplit("/", 1)[-1]
    out["device"] = name
    # a partition (sda1, nvme0n1p2) has its queue/ in the parent device directory
    for cand in (base, base + "/.."):
        rot = probe.read(cand + "/queue/rotational")
        if rot is None or rot.strip() not in ("0", "1"):
            continue
        out["rotational"] = rot.strip() == "1"
        sec = (probe.read(cand + "/queue/hw_sector_size") or "").strip()
        if sec.isdigit():
            out["hw_sector_size"] = int(sec)
        break
    if "/nvme" in real or name.startswith("nvme"):
        out.update(speed_class="nvme", transport="nvme", speed_reason=f"{name} is an NVMe device")
    elif out.get("rotational") is True:
        out.update(speed_class="hdd", transport="sata/sas", speed_reason=f"{name} is rotational")
    elif out.get("rotational") is False:
        transport = "virtio" if name.startswith("vd") else "sata/sas" if name.startswith("sd") else None
        out.update(speed_class="ssd", transport=transport, speed_reason=f"{name} is non-rotational (SSD)")
    else:
        out["speed_reason"] = f"no queue/rotational for {base} ({name})"
    return out


def detect_os(probe: Probe) -> dict:
    plat = probe.platform
    ver = (probe.read("/proc/version") or "") if plat.startswith("linux") else ""
    wsl = plat.startswith("linux") and ("microsoft" in ver.lower() or bool(probe.env.get("WSL_DISTRO_NAME")))
    container = plat.startswith("linux") and (probe.read("/.dockerenv") is not None or
                                              "docker" in (probe.read("/proc/1/cgroup") or "")
                                              or bool(probe.env.get("KUBERNETES_SERVICE_HOST")))
    name = "linux" if plat.startswith("linux") else "windows" if plat == "win32" else plat
    return {"platform": plat, "name": name, "release": probe.release(), "wsl": wsl,
            "wsl_distro": probe.env.get("WSL_DISTRO_NAME") if wsl else None, "container": container}


def detect_disk(probe: Probe, cache_root: str | None, wsl: bool, extra_paths: Mapping[str, str] | None = None) -> dict:
    """Cache root disk (free / total / class) plus the class of other data paths (runs dir, sources)."""
    root = cache_root or default_cache_root(probe.env, probe.platform)
    du = probe.disk_usage(root)
    out: dict[str, Any] = {"cache_root": root, "total_bytes": du[0] if du else None,
                           "free_bytes": du[1] if du else None, **_disk_class(probe, root, wsl)}
    paths = {}
    for label, p in (extra_paths or {}).items():
        if p:
            d = probe.disk_usage(p)
            paths[label] = {"path": p, "free_bytes": d[1] if d else None, **_disk_class(probe, p, wsl)}
    out["paths"] = paths
    return out


# ---------------------------------------------------------------------------------------------------- profile


def detect(probe: Probe | None = None, *, cache_root: str | None = None, timeout: float = DEFAULT_TIMEOUT_S,
           extra_paths: Mapping[str, str] | None = None) -> dict:
    """Uncached hardware profile. ``extra_paths``: {label: path} whose disk class is reported too (runs dir, data)."""
    probe = probe or Probe()
    t0 = time.monotonic()
    osd = detect_os(probe)
    prof = {"schema": "gtwb.hardware.profile/1", "os": osd, "cpu": detect_cpu(probe), "ram": detect_ram(probe),
            "disk": detect_disk(probe, cache_root, osd["wsl"], extra_paths), **detect_gpus(probe, timeout)}
    prof["detected_at"] = time.time()
    prof["detect_ms"] = round((time.monotonic() - t0) * 1000, 1)
    return prof


_memo_lock = threading.Lock()
_memo: dict[tuple, tuple[float, dict]] = {}


def cached(ttl_s: float = DEFAULT_TTL_S, *, refresh: bool = False, cache_root: str | None = None,
           timeout: float = DEFAULT_TIMEOUT_S, probe_factory: Callable[[], Probe] | None = None,
           extra_paths: Mapping[str, str] | None = None) -> dict:
    """``detect()`` cached for ``ttl_s`` seconds (per cache root). ``refresh`` forces a new probe."""
    key = (cache_root, tuple(sorted((extra_paths or {}).items())))
    now = time.monotonic()
    with _memo_lock:
        hit = _memo.get(key)
        if hit and not refresh and now - hit[0] < ttl_s:
            return hit[1]
    prof = detect(probe_factory() if probe_factory else None, cache_root=cache_root, timeout=timeout,
                  extra_paths=extra_paths)
    with _memo_lock:
        _memo[key] = (time.monotonic(), prof)
    return prof


def clear_cache() -> None:
    with _memo_lock:
        _memo.clear()
