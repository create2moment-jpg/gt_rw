"""How busy the machine is while the tuning times an evaluator, and what kind of disk the dataset is on. Standard library only; everything is only read.
What cannot be read here (no Linux, a network drive) is None, never 0."""

from __future__ import annotations

import contextlib
import itertools
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import part_timing as PT  # pyrefly: ignore[missing-import]

SECTOR = 512  # bytes: the unit of /proc/diskstats, whatever the disk itself uses


# ------------------------------------------------------------------------------------------------ the disk
@dataclass(frozen=True)
class Disk:
    kind: str  # "spinning" | "SSD" | "not known"
    device: str  # "major:minor" of what /proc/diskstats counts; "" = not known


def disk_of(path: Path, sys_dir: Path = Path("/sys"), number: str = "") -> Disk:
    """The disk under ``path``. LVM, RAID, network and overlay folders are "not known": what is below them can be several disks."""
    if not number:
        major, minor = getattr(os, "major", None), getattr(os, "minor", None)
        if major is None or minor is None:  # Windows
            return Disk("not known", "")
        try:
            dev = path.stat().st_dev
            number = f"{major(dev)}:{minor(dev)}"
        except OSError:
            return Disk("not known", "")
    try:
        here = (sys_dir / "dev" / "block" / number).resolve(strict=True)
        if here.name.startswith(("dm-", "md", "loop")):
            return Disk("not known", number)
        disk = here.parent if (here / "partition").exists() else here
        said = (disk / "queue" / "rotational").read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        return Disk("not known", "")
    return Disk({"1": "spinning", "0": "SSD"}.get(said, "not known"), number)


def sectors_read(device: str, proc: Path = Path("/proc")) -> int | None:
    with contextlib.suppress(OSError, ValueError, IndexError):
        for line in (proc / "diskstats").read_text(encoding="utf-8").splitlines():
            f = line.split()
            if device and f"{f[0]}:{f[1]}" == device:
                return int(f[5])
    return None


def wait_ticks(proc: Path = Path("/proc")) -> tuple[int, int] | None:
    """(ticks the processors waited for a disk, all ticks) since the start of the machine."""
    try:
        v = [int(x) for x in (proc / "stat").read_text(encoding="ascii").split("\n", 1)[0].split()[1:9]]
        return v[4], sum(v)
    except (OSError, ValueError, IndexError):
        return None


def free_ram_gb(proc: Path = Path("/proc")) -> float | None:
    """Memory that programs can still get, in GB."""
    with contextlib.suppress(OSError, ValueError, IndexError):
        for line in (proc / "meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / 1e9
    return None


def files_of(data: str, split: str, go_on: Callable[[], bool] = lambda: True) -> list[str] | None:
    """The files the evaluator may read of a local Loomy split (its folder, and a ``data_lake`` it shares with the other splits), in the order of their place
    on the disk: a dataset is a file per image, and in any other order a spinning disk needs hours to open them all. None = ``go_on`` said stop."""
    root = Path(data) / split
    root = root if root.is_dir() else Path(data)
    todo = [root, *([root.parent / "data_lake"] if not (root / "data_lake").exists() else [])]
    seen: set[str] = set()
    out: list[tuple[int, str]] = []
    while todo:
        folder = todo.pop()
        with contextlib.suppress(OSError):
            if (real := str(folder.resolve())) in seen:
                continue
            seen.add(real)
            with os.scandir(folder) as entries:
                for i, e in enumerate(entries):
                    if i % 256 == 0 and not go_on():
                        return None
                    if e.is_dir():
                        todo.append(Path(e.path))
                    else:
                        out.append((e.inode(), e.path))
    return [name for _i, name in sorted(out)]


def forget_files(files: Iterable[str], go_on: Callable[[], bool] = lambda: True) -> int | None:
    """Take these files out of the memory in which the system keeps what it has read, so that the next reader needs the disk. Read access is enough. Returns
    their size in bytes; None = not possible here, not for every file, or ``go_on`` said stop. Afterwards the system still knows WHERE the files are."""
    advise: Callable[..., None] | None = getattr(os, "posix_fadvise", None)
    if advise is None:
        return None
    size = 0
    try:
        for i, f in enumerate(files):
            if i % 256 == 0 and not go_on():
                return None
            fd = os.open(f, os.O_RDONLY)
            try:
                size += os.fstat(fd).st_size
                advise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # type: ignore[attr-defined]
            finally:
                os.close(fd)
    except OSError:
        return None
    return size


# ------------------------------------------------------------------------------------------------ the load over time
@dataclass(frozen=True)
class Look:
    t: float
    gpu: int | None
    group: dict[int, int]
    machine: int | None
    wait: tuple[int, int] | None
    sectors: int | None


class Meter:
    """Looks at an evaluator and the machine every few seconds; which part of the time counts is known only later (``between``)."""

    def __init__(self, gpu: PT.Gpu, clock: Callable[[], float], device: str = "", proc: Path = Path("/proc")) -> None:
        self.gpu, self.clock, self.device, self.proc = gpu, clock, device, proc
        self.pid = 0
        self.peak_mb = 0
        self.looks: list[Look] = []

    def tick(self, pid: int) -> None:
        self.pid = pid
        used, util = self.gpu()
        self.peak_mb = max(self.peak_mb, used)
        self.looks.append(Look(self.clock(), util, PT.group_ticks(pid, self.proc), PT.machine_ticks(self.proc), wait_ticks(self.proc), sectors_read(self.device, self.proc)))

    def measured(self, seen: dict[str, Any]) -> dict[str, Any]:
        """What ``performance.look_inside`` wants to know of the counted time of a profile (``profile_run.py``): the means, and the numbers over time as
        ``[seconds, gpu_pct, main_cores, cpu_cores, disk_mb_s]``."""
        start, end = seen.get("counted_from"), seen.get("counted_to")
        if not start or not end:
            return {}
        looks = [x.t for x in self.looks if start <= x.t <= end]
        names = ("gpu_pct", "main_cores", "cpu_cores", "disk_mb_s")
        rows = [[round(b - start, 1), *(load[k] for k in names)] for a, b in itertools.pairwise(looks) if (load := self.between(a, b))]
        return {"load": self.between(start, end), "series": rows}

    def between(self, start: float, end: float) -> dict[str, Any]:
        """Means between two times: ``gpu_pct``, ``cpu_cores`` (the evaluator with its loader processes), ``main_cores`` (its main process), ``machine_cores``
        (all programs), ``wait_pct`` (share of the processor time spent waiting for a disk), ``disk_mb_s``."""
        out: dict[str, Any] = dict.fromkeys(("gpu_pct", "cpu_cores", "main_cores", "machine_cores", "wait_pct", "disk_mb_s"))
        looks = [x for x in self.looks if start <= x.t <= end]
        gpu = [x.gpu for x in looks if x.gpu is not None]
        if gpu:
            out["gpu_pct"] = sum(gpu) / len(gpu)
        if len(looks) >= 2 and (secs := looks[-1].t - looks[0].t) > 0:
            a, b = looks[0], looks[-1]
            ticks = secs * (os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100)
            if b.group:
                used = {p: n - a.group.get(p, 0) for p, n in b.group.items()}
                out.update(cpu_cores=sum(used.values()) / ticks, main_cores=used.get(self.pid, 0) / ticks)
            if a.machine is not None and b.machine is not None:
                out["machine_cores"] = (b.machine - a.machine) / ticks
            if a.wait and b.wait and b.wait[1] > a.wait[1]:
                out["wait_pct"] = 100 * (b.wait[0] - a.wait[0]) / (b.wait[1] - a.wait[1])
            if a.sectors is not None and b.sectors is not None:
                out["disk_mb_s"] = (b.sectors - a.sectors) * SECTOR / 1e6 / secs
        return {k: None if v is None else round(v, 1) for k, v in out.items()}
