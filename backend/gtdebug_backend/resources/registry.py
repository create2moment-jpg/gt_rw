"""Process-wide RAM resource registry (W24, docs/architecture/DATA_CACHE_RESOURCES_DESIGN.md section 3). Stdlib only.

Every in-memory cache of the backend registers here. One global accountant keeps the sum of all caches below one
budget (``ram.max_mb``) by asking the least recently used caches to evict, and sheds load when the machine runs low
on free memory. Linux first (``/proc/meminfo``, cgroup v2/v1 limits, ``/proc/self/status``); Windows via ctypes
(``GlobalMemoryStatusEx``, ``GetProcessMemoryInfo``); elsewhere the probes return None and only the budget applies.

Public API (stable; used by the resources routes / Resources tab and the prefetcher):

    from gtdebug_backend.resources.registry import registry

    registry.register(cache)            # a ManagedCache (store.LRU / CostLRU are) or any object with the protocol below
    registry.unregister(cache)
    registry.notify(cache)              # call after an insert: enforces the budget, cheap when under budget
    registry.status() -> dict           # {budget_bytes, used_bytes, caches: [stats...], system, process, events}
    registry.clear(scope="all") -> dict # scope: "all" | "ram" | "run:<run key>" | "cache:<name or name prefix*>"
                                        #   -> {"scope", "freed_bytes", "caches": [{name, freed_bytes}]}
    registry.clear(scope, dry_run=True) # what would be freed, nothing evicted
    registry.set_budget(max_mb)         # runtime change (the PUT limits route)
    registry.configure(workspace_root)  # (re)read config/cache.toml [ram] max_mb / min_free_mb; env GTWB_RAM_MAX_MB
    registry.enforce() -> int           # bytes freed now (budget + memory pressure)
    system_memory() -> {"total_bytes", "available_bytes", "source", "cgroup_limit_bytes"?} | None
    process_rss_bytes() -> int | None

Cache protocol (duck-typed; ``ManagedCache`` implements the bookkeeping):
    name: str                    unique-ish label, e.g. "store.tensors" or "run:<key>/frames"
    shared_by_run: bool          optional: process-wide cache whose keys start with the run key; then
                                 drop_run(run_key) -> freed is called for clear("run:<key>")
    run: str | None              run key for clear("run:<key>"), None for process-wide caches
    max_bytes: int | None        the cache's own bound (None = only the global budget)
    last_used: float             time.monotonic() of the last hit / insert (global LRU order between caches)
    cost_bytes() -> int          current estimated bytes held
    evict(nbytes) -> int         evict least recently used entries until at least nbytes are freed; returns freed
    clear() -> int               drop everything; returns freed bytes
    stats() -> dict              {name, run, kind, items, bytes, max_bytes, max_items, hits, misses, evictions,
                                  evicted_bytes, last_used_s_ago, estimated}

Costs are estimates: exact for buffers (array / numpy / bytes), sampled deep ``sys.getsizeof`` for JSON-like values
(``approx_sizeof``). Caches are held through weak references, so a dropped Run (reloaded bundle) disappears from the
registry with its caches.
"""
from __future__ import annotations

import itertools
import os
import sys
import threading
import time
import weakref
from typing import Any, Protocol

DEFAULT_MAX_MB = 4096
DEFAULT_MIN_FREE_MB = 512          # shed when the machine has less free RAM than this
PRESSURE_CHECK_S = 1.0             # system-memory probe at most once per second
SHED_FRACTION = 0.5                # under pressure, shrink the managed caches to this fraction of their size


class CacheLike(Protocol):
    name: str
    run: str | None
    max_bytes: int | None
    last_used: float

    def cost_bytes(self) -> int: ...
    def evict(self, nbytes: int) -> int: ...
    def clear(self) -> int: ...
    def stats(self) -> dict: ...


# ---------------------------------------------------------------- size estimates


def approx_sizeof(obj: Any, depth: int = 6, sample: int = 48) -> int:
    """Estimated deep size in bytes. Buffers are exact; long containers are sampled and extrapolated."""
    nb = getattr(obj, "nbytes", None)            # numpy arrays, memoryview
    if isinstance(nb, int):
        return nb + 112
    if isinstance(obj, (bytes, bytearray, str)):
        return sys.getsizeof(obj)
    if hasattr(obj, "buffer_info") and hasattr(obj, "itemsize"):   # array.array
        return sys.getsizeof(obj)
    size = sys.getsizeof(obj)
    if depth <= 0:
        return size
    if isinstance(obj, dict):
        items = list(obj.items()) if len(obj) <= sample else list(itertools.islice(obj.items(), sample))
        if not items:
            return size
        s = sum(approx_sizeof(k, depth - 1, sample) + approx_sizeof(v, depth - 1, sample) for k, v in items)
        return size + int(s * len(obj) / len(items))
    if isinstance(obj, (list, tuple, set, frozenset)):
        n = len(obj)
        if not n:
            return size
        seq = list(obj) if n <= sample else list(itertools.islice(obj, sample))
        if isinstance(obj, (list, tuple)) and n > sample:      # spread the sample over the sequence
            step = n / sample
            seq = [obj[int(k * step)] for k in range(sample)]
        s = sum(approx_sizeof(x, depth - 1, sample) for x in seq)
        return size + int(s * n / len(seq))
    slots = getattr(type(obj), "__slots__", None)
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        size += approx_sizeof(d, depth - 1, sample)
    elif slots:
        for s in slots if isinstance(slots, (list, tuple)) else [slots]:
            if hasattr(obj, s):
                size += approx_sizeof(getattr(obj, s), depth - 1, sample)
    return size


# ---------------------------------------------------------------- system probes


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def _cgroup_limit() -> tuple[int, int] | None:
    """(limit, usage) bytes of the process's memory cgroup (v2, else v1), None when unlimited / absent."""
    for lim_p, use_p in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        lim = _read(lim_p)
        if lim is None:
            continue
        lim = lim.strip()
        if not lim.isdigit():
            return None                      # "max": unlimited
        limit = int(lim)
        if limit >= 1 << 60:                 # v1 "unlimited" is a huge number
            return None
        use = (_read(use_p) or "0").strip()
        return limit, int(use) if use.isdigit() else 0
    return None


def system_memory() -> dict | None:
    """Total / available physical memory (the tighter of the machine and the container cgroup)."""
    if sys.platform.startswith("linux"):
        txt = _read("/proc/meminfo")
        if txt is None:
            return None
        vals: dict[str, int] = {}
        for line in txt.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                vals[parts[0].rstrip(":")] = int(parts[1]) * 1024
        total = vals.get("MemTotal")
        avail = vals.get("MemAvailable", vals.get("MemFree"))
        if total is None or avail is None:
            return None
        out: dict = {"total_bytes": total, "available_bytes": avail, "source": "/proc/meminfo"}
        cg = _cgroup_limit()
        if cg is not None:
            limit, usage = cg
            out["cgroup_limit_bytes"] = limit
            out["total_bytes"] = min(total, limit)
            out["available_bytes"] = max(0, min(avail, limit - usage))
            out["source"] += " + cgroup"
        return out
    if sys.platform == "win32":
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
            return {"total_bytes": int(st.ullTotalPhys), "available_bytes": int(st.ullAvailPhys),
                    "source": "GlobalMemoryStatusEx"}
        except (OSError, AttributeError, ValueError):
            return None
    return None


def process_rss_bytes() -> int | None:
    """Resident set size of this process."""
    if sys.platform.startswith("linux"):
        txt = _read("/proc/self/status")
        for line in (txt or "").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                return int(parts[1]) * 1024 if len(parts) >= 2 and parts[1].isdigit() else None
        return None
    if sys.platform == "win32":
        import ctypes
        try:
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.windll.kernel32  # pyrefly: ignore
            psapi = ctypes.windll.psapi  # pyrefly: ignore
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return None
            return int(pmc.WorkingSetSize)
        except (OSError, AttributeError, ValueError, ctypes.ArgumentError):
            return None
    return None


# ---------------------------------------------------------------- config


def _read_ram_config(workspace_root: str | None) -> dict:
    out: dict = {}
    if workspace_root:
        path = os.path.join(workspace_root, "config", "cache.toml")
        if os.path.isfile(path):
            try:
                import tomllib
                with open(path, "rb") as f:
                    ram = (tomllib.load(f).get("ram") or {})
                if isinstance(ram.get("max_mb"), (int, float)) and ram["max_mb"] > 0:
                    out["max_mb"] = float(ram["max_mb"])
                if isinstance(ram.get("min_free_mb"), (int, float)) and ram["min_free_mb"] >= 0:
                    out["min_free_mb"] = float(ram["min_free_mb"])
                out["path"] = path
            except (OSError, ValueError) as e:
                out["error"] = f"{path}: {e}"
    env = os.environ.get("GTWB_RAM_MAX_MB")
    if env:
        try:
            if float(env) > 0:
                out["max_mb"] = float(env)
                out["env"] = "GTWB_RAM_MAX_MB"
        except ValueError:
            out["error"] = f"GTWB_RAM_MAX_MB={env!r} is not a number"
    return out


def _default_workspace() -> str:
    # backend/gtdebug_backend/resources/registry.py -> workspace root
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# ---------------------------------------------------------------- registry


class ResourceRegistry:
    def __init__(self, max_mb: float = DEFAULT_MAX_MB, min_free_mb: float = DEFAULT_MIN_FREE_MB):
        # re-entrant: a weakref callback (_drop) can run from the garbage collector inside a locked section of the
        # same thread (register() allocates); with a plain Lock that thread deadlocked on itself
        self._lock = threading.RLock()
        self._enforcing = threading.Lock()
        self._caches: dict[int, weakref.ref] = {}
        self.budget_bytes = int(max_mb * 2**20)
        self.min_free_bytes = int(min_free_mb * 2**20)
        self.config: dict = {"max_mb": max_mb, "min_free_mb": min_free_mb, "source": "default"}
        self._last_probe = 0.0
        self._last_system: dict | None = None
        self.events = {"budget_evictions": 0, "budget_freed_bytes": 0, "pressure_sheds": 0, "pressure_freed_bytes": 0,
                       "clears": 0, "clear_freed_bytes": 0}
        # memory guard (gtdebug_backend.guard): < 1.0 shrinks the effective budget under pressure; 1.0 = configured
        self.pressure_scale = 1.0
        # extra status sections: name -> callable() -> dict (GPU memory, guard level); add_status_provider()
        self._providers: dict = {}

    def add_status_provider(self, name: str, fn) -> None:
        """Public API: ``status()[name] = fn()`` (errors reported in place, never raised)."""
        self._providers[name] = fn

    def effective_budget(self) -> int:
        return int(self.budget_bytes * max(0.05, min(1.0, float(self.pressure_scale))))

    # ---- configuration
    def configure(self, workspace_root: str | None = None) -> dict:
        ws = workspace_root or _default_workspace()
        cfg = _read_ram_config(ws)
        hw = _hardware_ram_defaults(ws) if ("max_mb" not in cfg or "min_free_mb" not in cfg) else {}
        max_mb = cfg.get("max_mb", hw.get("max_mb", DEFAULT_MAX_MB))
        min_free = cfg.get("min_free_mb", hw.get("min_free_mb", DEFAULT_MIN_FREE_MB))
        if "max_mb" not in cfg and "max_mb" in hw:
            cfg["path"] = cfg.get("path") or "hardware (auto)"
            cfg["hardware_reason"] = hw.get("reason")
        self.budget_bytes = int(max_mb * 2**20)
        self.min_free_bytes = int(min_free * 2**20)
        self.config = {"max_mb": max_mb, "min_free_mb": min_free,
                       "source": cfg.get("env") or cfg.get("path") or "default", "error": cfg.get("error")}
        if cfg.get("hardware_reason"):
            self.config["hardware_reason"] = cfg["hardware_reason"]
        self.enforce()
        return dict(self.config)

    def set_budget(self, max_mb: float, min_free_mb: float | None = None) -> dict:
        if not max_mb > 0:
            raise ValueError("max_mb must be > 0")
        self.budget_bytes = int(max_mb * 2**20)
        self.config.update({"max_mb": max_mb, "source": "runtime"})
        if min_free_mb is not None and min_free_mb >= 0:
            self.min_free_bytes = int(min_free_mb * 2**20)
            self.config["min_free_mb"] = min_free_mb
        self.enforce()
        return dict(self.config)

    # ---- membership
    def register(self, cache: CacheLike) -> None:
        with self._lock:
            key = id(cache)
            self._caches[key] = weakref.ref(cache, lambda _r, k=key: self._drop(k))

    def unregister(self, cache: CacheLike) -> None:
        with self._lock:
            self._caches.pop(id(cache), None)

    def _drop(self, key: int) -> None:
        with self._lock:
            self._caches.pop(key, None)

    def caches(self) -> list[CacheLike]:
        with self._lock:
            refs = list(self._caches.values())
        out = []
        for r in refs:
            c = r()
            if c is not None:
                out.append(c)
        return out

    def used_bytes(self) -> int:
        return sum(int(c.cost_bytes()) for c in self.caches())

    # ---- accounting
    def notify(self, cache: CacheLike | None = None) -> int:
        """After an insert: enforce the budget (and, at most once per second, the free-memory floor)."""
        return self.enforce(protect=cache)

    def enforce(self, protect: CacheLike | None = None) -> int:
        if not self._enforcing.acquire(blocking=False):
            return 0             # another thread is already enforcing
        try:
            freed = 0
            caches = self.caches()
            costs = {id(c): int(c.cost_bytes()) for c in caches}
            total = sum(costs.values())
            budget = self.effective_budget()
            if total > budget:
                f = self._evict_lru(caches, costs, total - budget, protect)
                self.events["budget_evictions"] += 1
                self.events["budget_freed_bytes"] += f
                freed += f
                total -= f
            now = time.monotonic()
            if now - self._last_probe >= PRESSURE_CHECK_S:
                self._last_probe = now
                sysm = system_memory()
                self._last_system = sysm
                if sysm is not None and sysm["available_bytes"] < self.min_free_bytes and total > 0:
                    need = max(self.min_free_bytes - sysm["available_bytes"], int(total * (1 - SHED_FRACTION)))
                    costs = {id(c): int(c.cost_bytes()) for c in caches}
                    f = self._evict_lru(caches, costs, need, None)
                    self.events["pressure_sheds"] += 1
                    self.events["pressure_freed_bytes"] += f
                    freed += f
            return freed
        finally:
            self._enforcing.release()

    @staticmethod
    def _evict_lru(caches: list, costs: dict, need: int, protect) -> int:
        """Evict from the least recently used caches first; the cache that just inserted goes last."""
        order = sorted(caches, key=lambda c: (c is protect, getattr(c, "last_used", 0.0)))
        freed = 0
        for c in order:
            if freed >= need:
                break
            if costs.get(id(c), 0) <= 0:
                continue
            try:
                freed += int(c.evict(need - freed))
            except Exception:
                continue
        return freed

    # ---- inspection / clearing
    def _match(self, c: CacheLike, scope: str) -> bool:
        if scope in ("all", "ram"):
            return True
        if scope.startswith("run:"):
            return getattr(c, "run", None) == scope[4:]
        if scope.startswith("cache:"):
            pat = scope[6:]
            return c.name.startswith(pat[:-1]) if pat.endswith("*") else c.name == pat
        raise ValueError(f"unknown scope {scope!r} (all | ram | run:<key> | cache:<name>[*])")

    def clear(self, scope: str = "all", dry_run: bool = False) -> dict:
        rows: list[dict] = []
        total = 0
        for c in self.caches():
            if scope.startswith("run:") and getattr(c, "shared_by_run", False):
                # process-wide caches whose keys start with the run key (store.TENSOR_CACHE, frame contexts)
                b = int(c.run_bytes(scope[4:]) if dry_run else c.drop_run(scope[4:]))  # type: ignore[attr-defined]
                if b:
                    rows.append({"name": c.name, "run": scope[4:], "freed_bytes": b})
                    total += b
                continue
            if not self._match(c, scope):
                continue
            b = int(c.cost_bytes()) if dry_run else int(c.clear())
            rows.append({"name": c.name, "run": getattr(c, "run", None), "freed_bytes": b})
            total += b
        if not dry_run:
            self.events["clears"] += 1
            self.events["clear_freed_bytes"] += total
        return {"scope": scope, "dry_run": dry_run, "freed_bytes": total, "caches": rows}

    def status(self) -> dict:
        rows = sorted((c.stats() for c in self.caches()), key=lambda s: (-(s.get("bytes") or 0), s.get("name", "")))
        used = sum(int(s.get("bytes") or 0) for s in rows)
        try:       # W30: the persistent (disk) tier of each producer next to its RAM cache (row["disk"])
            from . import persist
            rows = persist.annotate(rows)
        except Exception:
            pass
        out = {"budget_bytes": self.budget_bytes, "min_free_bytes": self.min_free_bytes, "used_bytes": used,
               "config": dict(self.config), "caches": rows, "system": system_memory(),
               "process": {"rss_bytes": process_rss_bytes(), "pid": os.getpid()}, "events": dict(self.events),
               "probe_platform": sys.platform, "effective_budget_bytes": self.effective_budget(),
               "pressure_scale": self.pressure_scale}
        for name, fn in list(self._providers.items()):
            try:
                out[name] = fn()
            except Exception as e:   # a provider never breaks the status
                out[name] = {"available": False, "reason": f"{type(e).__name__}: {e}"}
        return out


def _hardware_ram_defaults(workspace_root: str) -> dict:
    """RAM budget from the hardware policy (W29) when config/cache.toml / env set none. Only when the workspace has a
    config/hardware.toml (a bare test workspace keeps the built-in default) and the layer is enabled."""
    if not os.path.isfile(os.path.join(workspace_root, "config", "hardware.toml")):
        return {}
    try:
        from .. import hardware as H
        if not H.enabled():
            return {}
        recs = H.recommendations()
    except Exception:
        return {}
    out: dict = {}
    if "resources.ram.max_mb" in recs:
        out["max_mb"] = float(recs["resources.ram.max_mb"]["value"])
        out["reason"] = recs["resources.ram.max_mb"]["reason"]
    if "resources.ram.min_free_mb" in recs:
        out["min_free_mb"] = float(recs["resources.ram.min_free_mb"]["value"])
    return out


def _gpu_status() -> dict:
    from .. import hardware as H
    return H.gpu_status()


def _guard_status() -> dict:
    """Memory guard fields for the Resources / Diagnostics tabs (level, evictions, rejections, OOM retries)."""
    from .. import guard as G
    g = G.get()
    adm = g.admission.status()
    return {"level": g.level, "mode": g.controller.mode, "counts": dict(g.counts),
            "rejections": {"memory": adm["rejected_memory"], "busy": adm["rejected_busy"],
                           "shed": adm["rejected_shed"]}, "queue_depth": adm["queue_depth"],
            "thresholds_mb": {k: round(v / 2**20) for k, v in g.thresholds.items() if isinstance(v, int)},
            "watchdog": g.running(), "summary": g.summary()}


registry = ResourceRegistry()
registry.configure(None)
def _derived_status() -> dict:
    """Persistent results tier (W30, resources/persist.py): producers, disk bytes / hits, write-behind queue."""
    from . import persist
    return persist.status()


registry.add_status_provider("gpu", _gpu_status)
registry.add_status_provider("guard", _guard_status)
registry.add_status_provider("derived", _derived_status)


def get_registry() -> ResourceRegistry:
    return registry


# ---------------------------------------------------------------- base class for caches


class ManagedCache:
    """Bookkeeping shared by the registered caches: counters, last use, registration, the stats() row."""

    kind = "cache"

    def __init__(self, name: str, run: str | None = None, max_bytes: int | None = None, register: bool = True,
                 estimated: bool = True):
        self.name = name
        self.run = run
        self.max_bytes = max_bytes
        self.last_used = time.monotonic()
        self.hits = self.misses = self.evictions = self.evicted_bytes = 0
        self.estimated = estimated
        if register:
            registry.register(self)

    def cost_bytes(self) -> int:  # pragma: no cover - overridden
        return 0

    def item_count(self) -> int:  # pragma: no cover - overridden
        return 0

    def max_items(self) -> int | None:
        return None

    def evict(self, nbytes: int) -> int:  # pragma: no cover - overridden
        return 0

    def clear(self) -> int:  # pragma: no cover - overridden
        return 0

    def stats(self) -> dict:
        return {"name": self.name, "run": self.run, "kind": self.kind, "items": self.item_count(),
                "bytes": self.cost_bytes(), "max_bytes": self.max_bytes, "max_items": self.max_items(),
                "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                "evicted_bytes": self.evicted_bytes, "last_used_s_ago": round(time.monotonic() - self.last_used, 1),
                "estimated": self.estimated}


class MappingCache(ManagedCache):
    """Registers an existing dict / OrderedDict cache (oldest-inserted first is evicted, ``max_items`` bound).

    For caches that predate the registry (studies / explain / insights / training state): the owner keeps using its
    mapping; it calls ``touch(hit)`` on lookups and ``added()`` after inserts so the registry sees use and size.
    Size per item: ``sizer(value)`` (default ``approx_sizeof``), measured at insert and remembered by key.
    """

    kind = "mapping"

    def __init__(self, name: str, mapping: dict, max_items: int | None = None, sizer=None, lock=None,
                 run: str | None = None, max_bytes: int | None = None, register: bool = True):
        super().__init__(name, run=run, max_bytes=max_bytes, register=register)
        self.mapping = mapping
        self._max_items = max_items
        self.sizer = sizer or approx_sizeof
        self.lock = lock or threading.RLock()
        self._sizes: dict = {}

    def max_items(self) -> int | None:
        return self._max_items

    def item_count(self) -> int:
        return len(self.mapping)

    def touch(self, hit: bool) -> None:
        self.last_used = time.monotonic()
        if hit:
            self.hits += 1
        else:
            self.misses += 1

    def added(self, key=None) -> None:
        """Call after inserting ``key`` (None: re-measure everything). Enforces max_items, then the global budget."""
        with self.lock:
            self.last_used = time.monotonic()
            if key is not None and key in self.mapping:
                self._sizes[key] = int(self.sizer(self.mapping[key]))
            elif key is None:
                self._sizes = {k: int(self.sizer(v)) for k, v in list(self.mapping.items())}
            if self._max_items is not None:
                while len(self.mapping) > self._max_items:
                    self._pop_oldest()
        registry.notify(self)

    def _pop_oldest(self) -> int:
        try:
            k = next(iter(list(self.mapping)))
        except StopIteration:
            return 0
        self.mapping.pop(k, None)
        b = self._sizes.pop(k, 0)
        self.evictions += 1
        self.evicted_bytes += b
        return b

    def _cost_locked(self) -> int:
        items = dict(list(self.mapping.items()))      # snapshot: owners without a lock may mutate concurrently
        for k in [k for k in self._sizes if k not in items]:
            self._sizes.pop(k, None)
        for k, v in items.items():
            if k not in self._sizes:
                self._sizes[k] = int(self.sizer(v))
        return sum(self._sizes.values())

    def cost_bytes(self) -> int:
        with self.lock:
            return self._cost_locked()

    def evict(self, nbytes: int) -> int:
        freed = 0
        with self.lock:
            self._cost_locked()
            while self.mapping and freed < nbytes:
                freed += self._pop_oldest()
        return freed

    def clear(self) -> int:
        with self.lock:
            b = self._cost_locked()
            self.mapping.clear()
            self._sizes.clear()
        return b


class ValueCache(ManagedCache):
    """Registers a single cached value held elsewhere (e.g. a parsed index in an extension's state dict).

    ``get()`` returns the value (None when not cached), ``drop()`` forgets it. Evicting drops the whole value.
    """

    kind = "value"

    def __init__(self, name: str, get, drop, run: str | None = None, register: bool = True):
        super().__init__(name, run=run, register=register)
        self._get, self._drop = get, drop
        self._size: tuple[int, int] | None = None     # (id of the value, bytes)

    def item_count(self) -> int:
        return 0 if self._get() is None else 1

    def max_items(self) -> int | None:
        return 1

    def cost_bytes(self) -> int:
        v = self._get()
        if v is None:
            return 0
        if self._size is None or self._size[0] != id(v):
            self._size = (id(v), int(approx_sizeof(v)))
        return self._size[1]

    def touch(self, hit: bool) -> None:
        self.last_used = time.monotonic()
        if hit:
            self.hits += 1
        else:
            self.misses += 1
            registry.notify(self)

    def evict(self, nbytes: int) -> int:
        b = self.cost_bytes()
        if b:
            self._drop()
            self.evictions += 1
            self.evicted_bytes += b
        return b

    def clear(self) -> int:
        b = self.cost_bytes()
        if b:
            self._drop()
        return b
