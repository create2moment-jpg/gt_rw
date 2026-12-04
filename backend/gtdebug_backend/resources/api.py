"""ResourceManager: the backend side of /api/x/resources/ (W24 Â§4) and the hooks other modules call.

One manager per server App (``manager(app)``, kept in ``app.ext_state["resources"]``). It owns
- the L1 ``DiskCache`` at the configured cache root (refused roots leave it ``None``: every disk operation is then
  refused, status explains why),
- the L0 sources (``[sources.<name>]``) wrapped in read-through ``CachedSource`` views,
- the ``Prefetcher``,
- the L2 view of the RAM ``registry`` (``registry.status()`` / ``registry.clear(scope)`` / ``registry.set_budget``;
  degrades to "RAM registry not available" when the module cannot be imported),
- the L3 reports posted by browsers (frame buffer ``stats()``).

Hooks for other modules:
- ``prefetch_focus(app, run, seq, frame)``: call when a frame is viewed (Sensor Player / frame routes); queues the
  read-ahead of the neighbouring frames (bundle files warmed into the OS page cache, Loomy datums L0 -> L1).
- ``attach_runs(app)``: lets the workbench list runs from the cache's ``bundles`` namespace (and
  ``[runs] search_paths``) in addition to artifacts/runs, without editing store.py (a ``Store`` subclass replaces
  ``app.store``; the primary runs dir keeps priority on name clashes).

Clear scopes: ``ram`` | ``disk`` | ``run:<id>`` | ``namespace:<raw|bundles|derived|thumbs>`` | ``all`` and the
persistent results tier (W30, resources/persist.py): ``derived`` (every persisted result), ``derived:run:<id>``
(results computed from that run), ``derived:producer:<name>`` (one producer). A derived scope also clears the
producers' RAM caches (all, or that run's entries) and drops queued write-behind writes of the scope. ``dry_run``
(default) returns exactly what would be freed. Disk deletion is confined to the cache root (DiskCache._safe_delete):
source data, the reference project and artifacts/runs are never touched.

Sources (``resources.sources.cache_local_sources``, hardware layer: off on SSD / NVMe): a plain ``local`` source
on a fast local disk is then read in place (no copy into ``raw``); mounted / slow sources are always cached.
"""
from __future__ import annotations

import collections
import contextlib
import functools
import os
import threading
import time
from typing import Any

from . import config as C
from . import persist as PS
from .disk import CacheError, DiskCache, disk_usage
from .prefetch import Prefetcher
from .sources import CachedSource, LocalSource, make_source

GB, MB = C.GB, C.MB
WARN_FRACTION = 0.9
CLIENT_REPORTS_MAX = 16
CLIENT_STALE_S = 60.0


class ResourceRefused(RuntimeError):
    """Disk-cache operation on a refused (unsafe) cache root."""


# ================================================================================================ L2 adapter


class RamLayer:
    """Adapter over gtdebug_backend.resources.registry (built by the RAM-cache owner)."""

    def __init__(self) -> None:
        self.reg: Any = None
        self.mod: Any = None
        self.reason: str | None = None
        try:
            from . import registry as mod
            self.mod = mod
            self.reg = getattr(mod, "registry", None) or (mod.get_registry() if hasattr(mod, "get_registry") else None)
            if self.reg is None:
                self.reason = "RAM registry not available (no registry object in resources/registry.py)"
        except Exception as e:  # missing or broken module: degrade, never break the API
            self.reason = f"RAM registry not available ({type(e).__name__}: {e})"

    @property
    def available(self) -> bool:
        return self.reg is not None

    def status(self) -> dict:
        if not self.available:
            return {"available": False, "reason": self.reason}
        try:
            return {"available": True, **self.reg.status()}
        except Exception as e:
            return {"available": False, "reason": f"registry.status() failed: {type(e).__name__}: {e}"}

    def clear(self, scope: str, dry_run: bool) -> dict:
        if not self.available:
            return {"available": False, "reason": self.reason, "freed_bytes": 0, "caches": []}
        try:
            return {"available": True, **self.reg.clear(scope, dry_run=dry_run)}
        except TypeError:  # an older registry without dry_run: estimate from status
            if dry_run:
                st = self.reg.status()
                rows = [c for c in st.get("caches", []) if scope in ("all", "ram") or c.get("run") == scope[4:]]
                return {"available": True, "scope": scope, "dry_run": True, "estimated": True,
                        "freed_bytes": sum(int(c.get("bytes") or 0) for c in rows),
                        "caches": [{"name": c.get("name"), "freed_bytes": c.get("bytes")} for c in rows]}
            return {"available": True, **self.reg.clear(scope)}

    def set_budget(self, max_mb: float, min_free_mb: float | None) -> dict | None:
        if not self.available or not hasattr(self.reg, "set_budget"):
            return None
        try:
            return self.reg.set_budget(max_mb, min_free_mb)
        except TypeError:
            return self.reg.set_budget(max_mb)

    def system_memory(self) -> dict | None:
        fn = getattr(self.mod, "system_memory", None) if self.mod else None
        return fn() if callable(fn) else None

    def process_rss(self) -> int | None:
        fn = getattr(self.mod, "process_rss_bytes", None) if self.mod else None
        return fn() if callable(fn) else None


# ================================================================================================ runs search path


def make_multi_root_store(primary: Any, extra_dirs: list[str]) -> Any:
    """A Store subclass instance listing runs from the primary runs dir plus ``extra_dirs`` (first root wins)."""
    from ..store import NotFound, Run, SchemaError, Store

    class MultiRootStore(Store):
        def __init__(self) -> None:
            super().__init__(primary.runs_dir)
            self.extra_dirs = [os.path.realpath(d) for d in extra_dirs
                               if os.path.normcase(os.path.realpath(d)) != os.path.normcase(self.runs_dir)]
            self._extra_runs: dict[str, Any] = {}
            self._xlock = threading.Lock()
            self.shadowed: list[dict] = []

        def _extra_keys(self, d: str) -> list[str]:
            if not os.path.isdir(d):
                return []
            return [n for n in sorted(os.listdir(d)) if not n.startswith(("_", ".")) and C.RUN_ID_RE.match(n)
                    and os.path.isfile(os.path.join(d, n, "manifest.json"))]

        def run_keys(self) -> list[str]:
            keys = list(super().run_keys())
            seen = set(keys)
            shadowed = []
            for d in self.extra_dirs:
                for k in self._extra_keys(d):
                    if k in seen:
                        shadowed.append({"run_id": k, "dir": d})
                        continue
                    seen.add(k)
                    keys.append(k)
            self.shadowed = shadowed
            return keys

        def location(self, run_key: str) -> str | None:
            if os.path.isfile(os.path.join(self.runs_dir, run_key, "manifest.json")):
                return self.runs_dir
            for d in self.extra_dirs:
                if os.path.isfile(os.path.join(d, run_key, "manifest.json")):
                    return d
            return None

        def list_runs(self) -> list[dict]:
            rows = []
            for k in self.run_keys():
                loc = self.location(k)
                try:
                    row = dict(self.get(k).summary_row())
                except SchemaError as e:
                    row = {"run_id": k, "error": e.message}
                row["storage"] = "runs" if loc == self.runs_dir else "cache"
                rows.append(row)
            return rows

        def get(self, run_key: str) -> Any:
            if not isinstance(run_key, str) or not C.RUN_ID_RE.match(run_key) or run_key.startswith(("_", ".")):
                raise NotFound(f"unknown run {run_key!r}")
            loc = self.location(run_key)
            if loc is None or loc == self.runs_dir:
                return super().get(run_key)
            path = os.path.join(loc, run_key)
            mtime = os.path.getmtime(os.path.join(path, "manifest.json"))
            with self._xlock:
                r = self._extra_runs.get(run_key)
                if r is not None and r.mtime == mtime and r.path == os.path.realpath(path):
                    return r
            r = Run(path, run_key)
            with self._xlock:
                prev = self._extra_runs.get(run_key)
                self._extra_runs[run_key] = r
            if prev is not None and prev is not r and hasattr(prev, "release"):
                with contextlib.suppress(Exception):
                    prev.release()
            return r

    return MultiRootStore()


def attach_runs(app: Any, mgr: ResourceManager | None = None) -> dict:
    """Make the cache's bundles (and configured search paths) visible in /api/runs. Idempotent."""
    mgr = mgr or manager(app)
    dirs = mgr.run_search_dirs()
    st = app.store
    if not dirs:
        return {"attached": False, "reason": "no search dirs (cache refused or attach disabled)", "dirs": []}
    if getattr(st, "extra_dirs", None) is not None:
        return {"attached": True, "dirs": st.extra_dirs, "shadowed": getattr(st, "shadowed", [])}
    try:
        app.store = make_multi_root_store(st, dirs)
    except Exception as e:  # store.py changed incompatibly: keep the primary store
        return {"attached": False, "reason": f"{type(e).__name__}: {e}", "dirs": dirs}
    return {"attached": True, "dirs": app.store.extra_dirs, "shadowed": []}


# ================================================================================================ manager


class ResourceManager:
    def __init__(self, cfg: dict | None = None, *, probe: Any = None) -> None:
        self.cfg = cfg or C.load_config()
        self.lock = threading.RLock()
        self.ram = RamLayer()
        self.disk: DiskCache | None = None
        self.problems: list[str] = list(self.cfg["cache"].get("problems") or [])
        self.root = self.cfg["cache"]["root"]
        if not self.problems:
            try:
                self.disk = self._make_disk(probe)
            except (OSError, CacheError) as e:
                self.problems.append(f"cache root unusable: {type(e).__name__}: {e}")
        if self.disk is not None:
            PS.adopt(self.disk)          # one DiskCache per root in this process (the W30 tier shares it)
        self.cache_local = cache_local_sources(self.cfg)
        self.sources: dict[str, Any] = {}
        self.cached: dict[str, CachedSource] = {}
        for name, scfg in (self.cfg.get("sources") or {}).items():
            src = make_source(name, scfg or {})
            self.sources[name] = src
            if self.disk is not None and isinstance(src, LocalSource):
                self.cached[name] = CachedSource(src, self.disk, listing_ttl_s=float(scfg.get("listing_ttl_s", 86400)),
                                                 groups=(f"dataset:{name}",),
                                                 cache_local=bool((scfg or {}).get("cache", self.cache_local)))
        p = self.cfg["prefetch"]
        self.prefetcher = Prefetcher(frames_ahead=int(p["frames_ahead"]), frames_behind=int(p["frames_behind"]),
                                     workers=int(p["workers"]), queue_max=int(p["queue_max"]),
                                     enabled=bool(p.get("enabled", True)))
        self.clients: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self.ram.set_budget(float(self.cfg["ram"]["max_mb"]), float(self.cfg["ram"].get("min_free_mb", 512)))

    def _make_disk(self, probe: Any) -> DiskCache:
        d = self.cfg["disk"]
        return DiskCache(self.root, max_bytes=int(float(d["max_gb"]) * GB), min_free_bytes=int(float(d["min_free_gb"]) * GB),
                         quotas={ns: int(float(d["quota_gb"].get(ns, d["max_gb"])) * GB) for ns in C.NAMESPACES},
                         probe=probe, running_stale_after_s=float(d.get("running_stale_after_h", 6)) * 3600,
                         auto_evict_captures=bool(d.get("auto_evict_captures", False)))

    def require_disk(self) -> DiskCache:
        if self.disk is None:
            raise ResourceRefused("disk cache unavailable: " + "; ".join(self.problems))
        return self.disk

    def run_search_dirs(self) -> list[str]:
        r = self.cfg.get("runs") or {}
        dirs = [os.path.expanduser(str(p)) for p in r.get("search_paths") or []]
        if self.disk is not None and r.get("attach_cache_bundles", True):
            dirs.insert(0, os.path.join(self.root, "bundles"))
        return dirs

    # ------------------------------------------------------------------ status
    def status(self, app: Any = None) -> dict:
        l1 = self.disk.stats() if self.disk is not None else None
        l2 = self.ram.status()
        now = time.time()
        clients = [{**c, "age_s": round(now - c["t"], 1), "stale": now - c["t"] > CLIENT_STALE_S}
                   for c in self.clients.values()]
        sysmem = self.ram.system_memory()
        try:
            du = disk_usage(self.root)
            sysdisk: dict | None = {"total": du.total, "used": du.used, "free": du.free, "path": self.root}
        except OSError:
            sysdisk = None
        out = {
            "cache": {"state": "ok" if self.disk is not None else "refused", "root": self.root,
                      "problems": self.problems, "config_file": self.cfg["cache"].get("config_file"),
                      "settings_file": os.path.join(self.root, C.SETTINGS_FILE) if self.disk else None},
            "l1": l1, "l2": l2,
            "l3": {"budget_bytes": int(float(self.cfg["browser"]["max_mb"]) * MB), "clients": clients},
            "system": {"ram": sysmem, "disk": sysdisk, "process_rss_bytes": self.ram.process_rss()},
            "prefetch": self.prefetcher.stats(),
            "sources": [{**s.describe(), **({"read_through": self.cached[n].stats()} if n in self.cached else {})}
                        for n, s in self.sources.items()],
            "limits": C.limits_view(self.cfg),
            "runs_search": self._runs_search(app),
            "derived": self.derived_status(),
            "io": {"mode": PS.io_mode(), "cache_local_sources": self.cache_local, "disk_class": PS.disk_class()},
        }
        out["warnings"] = warnings(out)
        return out

    def _runs_search(self, app: Any) -> dict:
        st = getattr(app, "store", None) if app is not None else None
        return {"dirs": self.run_search_dirs(), "attached": getattr(st, "extra_dirs", None) is not None,
                "primary": getattr(st, "runs_dir", None), "shadowed": getattr(st, "shadowed", [])}

    # ------------------------------------------------------------------ limits
    def limits(self) -> dict:
        return {"limits": C.limits_view(self.cfg), "ranges": {f"{a}.{b}": list(r) for (a, b), r in C.LIMIT_KEYS.items()},
                "settings_file": os.path.join(self.root, C.SETTINGS_FILE) if self.disk else None}

    def put_limits(self, patch: dict) -> dict:
        clean, probs = C.validate_limits(patch)
        if probs:
            raise ValueError("; ".join(probs))
        disk = self.require_disk()
        with self.lock:
            new = C.apply_limits(self.cfg, clean)
            if float(new["disk"]["min_free_gb"]) >= float(disk_usage(self.root).total) / GB:
                raise ValueError("disk.min_free_gb is larger than the drive")
            path = C.save_settings(self.root, clean)
            ram = self._apply(new, disk)
        return {"limits": C.limits_view(self.cfg), "saved_to": path, "ram": ram,
                "gc_preview": disk.gc(dry_run=True)}

    def apply_limits(self, clean: dict) -> dict:
        """Apply already-validated limits live without persisting them (W25 settings registry: the registry wrote
        <cache_root>/settings.json, or a reset fell back to the repo / default values)."""
        with self.lock:
            new = C.apply_limits(self.cfg, clean)
            ram = self._apply(new, self.disk)
        return {"limits": C.limits_view(self.cfg), "ram": ram}

    def _apply(self, new: dict, disk: DiskCache | None) -> Any:
        self.cfg = new
        d = new["disk"]
        if disk is not None:
            disk.max_bytes = int(float(d["max_gb"]) * GB)
            disk.min_free_bytes = int(float(d["min_free_gb"]) * GB)
            disk.quotas = {ns: int(float(d["quota_gb"].get(ns, d["max_gb"])) * GB) for ns in C.NAMESPACES}
        p = new["prefetch"]
        self.prefetcher.configure(frames_ahead=int(p["frames_ahead"]), frames_behind=int(p["frames_behind"]),
                                  workers=int(p["workers"]), queue_max=int(p["queue_max"]))
        return self.ram.set_budget(float(new["ram"]["max_mb"]), float(new["ram"].get("min_free_mb", 512)))

    # ------------------------------------------------------------------ persistent results tier (W30)
    def derived_status(self) -> dict:
        if self.disk is None:
            return {"available": False, "reason": "disk cache unavailable"}
        t = PS.view(self.disk)
        st = t.status() if t.enabled else {"available": False}
        proc = PS.tier()
        st["process_tier"] = proc is t
        if proc is not t:
            st["note"] = PS.status().get("reason") or "the backend's tier lives at another cache root"
        return st

    def clear_derived(self, scope: str, *, dry_run: bool = True, include_pinned: bool = False) -> dict:
        """``derived`` | ``derived:run:<id>`` | ``derived:producer:<name>``: disk objects (exact sizes from the index),
        the producers' RAM caches and queued writes of the scope."""
        rest = scope[len("derived:"):] if scope.startswith("derived:") else ""
        kind, _, arg = rest.partition(":")
        if scope != "derived":
            if kind not in ("run", "producer"):
                raise ValueError(f"unknown scope {scope!r} (derived | derived:run:<id> | derived:producer:<name>)")
            if kind == "run" and not C.RUN_ID_RE.match(arg):
                raise ValueError(f"invalid run id {arg!r}")
            if kind == "producer" and not arg:
                raise ValueError("derived:producer:<name> needs a producer name")
        disk = self.require_disk()
        t = PS.view(disk)
        dres = t.clear(scope, dry_run=dry_run, include_pinned=include_pinned)
        ram = self._clear_producer_ram("all" if scope == "derived" else kind, arg, dry_run)
        total = int(dres["selected"]["bytes"] if dry_run else (dres.get("result") or {}).get("freed_bytes", 0))
        total += int(ram["freed_bytes"])
        return {"scope": scope, "dry_run": dry_run, "disk": dres, "ram": ram, "total_bytes": total,
                "touches_only": self.root, "producers": sorted(PS.PRODUCERS)}

    def _clear_producer_ram(self, kind: str, arg: str, dry_run: bool) -> dict:
        """RAM caches of the producers (all / one producer's / one run's entries)."""
        names: set[str] = set()
        for p in PS.PRODUCERS.values():
            if kind != "producer" or p.name == arg:
                names.update(p.ram_caches)
        rows: list[dict] = []
        total = 0
        if not self.ram.available:
            return {"available": False, "freed_bytes": 0, "caches": []}
        for c in self.ram.reg.caches():
            if c.name not in names:
                continue
            if kind == "run":
                if getattr(c, "shared_by_run", False):
                    b = int(c.run_bytes(arg) if dry_run else c.drop_run(arg))
                elif getattr(c, "run", None) == arg:
                    b = int(c.cost_bytes() if dry_run else c.clear())
                else:
                    continue
            else:
                b = int(c.cost_bytes() if dry_run else c.clear())
            rows.append({"name": c.name, "freed_bytes": b})
            total += b
        return {"available": True, "freed_bytes": total, "caches": rows, "dry_run": dry_run}

    # ------------------------------------------------------------------ clear / gc / pins
    def clear(self, scope: str, *, dry_run: bool = True, include_pinned: bool = False,
              include_stale_running: bool = False) -> dict:
        scope = (scope or "").strip()
        if scope == "derived" or scope.startswith("derived:"):
            return self.clear_derived(scope, dry_run=dry_run, include_pinned=include_pinned)
        kind, _, arg = scope.partition(":")
        if scope not in ("ram", "disk", "all") and kind not in ("run", "namespace"):
            raise ValueError(f"unknown scope {scope!r} (ram | disk | run:<id> | namespace:<n> | all | derived | "
                             "derived:run:<id> | derived:producer:<name>)")
        if kind == "run" and not C.RUN_ID_RE.match(arg):
            raise ValueError(f"invalid run id {arg!r}")
        if kind == "namespace" and arg not in C.NAMESPACES:
            raise ValueError(f"unknown namespace {arg!r} ({', '.join(C.NAMESPACES)})")
        res: dict[str, Any] = {"scope": scope, "dry_run": dry_run}
        total = 0
        if scope in ("ram", "all") or kind == "run":
            ram = self.ram.clear("all" if scope in ("ram", "all") else scope, dry_run)
            res["ram"] = ram
            total += int(ram.get("freed_bytes") or 0)
            if scope in ("ram", "all"):
                res["prefetch"] = {"queued": self.prefetcher.stats()["queue_len"]} if dry_run else self.prefetcher.clear()
        if scope in ("disk", "all") or kind in ("run", "namespace"):
            disk = self.require_disk()
            dres = disk.clear("disk" if scope in ("disk", "all") else scope, dry_run=dry_run,
                              include_pinned=include_pinned, include_stale_running=include_stale_running)
            res["disk"] = dres
            total += int(dres["result"]["freed_bytes"] if not dry_run else dres["selected"]["bytes"])
        res["total_bytes"] = total
        res["touches_only"] = self.root
        return res

    def gc(self, dry_run: bool = True) -> dict:
        return self.require_disk().gc(dry_run=dry_run)

    def pin(self, group: str, on: bool) -> dict:
        disk = self.require_disk()
        if on:
            disk.pin(group)
            return {"pinned": group, "pins": disk.pins()}
        return {"unpinned": group, "existed": disk.unpin(group), "pins": disk.pins()}

    def verify(self, limit: int | None = None) -> dict:
        return self.require_disk().verify(limit=limit)

    # ------------------------------------------------------------------ L3 reports
    def report_client(self, body: dict) -> dict:
        cid = str(body.get("client_id") or "browser")[:64]
        fb = body.get("frame_buffer") if isinstance(body.get("frame_buffer"), dict) else None
        rec = {"client_id": cid, "t": time.time(), "frame_buffer": fb,
               "js_heap_bytes": body.get("js_heap_bytes") if isinstance(body.get("js_heap_bytes"), (int, float)) else None}
        with self.lock:
            self.clients[cid] = rec
            self.clients.move_to_end(cid)
            while len(self.clients) > CLIENT_REPORTS_MAX:
                self.clients.popitem(last=False)
        return {"ok": True}

    # ------------------------------------------------------------------ prefetch
    def prefetch_focus(self, app: Any, run_id: str, seq: str, frame: int) -> dict:
        run = app.store.get(run_id)
        frames = run.seq_frames.get(seq)
        if not frames or frame not in frames:
            raise KeyError(f"run {run_id!r}: no frame {seq}/{frame}")
        if self.disk is not None:
            with contextlib.suppress(CacheError):
                self.disk.touch("bundle:" + run_id)
        src = None
        sname = ((run.manifest.get("source") or {}).get("cache") or {}).get("source")
        if sname in self.cached:
            src = self.cached[sname]

        def items_of(pos: int) -> list:
            ix = frames[pos]
            items: list = [functools.partial(_warm, run.frame_path(seq, ix))]
            try:
                fr = run.frame(seq, ix)
            except Exception:
                return items
            with contextlib.suppress(Exception):
                for p in run.tensor_paths(seq, ix):
                    items.append(functools.partial(_warm, p))
            for cam in fr.get("cameras") or []:
                rel = cam.get("image") if isinstance(cam, dict) else None
                if isinstance(rel, str) and ".." not in rel:
                    items.append(functools.partial(_warm, os.path.join(run.path, *rel.split("/"))))
            if src is not None:
                for d in ((fr.get("loomy") or {}).get("datums") or []):
                    rel = d.get("rel") if isinstance(d, dict) else None
                    if isinstance(rel, str):
                        items.append(functools.partial(_ensure, src, rel))
            return items

        return self.prefetcher.focus(f"{run_id}/{seq}", frames.index(frame), len(frames), items_of)

    def close(self) -> None:
        self.prefetcher.close()
        if self.disk is not None:
            self.disk.close()


def _ensure(src: CachedSource, rel: str, cancelled: Any) -> bool:
    return src.ensure(rel, cancel=cancelled)


def _warm(path: str, cancelled: Any) -> bool:
    """Read a file into the OS page cache (data discarded). True if it exists."""
    try:
        with open(path, "rb") as fh:
            while fh.read(1 << 20):
                if cancelled():
                    break
        return True
    except OSError:
        return False


def cache_local_sources(cfg: dict) -> bool:
    """``resources.sources.cache_local_sources``: the settings registry (hardware layer: false on SSD / NVMe), else
    True (copy local sources into ``raw``). A source's own ``cache = true|false`` in cache.toml wins."""
    with contextlib.suppress(Exception):
        from ..settings.api import safe_get
        got = safe_get("resources.sources.cache_local_sources", None)
        if isinstance(got, bool):
            return got
    return True


def warnings(st: dict) -> list[dict]:
    """Near-limit warnings for the Resources tab (pure; tested)."""
    out: list[dict] = []
    if st["cache"]["state"] != "ok":
        out.append({"level": "error", "layer": "L1", "text": "disk cache refused: " + "; ".join(st["cache"]["problems"])})
    l1 = st.get("l1")
    if l1:
        if l1["max_bytes"] and l1["total_bytes"] >= WARN_FRACTION * l1["max_bytes"]:
            out.append({"level": "warn", "layer": "L1", "text": f"disk cache at {100 * l1['total_bytes'] / l1['max_bytes']:.0f} % of max"})
        for ns, v in l1["namespaces"].items():
            if v["quota_bytes"] and v["bytes"] >= WARN_FRACTION * v["quota_bytes"]:
                out.append({"level": "warn", "layer": "L1", "text": f"namespace {ns} at {100 * v['bytes'] / v['quota_bytes']:.0f} % of its quota"})
        d = l1["disk"]
        if d["free"] < 1.2 * l1["min_free_bytes"]:
            out.append({"level": "error" if d["free"] < l1["min_free_bytes"] else "warn", "layer": "disk",
                        "text": f"drive free {d['free'] / GB:.1f} GB near the floor min_free {l1['min_free_bytes'] / GB:.1f} GB"})
        for r in l1["runs"]:
            if r["live"].get("stale"):
                out.append({"level": "warn", "layer": "L1", "text": f"run {r['run_id']}: progress.json says running but "
                            f"was not updated for {r['live']['updated_age_s'] / 3600:.1f} h (crashed capture?)"})
        if l1.get("partial_bytes"):
            out.append({"level": "info", "layer": "L1", "text": f"{l1['partial_bytes'] / MB:.1f} MB of partial downloads (resumable)"})
    l2 = st.get("l2") or {}
    if not l2.get("available"):
        out.append({"level": "info", "layer": "L2", "text": l2.get("reason") or "RAM registry not available"})
    elif l2.get("budget_bytes") and l2.get("used_bytes", 0) >= WARN_FRACTION * l2["budget_bytes"]:
        out.append({"level": "warn", "layer": "L2", "text": f"RAM caches at {100 * l2['used_bytes'] / l2['budget_bytes']:.0f} % of the budget"})
    ram = (st.get("system") or {}).get("ram") or {}
    tot = ram.get("total_bytes") or ram.get("total")
    av = ram.get("available_bytes") if ram.get("available_bytes") is not None else ram.get("available")
    if tot and av is not None and av < 0.1 * tot:
        out.append({"level": "warn", "layer": "system", "text": f"system RAM low: {av / GB:.1f} GB available of {tot / GB:.1f} GB"})
    for c in (st.get("l3") or {}).get("clients") or []:
        fb = c.get("frame_buffer") or {}
        bud = fb.get("max_bytes") or st["l3"]["budget_bytes"]
        if bud and (fb.get("bytes") or 0) >= WARN_FRACTION * bud:
            out.append({"level": "warn", "layer": "L3", "text": f"browser {c['client_id']}: frame buffer near its budget"})
    return out


# ================================================================================================ per-app singleton

_mlock = threading.Lock()


def manager(app: Any) -> ResourceManager:
    st = app.ext_state.setdefault("resources", {})
    m = st.get("manager")
    if m is None:
        with _mlock:
            m = st.get("manager")
            if m is None:
                injected = st.get("config") is not None
                m = ResourceManager(st.get("config"))
                st["manager"] = m
                if not injected:   # W25: limits from the hardware (auto) / env layers of the settings registry
                    with contextlib.suppress(Exception):
                        from ..settings.api import apply_resources, registry_for
                        apply_resources(app, registry_for(app))
                if (m.cfg.get("runs") or {}).get("attach_cache_bundles", True) or (m.cfg.get("runs") or {}).get("search_paths"):
                    st["attach"] = attach_runs(app, m)
    return m


def prefetch_focus(app: Any, run_id: str, seq: str, frame: int) -> dict | None:
    """Hook for the frame routes / Sensor Player: never raises, never blocks (enqueue only). Uses the resource
    manager only when it exists (the server creates it at start-up): a frame request never creates it (creating it
    attaches the data-cache runs, which must not be a side effect of viewing a frame)."""
    try:
        m = (getattr(app, "ext_state", {}).get("resources") or {}).get("manager")
        if m is None:
            return None
        return m.prefetch_focus(app, run_id, seq, frame)
    except Exception:
        return None
