"""Read the Loomy test data through the workbench disk cache (W24): ``paths.use_io(CachedIO(...))``.

Every file the readers touch (Delta commits, parquet parts, data_lake JPEG / PCD / JSON) goes through
``gtdebug_backend.resources.sources.CachedSource``: data_lake files are keyed by their Loomy digest (verified:
digest = sha256 of the content), the rest by (source, path); directory listings, stats and link resolutions are
cached with the source's TTL. After the first open, a second open of the same dataset never touches the source.

Usage::

    from gtdebug_loomy_direct import cache_io, paths
    cio = cache_io.open_cached(data_root)            # cache root / limits from config/cache.toml (+ env)
    with paths.use_io(cio):
        lay = dataset.SplitLayout.resolve(data_root, "tiny_test"); ...
    cio.source.ops                                   # Counter of source operations (list / stat / open / bytes)
"""
from __future__ import annotations

import hashlib
import os
import posixpath
import sys
from pathlib import Path
from typing import Any

from .paths import LocalIO, strip_long

WS = Path(__file__).resolve().parents[3]


def import_resources() -> Any:
    """The backend's resources package (stdlib only); adds <workspace>/backend to sys.path."""
    be = str(WS / "backend")
    if be not in sys.path:
        sys.path.insert(0, be)
    from gtdebug_backend.resources import config, disk, sources
    return config, disk, sources


class CachedIO:
    """paths.IO backend over a CachedSource rooted at ``base`` (paths outside ``base`` are read directly)."""

    def __init__(self, base: str, cached: Any) -> None:
        self.base = os.path.abspath(base)
        self.cs = cached
        self.source = cached.source
        self._local = LocalIO()

    # ------------------------------------------------------------------ path mapping
    def rel(self, p: str) -> str | None:
        a = os.path.abspath(strip_long(os.fspath(p)))
        b = self.base
        if os.path.normcase(a) == os.path.normcase(b):
            return ""
        prefix = os.path.normcase(b.rstrip(os.sep) + os.sep)
        if not os.path.normcase(a).startswith(prefix):
            return None
        return a[len(prefix):].replace(os.sep, "/")

    def _abs(self, rel: str) -> str:
        return os.path.join(self.base, *rel.split("/")) if rel else self.base

    def _link_rel(self, rel: str, target: str) -> str | None:
        t = strip_long(target).replace("\\", "/")
        if os.path.isabs(t) or (len(t) > 1 and t[1] == ":"):
            return self.rel(t)
        joined = posixpath.normpath(posixpath.join(posixpath.dirname(rel), t))
        return None if joined.startswith("..") else ("" if joined == "." else joined)

    def _follow(self, rel: str, hops: int = 8) -> tuple[str, dict]:
        """Follow OS symlinks (not git placeholders) -> (rel, stat)."""
        for _ in range(hops):
            st = self.cs.stat(rel)
            if st.get("type") != "link":
                return rel, st
            nxt = self._link_rel(rel, st.get("target") or "")
            if nxt is None:
                return rel, {"type": "outside"}
            rel = nxt
        raise OSError(f"too many link hops at {rel}")

    # ------------------------------------------------------------------ IO protocol
    def listdir(self, p: str) -> list[str]:
        r = self.rel(p)
        if r is None:
            return self._local.listdir(p)
        r, _ = self._follow(r)
        return sorted(self.cs.list(r))

    def is_dir(self, p: str) -> bool:
        r = self.rel(p)
        if r is None:
            return self._local.is_dir(p)
        try:
            return self._follow(r)[1].get("type") == "dir"
        except OSError:
            return False

    def is_file(self, p: str) -> bool:
        r = self.rel(p)
        if r is None:
            return self._local.is_file(p)
        try:
            return self._follow(r)[1].get("type") == "file"
        except OSError:
            return False

    def lexists(self, p: str) -> bool:
        r = self.rel(p)
        if r is None:
            return self._local.lexists(p)
        return self.cs.stat(r).get("type") != "missing"

    def read_bytes(self, p: str) -> bytes:
        r = self.rel(p)
        if r is None:
            return self._local.read_bytes(p)
        r, _ = self._follow(r)
        return self.cs.read_bytes(r)

    def file_size(self, p: str) -> int:
        r = self.rel(p)
        if r is None:
            return self._local.file_size(p)
        return int(self._follow(r)[1].get("size") or 0)

    def resolve_link(self, p: str, max_hops: int = 8) -> Path:
        """As LocalIO.resolve_link (OS symlinks and git text placeholders), answered from the cache."""
        r = self.rel(p)
        if r is None:
            return self._local.resolve_link(p, max_hops)
        for _ in range(max_hops):
            st = self.cs.stat(r)
            if st.get("type") == "link":
                nxt = self._link_rel(r, st.get("target") or "")
                if nxt is None:
                    return self._local.resolve_link(self._abs(r), max_hops)
                r = nxt
                continue
            if st.get("type") == "file" and int(st.get("size") or 0) < 256:
                target = self.cs.read_bytes(r).decode("utf-8", errors="replace").strip()
                cand = self._link_rel(r, target) if target and "\n" not in target else None
                if cand is not None and self.cs.stat(cand).get("type") not in ("missing", None):
                    r = cand
                    continue
            return Path(self._abs(r))
        raise OSError(f"too many link hops resolving {p}")

    def stats(self) -> dict:
        return self.cs.stats()


def source_name_for(base: str) -> str:
    return "local_" + hashlib.sha256(os.path.normcase(os.path.abspath(base)).encode()).hexdigest()[:10]


def open_cached(data_root: str, *, cache_root: str | None = None, source_name: str | None = None,
                listing_ttl_s: float | None = None, offline: bool = False, probe: Any = None,
                simulate_remote: tuple[float, float] | None = None) -> CachedIO:
    """A CachedIO for ``data_root`` with the configured cache (``cache_root`` overrides the configured root).

    The source name is the configured ``[sources.<name>]`` whose base_path is ``data_root``, else a stable
    ``local_<hash>``. Raises ConfigError when the cache root is refused.
    """
    config, disk, sources = import_resources()
    env = dict(os.environ)
    if cache_root:
        env["GTWB_CACHE_ROOT"] = cache_root
    cfg = config.load_config(env=env)
    if cfg["cache"]["problems"]:
        raise config.ConfigError("cache root refused: " + "; ".join(cfg["cache"]["problems"]))
    name, ttl = source_name, listing_ttl_s
    for n, s in (cfg.get("sources") or {}).items():
        bp = s.get("base_path")
        if bp and os.path.normcase(os.path.abspath(bp)) == os.path.normcase(os.path.abspath(data_root)):
            name = name or n
            ttl = float(s.get("listing_ttl_s", 86400)) if ttl is None else ttl
    name = name or source_name_for(data_root)
    d = cfg["disk"]
    gb = config.GB
    dc = disk.DiskCache(cfg["cache"]["root"], max_bytes=int(d["max_gb"] * gb), min_free_bytes=int(d["min_free_gb"] * gb),
                        quotas={ns: int(float(d["quota_gb"].get(ns, d["max_gb"])) * gb) for ns in config.NAMESPACES},
                        probe=probe, regenerable_kinds=("loomy_direct",))
    src: Any = sources.LocalSource(name, data_root)
    if simulate_remote:
        src = sources.SimulatedRemote(src, latency_s=simulate_remote[0], mb_per_s=simulate_remote[1])
    cs = sources.CachedSource(src, dc, listing_ttl_s=86400.0 if ttl is None else ttl, groups=(f"dataset:{name}",),
                              offline=offline)
    return CachedIO(data_root, cs)
