"""L0 source adapters and the read-through into the L1 disk cache (W24 §3).

Adapters (``make_source``):
  local     a local folder (e.g. the Loomy test data)                       implemented
  mounted   a mounted share (NFS / SMB / sshfs / blobfuse mount point)      implemented (as local, marked slow)
  remote    azure_blob / adls / https / s3                                  documented stub: ``SourceNotConfigured``
  loomy_runtime                                                             documented stub (runs in the model env)

Owner decision 2026-11-30: the production remote Loomy base path is Azure Blob over HTTPS, and **Loomy does the
loading (auth included) during eval**; the capture adapter writes bundles straight into the cache root's
``bundles`` namespace. Direct Azure access by this tool is intentionally not implemented (no Azure library).

:class:`CachedSource` reads a source through the cache: a file whose name is a Loomy datum digest
(``data_lake/<sha256>.<ext>``) is keyed by that digest and verified (digest = sha256 of the content, checked on all
358 test-data files); other files are keyed by (source, path) and, unless immutable (Delta commits, parquet parts,
data_lake files), by (size, mtime) too. Directory listings and stats are cached with a TTL (``listing_ttl_s``;
-1 = never revalidate, 0 = always). Within the TTL a second open never touches the source.

``cache_local=False`` (``resources.sources.cache_local_sources``, the hardware layer's choice on SSD / NVMe): a plain
``local`` source is read **in place** - no copy into ``raw`` (it already is a fast local disk); listings / stats
stay cached. Mounted / slow sources are always copied.
"""
from __future__ import annotations

import collections
import fnmatch
import hashlib
import os
import posixpath
import re
import threading
import time
from typing import IO, Any, Protocol

from .disk import CacheError, CacheFull, DiskCache

DIGEST_NAME_RE = re.compile(r"^([0-9a-f]{64})\.[A-Za-z0-9]{1,8}$")
DEFAULT_IMMUTABLE = ("*/_delta_log/*.json", "*.parquet", "*/data_lake/*", "data_lake/*")
STREAM_THRESHOLD: int = 64 * 1024 * 1024
REMOTE_KINDS = ("azure_blob", "adls", "https", "s3", "gcs")


class SourceError(OSError):
    pass


class SourceNotConfigured(SourceError):
    pass


class SourceAdapter(Protocol):
    name: str
    kind: str
    ops: collections.Counter

    def list(self, rel: str) -> list[str]: ...
    def stat(self, rel: str) -> dict: ...
    def open(self, rel: str, offset: int = 0) -> Any: ...
    def describe(self) -> dict: ...


def clean_rel(rel: str) -> str:
    """Normalised relative POSIX path inside a source; refuses absolute paths and '..'."""
    r = (rel or "").replace("\\", "/")
    if r.startswith("/"):
        raise SourceError(f"illegal source path {rel!r} (absolute)")
    r = r.strip("/")
    if r in ("", "."):
        return ""
    parts = r.split("/")
    if any(p in ("..", "") for p in parts) or re.match(r"^[A-Za-z]:", r):
        raise SourceError(f"illegal source path {rel!r}")
    return posixpath.normpath(r)


def _long(p: str) -> str:
    """Windows MAX_PATH prefix (Loomy table folders carry 64-hex suffixes); identity on POSIX."""
    if os.name == "nt" and not p.startswith("\\\\?\\"):  # pragma: no cover - Windows only
        p = os.path.abspath(p)
        return "\\\\?\\UNC\\" + p[2:] if p.startswith("\\\\") else "\\\\?\\" + p
    return p


class LocalSource:
    """A local (or mounted) folder. Symlinks are reported, never followed outside the base by the cache layer."""

    kind = "local"

    def __init__(self, name: str, base_path: str, *, slow: bool = False) -> None:
        self.name = name
        # "" = not configured; never os.path.abspath("") (that would silently read the current directory)
        self.base = os.path.abspath(base_path) if base_path else ""
        self.slow = slow
        self.ops: collections.Counter = collections.Counter()
        self._lock = threading.Lock()

    def _abs(self, rel: str) -> str:
        if not self.base:
            raise SourceNotConfigured(f"source {self.name!r} has no base_path on this machine "
                                      "(set the reference path or base_path)")
        r = clean_rel(rel)
        return os.path.join(self.base, *r.split("/")) if r else self.base

    def _op(self, what: str, n: int = 1) -> None:
        with self._lock:
            self.ops[what] += n

    def list(self, rel: str) -> list[str]:
        self._op("list")
        return sorted(os.listdir(_long(self._abs(rel))))

    def stat(self, rel: str) -> dict:
        self._op("stat")
        p = self._abs(rel)
        try:
            st = os.lstat(_long(p))
        except FileNotFoundError:
            return {"type": "missing"}
        if os.path.islink(_long(p)):
            return {"type": "link", "target": os.readlink(_long(p)), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        if os.path.isdir(_long(p)):
            return {"type": "dir", "mtime_ns": st.st_mtime_ns}
        return {"type": "file", "size": st.st_size, "mtime_ns": st.st_mtime_ns}

    def open(self, rel: str, offset: int = 0) -> Any:
        self._op("open")
        fh = _CountingReader(open(_long(self._abs(rel)), "rb"), self)  # noqa: SIM115 - the caller closes it
        if offset:
            fh.seek(offset)
        return fh

    def describe(self) -> dict:
        return {"name": self.name, "kind": self.kind, "base_path": self.base, "configured": bool(self.base) and os.path.isdir(self.base),
                "slow": self.slow}


class MountedSource(LocalSource):
    """A mounted share (NFS / SMB / sshfs / blobfuse). Same code path as local; marked slow so the prefetcher and
    the UI treat it as remote-like."""

    kind = "mounted"

    def __init__(self, name: str, base_path: str) -> None:
        super().__init__(name, base_path, slow=True)


class _CountingReader:
    def __init__(self, fh: IO[bytes], src: LocalSource) -> None:
        self._fh = fh
        self._src = src

    def read(self, n: int = -1) -> bytes:
        b = self._fh.read(n)
        self._src._op("bytes_read", len(b))
        return b

    def seek(self, off: int) -> int:
        return self._fh.seek(off)

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> _CountingReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class RemoteSourceStub:
    """Documented stub for remote kinds. Remote data arrives via Loomy during eval (the capture writes bundles into
    the cache); direct Azure access is intentionally not implemented."""

    def __init__(self, name: str, kind: str, cfg: dict) -> None:
        self.name = name
        self.kind = kind
        self.cfg = cfg
        self.ops: collections.Counter = collections.Counter()

    def needs(self) -> list[str]:
        if self.kind in ("azure_blob", "adls", "https"):
            return ["intentionally not implemented: remote Loomy data arrives via Loomy during eval (adapters/capture "
                    "writes bundles into the cache root's bundles namespace)",
                    "a direct adapter would need: azure-storage-blob (or azure-storage-file-datalake) + azure-identity "
                    "(DefaultAzureCredential / managed identity / SAS token), the account URL "
                    "https://<account>.blob.core.windows.net, the container and the dataset prefix, and owner "
                    "approval to install them (blocker B3)",
                    "alternative without code: mount the container (blobfuse2 on Linux) and use kind = \"mounted\""]
        if self.kind == "s3":
            return ["not implemented: would need boto3 + credentials; or mount (s3fs / mountpoint-s3) as kind mounted"]
        return [f"not implemented: {self.kind}"]

    def _refuse(self, *_a: Any, **_k: Any) -> Any:
        raise SourceNotConfigured(f"source {self.name!r} ({self.kind}) is not configured: " + "; ".join(self.needs()))

    list = _refuse
    stat = _refuse
    open = _refuse

    def describe(self) -> dict:
        return {"name": self.name, "kind": self.kind, "configured": False, "needs": self.needs(),
                "base_path": self.cfg.get("base_path")}


class LoomyRuntimeStub(RemoteSourceStub):
    def needs(self) -> list[str]:
        return ["the Loomy runtime lives in the model environment (pyarrow, deltalake, azure SDKs; decision 0001): run "
                "adapters/capture (run_capture / --no-model) there; its bundles land in the cache's bundles namespace"]


class SimulatedRemote:
    """Wrap a source with latency and bandwidth (to measure the cache / prefetch effect of a slow remote link)."""

    def __init__(self, inner: LocalSource, latency_s: float = 0.02, mb_per_s: float = 50.0) -> None:
        self.inner = inner
        self.name, self.kind = inner.name, "simulated_remote"
        self.latency_s, self.bps = latency_s, mb_per_s * 1024 * 1024
        self.ops = inner.ops

    def list(self, rel: str) -> list[str]:
        time.sleep(self.latency_s)
        return self.inner.list(rel)

    def stat(self, rel: str) -> dict:
        time.sleep(self.latency_s)
        return self.inner.stat(rel)

    def open(self, rel: str, offset: int = 0) -> Any:
        time.sleep(self.latency_s)
        fh = self.inner.open(rel, offset)
        outer = self

        class _Slow:
            def read(self, n: int = -1) -> bytes:
                b = fh.read(n)
                time.sleep(len(b) / outer.bps)
                return b

            def close(self) -> None:
                fh.close()

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *exc: object) -> None:
                self.close()

        return _Slow()

    def describe(self) -> dict:
        return {**self.inner.describe(), "kind": self.kind, "latency_s": self.latency_s}


def _base_path(cfg: dict) -> str:
    """``base_path`` with ``~`` and ``{reference}`` (the per-machine reference checkout) expanded; "" if unknown."""
    raw = str(cfg.get("base_path") or "")
    if "{reference}" in raw:
        from .config import reference_root
        ref = reference_root()
        if not ref:
            return ""
        raw = raw.replace("{reference}", ref)
    return os.path.expanduser(raw)


def make_source(name: str, cfg: dict) -> Any:
    kind = (cfg or {}).get("kind", "local")
    if kind == "local":
        return LocalSource(name, _base_path(cfg))
    if kind == "mounted":
        return MountedSource(name, _base_path(cfg))
    if kind == "loomy_runtime":
        return LoomyRuntimeStub(name, kind, cfg)
    return RemoteSourceStub(name, kind, cfg)


# ================================================================================================ read-through


class CachedSource:
    """Read-through view of a source: data from L1 when present, else from L0 (then stored in L1)."""

    def __init__(self, source: Any, cache: DiskCache, *, listing_ttl_s: float = 86400.0,
                 immutable_globs: tuple[str, ...] = DEFAULT_IMMUTABLE, groups: tuple[str, ...] = (),
                 offline: bool = False, cache_local: bool = True) -> None:
        self.source = source
        self.cache = cache
        self.ttl = listing_ttl_s
        self.immutable = immutable_globs
        self.groups = tuple(groups)
        self.offline = offline  # never touch the source; a miss raises SourceError
        self.counters: collections.Counter = collections.Counter()
        self.sid = source.name
        # read a fast local source in place (never for mounted / slow / remote kinds)
        self.in_place = (not cache_local and getattr(source, "kind", "") == "local"
                         and not getattr(source, "slow", True) and not offline)

    def source_path(self, rel: str) -> str | None:
        """Absolute path of ``rel`` in a local source read in place (None otherwise)."""
        if not self.in_place:
            return None
        return self.source._abs(clean_rel(rel))

    def _mk(self, what: str, rel: str) -> str:
        return f"src:{self.sid}:{what}:{rel}"

    def _ttl(self) -> float | None:
        return None if self.ttl < 0 else self.ttl

    # --------------------------------------------------------------- metadata
    def stat(self, rel: str) -> dict:
        rel = clean_rel(rel)
        k = self._mk("stat", rel)
        v = self.cache.meta_get(k, self._ttl())
        if v is not None:
            self.counters["meta_hits"] += 1
            return v
        if self.offline:
            v = self.cache.meta_get(k)
            if v is not None:
                return v
            raise SourceError(f"offline: {rel} not cached")
        self.counters["meta_misses"] += 1
        v = self.source.stat(rel)
        self.cache.meta_put(k, v)
        return v

    def list(self, rel: str) -> list[str]:
        rel = clean_rel(rel)
        k = self._mk("list", rel)
        v = self.cache.meta_get(k, self._ttl())
        if v is not None:
            self.counters["meta_hits"] += 1
            return v
        if self.offline:
            v = self.cache.meta_get(k)
            if v is not None:
                return v
            raise SourceError(f"offline: listing of {rel} not cached")
        self.counters["meta_misses"] += 1
        v = self.source.list(rel)
        self.cache.meta_put(k, v)
        return v

    # --------------------------------------------------------------- data
    def is_immutable(self, rel: str) -> bool:
        return any(fnmatch.fnmatchcase(rel, g) for g in self.immutable)

    def key_for(self, rel: str) -> tuple[str, bool]:
        """(cache key, is_digest)."""
        m = DIGEST_NAME_RE.match(posixpath.basename(rel))
        if m and posixpath.basename(posixpath.dirname(rel)) == "data_lake":
            return m.group(1), True
        if self.is_immutable(rel):
            return hashlib.sha256(f"{self.sid}\0{rel}".encode()).hexdigest(), False
        st = self.stat(rel)
        return hashlib.sha256(f"{self.sid}\0{rel}\0{st.get('size')}\0{st.get('mtime_ns')}".encode()).hexdigest(), False

    def cached_path(self, rel: str) -> str | None:
        if self.in_place:
            return self.source_path(rel)
        key, _ = self.key_for(clean_rel(rel))
        return self.cache.get_path(key, "raw")

    def read_bytes(self, rel: str) -> bytes:
        rel = clean_rel(rel)
        if self.in_place:
            with self.source.open(rel) as fh:
                data = fh.read()
            self.counters["in_place"] += 1
            self.counters["in_place_bytes"] += len(data)
            return data
        key, is_digest = self.key_for(rel)
        data = self.cache.read_bytes(key, "raw")
        if data is not None:
            self.counters["hits"] += 1
            self.counters["hit_bytes"] += len(data)
            return data
        if self.offline:
            raise SourceError(f"offline: {rel} not cached")
        self.counters["misses"] += 1
        return self._fetch(rel, key, is_digest)

    def ensure(self, rel: str, cancel: Any = None) -> bool:
        """Bring ``rel`` into L1 without returning the data (prefetch). True if it was fetched now."""
        rel = clean_rel(rel)
        if self.in_place:
            return False            # nothing to copy: the source is read where it is
        key, is_digest = self.key_for(rel)
        if self.cache.entry(key) is not None and os.path.isfile(self.cache.object_path(key)):
            return False
        self._fetch(rel, key, is_digest, cancel=cancel, want_data=False)
        return True

    def _fetch(self, rel: str, key: str, is_digest: bool, cancel: Any = None, want_data: bool = True) -> bytes:
        st = self.stat(rel)
        size = int(st.get("size") or 0)
        src = f"{self.sid}:{rel}"
        if size >= STREAM_THRESHOLD or not want_data:
            try:
                p = self.cache.put_stream(key, lambda off: self.source.open(rel, off), size, "raw", refs=self.groups,
                                          source=src, expected_sha256=key if is_digest else None,
                                          source_tag=f"{st.get('size')}:{st.get('mtime_ns')}", cancel=cancel)
                self.counters["fetched_bytes"] += size
                if not want_data:
                    return b""
                with open(p, "rb") as fh:
                    return fh.read()
            except CacheFull:
                self.counters["uncached"] += 1
                if not want_data:
                    return b""
        with self.source.open(rel) as fh:
            data = fh.read()
        self.counters["fetched_bytes"] += len(data)
        if is_digest and hashlib.sha256(data).hexdigest() != key:
            raise CacheError(f"integrity: {rel}: content sha256 does not match its digest name")
        try:
            self.cache.put_bytes(key, data, "raw", refs=self.groups, source=src, digest_key=is_digest)
        except CacheFull:
            self.counters["uncached"] += 1
        return data

    def stats(self) -> dict:
        look = self.counters["hits"] + self.counters["misses"]
        return {"source": self.source.describe(), **dict(self.counters), "in_place": self.in_place,
                "hit_rate": self.counters["hits"] / look if look else None, "source_ops": dict(self.source.ops)}
