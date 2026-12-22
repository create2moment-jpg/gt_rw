"""Persistent results tier (W30): expensive computed results kept in the L1 cache's ``derived`` namespace.

Owner requirement (2026-11-30): "keep it on SSD / even SATA and load it to RAM as needed, so that if I close the app
and open it again it is still there until we request to wipe it (from the resource monitor widget)".

Read order of every producer: **RAM LRU** (its own registered cache) -> **disk** (this module) -> **compute**. A
computed value is handed to a bounded background writer (write-behind) and the request returns at once.

Content key = sha256 of ``{producer, producer version, code version, inputs, params}``:
- inputs: file identities of what was read (``file_identity``: size + mtime_ns per file, e.g. the frame JSON, its
  neighbours, the tensor blob and the manifest; or the studies ``run_signature`` / a capture manifest digest),
- params: every parameter that changes the result,
- code version: sha256 of the producer's source modules (``Producer.modules``), so an edited producer never serves
  old results; ``Producer.version`` is bumped for format changes.
A changed input / parameter / code gives a new key (no stale reuse); old keys age out by LRU inside the namespace
quota (``disk.quota_gb.derived``) or are wiped explicitly.

On-disk formats (one content-addressed object per key, ``<cache_root>/objects/ab/<key>``, atomic writes):
- arrays  ``GTDA0001`` + u64 little-endian header length + JSON header + zero padding to 64 B + raw little-endian
          columns, each 64-byte aligned. Header ``{"format": "arrays", "producer", "columns": [{"name", "dtype"
          (numpy style, e.g. "<f4"), "shape", "offset", "nbytes"}], "meta": {...}}``. Read with ``numpy.frombuffer``
          over an ``mmap`` (SSD / NVMe, ``resources.io.prefer_mmap``: zero copy, pages loaded on demand) or over one
          buffered sequential read (HDD / unknown: read-ahead); without numpy as ``array.array`` (stdlib fallback).
- json    ``GTDJ0001`` + UTF-8 JSON. Tuples and dicts with non-string keys are tagged (``{"\\u0000t": [...]}``,
          ``{"\\u0000d": [[k, v], ...]}``) so a value round-trips exactly; NaN / inf are kept (Python JSON).

Entries: namespace ``derived``, ``source = "derived:<producer>"``, refs ``run:<id>`` for every run the result was
computed from (clear scopes ``derived``, ``derived:run:<id>``, ``derived:producer:<name>``, dry run first).

Write-behind: one daemon thread, queue bounded by items and bytes; a full queue, disk pressure (free space minus the
object would fall below ``disk.min_free_gb`` + margin), the guard at ``shed`` or an unencodable value **skip** the
write (counted) - a write never blocks or fails a request. The writer yields while foreground player requests run.

Enablement: the process-wide tier (``tier()``) is created on first use at the configured cache root. Env
``GTWB_DERIVED_PERSIST=0`` disables it; test processes (pytest / tests/*/run_tests.py) default to RAM only so suites
stay hermetic, and tests enable it explicitly with :func:`configure` on a temporary root.

Stage timing (W31, ``gtdebug_backend.stages``, optional import): ``ram_hit`` on RAM hits (``ram_hit()``),
``nvme_read`` / ``ssd_read`` / ``hdd_read`` / ``net_read`` for disk-tier reads, ``mmap`` for mapping, ``decode`` for
JSON decoding, ``derive`` for computing (``derive_stage()``).
"""
from __future__ import annotations

import array
import contextlib
import hashlib
import json
import mmap
import os
import struct
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

from ..plugins.source_props import source_props
from .disk import CacheError, CacheFull, DiskCache, Entry

NS = "derived"
MAGIC_A = b"GTDA0001"
MAGIC_J = b"GTDJ0001"
ALIGN = 64
QUEUE_MAX_ITEMS = 64
QUEUE_MAX_BYTES = 512 * 2**20
PRESSURE_MARGIN_BYTES = 256 * 2**20
FOREGROUND_YIELD_S = 0.5
MISS = object()

_TAG_T = "\u0000t"
_TAG_D = "\u0000d"
_TAG_S = "\u0000s"


# ================================================================================================ stage timing

try:   # W31 request-scoped stage timing (stdlib, import-free); absent in an old checkout -> no-op stages
    from .. import stages as _ST
except Exception:  # pragma: no cover - only without stages.py
    _ST = None


def stage(name: str, desc: str | None = None) -> Any:
    """``with stage("derive", desc):`` (no-op without a recorder or without stages.py)."""
    return _ST.stage(name, desc) if _ST is not None else contextlib.nullcontext()


def add_stage(name: str, dur_ms: float, desc: str | None = None) -> None:
    if _ST is not None:
        _ST.add_stage(name, dur_ms, desc)


def ram_hit(desc: str | None = None) -> None:
    """Record a RAM-cache hit (zero-length ``ram_hit`` stage)."""
    add_stage("ram_hit", 0.0, desc)


def derive_stage(desc: str | None = None) -> Any:
    return stage("derive", desc)


def storage_stage(path: str, desc: str | None = None, *, mmap: bool = False) -> Any:
    """A read from ``path`` timed as nvme_read / ssd_read / hdd_read / net_read by the disk class (``mmap``)."""
    return _ST.storage_stage(path, desc, mmap=mmap) if _ST is not None else contextlib.nullcontext()


_DISK_CLASS: dict[str, Any] = {"t": -1e9, "v": None}


def disk_class() -> str:
    """Speed class of the cache root (nvme | ssd | hdd | network | unknown; hardware profile, cached 60 s)."""
    now = time.monotonic()
    if now - _DISK_CLASS["t"] > 60.0:
        v = "unknown"
        try:
            from .. import hardware as H
            v = str(((H.profile() or {}).get("disk") or {}).get("speed_class") or "unknown")
        except Exception:
            v = "unknown"
        _DISK_CLASS.update(t=now, v=v)
    return str(_DISK_CLASS["v"])


# ================================================================================================ producers


class Producer:
    """A versioned producer of persisted results. ``modules``: source modules whose code defines the result (their
    file bytes are hashed into every key); ``ram_caches``: names of the RAM caches (ResourceRegistry) that hold its
    results in memory (the Resources tab shows both tiers in one row)."""

    def __init__(self, name: str, version: str, modules: Iterable[str] = (), ram_caches: Iterable[str] = (),
                 kind: str = "json", description: str = "") -> None:
        self.name, self.version, self.kind, self.description = name, version, kind, description
        self.modules = tuple(modules)
        self.ram_caches = tuple(ram_caches)
        self._code: str | None = None

    def code_version(self) -> str:
        if self._code is None:
            h = hashlib.sha256(self.version.encode())
            for mod in self.modules:
                h.update(b"\0" + mod.encode() + b"\0" + _module_digest(mod).encode())
            self._code = h.hexdigest()[:16]
        return self._code

    def describe(self) -> dict:
        return {"name": self.name, "version": self.version, "code_version": self.code_version(), "kind": self.kind,
                "modules": list(self.modules), "ram_caches": list(self.ram_caches), "description": self.description}


PRODUCERS: dict[str, Producer] = {}


def producer(name: str, version: str, modules: Iterable[str] = (), ram_caches: Iterable[str] = (),
             kind: str = "json", description: str = "") -> Producer:
    p = PRODUCERS.get(name)
    if p is None or p.version != version:
        p = PRODUCERS[name] = Producer(name, version, modules, ram_caches, kind, description)
    return p


def _module_digest(mod: str) -> str:
    """sha256 of a module's source file (``gtdebug_backend.x.y``; ``gtdebug_backend.pkg.*`` = every .py of the
    package directory); "?" when it cannot be found."""
    if mod.endswith(".*"):
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # backend/
        d = os.path.join(base, *mod[:-2].split("."))
        h = hashlib.sha256()
        with contextlib.suppress(OSError):
            for fn in sorted(os.listdir(d)):
                if fn.endswith(".py"):
                    with open(os.path.join(d, fn), "rb") as f:
                        h.update(fn.encode() + b"\0" + f.read())
        return h.hexdigest()[:16]
    m = sys.modules.get(mod)
    path = getattr(m, "__file__", None) if m is not None else None
    if not path:
        base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # backend/
        cand = os.path.join(base, *mod.split(".")) + ".py"
        path = cand if os.path.isfile(cand) else None
    if not path:
        return "?"
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    except OSError:
        return "?"


def file_identity(paths: Iterable[str]) -> list:
    """[[basename, size, mtime_ns] | [basename, None, None]] - cheap content proxy of the files a result was read
    from (a rewritten file changes mtime_ns and almost always size)."""
    out: list[list] = []
    for p in paths:
        try:
            st = os.stat(p)
            out.append([os.path.basename(p), st.st_size, st.st_mtime_ns])
        except OSError:
            out.append([os.path.basename(p), None, None])
    return out


def content_key(prod: Producer, inputs: Any, params: Any = None) -> str:
    doc = {"p": prod.name, "v": prod.version, "code": prod.code_version(), "in": inputs, "par": params}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, default=repr, separators=(",", ":")).encode()).hexdigest()


# ================================================================================================ codecs


def _tag(o: Any) -> Any:
    if isinstance(o, dict):
        if all(isinstance(k, str) for k in o):
            return {k: _tag(v) for k, v in o.items()}
        return {_TAG_D: [[_tag(k), _tag(v)] for k, v in o.items()]}
    if isinstance(o, list):
        return [_tag(v) for v in o]
    if isinstance(o, tuple):
        return {_TAG_T: [_tag(v) for v in o]}
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    if isinstance(o, (set, frozenset)):
        return {_TAG_S: [_tag(v) for v in sorted(o, key=repr)]}
    item = getattr(o, "item", None)               # numpy scalar
    if callable(item) and getattr(o, "ndim", None) == 0:
        return _tag(item())
    tolist = getattr(o, "tolist", None)           # numpy array / array.array
    if callable(tolist):
        return _tag(tolist())
    raise TypeError(f"cannot persist a {type(o).__name__}")


def _hook(d: dict) -> Any:
    if len(d) == 1:
        if _TAG_T in d:
            return tuple(d[_TAG_T])
        if _TAG_D in d:
            return {_hashable(k): v for k, v in d[_TAG_D]}
        if _TAG_S in d:
            return {_hashable(v) for v in d[_TAG_S]}
    return d


def _hashable(k: Any) -> Any:
    return tuple(_hashable(x) for x in k) if isinstance(k, list) else k


def encode_json(value: Any) -> bytes:
    return MAGIC_J + json.dumps(_tag(value), separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def decode_json(buf: bytes | bytearray | memoryview) -> Any:
    b = bytes(buf)
    if b[:8] != MAGIC_J:
        raise CacheError("not a GTDJ object")
    return json.loads(b[8:].decode("utf-8"), object_hook=_hook)


_TC_DTYPE = {"f": "<f4", "d": "<f8", "b": "|i1", "B": "|u1", "h": "<i2", "H": "<u2", "i": "<i4", "I": "<u4",
             "q": "<i8", "Q": "<u8"}


def _array_dtype(a: array.array) -> str:
    tc = a.typecode
    if tc in ("l", "L"):
        return ("<i" if tc == "l" else "<u") + str(a.itemsize)
    if tc not in _TC_DTYPE:
        raise TypeError(f"array typecode {tc!r} not persistable")
    return _TC_DTYPE[tc]


def _stdlib_typecode(dtype: str) -> str:
    kind, size = dtype[1], int(dtype[2:])
    if kind == "f":
        return {4: "f", 8: "d"}[size]
    if kind == "b":
        return "b"
    for tc in (("b", "h", "i", "l", "q") if kind == "i" else ("B", "H", "I", "L", "Q")):
        if array.array(tc).itemsize == size:
            return tc
    raise TypeError(f"no array typecode for {dtype}")


def _col_bytes(col: Any) -> tuple[str, list[int], memoryview]:
    """(dtype, shape, little-endian bytes) of a numpy array or array.array."""
    if isinstance(col, array.array):
        a = col
        if sys.byteorder != "little":
            a = array.array(col.typecode, col)
            a.byteswap()
        return _array_dtype(col), [len(col)], memoryview(a).cast("B")
    np = _np()
    if np is None or not isinstance(col, np.ndarray):
        raise TypeError(f"cannot persist column of type {type(col).__name__}")
    a = col
    if a.dtype.byteorder == ">" or (a.dtype.byteorder == "=" and sys.byteorder != "little"):
        a = a.astype(a.dtype.newbyteorder("<"))
    a = np.ascontiguousarray(a)
    dt = a.dtype.str
    if dt[0] == "=":
        dt = "<" + dt[1:]
    return dt, [int(x) for x in a.shape], memoryview(a.reshape(-1).view(np.uint8))


def encode_arrays(cols: dict, meta: Any = None, producer_name: str = "") -> bytes:
    specs, blobs = [], []
    for name, col in cols.items():
        dt, shape, mv = _col_bytes(col)
        specs.append({"name": str(name), "dtype": dt, "shape": shape, "nbytes": mv.nbytes})
        blobs.append(mv)
    # header length depends on the offsets, which depend on the header length: iterate to a fixed point
    hlen = 0
    for _ in range(4):
        off = _align(16 + hlen)
        for s in specs:
            s["offset"] = off
            off = _align(off + s["nbytes"])
        hdr = json.dumps({"format": "arrays", "producer": producer_name, "columns": specs, "meta": _tag(meta)},
                         separators=(",", ":")).encode()
        if len(hdr) == hlen:
            break
        hlen = len(hdr)
    out = bytearray(MAGIC_A + struct.pack("<Q", len(hdr)) + hdr)
    for s, mv in zip(specs, blobs, strict=True):
        out.extend(b"\0" * (s["offset"] - len(out)))
        out.extend(mv)
    return bytes(out)


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _parse_header(buf: Any) -> dict:
    if bytes(buf[:8]) != MAGIC_A:
        raise CacheError("not a GTDA object")
    (hlen,) = struct.unpack("<Q", bytes(buf[8:16]))
    hdr = json.loads(bytes(buf[16:16 + hlen]).decode())
    hdr["meta"] = json.loads(json.dumps(hdr.get("meta")), object_hook=_hook)
    return hdr


def decode_arrays(buf: Any, numpy: bool = True) -> tuple[dict, Any]:
    """({name: column}, meta) from an arrays object (``buf``: mmap, bytes or bytearray). numpy columns are
    read-only views of ``buf`` (zero copy); stdlib columns are ``array.array`` copies."""
    hdr = _parse_header(buf)
    np = _np() if numpy else None
    cols: dict = {}
    for c in hdr["columns"]:
        n = 1
        for s in c["shape"]:
            n *= int(s)
        if np is not None:
            a = np.frombuffer(buf, dtype=np.dtype(c["dtype"]), count=n, offset=int(c["offset"]))
            a = a.reshape(c["shape"])
            if a.flags.writeable:
                a.flags.writeable = False
            cols[c["name"]] = a
        else:
            arr = array.array(_stdlib_typecode(c["dtype"]))
            arr.frombytes(bytes(memoryview(buf)[int(c["offset"]):int(c["offset"]) + int(c["nbytes"])]))
            if sys.byteorder != "little":
                arr.byteswap()
            cols[c["name"]] = arr
    return cols, hdr["meta"]


def _np() -> Any:
    try:
        import numpy
        return numpy
    except Exception:
        return None


# ================================================================================================ the tier


def _io_mode_setting() -> str:
    """mmap | buffered: env ``GTWB_IO_MODE`` wins; else ``resources.io.prefer_mmap`` (settings registry incl. the
    hardware layer: true on SSD / NVMe). Windows (dev box) stays buffered unless the env forces mmap: a mapped file
    cannot be deleted or replaced there (wipes would report it busy, a re-capture could not rewrite a blob)."""
    env = os.environ.get("GTWB_IO_MODE")
    if env in ("mmap", "buffered"):
        return env
    if os.name == "nt":
        return "buffered"
    v = None
    with contextlib.suppress(Exception):
        from ..settings.api import safe_get
        v = safe_get("resources.io.prefer_mmap", None)
    if v is None:
        with contextlib.suppress(Exception):
            from .. import hardware as H
            v = H.effective("resources.io.prefer_mmap", default=False)
    return "mmap" if v else "buffered"


_IO: dict[str, Any] = {"t": -1e9, "v": "buffered", "forced": None}


def io_mode() -> str:
    """Process-wide read mode for bundle blobs and derived objects (memoised 30 s; ``set_io_mode`` forces it)."""
    if _IO["forced"]:
        return str(_IO["forced"])
    now = time.monotonic()
    if now - _IO["t"] > 30.0:
        _IO.update(t=now, v=_io_mode_setting())
    return str(_IO["v"])


_resolve_io_mode = io_mode


def set_io_mode(mode: str | None) -> None:
    """Force ``mmap`` / ``buffered`` (tests, measurements); None returns to the setting."""
    if mode not in (None, "mmap", "buffered"):
        raise ValueError("mode must be mmap, buffered or None")
    _IO["forced"] = mode
    t = _TIER
    if t is not None:
        t.io_mode = mode or _io_mode_setting()


def map_range(path: str, offset: int, nbytes: int) -> memoryview:
    """Read-only zero-copy view of ``nbytes`` at ``offset`` of a file (mmap; the view keeps the mapping alive)."""
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    if offset + nbytes > len(mm):
        n = len(mm)
        mm.close()
        raise CacheError(f"short file: {n} bytes, need {offset + nbytes}")
    return memoryview(mm)[offset:offset + nbytes]


class DerivedTier:
    """Disk tier over a DiskCache's ``derived`` namespace + the write-behind queue."""

    def __init__(self, disk: DiskCache | None, *, io_mode: str | None = None, queue_items: int = QUEUE_MAX_ITEMS,
                 queue_bytes: int = QUEUE_MAX_BYTES, writer: bool = True,
                 pressure_margin: int = PRESSURE_MARGIN_BYTES) -> None:
        self.disk = disk
        self.io_mode = io_mode or _resolve_io_mode()
        self.queue_items, self.queue_bytes = int(queue_items), int(queue_bytes)
        self.pressure_margin = int(pressure_margin)
        self._cv = threading.Condition()
        self._q: deque = deque()
        self._q_bytes = 0
        self._pending: set[str] = set()
        self._writing: str | None = None
        self._paused = False
        self._writer_enabled = writer
        self._thread: threading.Thread | None = None
        self._stats_lock = threading.Lock()
        self.counters: dict[str, dict[str, float]] = {}
        self._free_memo = (-1e9, 0)
        self._usage_memo: tuple[float, dict] = (-1e9, {})
        self.closed = False

    # ------------------------------------------------------------------ bookkeeping
    @property
    def enabled(self) -> bool:
        return self.disk is not None and not self.closed

    def _count(self, prod: str, what: str, n: float = 1) -> None:
        with self._stats_lock:
            c = self.counters.setdefault(prod, {})
            c[what] = c.get(what, 0) + n

    # ------------------------------------------------------------------ read
    def _path(self, prod: str, key: str) -> str | None:
        if not self.enabled:
            return None
        assert self.disk is not None
        try:
            p = self.disk.get_path(key, NS)
        except Exception:  # a broken index never breaks a request
            p = None
        if p is None:
            self._count(prod, "disk_misses")
        return p

    def _read_all(self, path: str) -> bytes | bytearray:
        """One sequential read of the whole object (HDD / unknown: kernel read-ahead hint)."""
        with open(path, "rb", buffering=0) as fh:
            size = os.fstat(fh.fileno()).st_size
            if hasattr(os, "posix_fadvise"):
                with contextlib.suppress(OSError, AttributeError):
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)  # pyrefly: ignore
            buf = bytearray(size)
            view = memoryview(buf)
            got = 0
            while got < size:
                n = fh.readinto(view[got:got + 8 * 2**20])
                if not n:
                    break
                got += n
            if got != size:
                raise CacheError(f"short read {got} of {size} bytes")
            return buf

    def _map(self, path: str) -> mmap.mmap:
        with open(path, "rb") as fh:
            return mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

    def get_json(self, prod: Producer | str, key: str) -> Any:
        """The persisted value or ``MISS``."""
        name = prod if isinstance(prod, str) else prod.name
        p = self._path(name, key)
        if p is None:
            return MISS
        t0 = time.perf_counter()
        try:
            with storage_stage(p, f"derived {name}"):
                buf = self._read_all(p)
            with stage("decode", f"derived {name} json"):
                v = decode_json(buf)
        except (OSError, ValueError, CacheError) as e:
            self._count(name, "read_errors")
            self._drop_corrupt(key, e)
            return MISS
        self._count(name, "disk_hits")
        self._count(name, "disk_read_bytes", len(buf))
        self._count(name, "disk_read_ms", (time.perf_counter() - t0) * 1000.0)
        return v

    def get_arrays(self, prod: Producer | str, key: str, numpy: bool = True) -> tuple[dict, Any] | None:
        """({name: column}, meta) or None. mmap mode: zero-copy read-only numpy views over a mapping."""
        name = prod if isinstance(prod, str) else prod.name
        p = self._path(name, key)
        if p is None:
            return None
        t0 = time.perf_counter()
        use_np = numpy and _np() is not None
        try:
            if self.io_mode == "mmap" and use_np:
                with storage_stage(p, f"derived {name}", mmap=True):
                    buf: Any = self._map(p)
                nbytes = len(buf)
            else:
                with storage_stage(p, f"derived {name}"):
                    buf = self._read_all(p)
                nbytes = len(buf)
            cols, meta = decode_arrays(buf, numpy=use_np)
        except (OSError, ValueError, CacheError, KeyError, TypeError) as e:
            self._count(name, "read_errors")
            self._drop_corrupt(key, e)
            return None
        self._count(name, "disk_hits")
        self._count(name, "disk_read_bytes", nbytes)
        self._count(name, "disk_read_ms", (time.perf_counter() - t0) * 1000.0)
        return cols, meta

    def _drop_corrupt(self, key: str, err: Exception) -> None:
        if self.disk is None:
            return
        with contextlib.suppress(Exception):
            self.disk.clear("key:" + key, dry_run=False, include_pinned=True)

    def contains(self, key: str) -> bool:
        if not self.enabled:
            return False
        assert self.disk is not None
        e = self.disk.entry(key)
        return e is not None and os.path.isfile(self.disk.object_path(key))

    # ------------------------------------------------------------------ write-behind
    def _disk_pressure(self, nbytes: int) -> bool:
        assert self.disk is not None
        now = time.monotonic()
        t, free = self._free_memo
        if now - t > 1.0:
            try:
                free = int(self.disk.probe(self.disk.root).free)
            except OSError:
                free = 0
            self._free_memo = (now, free)
        return free - nbytes - self._q_bytes < self.disk.min_free_bytes + self.pressure_margin

    def _guard_shed(self) -> bool:
        try:
            from .. import guard as G
            return G.get().level == "shed"
        except Exception:
            return False

    def put(self, prod: Producer | str, key: str, kind: str, payload: Any, runs: Iterable[str] = (),
            est_bytes: int = 0, meta: Any = None) -> bool:
        """Queue a write (never blocks). Returns True when queued."""
        name = prod if isinstance(prod, str) else prod.name
        if not self.enabled or self._paused:
            return False
        with self._cv:
            if key in self._pending or key == self._writing:
                return True
        if self.contains(key):
            self._count(name, "already_on_disk")
            return False
        if self._disk_pressure(est_bytes):
            self._count(name, "skipped_pressure")
            return False
        if self._guard_shed():
            self._count(name, "skipped_memory")
            return False
        item = (name, key, kind, payload, meta, tuple(sorted({r for r in runs if r})), int(est_bytes))
        with self._cv:
            if len(self._q) >= self.queue_items or self._q_bytes + est_bytes > self.queue_bytes:
                self._count(name, "skipped_queue_full")
                return False
            self._q.append(item)
            self._q_bytes += int(est_bytes)
            self._pending.add(key)
            self._count(name, "queued")
            self._cv.notify_all()
        self._ensure_writer()
        return True

    def put_json(self, prod: Producer | str, key: str, value: Any, runs: Iterable[str] = ()) -> bool:
        return self.put(prod, key, "json", value, runs, est_bytes=0)

    def put_arrays(self, prod: Producer | str, key: str, cols: dict, meta: Any = None, runs: Iterable[str] = ()) -> bool:
        est = 0
        for c in cols.values():
            est += int(getattr(c, "nbytes", 0) or (len(c) * getattr(c, "itemsize", 8)))
        return self.put(prod, key, "arrays", cols, runs, est_bytes=est, meta=meta)

    def _ensure_writer(self) -> None:
        if not self._writer_enabled:
            return
        with self._cv:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._writer_loop, name="derived-writer", daemon=True)
                self._thread.start()

    def _writer_loop(self) -> None:
        while True:
            with self._cv:
                while not self._q and not self.closed:
                    if not self._cv.wait(timeout=30.0):
                        self._thread = None
                        return
                if self.closed:
                    self._thread = None
                    return
            _yield_to_foreground(FOREGROUND_YIELD_S)
            with self._cv:
                if not self._q:
                    continue
                item = self._q.popleft()
                self._q_bytes -= item[6]
                self._writing = item[1]
                self._pending.discard(item[1])
            try:
                self.write_now(*item[:6])
            finally:
                with self._cv:
                    self._writing = None
                    self._cv.notify_all()

    def write_now(self, name: str, key: str, kind: str, payload: Any, meta: Any = None,
                  runs: tuple[str, ...] = ()) -> bool:
        """Encode and store one item synchronously (the writer thread; tests)."""
        if not self.enabled:
            return False
        assert self.disk is not None
        try:
            data = encode_arrays(payload, meta, name) if kind == "arrays" else encode_json(payload)
        except (TypeError, ValueError, OverflowError, RecursionError):
            self._count(name, "skipped_unencodable")
            return False
        if self._disk_pressure(len(data)):
            self._count(name, "skipped_pressure")
            return False
        try:
            self.disk.put_bytes(key, data, NS, refs=[f"run:{r}" for r in runs], source=f"derived:{name}",
                                info={"producer": name, "format": kind, "runs": list(runs)})
        except CacheFull:
            self._count(name, "skipped_full")
            return False
        except Exception:  # a failed write is counted, never raised into a request
            self._count(name, "write_errors")
            return False
        self._count(name, "writes")
        self._count(name, "write_bytes", len(data))
        return True

    def flush(self, timeout: float = 30.0) -> bool:
        """Wait until the queue is empty (tests, shutdown). True if drained."""
        end = time.monotonic() + timeout
        with self._cv:
            while self._q or self._writing is not None:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(timeout=min(0.05, left))
        return True

    def drop_pending(self, pred: Callable[[tuple], bool] | None = None) -> int:
        """Remove queued writes (all, or those matching ``pred(item)``); returns how many."""
        with self._cv:
            keep, n = deque(), 0
            for it in self._q:
                if pred is None or pred(it):
                    n += 1
                    self._q_bytes -= it[6]
                    self._pending.discard(it[1])
                else:
                    keep.append(it)
            self._q = keep
            return n

    def queue_status(self) -> dict:
        with self._cv:
            by: dict[str, int] = {}
            for it in self._q:
                by[it[0]] = by.get(it[0], 0) + 1
            return {"items": len(self._q), "bytes": self._q_bytes, "max_items": self.queue_items,
                    "max_bytes": self.queue_bytes, "writing": self._writing is not None, "by_producer": by,
                    "writer_alive": bool(self._thread and self._thread.is_alive())}

    def close(self) -> None:
        with self._cv:
            self.closed = True
            self._cv.notify_all()

    # ------------------------------------------------------------------ selection / usage / clear
    def usage(self, max_age_s: float = 2.0) -> dict[str, dict]:
        """{producer: {bytes, items}} of the derived namespace (sqlite, memoised ``max_age_s``)."""
        if not self.enabled:
            return {}
        now = time.monotonic()
        if now - self._usage_memo[0] < max_age_s:
            return self._usage_memo[1]
        assert self.disk is not None
        out: dict[str, dict] = {}
        try:
            rows = self.disk._db().execute(
                "SELECT source, SUM(size), COUNT(*) FROM entries WHERE ns=? GROUP BY source", (NS,)).fetchall()
        except Exception:
            rows = []
        for src, b, n in rows:
            name = src[8:] if isinstance(src, str) and src.startswith("derived:") else (src or "?")
            out[name] = {"bytes": int(b or 0), "items": int(n)}
        self._usage_memo = (now, out)
        return out

    def usage_by_run(self, limit: int = 200) -> list[dict]:
        """[{run, bytes, items}] of the derived namespace per ``run:<id>`` ref, largest first."""
        if not self.enabled:
            return []
        assert self.disk is not None
        try:
            rows = self.disk._db().execute(
                "SELECT r.grp, SUM(e.size), COUNT(*) FROM refs r JOIN entries e ON e.key = r.key "
                "WHERE e.ns=? AND r.grp LIKE 'run:%' GROUP BY r.grp ORDER BY SUM(e.size) DESC LIMIT ?",
                (NS, int(limit))).fetchall()
        except Exception:
            return []
        return [{"run": g[4:], "bytes": int(b or 0), "items": int(n)} for g, b, n in rows]

    def select(self, scope: str) -> list[Entry]:
        """Entries of ``derived`` | ``derived:run:<id>`` | ``derived:producer:<name>``."""
        if not self.enabled:
            return []
        assert self.disk is not None
        if scope == "derived":
            return self.disk.entries(NS)
        rest = scope[len("derived:"):] if scope.startswith("derived:") else ""
        kind, _, arg = rest.partition(":")
        db = self.disk._db()
        q = ("SELECT key, ns, kind, size, created, accessed, hits, sha256, source, info FROM entries "
             "WHERE ns=? AND ")
        if kind == "run" and arg:
            rows = db.execute(q + "key IN (SELECT key FROM refs WHERE grp=?) ORDER BY accessed",
                              (NS, "run:" + arg)).fetchall()
        elif kind == "producer" and arg:
            rows = db.execute(q + "source=? ORDER BY accessed", (NS, "derived:" + arg)).fetchall()
        else:
            raise CacheError(f"unknown derived scope {scope!r} (derived | derived:run:<id> | derived:producer:<name>)")
        return [self.disk._row(r) for r in rows]

    def clear(self, scope: str, *, dry_run: bool = True, include_pinned: bool = False) -> dict:
        """Delete what ``scope`` selects (exact sizes from the index; dry run first). Pending writes of the scope
        are dropped too, so a wipe is not undone by the write-behind queue."""
        if not self.enabled:
            return {"scope": scope, "dry_run": dry_run, "available": False,
                    "selected": {"bytes": 0, "items": 0, "by_namespace": {}, "runs": [], "keys": [],
                                 "keys_truncated": 0, "by_producer": {}}, "skipped": []}
        assert self.disk is not None
        from .disk import _summary
        with self.disk.lock:
            pinned = self.disk._pinned_keys()
            take, skipped = [], []
            for e in self.select(scope):
                if e.key in pinned and not include_pinned:
                    skipped.append({"key": e.key, "ns": e.ns, "bytes": e.size, "reason": "pinned"})
                    continue
                take.append(e)
            sel = _summary(take)
            byp: dict[str, dict] = {}
            for e in take:
                pn = (e.source or "")[8:] if (e.source or "").startswith("derived:") else (e.source or "?")
                d = byp.setdefault(pn, {"bytes": 0, "items": 0})
                d["bytes"] += e.size
                d["items"] += 1
            sel["by_producer"] = byp
            res: dict[str, Any] = {"scope": scope, "dry_run": dry_run, "selected": sel, "skipped": skipped,
                                   "available": True}
            pend = self._pending_pred(scope)
            if dry_run:
                with self._cv:
                    res["pending_writes"] = sum(1 for it in self._q if pend(it))
            else:
                res["pending_dropped"] = self.drop_pending(pend)
                res["result"] = self.disk._remove(take, reason="cleared")
                self._usage_memo = (-1e9, {})
            return res

    @staticmethod
    def _pending_pred(scope: str) -> Callable[[tuple], bool]:
        if scope == "derived":
            return lambda it: True
        rest = scope[len("derived:"):]
        kind, _, arg = rest.partition(":")
        if kind == "run":
            return lambda it: arg in it[5]
        return lambda it: it[0] == arg

    # ------------------------------------------------------------------ stats
    def producer_stats(self, name: str) -> dict:
        with self._stats_lock:
            c = dict(self.counters.get(name, {}))
        u = self.usage().get(name, {"bytes": 0, "items": 0})
        look = c.get("disk_hits", 0) + c.get("disk_misses", 0)
        q = 0
        with self._cv:
            q = sum(1 for it in self._q if it[0] == name)
        return {"bytes": u["bytes"], "items": u["items"], "hits": int(c.get("disk_hits", 0)),
                "misses": int(c.get("disk_misses", 0)), "hit_rate": (c.get("disk_hits", 0) / look) if look else None,
                "writes": int(c.get("writes", 0)), "write_bytes": int(c.get("write_bytes", 0)),
                "read_bytes": int(c.get("disk_read_bytes", 0)), "read_ms": round(c.get("disk_read_ms", 0.0), 1),
                "queued": q, "skipped": {k[8:]: int(v) for k, v in c.items() if k.startswith("skipped_")},
                "errors": int(c.get("read_errors", 0) + c.get("write_errors", 0))}

    def status(self) -> dict:
        if not self.enabled:
            return {"available": False, "reason": _STATE.get("reason") or "disabled"}
        assert self.disk is not None
        names = sorted(set(PRODUCERS) | set(self.usage()) | set(self.counters))
        return {"available": True, "root": self.disk.root, "io_mode": self.io_mode, "disk_class": disk_class(),
                "quota_bytes": self.disk.quotas.get(NS), "queue": self.queue_status(), "runs": self.usage_by_run(),
                "bytes": sum(u["bytes"] for u in self.usage().values()),
                "items": sum(u["items"] for u in self.usage().values()),
                "producers": [{**(PRODUCERS[n].describe() if n in PRODUCERS else {"name": n}),
                               "disk": self.producer_stats(n)} for n in names]}


def _yield_to_foreground(max_s: float) -> None:
    """Let foreground player requests finish first (bounded)."""
    from . import hooks
    end = time.monotonic() + max_s
    while hooks.foreground_count() > 0 and time.monotonic() < end:
        time.sleep(0.01)


# ================================================================================================ process-wide tier

_TIER: DerivedTier | None = None
_STATE: dict[str, Any] = {"configured": False, "reason": None}
_tlock = threading.Lock()


def _under_tests() -> bool:
    if "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    main = getattr(sys.modules.get("__main__"), "__file__", "") or ""
    return os.path.basename(main) in ("run_tests.py",) or "unittest" in os.path.basename(sys.argv[0] if sys.argv else "")


def _auto_enabled() -> tuple[bool, str]:
    env = os.environ.get("GTWB_DERIVED_PERSIST")
    if env is not None:
        on = env.strip().lower() not in ("0", "false", "no", "off", "")
        return on, "env GTWB_DERIVED_PERSIST=" + env
    if _under_tests():
        return False, "test process (RAM only; tests enable it with persist.configure)"
    return True, "default"


def tier() -> DerivedTier | None:
    """The process-wide tier, or None when disabled / the cache root is refused."""
    t = _TIER
    if t is not None or _STATE["configured"]:
        return t if t is not None and t.enabled else None
    with _tlock:
        if _TIER is not None or _STATE["configured"]:
            return _TIER if _TIER is not None and _TIER.enabled else None
        _STATE["configured"] = True
        on, why = _auto_enabled()
        if not on:
            _STATE["reason"] = why
            return None
        try:
            from . import config as C
            cfg = C.load_config()
            if cfg["cache"].get("problems"):
                _STATE["reason"] = "cache root refused: " + "; ".join(cfg["cache"]["problems"])
                return None
            d = cfg["disk"]
            disk = DiskCache(cfg["cache"]["root"], max_bytes=int(float(d["max_gb"]) * C.GB),
                             min_free_bytes=int(float(d["min_free_gb"]) * C.GB),
                             quotas={ns: int(float(d["quota_gb"].get(ns, d["max_gb"])) * C.GB) for ns in C.NAMESPACES},
                             running_stale_after_s=float(d.get("running_stale_after_h", 6)) * 3600,
                             auto_evict_captures=bool(d.get("auto_evict_captures", False)),
                             regenerable_kinds=source_props().regenerable_kinds)
        except Exception as e:  # the tier is an optimisation: RAM only on any problem
            _STATE["reason"] = f"cache unusable: {type(e).__name__}: {e}"
            return None
        _set(DerivedTier(disk), why)
        return _TIER


def tier_for(run: Any) -> DerivedTier | None:
    """:func:`tier`, or None for a run without files of its own (``run.virtual``): what is read from the original data on demand
    stays in memory, no part of it is written to disk."""
    return None if getattr(run, "virtual", False) else tier()


def _set(t: DerivedTier | None, why: str) -> None:
    global _TIER
    prev = _TIER
    _TIER = t
    _STATE.update(configured=True, reason=why)
    if prev is not None and prev is not t:
        prev.close()


def configure(root: str | None = None, *, disk: DiskCache | None = None, enabled: bool = True,
              io_mode: str | None = None, **kw: Any) -> DerivedTier | None:
    """Explicit setup (tests, tools): a tier on ``disk`` or a fresh DiskCache at ``root``; ``enabled=False`` turns
    the tier off. Replaces the process-wide tier."""
    with _tlock:
        if not enabled:
            _set(None, "disabled by configure()")
            return None
        if disk is None:
            if root is None:
                raise ValueError("configure needs root or disk")
            disk = DiskCache(root, max_bytes=kw.pop("max_bytes", 64 * 2**30),
                             min_free_bytes=kw.pop("min_free_bytes", 0), quotas=kw.pop("quotas", None),
                             probe=kw.pop("probe", None), regenerable_kinds=source_props().regenerable_kinds)
        t = DerivedTier(disk, io_mode=io_mode, **kw)
        _set(t, "configured")
        return t


def adopt(disk: DiskCache) -> DerivedTier | None:
    """The ResourceManager's DiskCache becomes the tier's (same cache root: one index connection set, one set of
    namespace counters). No-op when the tier is disabled or lives at another root."""
    t = tier()
    if t is None or t.disk is None or t.disk is disk:
        return t
    if os.path.normcase(os.path.realpath(t.disk.root)) == os.path.normcase(os.path.realpath(disk.root)):
        t.disk = disk
    return t


def view(disk: DiskCache | None) -> DerivedTier:
    """The process tier when it is on ``disk``, else a read / clear view without a writer (Resources API)."""
    t = tier()
    if t is not None and disk is not None and t.disk is not None and (
            t.disk is disk or os.path.normcase(os.path.realpath(t.disk.root)) ==
            os.path.normcase(os.path.realpath(disk.root))):
        return t
    return DerivedTier(disk, writer=False, io_mode="buffered")


def reset() -> None:
    """Forget the process tier (tests); the next tier() call re-resolves."""
    with _tlock:
        _set(None, "reset")
        _STATE.update(configured=False, reason=None)


def status() -> dict:
    t = tier()
    if t is None:
        return {"available": False, "reason": _STATE.get("reason") or "disabled",
                "producers": [p.describe() for p in PRODUCERS.values()]}
    return t.status()


def annotate(rows: list[dict]) -> list[dict]:
    """Add the disk tier to the registry rows of the producers' RAM caches (``row["disk"]``) and add a row for a
    producer whose RAM cache is not registered in this process (bytes 0, kind ``disk_tier``)."""
    t = tier()
    if t is None:
        return rows
    by_cache: dict[str, list[str]] = {}
    for p in PRODUCERS.values():
        for c in p.ram_caches:
            by_cache.setdefault(c, []).append(p.name)
    seen: set[str] = set()
    for r in rows:
        names = by_cache.get(str(r.get("name")))
        if not names:
            continue
        r["disk"] = _merge_disk([t.producer_stats(n) for n in names])
        r["disk"]["producers"] = names
        seen.update(names)
    for n, p in PRODUCERS.items():
        if n in seen:
            continue
        st = t.producer_stats(n)
        if not (st["items"] or st["hits"] or st["misses"] or st["writes"]):
            continue
        rows.append({"name": f"derived.{n}", "run": None, "kind": "disk_tier", "items": 0, "bytes": 0,
                     "max_bytes": None, "max_items": None, "hits": 0, "misses": 0, "evictions": 0,
                     "evicted_bytes": 0, "last_used_s_ago": None, "estimated": False,
                     "disk": {**st, "producers": [n]}, "ram_caches": list(p.ram_caches)})
    return rows


def _merge_disk(parts: list[dict]) -> dict:
    out: dict[str, Any] = {}
    for d in parts:
        for k, v in d.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "hit_rate":
                out[k] = out.get(k, 0) + v
            elif isinstance(v, dict):
                sub = out.setdefault(k, {})
                for kk, vv in v.items():
                    sub[kk] = sub.get(kk, 0) + vv
    look = out.get("hits", 0) + out.get("misses", 0)
    out["hit_rate"] = out.get("hits", 0) / look if look else None
    return out


# ================================================================================================ read-through helpers


def through_json(prod: Producer, key: str, compute: Callable[[], Any], runs: Iterable[str] = (),
                 desc: str | None = None, disk: bool = True) -> tuple[Any, str]:
    """disk -> compute for a JSON result; returns (value, "disk" | "compute"). The computed value is queued for
    write-behind. (RAM is the caller's cache.) ``disk`` False: only compute (see :func:`tier_for`)."""
    t = tier() if disk else None
    if t is not None:
        v = t.get_json(prod, key)
        if v is not MISS:
            return v, "disk"
    with derive_stage(desc or prod.name):
        v = compute()
    if t is not None:
        t.put_json(prod, key, v, runs)
    return v, "compute"
