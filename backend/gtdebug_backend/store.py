"""Run discovery, bundle loading (manifest, frames, tensor index), validation and tensor reading.

Everything is lazy and LRU-cached. Tensors are read with `array` from the byte range named
in the .idx.json (f16 decoded via struct 'e'). ``Run.tensor_bytes`` (numpy consumers, sensors/points.py) maps the
blob (``resources.io.prefer_mmap``: SSD / NVMe, zero copy) or reads the byte range (buffered).

LRU.get is single-flight with bounded waits (``guard.singleflight.SingleFlight``): a waiter gives up after
``SINGLEFLIGHT_TIMEOUT_S`` (503 busy), on its own deadline, or computes itself when the owner died or failed.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import struct
import sys
import threading
import time
from array import array
from collections import OrderedDict
from typing import Any, Callable

from . import SCHEMA_NAME, SUPPORTED_SCHEMA_MAJOR
from .profile import CODE_SLOT_KINDS, SlotMap, model_profile, profile_problems
from .resources.registry import ManagedCache, approx_sizeof, registry

# ---------------------------------------------------------------- errors


class StoreError(Exception):
    status = 500
    code = "internal_error"

    def __init__(self, message: str, details: Any = None):
        super().__init__(message)
        self.message = message
        self.details = details


class NotFound(StoreError):
    status = 404
    code = "not_found"


class BadRequest(StoreError):
    status = 400
    code = "bad_request"


class Forbidden(StoreError):
    status = 403
    code = "forbidden"


class SchemaError(StoreError):
    """A bundle file violates schema v1. `details` is a list of 'path: problem' strings."""
    status = 422
    code = "schema_error"

    def __init__(self, source: str, problems: list[str]):
        shown = problems[:20]
        more = f" (+{len(problems) - 20} more)" if len(problems) > 20 else ""
        super().__init__(f"{source}: schema v1 violation: " + "; ".join(shown) + more, problems)
        self.source = source
        self.problems = problems


# ---------------------------------------------------------------- LRU


SINGLEFLIGHT_TIMEOUT_S = float(os.environ.get("GTWB_SINGLEFLIGHT_TIMEOUT_S", "120") or 120)


class LRU(ManagedCache):
    """Thread-safe LRU cache with a get-or-compute helper, registered with the RAM ResourceRegistry.

    Bounded by entry count, and by bytes when ``max_bytes`` is given (``cost(value)`` = bytes of an entry, default
    ``approx_sizeof``; measured once at insert). ``get`` is single-flight: concurrent requests for a key that is being
    computed wait for that computation instead of repeating it (on real data several requests of one frame switch
    arrive together; computing a 380k-point frame context 6 times in parallel under the GIL took seconds). Waits are
    bounded (``guard.singleflight``: ``SINGLEFLIGHT_TIMEOUT_S`` then 503 busy, the waiter's own deadline, a dead or
    failed owner lets the waiter compute) - no unbounded waits.
    """

    kind = "lru"
    shared_by_run = False     # True for process-wide caches keyed by (run key, path, mtime, ...)

    def __init__(self, maxsize: int = 128, name: str | None = None, cost: Callable[[Any], float] | None = None,
                 max_bytes: float | None = None, min_entries: int = 0, run: str | None = None,
                 register: bool = True):
        super().__init__(name or f"lru@{id(self):x}", run=run, max_bytes=int(max_bytes) if max_bytes else None,
                         register=register)
        self.maxsize = maxsize
        self.cost = cost or approx_sizeof
        self.min_entries = min_entries
        self._d: OrderedDict = OrderedDict()
        self._costs: dict = {}
        self._total = 0.0
        self._lock = threading.Lock()
        self._sf: Any = None          # guard.singleflight.SingleFlight, created on first use (import cycle)

    def _flight(self) -> Any:
        sf = self._sf
        if sf is None:
            from .guard.singleflight import SingleFlight  # guard.deadline imports this module's errors
            with self._lock:
                if self._sf is None:
                    self._sf = SingleFlight(timeout_s=SINGLEFLIGHT_TIMEOUT_S)
                sf = self._sf
        return sf

    def get(self, key, factory: Callable[[], Any]):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                self.hits += 1
                self.last_used = time.monotonic()
                return self._d[key]
        computed = []

        def compute():
            computed.append(1)
            with self._lock:          # another flight may have finished between the check above and now
                if key in self._d:
                    self._d.move_to_end(key)
                    self.hits += 1
                    return self._d[key]
                self.misses += 1
            value = factory()
            self.put(key, value)
            return value

        value = self._flight().do(key, compute)
        if not computed:              # shared the owner's computation
            with self._lock:
                self.hits += 1
                self.last_used = time.monotonic()
        return value

    def inflight(self) -> int:
        return self._sf.inflight() if self._sf is not None else 0

    def peek(self, key, default=None):
        with self._lock:
            return self._d.get(key, default)

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._d

    def put(self, key, value) -> None:
        c = float(self.cost(value) or 0.0)
        with self._lock:
            if key in self._d:
                self._total -= self._costs.get(key, 0.0)
            self._d[key] = value
            self._costs[key] = c
            self._total += c
            self._d.move_to_end(key)
            self.last_used = time.monotonic()
            self._shrink_locked()
        registry.notify(self)

    def _over(self) -> bool:
        return len(self._d) > self.maxsize or (self.max_bytes is not None and self._total > self.max_bytes)

    def _pop_oldest_locked(self) -> float:
        k, _ = self._d.popitem(last=False)
        c = self._costs.pop(k, 0.0)
        self._total -= c
        self.evictions += 1
        self.evicted_bytes += int(c)
        return c

    def _shrink_locked(self) -> None:
        while len(self._d) > self.min_entries and self._over():
            self._pop_oldest_locked()

    def drop_where(self, pred: Callable[[Any], bool]) -> int:
        """Remove entries whose key matches; returns freed bytes."""
        freed = 0.0
        with self._lock:
            for k in [k for k in self._d if pred(k)]:
                del self._d[k]
                c = self._costs.pop(k, 0.0)
                self._total -= c
                freed += c
        return int(freed)

    def run_bytes(self, run_key: str) -> int:
        with self._lock:
            return int(sum(c for k, c in self._costs.items() if isinstance(k, tuple) and k and k[0] == run_key))

    def drop_run(self, run_key: str) -> int:
        """Shared caches (keys start with Run.cache_key): drop one run's entries; returns freed bytes."""
        return self.drop_where(lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == run_key)

    def recost(self, key=None) -> None:
        """Re-measure entries whose size changed after insert (e.g. lazily grown frame contexts)."""
        with self._lock:
            keys = [key] if key is not None else list(self._d)
            for k in keys:
                if k in self._d:
                    c = float(self.cost(self._d[k]) or 0.0)
                    self._total += c - self._costs.get(k, 0.0)
                    self._costs[k] = c
            self._shrink_locked()
        registry.notify(self)

    # ---- registry protocol
    def cost_bytes(self) -> int:
        return int(self._total)

    def item_count(self) -> int:
        return len(self._d)

    def max_items(self) -> int | None:
        return self.maxsize

    def evict(self, nbytes: int) -> int:
        freed = 0.0
        with self._lock:
            while self._d and freed < nbytes:
                freed += self._pop_oldest_locked()
        return int(freed)

    def clear(self) -> int:
        with self._lock:
            b = int(self._total)
            self._d.clear()
            self._costs.clear()
            self._total = 0.0
        return b

    def __len__(self):
        return len(self._d)


class CostLRU(LRU):
    """LRU bounded by entry count **and** a total cost (bytes), keeping at least ``min_entries``.

    Real Loomy frames carry ~380k lidar points; a count-only bound of 24-48 frames then holds several GB
    (perf probe tests/loomy_direct/perf_frame_switch.py: backend RSS 3.4 GB after 60 switches).
    """

    def __init__(self, maxsize: int, max_cost: float, cost: Callable[[Any], float], min_entries: int = 2,
                 name: str | None = None, run: str | None = None, register: bool = True):
        super().__init__(maxsize, name=name, cost=cost, max_bytes=max_cost, min_entries=min_entries, run=run,
                         register=register)
        self.max_cost = max_cost


# ---------------------------------------------------------------- validation

_NUM = (int, float)
DTYPES = {"u8": ("B", 1), "i32": ("i", 4), "f16": ("e", 2), "f32": ("f", 4)}
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
SEQ_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
_FRAME_FILE_RE = re.compile(r"^(\d{6,9})\.json$")


def _is_num(x) -> bool:
    return isinstance(x, _NUM) and not isinstance(x, bool)


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _vec(x, n) -> bool:
    if type(x) is not list or len(x) != n:
        return False
    for v in x:
        t = type(v)
        if t is not float and t is not int:
            return False
    return True


def validate_manifest(m: Any, source: str = "manifest.json") -> None:
    p: list[str] = []
    if not isinstance(m, dict):
        raise SchemaError(source, ["top level: expected object"])
    if m.get("schema") != SCHEMA_NAME:
        p.append(f"schema: expected '{SCHEMA_NAME}', got {m.get('schema')!r}")
    ver = m.get("schema_version")
    if not isinstance(ver, str) or not re.match(r"^\d+\.\d+\.\d+$", ver):
        p.append(f"schema_version: expected semver string, got {ver!r}")
    elif int(ver.split(".")[0]) != SUPPORTED_SCHEMA_MAJOR:
        p.append(f"schema_version: major {ver.split('.')[0]} not supported (reader supports {SUPPORTED_SCHEMA_MAJOR}.x)")
    if not isinstance(m.get("run_id"), str) or not m.get("run_id"):
        p.append("run_id: expected non-empty string")
    model = m.get("model")
    if not isinstance(model, dict):
        p.append("model: expected object")
    else:
        for k in ("num_learned_queries", "num_layers"):
            if not _is_int(model.get(k)) or model.get(k) <= 0:
                p.append(f"model.{k}: expected positive integer")
        if not _is_int(model.get("num_memory_tokens")) or model.get("num_memory_tokens") < 0:
            p.append("model.num_memory_tokens: expected non-negative integer (0 = no temporal memory)")
        cls = model.get("classes")
        if not isinstance(cls, list) or not cls or not all(isinstance(c, str) for c in cls):
            p.append("model.classes: expected non-empty list of strings")
        cams = model.get("cameras", [])
        if not isinstance(cams, list):
            p.append("model.cameras: expected list")
        else:
            for i, c in enumerate(cams):
                if not isinstance(c, dict) or not isinstance(c.get("id"), str):
                    p.append(f"model.cameras[{i}].id: expected string")
                elif c.get("model", "cylindrical") not in ("cylindrical", "deformed_cylinder"):
                    p.append(f"model.cameras[{i}].model: only 'cylindrical' / 'deformed_cylinder' are supported")
        fms = model.get("feature_maps", [])
        if not isinstance(fms, list) or not all(isinstance(f, dict) and isinstance(f.get("id"), str) for f in fms):
            p.append("model.feature_maps: expected list of objects with string id")
        notes = model.get("notes")
        if isinstance(notes, list) and any(isinstance(n, str) for n in notes):
            # plain-text notes (merged parallel captures and head-only re-runs of 2026-12-05) read as note objects
            model["notes"] = [n if not isinstance(n, str) else {"id": f"N{i + 1}", "level": "info", "text": n}
                              for i, n in enumerate(notes)]
        if not p:
            p.extend(profile_problems(model))  # schema 1.1 additions (slot groups, capabilities, notes)
    seqs = m.get("sequences")
    if not isinstance(seqs, list):
        p.append("sequences: expected list")
    else:
        seen = set()
        for i, s in enumerate(seqs):
            if not isinstance(s, dict) or not isinstance(s.get("id"), str):
                p.append(f"sequences[{i}].id: expected string")
                continue
            if not SEQ_ID_RE.match(s["id"]):
                p.append(f"sequences[{i}].id: invalid characters in {s['id']!r}")
            if s["id"] in seen:
                p.append(f"sequences[{i}].id: duplicate {s['id']!r}")
            seen.add(s["id"])
            fr = s.get("frames")
            if not isinstance(fr, list):
                p.append(f"sequences[{i}].frames: expected list")
                continue
            for j, f in enumerate(fr):
                if not isinstance(f, dict) or not _is_int(f.get("index")) or f["index"] < 0:
                    p.append(f"sequences[{i}].frames[{j}].index: expected non-negative integer")
                    break
    if p:
        raise SchemaError(source, p)


def validate_frame(fr: Any, source: str, model: dict, seq_id: str | None = None, index: int | None = None,
                   profile: dict | None = None) -> None:
    p: list[str] = []
    if not isinstance(fr, dict):
        raise SchemaError(source, ["top level: expected object"])
    if profile is None:
        profile = model_profile({"model": model})
    n_slots = profile["num_slots"]
    caps = profile["capabilities"]
    mem_size = caps["memory_size"] if caps["temporal_memory"] else 0
    n_cls = len(model["classes"])
    if not isinstance(fr.get("seq_id"), str):
        p.append("seq_id: expected string")
    elif seq_id is not None and fr["seq_id"] != seq_id:
        p.append(f"seq_id: {fr['seq_id']!r} does not match path sequence {seq_id!r}")
    if not _is_int(fr.get("index")):
        p.append("index: expected integer")
    elif index is not None and fr["index"] != index:
        p.append(f"index: {fr['index']} does not match path index {index}")
    for key, need in (("gt", ("id", "cls", "center", "size", "yaw")),
                      ("detections", ("id", "query", "cls", "score", "center", "size", "yaw"))):
        items = fr.get(key)
        if not isinstance(items, list):
            p.append(f"{key}: expected list")
            continue
        ids = set()
        for i, o in enumerate(items):
            if not isinstance(o, dict):
                p.append(f"{key}[{i}]: expected object")
                continue
            for k in need:
                if k not in o:
                    p.append(f"{key}[{i}].{k}: missing")
            if "id" in o:
                if not _is_int(o["id"]):
                    p.append(f"{key}[{i}].id: expected integer")
                elif o["id"] in ids:
                    p.append(f"{key}[{i}].id: duplicate id {o['id']}")
                else:
                    ids.add(o["id"])
            if "cls" in o and (not _is_int(o["cls"]) or not 0 <= o["cls"] < n_cls):
                p.append(f"{key}[{i}].cls: expected integer in [0, {n_cls})")
            for k in ("center", "size"):
                if k in o and not _vec(o[k], 3):
                    p.append(f"{key}[{i}].{k}: expected 3 numbers")
            if "yaw" in o and not _is_num(o["yaw"]):
                p.append(f"{key}[{i}].yaw: expected number")
            if key == "detections":
                if "score" in o and not _is_num(o["score"]):
                    p.append(f"{key}[{i}].score: expected number")
                if "query" in o and (not _is_int(o["query"]) or not 0 <= o["query"] < n_slots):
                    p.append(f"{key}[{i}].query: expected integer in [0, {n_slots})")
            if len(p) > 40:
                break
    mss = fr.get("memory_selected_slots")
    if mss is not None:
        if not isinstance(mss, list) or len(mss) != mem_size:
            p.append(f"memory_selected_slots: expected list of {mem_size} integers (capabilities.memory_size"
                     + ("" if mem_size else "; null or [] without temporal memory") + ")")
        elif not all(_is_int(s) and 0 <= s < n_slots for s in mss):
            p.append(f"memory_selected_slots: values must be integers in [0, {n_slots})")
    cams = fr.get("cameras")
    if cams is not None:
        if not isinstance(cams, list):
            p.append("cameras: expected list")
        else:
            for i, c in enumerate(cams):
                if not isinstance(c, dict):
                    p.append(f"cameras[{i}]: expected object")
                    continue
                for k in ("id", "image_size", "intrinsics", "R", "t"):
                    if k not in c:
                        p.append(f"cameras[{i}].{k}: missing")
    if p:
        raise SchemaError(source, p)


def validate_idx(idx: Any, source: str, blob_size: int | None = None) -> None:
    p: list[str] = []
    if not isinstance(idx, dict):
        raise SchemaError(source, ["top level: expected object"])
    if idx.get("byte_order", "little") != "little":
        p.append("byte_order: only 'little' is supported")
    ts = idx.get("tensors")
    if not isinstance(ts, dict):
        p.append("tensors: expected object")
    else:
        for name, t in ts.items():
            if not isinstance(t, dict):
                p.append(f"tensors.{name}: expected object")
                continue
            dt = t.get("dtype")
            if dt not in DTYPES:
                p.append(f"tensors.{name}.dtype: unknown dtype {dt!r} (allowed {sorted(DTYPES)})")
                continue
            shape, off, nb = t.get("shape"), t.get("offset"), t.get("nbytes")
            if not isinstance(shape, list) or not all(_is_int(s) and s >= 0 for s in shape):
                p.append(f"tensors.{name}.shape: expected list of non-negative integers")
                continue
            if not _is_int(off) or off < 0 or off % 8:
                p.append(f"tensors.{name}.offset: expected non-negative multiple of 8, got {off!r}")
            n = 1
            for s in shape:
                n *= s
            if nb != n * DTYPES[dt][1]:
                p.append(f"tensors.{name}.nbytes: {nb!r} != prod(shape)*itemsize = {n * DTYPES[dt][1]}")
            if blob_size is not None and _is_int(off) and _is_int(nb) and off + nb > blob_size:
                p.append(f"tensors.{name}: range [{off}, {off + nb}) exceeds blob size {blob_size}")
    if p:
        raise SchemaError(source, p)


# ---------------------------------------------------------------- tensors


class TensorArray:
    """A decoded tensor: flat `data` (array or list) plus shape, with block helpers."""

    __slots__ = ("name", "dtype", "shape", "data", "strides")

    def __init__(self, name: str, dtype: str, shape: list[int], raw):
        self.name, self.dtype, self.shape = name, dtype, list(shape)
        mv = memoryview(raw)
        if dtype == "f16":
            self.data = list(struct.unpack("<%de" % (len(mv) // 2), mv))
        else:
            arr = array(DTYPES[dtype][0])
            arr.frombytes(mv)
            if sys.byteorder != "little":
                arr.byteswap()
            self.data = arr
        st = []
        acc = 1
        for s in reversed(self.shape):
            st.append(acc)
            acc *= s
        self.strides = list(reversed(st))

    def offset(self, *idx: int) -> int:
        o = 0
        for i, v in enumerate(idx):
            if not 0 <= v < self.shape[i]:
                raise IndexError(f"{self.name}: index {v} out of range for dim {i} (size {self.shape[i]})")
            o += v * self.strides[i]
        return o

    def block(self, *prefix: int) -> list:
        """Flat list of all values under the index prefix (e.g. block(l, n) of [L,N,C,2] -> 2C values)."""
        o = self.offset(*prefix)
        n = self.strides[len(prefix) - 1] if prefix else len(self.data)
        return list(self.data[o:o + n])

    def at(self, *idx: int):
        return self.data[self.offset(*idx)]


# ---------------------------------------------------------------- paths


def safe_join(root: str, rel: str) -> str:
    """Join `rel` (forward-slash relative path) under `root`; raise Forbidden if it escapes."""
    if not isinstance(rel, str) or "\x00" in rel or rel.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", rel):
        raise Forbidden(f"illegal path {rel!r}")
    parts = rel.replace("\\", "/").split("/")
    if any(p == ".." or ":" in p for p in parts):
        raise Forbidden(f"path traversal rejected: {rel!r}")
    root_abs = os.path.realpath(root)
    full = os.path.realpath(os.path.join(root_abs, *[p for p in parts if p not in ("", ".")]))
    try:
        inside = os.path.commonpath([root_abs, full]) == root_abs
    except ValueError:
        inside = False
    if not inside:
        raise Forbidden(f"path escapes root: {rel!r}")
    return full


# ---------------------------------------------------------------- run


def _tensor_nbytes(t) -> int:
    if t is None:
        return 0
    n = 1
    for s in t.shape:
        n *= int(s)
    return n * {"u8": 1, "f16": 2}.get(t.dtype, 4)


# Process-wide caches keyed by (run path, manifest mtime, ...): one byte bound across all open runs. Real lidar point
# tensors are ~9 MB each; point clouds of the sensor player do not go through here (sensors/points.py decodes them
# with numpy and caches them in its own registered cache).
TENSOR_CACHE = CostLRU(384, 256 * 2**20, lambda t: _tensor_nbytes(t), min_entries=4, name="store.tensors")
TENSOR_CACHE.shared_by_run = True
SHARED_RUN_CACHES: list[LRU] = [TENSOR_CACHE]


def _read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Run:
    def __init__(self, path: str, run_key: str):
        self.path = os.path.realpath(path)
        self.key = run_key
        mpath = os.path.join(self.path, "manifest.json")
        try:
            m = _read_json(mpath)
        except json.JSONDecodeError as e:
            raise SchemaError(f"{run_key}/manifest.json", [f"invalid JSON: {e}"])
        validate_manifest(m, f"{run_key}/manifest.json")
        self.manifest = m
        self.model = m["model"]
        # The profile (profile.py) is the only source of slot layout and capabilities.
        self.profile = model_profile(m)
        self.slots = SlotMap(self.profile)
        self.caps = self.profile["capabilities"]
        self.temporal = self.slots.temporal
        self.num_learned = int(self.model["num_learned_queries"])  # kept for old callers; use self.slots
        self.num_memory = self.slots.memory_size
        self.memory_start = self.slots.memory_start
        self.num_slots = self.slots.num_slots
        self.num_layers = int(self.model["num_layers"])
        self._resolved_profile = None
        self.classes = list(self.model["classes"])
        self.camera_ids = [c["id"] for c in self.model.get("cameras", [])]
        self.fov_sectors: dict[str, tuple[float, float]] = {
            k: (v[0], v[1]) for k, v in self.profile["fov_metric_ranges_deg"].items()}   # fov.py (schema 1.5)
        self.fov_sector_cameras: dict[str, list[str]] = dict(self.profile["fov_sector_cameras"])
        self.feature_map_ids = [f["id"] for f in self.model.get("feature_maps", [])]
        self.seq_frames: dict[str, list[int]] = {}
        for s in m["sequences"]:
            self.seq_frames[s["id"]] = sorted(int(f["index"]) for f in s["frames"])
        self._pos = {sid: {ix: i for i, ix in enumerate(fr)} for sid, fr in self.seq_frames.items()}
        self.mtime = os.path.getmtime(mpath)
        # per-run caches (registered with the RAM ResourceRegistry as run:<key>/...); decoded tensors live in the
        # process-wide TENSOR_CACHE so that several open runs share one byte bound
        rk = run_key
        self._frames = LRU(512, name=f"run:{rk}/frames", max_bytes=96 * 2**20, run=rk,
                           cost=lambda fr: approx_sizeof(fr, depth=5, sample=24))
        self._idx = LRU(512, name=f"run:{rk}/tensor_index", max_bytes=32 * 2**20, run=rk)
        self._sel_inv = LRU(1024, name=f"run:{rk}/selected_inverse", max_bytes=16 * 2**20, run=rk)
        self.analysis_cache = LRU(1024, name=f"run:{rk}/analysis", max_bytes=128 * 2**20, run=rk)   # analysis.py
        self.derived_cache = LRU(64, name=f"run:{rk}/derived", max_bytes=64 * 2**20, run=rk)       # summary / tracks
        self.cache_key = (run_key, self.path, self.mtime)   # prefix of this run's keys in the shared caches
        self._refresh_lock = threading.Lock()

    def refresh_frames(self) -> list[tuple[str, int]]:
        """Pick up frame files written after the last manifest flush (a run that is still being written; the capture
        flushes the manifest every few frames). New frames are added to the index and to the in-memory manifest's
        sequences, so every route can read them. Returns the added (seq_id, index) pairs; cheap when nothing changed."""
        root = os.path.join(self.path, "frames")
        if not os.path.isdir(root):
            return []
        with self._refresh_lock:
            found: list[tuple[str, int, int]] = []
            for seq in sorted(os.listdir(root)):
                d = os.path.join(root, seq)
                if not SEQ_ID_RE.match(seq) or not os.path.isdir(d):
                    continue
                have = self._pos.get(seq, {})
                for fn in os.listdir(d):
                    mt = _FRAME_FILE_RE.match(fn)
                    if not mt or int(mt.group(1)) in have:
                        continue
                    try:   # frames are written atomically (tmp + replace); skip anything unreadable
                        ts = _read_json(os.path.join(d, fn)).get("timestamp_ns")
                    except (OSError, ValueError, AttributeError):
                        continue
                    found.append((seq, int(mt.group(1)), ts if _is_int(ts) else 0))
            if not found:
                return []
            seq_frames = {k: list(v) for k, v in self.seq_frames.items()}
            m = dict(self.manifest)
            seqs = [dict(s, frames=list(s.get("frames") or [])) for s in m["sequences"]]
            by_id = {s["id"]: s for s in seqs}
            for seq, ix, ts in sorted(found):
                seq_frames.setdefault(seq, []).append(ix)
                if seq not in by_id:
                    by_id[seq] = {"id": seq, "name": None, "frames": []}
                    seqs.append(by_id[seq])
                by_id[seq]["frames"].append({"index": ix, "timestamp_ns": ts})
            for s in seqs:
                s["frames"].sort(key=lambda f: f["index"])
            seq_frames = {k: sorted(v) for k, v in seq_frames.items()}
            m["sequences"] = seqs
            # _pos before seq_frames: check_frame() reads seq_frames first
            self._pos = {sid: {ix: i for i, ix in enumerate(fr)} for sid, fr in seq_frames.items()}
            self.seq_frames = seq_frames
            self.manifest = m
            self.derived_cache.clear()
            return [(s, i) for s, i, _ in sorted(found)]

    # ---- index helpers
    def check_frame(self, seq: str, index: int) -> None:
        if seq not in self.seq_frames:
            raise NotFound(f"run {self.key!r}: unknown sequence {seq!r}")
        if index not in self._pos[seq]:
            raise NotFound(f"run {self.key!r}: sequence {seq!r} has no frame {index}")

    def prev_index(self, seq: str, index: int) -> int | None:
        p = self._pos[seq][index]
        return self.seq_frames[seq][p - 1] if p > 0 else None

    def next_index(self, seq: str, index: int) -> int | None:
        p = self._pos[seq][index]
        fr = self.seq_frames[seq]
        return fr[p + 1] if p + 1 < len(fr) else None

    def num_frames(self) -> int:
        return sum(len(v) for v in self.seq_frames.values())

    # ---- frames
    def frame_path(self, seq: str, index: int) -> str:
        return os.path.join(self.path, "frames", seq, f"{index:06d}.json")

    def frame(self, seq: str, index: int) -> dict:
        self.check_frame(seq, index)
        return self._frames.get((seq, index), lambda: self._load_frame(seq, index))

    def _load_frame(self, seq: str, index: int) -> dict:
        path = self.frame_path(seq, index)
        src = f"{self.key}/frames/{seq}/{index:06d}.json"
        if not os.path.isfile(path):
            raise NotFound(f"{src}: file missing")
        try:
            fr = _read_json(path)
        except json.JSONDecodeError as e:
            raise SchemaError(src, [f"invalid JSON: {e}"])
        validate_frame(fr, src, self.model, seq, index, profile=self.profile)
        for g in fr["gt"]:
            g.setdefault("track_id", -1)
            g.setdefault("ignore", False)
            g.setdefault("manual", False)
            # labels without motion GT (e.g. real manual Loomy labels, bev_box3d_loader.py:431-443) carry no velocity:
            # keep the [0, 0] default for readers but flag it, so Doppler / speed statistics do not assume "static"
            g.setdefault("velocity_known", g.get("velocity") is not None)
            g.setdefault("velocity", [0.0, 0.0])
        for d in fr["detections"]:
            d.setdefault("track_id", -1)
            d.setdefault("velocity", [0.0, 0.0])
        fr.setdefault("cameras", [])
        fr.setdefault("dn", None)
        return fr

    # ---- profile / slots
    def resolved_profile(self) -> dict:
        """The profile with `self_attention` resolved by probing the first frame with tensors (GET .../profile)."""
        if self._resolved_profile is None:
            self._resolved_profile = model_profile(self.manifest, self._probe_self_attention)
        return self._resolved_profile

    def _probe_self_attention(self) -> bool:
        for seq, idxs in self.seq_frames.items():
            for index in idxs[:3]:
                try:
                    if "q.layer.attn_topk_idx" in self.idx(seq, index)["tensors"]:
                        return True
                    return False
                except (NotFound, SchemaError):
                    continue
        return False

    def slot_kind(self, slot: int, slot_type_code: int | None = None) -> str:
        """learned | memory | radar | other, from q.slot_type when captured, else from the slot groups."""
        if slot_type_code is not None and slot_type_code in CODE_SLOT_KINDS:
            return CODE_SLOT_KINDS[slot_type_code]
        return self.slots.kind(slot)

    def selected_inverse(self, seq: str, index: int) -> dict[int, int] | None:
        """slot -> memory position j for this frame's memory_selected_slots (None if absent / not temporal)."""
        def build():
            mss = self.frame(seq, index).get("memory_selected_slots")
            if mss is None or not self.temporal:
                return None
            inv = {}
            for j, s in enumerate(mss):
                inv.setdefault(s, j)
            return inv
        return self._sel_inv.get((seq, index), build)

    # ---- tensors
    def tensor_paths(self, seq: str, index: int) -> tuple[str, str]:
        fr = self.frame(seq, index)
        rel = fr.get("tensors") or f"tensors/{seq}/{index:06d}.bin"
        bin_path = safe_join(self.path, rel)
        idx_path = bin_path[:-4] + ".idx.json" if bin_path.endswith(".bin") else bin_path + ".idx.json"
        return bin_path, idx_path

    def has_tensors(self, seq: str, index: int) -> bool:
        b, i = self.tensor_paths(seq, index)
        return os.path.isfile(b) and os.path.isfile(i)

    def idx(self, seq: str, index: int) -> dict:
        self.check_frame(seq, index)

        def load():
            b, i = self.tensor_paths(seq, index)
            src = f"{self.key}/{os.path.relpath(i, self.path).replace(os.sep, '/')}"
            if not os.path.isfile(i):
                raise NotFound(f"{src}: no tensor index for this frame")
            try:
                d = _read_json(i)
            except json.JSONDecodeError as e:
                raise SchemaError(src, [f"invalid JSON: {e}"])
            size = os.path.getsize(b) if os.path.isfile(b) else None
            if size is None:
                raise NotFound(f"{src}: tensor blob missing")
            validate_idx(d, src, size)
            return d
        return self._idx.get((seq, index), load)

    def tensor(self, seq: str, index: int, name: str) -> TensorArray | None:
        """Decoded tensor or None if the frame has no tensors or lacks this tensor."""
        def load():
            try:
                ix = self.idx(seq, index)
            except NotFound:
                return None
            t = ix["tensors"].get(name)
            if t is None:
                return None
            b, _ = self.tensor_paths(seq, index)
            with open(b, "rb") as f:
                f.seek(t["offset"])
                raw = f.read(t["nbytes"])
            if len(raw) != t["nbytes"]:
                raise SchemaError(name, [f"short read: {len(raw)} of {t['nbytes']} bytes"])
            return TensorArray(name, t["dtype"], t["shape"], raw)
        return TENSOR_CACHE.get((*self.cache_key, seq, index, name), load)

    def tensor_bytes(self, seq: str, index: int, name: str) -> tuple[dict, bytes | memoryview] | None:
        """(index entry {dtype, shape, offset, nbytes}, raw little-endian bytes) of one tensor, uncached.

        For callers that decode with numpy (sensors/points.py) and cache the decoded form themselves. With
        ``resources.io.prefer_mmap`` (SSD / NVMe, resources/persist.io_mode) the bytes are a read-only memoryview of
        a mapping of the blob (zero copy, pages loaded on demand); otherwise one buffered read of the range.
        """
        try:
            ix = self.idx(seq, index)
        except NotFound:
            return None
        t = ix["tensors"].get(name)
        if t is None:
            return None
        b, _ = self.tensor_paths(seq, index)
        from .resources import persist as PS
        if PS.io_mode() == "mmap" and int(t["nbytes"]) > 0:
            try:
                with PS.storage_stage(b, name, mmap=True):
                    return t, PS.map_range(b, int(t["offset"]), int(t["nbytes"]))
            except (OSError, ValueError, PS.CacheError):
                pass            # short / unmappable file: the buffered read below reports it
        with PS.storage_stage(b, name), open(b, "rb") as f:
            f.seek(t["offset"])
            raw = f.read(t["nbytes"])
        if len(raw) != t["nbytes"]:
            raise SchemaError(name, [f"short read: {len(raw)} of {t['nbytes']} bytes"])
        return t, raw

    def release(self) -> None:
        """Drop this Run's entries from the process-wide caches (called when a reloaded bundle replaces it)."""
        key = self.cache_key
        for c in SHARED_RUN_CACHES:
            c.drop_where(lambda k: isinstance(k, tuple) and k[:3] == key)

    def point_tensor(self, seq: str, index: int, name: str) -> tuple[TensorArray | None, int | None]:
        """(tensor, P) for a per-point tensor, deciding the layout by rank (schemas/README.md, rank rules).

        P = 1 (1.0 layout) when the rank is the base rank, P = shape[2] when it is base rank + 1; any other rank
        is not understood and gives (None, None).
        """
        base = POINT_TENSOR_BASE_RANK[name]
        t = self.tensor(seq, index, name)
        if t is None:
            return None, None
        if len(t.shape) == base:
            return t, 1
        if len(t.shape) == base + 1:
            return t, int(t.shape[2])
        return None, None

    def summary_row(self) -> dict:
        m = self.manifest
        pr = self.profile
        return {"run_id": self.key, "manifest_run_id": m["run_id"], "created": m.get("created"),
                "source_kind": (m.get("source") or {}).get("kind"),
                "capture_level": (m.get("source") or {}).get("capture_level"),
                "schema_version": m.get("schema_version"),
                "config_name": pr["config_name"], "task_id": pr["task_id"], "head_type": pr["head_type"],
                "num_sequences": len(self.seq_frames), "num_frames": self.num_frames(),
                **self._radar_k()}

    def _radar_k(self) -> dict:
        """Radar scans per sensor the capture's voxelizer kept (source.radar_accumulation, decision 0008); None when absent."""
        rec = (self.manifest.get("source") or {}).get("radar_accumulation")
        rec = rec if isinstance(rec, dict) else {}
        k, default = rec.get("voxelizer_frames_per_sensor"), rec.get("model_default")
        ok = isinstance(k, int) and not isinstance(k, bool)
        pf = (self.manifest.get("source") or {}).get("radar_point_filter")
        spec = pf.get("spec") if isinstance(pf, dict) and isinstance(pf.get("spec"), str) and pf.get("rules") else None
        return {"radar_frames_per_sensor": k if ok else None,
                "radar_frames_overridden": bool(ok and isinstance(default, int) and k != default),
                "radar_point_filter": spec}   # decision 0012: the experimental filter's rules, None = no filter


# Base rank (P = 1 layout) of the tensors with an optional point axis at dim 2 (schema 1.1 rank rules).
POINT_TENSOR_BASE_RANK = {"q.layer.sample_point": 3, "q.layer.cam_uv": 4, "q.layer.cam_valid": 3,
                          "q.layer.sensor_norm": 3, "q.layer.xattn_w": 3}


class Store:
    """Discovers runs under `runs_dir` (each a directory with manifest.json).

    Directories whose names start with '_' or '.' are skipped. The run key used in URLs is the
    directory name.
    """

    def __init__(self, runs_dir: str):
        self.runs_dir = os.path.realpath(runs_dir)
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()

    def run_keys(self) -> list[str]:
        if not os.path.isdir(self.runs_dir):
            return []
        out = []
        for name in sorted(os.listdir(self.runs_dir)):
            if name.startswith(("_", ".")) or not RUN_ID_RE.match(name):
                continue
            if os.path.isfile(os.path.join(self.runs_dir, name, "manifest.json")):
                out.append(name)
        return out

    def _open_cold(self, keys: list[str]) -> None:
        """Open runs that are not cached yet on a few threads (W32). The cold cost is the first open of each
        manifest: on Windows the on-access virus scan of a freshly written file takes ~10-20 ms, on a network share
        a round trip; both wait outside the GIL, so a handful of threads cut a cold listing ~3x. Errors are left
        to the ordered pass in ``list_runs``."""
        with self._lock:
            cold = [k for k in keys if k not in self._runs]
        if len(cold) < 8:
            return
        import concurrent.futures as cf

        def one(k: str) -> None:
            with contextlib.suppress(StoreError):
                self.get(k)
        ex = cf.ThreadPoolExecutor(max_workers=min(8, len(cold)), thread_name_prefix="gtwb-runs")
        try:   # bounded: a stuck open falls back to the ordered pass instead of blocking the listing here
            list(ex.map(one, cold, timeout=60.0))
        except cf.TimeoutError:
            pass
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    def list_runs(self) -> list[dict]:
        rows = []
        keys = self.run_keys()
        self._open_cold(keys)
        for k in keys:
            try:
                rows.append(self.get(k).summary_row())
            except SchemaError as e:
                rows.append({"run_id": k, "error": e.message})
        return rows

    def get(self, run_key: str) -> Run:
        if not isinstance(run_key, str) or not RUN_ID_RE.match(run_key) or run_key.startswith(("_", ".")):
            raise NotFound(f"unknown run {run_key!r}")
        path = os.path.join(self.runs_dir, run_key)
        mpath = os.path.join(path, "manifest.json")
        if not os.path.isfile(mpath):
            raise NotFound(f"unknown run {run_key!r}")
        mtime = os.path.getmtime(mpath)
        with self._lock:
            r = self._runs.get(run_key)
            if r is not None and r.mtime == mtime:
                return r
        r = Run(path, run_key)
        with self._lock:
            prev = self._runs.get(run_key)
            self._runs[run_key] = r
        if prev is not None and prev is not r:
            prev.release()
        return r
