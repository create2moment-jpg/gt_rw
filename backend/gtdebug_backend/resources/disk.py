"""L1 disk cache (W24 §3): content-addressed objects + bundle folders under one fixed cache root. Stdlib only.

Layout of ``<root>``::

    index.sqlite            entries (key, namespace, size, access time, hits, sha256, source), refs, pins, meta
    objects/ab/<64 hex>     content-addressed files (key = source datum digest = sha256 of the content, verified;
                            other source files: sha256 of "<source id>\\0<relative path>")
    bundles/<run_id>/       workbench bundles (exports from a dataset, or captures written here during eval)
    tmp/                    atomic-write temp files and resumable ``.part`` downloads
    settings.json           user limits (config.save_settings)
    .lock                   cross-process lock (fcntl on POSIX, msvcrt on Windows)

Rules
- Writes are atomic: temp file in ``tmp/`` (same filesystem) -> flush + fsync -> ``os.replace`` -> fsync of the
  directory on POSIX. A reader never sees a partial object; an interrupted copy leaves only ``tmp/<key>.part``,
  which the next put resumes.
- LRU by last access; pins per group (``run:<id>``, ``dataset:<id>``, ``key:<k>``); quotas per namespace; a global
  ``max_bytes``; ``min_free_bytes`` of the drive is never consumed (probe injectable for tests).
- Bundles whose ``progress.json`` says ``state: running`` are protected (never evicted or cleared; a ``running``
  state not updated for ``running_stale_after_s`` is reported as stale and may be cleared explicitly). Capture
  bundles (not regenerable) are never auto-evicted by gc, only cleared explicitly; dataset exports are.
- Nothing outside ``<root>`` is ever deleted (:meth:`DiskCache._safe_delete`).

Platform-specific code paths (all others are shared):
- ``FileLock``: ``fcntl.flock`` (POSIX) / ``msvcrt.locking`` (Windows)
- ``fsync_dir``: POSIX only (Windows cannot open directories for fsync; NTFS metadata is journaled)
- system RAM / process RSS probes live in ``registry.py`` (RAM layer, other builder)
- ``disk_usage``: ``shutil.disk_usage`` (``statvfs`` on POSIX, ``GetDiskFreeSpaceEx`` on Windows)
- removing a file another process holds open fails on Windows (counted as ``busy``); POSIX unlinks it
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import IO, Any

KEY_RE = re.compile(r"^[0-9a-f]{64}$")
CHUNK = 4 * 1024 * 1024
NAMESPACES = ("raw", "bundles", "derived", "thumbs")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")


class CacheError(RuntimeError):
    pass


class CacheFull(CacheError):
    """The write would exceed a limit and nothing evictable is left (caller reads from the source uncached)."""


class UnsafePath(CacheError):
    pass


# ================================================================================================ platform helpers


class FileLock:
    """Exclusive cross-process lock on ``path`` (reentrant within a process). POSIX: ``fcntl.flock``; Windows:
    ``msvcrt.locking`` on byte 0. Waits up to ``timeout`` seconds, then raises TimeoutError."""

    def __init__(self, path: str, timeout: float = 30.0) -> None:
        self.path = path
        self.timeout = timeout
        self._tlock = threading.RLock()
        self._depth = 0
        self._fd: int | None = None

    def acquire(self) -> None:
        self._tlock.acquire()
        if self._depth:
            self._depth += 1
            return
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            deadline = time.monotonic() + self.timeout
            while True:
                if _try_lock(fd):
                    break
                if time.monotonic() > deadline:
                    os.close(fd)
                    raise TimeoutError(f"lock {self.path} busy for {self.timeout} s")
                time.sleep(0.01)
            self._fd = fd
            self._depth = 1
        except BaseException:
            self._tlock.release()
            raise

    def release(self) -> None:
        self._depth -= 1
        if self._depth == 0 and self._fd is not None:
            _unlock(self._fd)
            os.close(self._fd)
            self._fd = None
        self._tlock.release()

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


if os.name == "nt":  # pragma: no cover - platform branch (Windows dev box)
    import msvcrt

    def _try_lock(fd: int) -> bool:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(fd: int) -> None:
        with contextlib.suppress(OSError):
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:  # POSIX (Linux target): Linux-verified only on the target
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(fd: int) -> None:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)


def fsync_dir(path: str) -> None:
    """Persist a rename on POSIX (no-op on Windows, where directories cannot be fsynced)."""
    if os.name == "nt":
        return
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic_write_bytes(path: str, data: bytes, tmp_dir: str | None = None) -> None:
    """temp file (same filesystem) -> fsync -> os.replace -> fsync(dir)."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tdir = tmp_dir or d
    os.makedirs(tdir, exist_ok=True)
    tmp = os.path.join(tdir, f".{os.path.basename(path)}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            os.remove(tmp)
    fsync_dir(d)


@dataclass
class DiskUsage:
    total: int
    used: int
    free: int


def disk_usage(path: str) -> DiskUsage:
    p = path
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    u = shutil.disk_usage(p or ".")
    return DiskUsage(u.total, u.used, u.free)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_size(path: str) -> tuple[int, int]:
    """(bytes, files) of a folder, not following symlinks."""
    total = n = 0
    for dp, dns, fns in os.walk(path, followlinks=False):
        dns[:] = [d for d in dns if not os.path.islink(os.path.join(dp, d))]
        for f in fns:
            try:
                st = os.lstat(os.path.join(dp, f))
            except OSError:
                continue
            total += st.st_size
            n += 1
    return total, n


def bundle_live_state(path: str, now: float | None = None, stale_after_s: float = 6 * 3600) -> dict:
    """progress.json of a (capture) bundle: {"state", "updated_age_s", "stale", "protected"}."""
    now = time.time() if now is None else now
    p = os.path.join(path, "progress.json")
    try:
        with open(p, encoding="utf-8") as fh:
            pj = json.load(fh)
    except (OSError, ValueError):
        return {"state": None, "protected": False, "stale": False, "updated_age_s": None}
    state = pj.get("state") if isinstance(pj, dict) else None
    age = None
    upd = pj.get("updated") if isinstance(pj, dict) else None
    if isinstance(upd, str):
        try:
            age = now - _dt.datetime.fromisoformat(upd.replace("Z", "+00:00")).timestamp()
        except ValueError:
            age = None
    if age is None:
        with contextlib.suppress(OSError):
            age = now - os.path.getmtime(p)
    stale = state == "running" and age is not None and age > stale_after_s
    return {"state": state, "protected": state == "running", "stale": stale,
            "updated_age_s": None if age is None else round(age, 1)}


# ================================================================================================ DiskCache

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
  key TEXT PRIMARY KEY, ns TEXT NOT NULL, kind TEXT NOT NULL, size INTEGER NOT NULL,
  created REAL NOT NULL, accessed REAL NOT NULL, hits INTEGER NOT NULL DEFAULT 0,
  sha256 TEXT, source TEXT, info TEXT);
CREATE INDEX IF NOT EXISTS entries_lru ON entries(ns, accessed);
CREATE TABLE IF NOT EXISTS refs (key TEXT NOT NULL, grp TEXT NOT NULL, PRIMARY KEY (key, grp));
CREATE INDEX IF NOT EXISTS refs_grp ON refs(grp);
CREATE TABLE IF NOT EXISTS pins (grp TEXT PRIMARY KEY, created REAL NOT NULL, note TEXT);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL, t REAL NOT NULL);
"""


@dataclass
class Entry:
    key: str
    ns: str
    kind: str
    size: int
    created: float
    accessed: float
    hits: int
    sha256: str | None
    source: str | None
    info: dict

    @property
    def run_id(self) -> str | None:
        return self.key[7:] if self.key.startswith("bundle:") else None


ProbeFn = Callable[[str], DiskUsage]


class DiskCache:
    def __init__(self, root: str, *, max_bytes: int, min_free_bytes: int, quotas: dict[str, int] | None = None,
                 probe: ProbeFn | None = None, clock: Callable[[], float] = time.time,
                 running_stale_after_s: float = 6 * 3600, auto_evict_captures: bool = False,
                 regenerable_kinds: Iterable[str] = ()) -> None:
        self.root = os.path.abspath(root)
        self.max_bytes = int(max_bytes)
        self.min_free_bytes = int(min_free_bytes)
        self.quotas = {ns: int((quotas or {}).get(ns, max_bytes)) for ns in NAMESPACES}
        self.probe: ProbeFn = probe or disk_usage
        self.clock = clock
        self.running_stale_after_s = running_stale_after_s
        self.auto_evict_captures = auto_evict_captures
        self.regenerable_kinds = frozenset(regenerable_kinds)      # bundle source kinds rebuilt from their source (declared by an integration)
        for d in ("objects", "bundles", "tmp"):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)
        self.lock = FileLock(os.path.join(self.root, ".lock"))
        self._local = threading.local()
        self._stats_lock = threading.Lock()
        self.counters = {ns: {"hits": 0, "misses": 0, "puts": 0, "bytes_in": 0, "evictions": 0, "evicted_bytes": 0,
                              "uncached": 0} for ns in NAMESPACES}
        self._bundle_scan_t = 0.0
        with self.lock:
            c = self._db()
            c.executescript(SCHEMA)
        self._cleanup_tmp()

    # ------------------------------------------------------------------ plumbing
    def _db(self) -> sqlite3.Connection:
        c = getattr(self._local, "db", None)
        if c is None:
            c = sqlite3.connect(os.path.join(self.root, "index.sqlite"), timeout=30.0, isolation_level=None)
            c.execute("PRAGMA busy_timeout=30000")
            with contextlib.suppress(sqlite3.DatabaseError):
                c.execute("PRAGMA journal_mode=WAL")  # local disks; on network shares sqlite falls back
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.db = c
        return c

    def close(self) -> None:
        c = getattr(self._local, "db", None)
        if c is not None:
            c.close()
            self._local.db = None

    def _count(self, ns: str, what: str, n: int = 1) -> None:
        with self._stats_lock:
            self.counters.setdefault(ns, {}).setdefault(what, 0)
            self.counters[ns][what] += n

    def object_path(self, key: str) -> str:
        if not KEY_RE.match(key):
            raise CacheError(f"invalid object key {key!r}")
        return os.path.join(self.root, "objects", key[:2], key)

    def bundle_path(self, run_id: str) -> str:
        if not RUN_ID_RE.match(run_id) or run_id.startswith(("_", ".")):
            raise CacheError(f"invalid run id {run_id!r}")
        return os.path.join(self.root, "bundles", run_id)

    def _cleanup_tmp(self, max_age_s: float = 3600) -> None:
        tdir = os.path.join(self.root, "tmp")
        now = time.time()
        for n in os.listdir(tdir):
            p = os.path.join(tdir, n)
            if n.endswith(".tmp"):
                with contextlib.suppress(OSError):
                    if now - os.path.getmtime(p) > max_age_s:
                        os.remove(p)

    def _row(self, r: tuple) -> Entry:
        return Entry(r[0], r[1], r[2], int(r[3]), float(r[4]), float(r[5]), int(r[6]), r[7], r[8],
                     json.loads(r[9]) if r[9] else {})

    def entry(self, key: str) -> Entry | None:
        r = self._db().execute("SELECT key, ns, kind, size, created, accessed, hits, sha256, source, info "
                               "FROM entries WHERE key=?", (key,)).fetchone()
        return self._row(r) if r else None

    def entries(self, ns: str | None = None) -> list[Entry]:
        q = "SELECT key, ns, kind, size, created, accessed, hits, sha256, source, info FROM entries"
        rows = self._db().execute(q + (" WHERE ns=?" if ns else "") + " ORDER BY accessed", (ns,) if ns else ())
        return [self._row(r) for r in rows.fetchall()]

    # ------------------------------------------------------------------ meta (small KV, e.g. source listings)
    def meta_get(self, k: str, max_age_s: float | None = None) -> Any:
        r = self._db().execute("SELECT v, t FROM meta WHERE k=?", (k,)).fetchone()
        if not r:
            return None
        if max_age_s is not None and max_age_s >= 0 and self.clock() - float(r[1]) > max_age_s:
            return None
        return json.loads(r[0])

    def meta_put(self, k: str, v: Any) -> None:
        self._db().execute("INSERT OR REPLACE INTO meta(k, v, t) VALUES (?, ?, ?)", (k, json.dumps(v), self.clock()))

    def meta_clear(self, prefix: str) -> int:
        cur = self._db().execute("DELETE FROM meta WHERE k LIKE ? ESCAPE '\\'",
                                 (prefix.replace("%", "\\%").replace("_", "\\_") + "%",))
        return cur.rowcount

    # ------------------------------------------------------------------ read
    def get_path(self, key: str, ns: str = "raw", verify: bool = False) -> str | None:
        """Path of a cached object (access time and hit counted) or None (miss)."""
        p = self.object_path(key)
        e = self.entry(key)
        if e is None or not os.path.isfile(p):
            if e is not None:  # index says present, file gone (manual delete): drop the row
                self._drop_rows([key])
            self._count(ns, "misses")
            return None
        if verify and e.sha256 and sha256_file(p) != e.sha256:
            self._quarantine(key, p)
            self._count(ns, "misses")
            return None
        self._db().execute("UPDATE entries SET accessed=?, hits=hits+1 WHERE key=?", (self.clock(), key))
        self._count(e.ns, "hits")
        return p

    def read_bytes(self, key: str, ns: str = "raw") -> bytes | None:
        p = self.get_path(key, ns)
        if p is None:
            return None
        for attempt in range(5):
            try:
                with open(p, "rb") as fh:
                    return fh.read()
            except PermissionError:  # Windows: being replaced by another process right now (same content)
                time.sleep(0.005 * (attempt + 1))
            except OSError:  # evicted between lookup and open (other process)
                return None
        return None

    def touch(self, key: str) -> None:
        self._db().execute("UPDATE entries SET accessed=? WHERE key=?", (self.clock(), key))

    # ------------------------------------------------------------------ write
    def _insert(self, key: str, ns: str, kind: str, size: int, sha: str | None, source: str | None,
                refs: Iterable[str], info: dict | None = None) -> None:
        now = self.clock()
        db = self._db()
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute("INSERT INTO entries(key, ns, kind, size, created, accessed, hits, sha256, source, info) "
                       "VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET size=excluded.size, "
                       "accessed=excluded.accessed, sha256=excluded.sha256, info=excluded.info",
                       (key, ns, kind, size, now, now, sha, source, json.dumps(info) if info else None))
            for g in refs:
                db.execute("INSERT OR IGNORE INTO refs(key, grp) VALUES (?, ?)", (key, g))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise

    def add_refs(self, key: str, refs: Iterable[str]) -> None:
        for g in refs:
            self._db().execute("INSERT OR IGNORE INTO refs(key, grp) VALUES (?, ?)", (key, g))

    def put_bytes(self, key: str, data: bytes, ns: str = "raw", *, refs: Iterable[str] = (),
                  source: str | None = None, digest_key: bool = False, info: dict | None = None) -> str:
        """Store ``data`` under ``key``; ``digest_key``: the key must equal sha256(data) (verified). ``info``: small
        JSON metadata kept in the index row (derived tier: producer, format, runs)."""
        if ns not in NAMESPACES:
            raise CacheError(f"unknown namespace {ns!r}")
        sha = hashlib.sha256(data).hexdigest()
        if digest_key and sha != key:
            raise CacheError(f"integrity: sha256 {sha[:16]}... != digest key {key[:16]}...")
        p = self.object_path(key)
        if os.path.isfile(p) and os.path.getsize(p) == len(data) and (self.entry(key) is not None or digest_key):
            # present (maybe written by another process just now): content-addressed, so only (re)index it
            if self.entry(key) is None:
                self._insert(key, ns, "obj", len(data), sha, source, refs, info)
            self.add_refs(key, refs)
            return p
        self.reserve(len(data), ns)
        try:
            atomic_write_bytes(p, data, tmp_dir=os.path.join(self.root, "tmp"))
        except PermissionError:
            # Windows: another process wrote the same content-addressed object and holds it open; same key = same
            # content, so the existing file is fine (POSIX replaces atomically and never gets here)
            if not (os.path.isfile(p) and os.path.getsize(p) == len(data)):
                raise
        self._insert(key, ns, "obj", len(data), sha, source, refs, info)
        self._count(ns, "puts")
        self._count(ns, "bytes_in", len(data))
        return p

    def put_stream(self, key: str, open_at: Callable[[int], IO[bytes]], size: int, ns: str = "raw", *,
                   refs: Iterable[str] = (), source: str | None = None, expected_sha256: str | None = None,
                   source_tag: str = "", cancel: Callable[[], bool] | None = None) -> str:
        """Resumable copy of a large source into the cache.

        ``open_at(offset)`` returns a binary stream positioned at ``offset``. Partial data lives in ``tmp/<key>.part``
        with ``tmp/<key>.part.json`` = {size, source_tag}; a later call with the same size/tag resumes from the part's
        length. ``cancel()`` returning True stops between chunks (the part is kept for resuming).
        """
        if ns not in NAMESPACES:
            raise CacheError(f"unknown namespace {ns!r}")
        p = self.object_path(key)
        if self.entry(key) is not None and os.path.isfile(p):
            self.add_refs(key, refs)
            return p
        tdir = os.path.join(self.root, "tmp")
        part, pmeta = os.path.join(tdir, key + ".part"), os.path.join(tdir, key + ".part.json")
        with FileLock(os.path.join(tdir, key + ".lock")):
            if self.entry(key) is not None and os.path.isfile(p):  # another process finished it meanwhile
                self.add_refs(key, refs)
                return p
            self.reserve(size, ns)
            want = {"size": size, "source_tag": source_tag}
            offset = 0
            h = hashlib.sha256()
            try:
                with open(pmeta, encoding="utf-8") as fh:
                    same = json.load(fh) == want
            except (OSError, ValueError):
                same = False
            if same and os.path.isfile(part) and os.path.getsize(part) <= size:
                with open(part, "rb") as fh:
                    for chunk in iter(lambda: fh.read(CHUNK), b""):
                        h.update(chunk)
                        offset += len(chunk)
            else:
                with contextlib.suppress(OSError):
                    os.remove(part)
                atomic_write_bytes(pmeta, json.dumps(want).encode())
            resumed_from = offset
            with open(part, "ab") as out:
                if offset < size:
                    src = open_at(offset)
                    try:
                        while offset < size:
                            if cancel is not None and cancel():
                                out.flush()
                                raise CacheError("cancelled (partial copy kept for resume)")
                            chunk = src.read(min(CHUNK, size - offset))
                            if not chunk:
                                break
                            out.write(chunk)
                            h.update(chunk)
                            offset += len(chunk)
                    finally:
                        src.close()
                out.flush()
                os.fsync(out.fileno())
            if offset != size:
                raise CacheError(f"short read: {offset} of {size} bytes (partial copy kept)")
            sha = h.hexdigest()
            if expected_sha256 and sha != expected_sha256:
                for f in (part, pmeta):
                    with contextlib.suppress(OSError):
                        os.remove(f)
                raise CacheError(f"integrity: sha256 {sha[:16]}... != expected {expected_sha256[:16]}...")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            os.replace(part, p)
            fsync_dir(os.path.dirname(p))
            with contextlib.suppress(OSError):
                os.remove(pmeta)
            self._insert(key, ns, "obj", size, sha, source, refs, {"resumed_from": resumed_from} if resumed_from else None)
            self._count(ns, "puts")
            self._count(ns, "bytes_in", size - resumed_from)
            return p

    # ------------------------------------------------------------------ bundles
    def sync_bundles(self, min_interval_s: float = 0.0) -> list[Entry]:
        """Reconcile the ``bundles`` namespace with the folders under ``<root>/bundles`` (captures write there
        directly, without the index). Sizes are re-measured when the folder changed (or every scan while running)."""
        now = time.monotonic()
        if min_interval_s and now - self._bundle_scan_t < min_interval_s:
            return self.entries("bundles")
        self._bundle_scan_t = now
        base = os.path.join(self.root, "bundles")
        seen = set()
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if not RUN_ID_RE.match(name) or name.startswith(("_", ".")) or not os.path.isdir(path) \
                    or os.path.islink(path):
                continue
            key = "bundle:" + name
            seen.add(key)
            live = bundle_live_state(path, stale_after_s=self.running_stale_after_s)
            sig = _bundle_signature(path)
            e = self.entry(key)
            if e is not None and e.info.get("sig") == sig and not live["protected"]:
                continue
            size, files = tree_size(path)
            kind = _bundle_kind(path)
            info = {"sig": sig, "files": files, "source_kind": kind, "regenerable": kind in self.regenerable_kinds}
            if e is None:
                mt = _safe_mtime(os.path.join(path, "manifest.json")) or _safe_mtime(path) or self.clock()
                self._insert(key, "bundles", "dir", size, None, kind, ["run:" + name], info)
                self._db().execute("UPDATE entries SET created=?, accessed=? WHERE key=?", (mt, mt, key))
            else:
                self._db().execute("UPDATE entries SET size=?, info=? WHERE key=?", (size, json.dumps(info), key))
        gone = [e.key for e in self.entries("bundles") if e.key not in seen]
        self._drop_rows(gone)
        return self.entries("bundles")

    def register_bundle(self, run_id: str, refs: Iterable[str] = ()) -> Entry | None:
        self.sync_bundles()
        key = "bundle:" + run_id
        self.add_refs(key, ["run:" + run_id, *refs])
        return self.entry(key)

    # ------------------------------------------------------------------ pins & protection
    def pin(self, grp: str, note: str = "") -> None:
        _check_group(grp)
        self._db().execute("INSERT OR REPLACE INTO pins(grp, created, note) VALUES (?, ?, ?)", (grp, self.clock(), note))

    def unpin(self, grp: str) -> bool:
        _check_group(grp)
        return self._db().execute("DELETE FROM pins WHERE grp=?", (grp,)).rowcount > 0

    def pins(self) -> list[dict]:
        rows = self._db().execute("SELECT grp, created, note FROM pins ORDER BY grp").fetchall()
        return [{"group": g, "created": c, "note": n} for g, c, n in rows]

    def _pinned_keys(self) -> set[str]:
        db = self._db()
        keys = {r[0] for r in db.execute("SELECT r.key FROM refs r JOIN pins p ON p.grp = r.grp").fetchall()}
        keys |= {r[0][4:] for r in db.execute("SELECT grp FROM pins WHERE grp LIKE 'key:%'").fetchall()}
        return keys

    def groups_of(self, key: str) -> list[str]:
        return [r[0] for r in self._db().execute("SELECT grp FROM refs WHERE key=?", (key,)).fetchall()]

    def protection(self, e: Entry, pinned: set[str]) -> str | None:
        """Why an entry must not be removed (None = removable)."""
        if e.key in pinned:
            return "pinned"
        if e.kind == "dir" and e.run_id:
            live = bundle_live_state(self.bundle_path(e.run_id), stale_after_s=self.running_stale_after_s)
            if live["protected"]:
                return "running_stale" if live["stale"] else "running"
        return None

    # ------------------------------------------------------------------ usage, gc, clear
    def usage(self) -> dict[str, dict]:
        out = {ns: {"bytes": 0, "items": 0} for ns in NAMESPACES}
        for ns, b, n in self._db().execute("SELECT ns, SUM(size), COUNT(*) FROM entries GROUP BY ns").fetchall():
            out.setdefault(ns, {"bytes": 0, "items": 0})
            out[ns] = {"bytes": int(b or 0), "items": int(n)}
        return out

    def total_bytes(self) -> int:
        return sum(v["bytes"] for v in self.usage().values())

    def plan_gc(self, extra: int = 0, extra_ns: str | None = None) -> dict:
        """Which entries to evict (LRU first, unprotected only) so that quotas, max_bytes and min_free hold
        (``extra`` bytes about to be written into ``extra_ns`` included). Nothing is deleted here."""
        use = self.usage()
        du = self.probe(self.root)
        need_ns = {ns: max(0, use[ns]["bytes"] + (extra if ns == extra_ns else 0) - self.quotas[ns]) for ns in NAMESPACES}
        need_total = max(0, sum(u["bytes"] for u in use.values()) + extra - self.max_bytes)
        need_free = max(0, self.min_free_bytes - (du.free - extra))
        pinned = self._pinned_keys()
        victims: list[Entry] = []
        skipped: dict[str, int] = {}
        for e in self.entries():
            if not (need_ns.get(e.ns, 0) > 0 or need_total > 0 or need_free > 0):
                continue
            why = self.protection(e, pinned)
            if why is None and e.kind == "dir" and not self.auto_evict_captures and not e.info.get("regenerable"):
                why = "capture (not auto-evicted)"
            if why:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            if need_ns.get(e.ns, 0) <= 0 and need_total <= 0 and need_free <= 0:
                continue
            victims.append(e)
            need_ns[e.ns] = need_ns.get(e.ns, 0) - e.size
            need_total -= e.size
            need_free -= e.size
        short = {"namespace": {k: v for k, v in need_ns.items() if v > 0}, "total": max(0, need_total),
                 "min_free": max(0, need_free)}
        return {"victims": victims, "skipped": skipped, "short": short,
                "satisfied": not short["namespace"] and not short["total"] and not short["min_free"],
                "free_bytes": du.free}

    def reserve(self, size: int, ns: str) -> None:
        """Make room for ``size`` bytes in ``ns`` (evicting LRU); CacheFull if impossible (nothing is evicted then)."""
        with self.lock:
            plan = self.plan_gc(size, ns)
            if not plan["satisfied"]:
                self._count(ns, "uncached")
                raise CacheFull(f"no room for {size} bytes in {ns!r}: short {plan['short']} "
                                f"(protected: {plan['skipped']})")
            if plan["victims"]:
                self._remove(plan["victims"], reason="evicted")

    def gc(self, dry_run: bool = False) -> dict:
        with self.lock:
            plan = self.plan_gc()
            res = {"dry_run": dry_run, "would_free" if dry_run else "freed": _summary(plan["victims"]),
                   "skipped": plan["skipped"], "short": plan["short"], "satisfied": plan["satisfied"]}
            if not dry_run and plan["victims"]:
                res["result"] = self._remove(plan["victims"], reason="evicted")
            return res

    def select(self, scope: str) -> list[Entry]:
        """Entries a clear scope covers: disk | all | namespace:<ns> | run:<id> | group:<grp> | key:<k>."""
        if scope in ("disk", "all"):
            return self.entries()
        kind, _, arg = scope.partition(":")
        if kind == "namespace":
            if arg not in NAMESPACES:
                raise CacheError(f"unknown namespace {arg!r}")
            return self.entries(arg)
        if kind in ("run", "group", "dataset"):
            grp = scope if kind != "group" else arg
            _check_group(grp)
            keys = [r[0] for r in self._db().execute("SELECT key FROM refs WHERE grp=?", (grp,)).fetchall()]
            out = []
            for k in keys:
                e = self.entry(k)
                if e is not None:
                    e.info = {**e.info, "_shared_with": [g for g in self.groups_of(k) if g != grp]}
                    out.append(e)
            return out
        if kind == "key":
            e = self.entry(arg)
            return [e] if e else []
        raise CacheError(f"unknown clear scope {scope!r}")

    def clear(self, scope: str, *, dry_run: bool = True, include_pinned: bool = False,
              include_stale_running: bool = False, keep_shared: bool = True) -> dict:
        """Remove what ``scope`` covers. Never: running bundles (stale ones only with include_stale_running),
        pinned entries (unless include_pinned), objects still referenced by another group for run/dataset scopes
        (unless keep_shared=False). ``dry_run`` reports exactly the same selection without deleting."""
        with self.lock:
            if scope in ("disk", "all"):
                self.sync_bundles()
            pinned = self._pinned_keys()
            take: list[Entry] = []
            skipped: list[dict] = []
            for e in self.select(scope):
                why = self.protection(e, pinned)
                if why == "pinned" and include_pinned:
                    why = None
                if why == "running_stale" and include_stale_running:
                    why = None
                if why is None and keep_shared and e.kind == "obj" and e.info.get("_shared_with"):
                    why = "shared"
                if why:
                    skipped.append({"key": e.key, "ns": e.ns, "bytes": e.size, "reason": why,
                                    "shared_with": e.info.get("_shared_with") or None})
                    continue
                take.append(e)
            res: dict[str, Any] = {"scope": scope, "dry_run": dry_run, "selected": _summary(take),
                                   "skipped": skipped, "root": self.root}
            if not dry_run:
                res["result"] = self._remove(take, reason="cleared")
                if scope in ("disk", "all"):
                    res["result"]["meta_cleared"] = self.meta_clear("")
                    res["result"]["partials_removed"] = self._clear_partials()
            return res

    def _clear_partials(self) -> int:
        n = 0
        tdir = os.path.join(self.root, "tmp")
        for name in os.listdir(tdir):
            if name.endswith((".part", ".part.json", ".tmp")):
                with contextlib.suppress(OSError):
                    self._safe_delete(os.path.join(tdir, name))
                    n += 1
        return n

    def _safe_delete(self, path: str) -> None:
        """Delete a file or folder, refusing anything outside the cache root or reached through a link."""
        real = os.path.realpath(path)
        root = os.path.realpath(self.root)
        if os.path.normcase(real) == os.path.normcase(root) or \
                not os.path.normcase(real).startswith(os.path.normcase(root).rstrip(os.sep) + os.sep):
            raise UnsafePath(f"refusing to delete {path} (outside the cache root {self.root})")
        if os.path.islink(path) or (hasattr(os.path, "isjunction") and os.path.isjunction(path)):
            os.unlink(path)  # the link itself (inside the root), never its target
            return
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.remove(path)

    def _remove(self, victims: list[Entry], reason: str) -> dict:
        freed = 0
        removed: list[str] = []
        busy: list[str] = []
        for e in victims:
            try:
                if e.kind == "dir" and e.run_id:
                    self._safe_delete(self.bundle_path(e.run_id))
                else:
                    p = self.object_path(e.key)
                    if os.path.lexists(p):
                        self._safe_delete(p)
            except PermissionError:  # Windows: open in another process
                busy.append(e.key)
                continue
            except FileNotFoundError:
                pass
            removed.append(e.key)
            freed += e.size
            self._count(e.ns, "evictions" if reason == "evicted" else "cleared")
            self._count(e.ns, "evicted_bytes" if reason == "evicted" else "cleared_bytes", e.size)
        self._drop_rows(removed)
        return {"removed": len(removed), "freed_bytes": freed, "busy": busy}

    def _drop_rows(self, keys: list[str]) -> None:
        if not keys:
            return
        db = self._db()
        db.execute("BEGIN IMMEDIATE")
        try:
            for k in keys:
                db.execute("DELETE FROM entries WHERE key=?", (k,))
                db.execute("DELETE FROM refs WHERE key=?", (k,))
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise

    def _quarantine(self, key: str, path: str) -> None:
        with contextlib.suppress(OSError):
            self._safe_delete(path)
        self._drop_rows([key])
        self._count("raw", "corrupt")

    # ------------------------------------------------------------------ integrity
    def verify(self, keys: Iterable[str] | None = None, limit: int | None = None, repair: bool = True) -> dict:
        """Re-hash objects (sha256 vs the stored digest); corrupt or missing ones are removed when ``repair``."""
        objs = [e for e in self.entries() if e.kind == "obj" and (keys is None or e.key in set(keys))]
        if limit:
            objs = objs[-limit:]
        ok, bad, missing = 0, [], []
        for e in objs:
            p = self.object_path(e.key)
            if not os.path.isfile(p):
                missing.append(e.key)
                continue
            if e.sha256 and sha256_file(p) != e.sha256:
                bad.append(e.key)
                if repair:
                    self._quarantine(e.key, p)
                continue
            ok += 1
        if repair:
            self._drop_rows(missing)
        orphans = self._orphans(repair)
        return {"checked": len(objs), "ok": ok, "corrupt": bad, "missing": missing, "orphans_removed": orphans}

    def _orphans(self, repair: bool) -> int:
        """Object files without an index row (crash between rename and insert)."""
        n = 0
        base = os.path.join(self.root, "objects")
        known = {r[0] for r in self._db().execute("SELECT key FROM entries WHERE kind='obj'").fetchall()}
        for sub in os.listdir(base):
            d = os.path.join(base, sub)
            if not os.path.isdir(d):
                continue
            for k in os.listdir(d):
                if KEY_RE.match(k) and k not in known:
                    n += 1
                    if repair:
                        with contextlib.suppress(OSError):
                            self._safe_delete(os.path.join(d, k))
        return n

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        self.sync_bundles(min_interval_s=2.0)
        use = self.usage()
        du = self.probe(self.root)
        pinned = self._pinned_keys()
        ns_out = {}
        with self._stats_lock:
            counters = json.loads(json.dumps(self.counters))
        for ns in NAMESPACES:
            c = counters.get(ns, {})
            look = c.get("hits", 0) + c.get("misses", 0)
            ns_out[ns] = {**use.get(ns, {"bytes": 0, "items": 0}), "quota_bytes": self.quotas[ns],
                          "hit_rate": (c.get("hits", 0) / look) if look else None, **c}
        runs = []
        for e in self.entries("bundles"):
            rid = e.run_id or ""
            live = bundle_live_state(self.bundle_path(rid), stale_after_s=self.running_stale_after_s)
            grp_bytes = self._db().execute(
                "SELECT COALESCE(SUM(e.size), 0), COUNT(*) FROM refs r JOIN entries e ON e.key=r.key "
                "WHERE r.grp=? AND e.kind='obj'", ("run:" + rid,)).fetchone()
            runs.append({"run_id": rid, "bytes": e.size, "files": e.info.get("files"),
                         "source_kind": e.info.get("source_kind"), "regenerable": bool(e.info.get("regenerable")),
                         "pinned": e.key in pinned, "live": live, "accessed": e.accessed, "created": e.created,
                         "object_bytes": int(grp_bytes[0]), "path": self.bundle_path(rid)})
        groups = []
        for g, b, n in self._db().execute(
                "SELECT r.grp, SUM(e.size), COUNT(*) FROM refs r JOIN entries e ON e.key=r.key "
                "WHERE r.grp NOT LIKE 'run:%' GROUP BY r.grp ORDER BY r.grp").fetchall():
            groups.append({"group": g, "bytes": int(b or 0), "items": int(n),
                           "pinned": any(p["group"] == g for p in self.pins())})
        partial = sum(os.path.getsize(os.path.join(self.root, "tmp", f)) for f in os.listdir(os.path.join(self.root, "tmp"))
                      if f.endswith(".part"))
        return {"root": self.root, "total_bytes": sum(u["bytes"] for u in use.values()), "max_bytes": self.max_bytes,
                "min_free_bytes": self.min_free_bytes, "namespaces": ns_out, "runs": runs, "groups": groups,
                "pins": self.pins(), "partial_bytes": partial,
                "disk": {"total": du.total, "used": du.used, "free": du.free}}


def _check_group(grp: str) -> None:
    if not re.fullmatch(r"(run|dataset|key):[A-Za-z0-9][A-Za-z0-9_.:/\-]{0,200}", grp or ""):
        raise CacheError(f"invalid group {grp!r} (run:<id> | dataset:<id> | key:<k>)")


def _safe_mtime(p: str) -> float | None:
    try:
        return os.path.getmtime(p)
    except OSError:
        return None


def _bundle_signature(path: str) -> list:
    return [_safe_mtime(path), _safe_mtime(os.path.join(path, "manifest.json")),
            _safe_mtime(os.path.join(path, "progress.json"))]


def _bundle_kind(path: str) -> str | None:
    try:
        with open(os.path.join(path, "manifest.json"), encoding="utf-8") as fh:
            m = json.load(fh)
        return ((m.get("source") or {}).get("kind")) if isinstance(m, dict) else None
    except (OSError, ValueError):
        return None


def _summary(entries: list[Entry]) -> dict:
    by_ns: dict[str, dict] = {}
    for e in entries:
        d = by_ns.setdefault(e.ns, {"bytes": 0, "items": 0})
        d["bytes"] += e.size
        d["items"] += 1
    return {"bytes": sum(e.size for e in entries), "items": len(entries), "by_namespace": by_ns,
            "runs": [e.run_id for e in entries if e.run_id],
            "keys": [e.key for e in entries[:200]], "keys_truncated": max(0, len(entries) - 200)}
