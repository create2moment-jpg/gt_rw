"""Shared fixture-run cache for the test suites: synthetic runs are generated ONCE into a content-keyed cache dir and
reused across test classes, test files, processes and sessions.

    from helpers import fixture_run, fixture_runs, private_copy
    run_dir = fixture_run("x", seed=21, variant="b", n_seq=2, n_frames=16, images=False, quiet=True)   # one run
    runs_dir = fixture_runs({"x": {...}, "x_nogt": {...}})                                             # a runs dir

Key: sha256 of (the generator arguments, the run names, the code of a builder function if any, and the generator
code version = sha256 of tools/synth/*.py + the backend / capture modules the generators import). A change of any
of them gives a new entry; entries of other code versions are pruned after a day.

Layout (git-ignored, artifacts/*)::

    artifacts/runs/_tmp_tests/_fixture_cache/
        <key>/.fixture.json    {key info, code version, files: {relpath: [size, mtime_ns, sha256]}} (written last)
        <key>/data/...         the generated runs (data/<name> for every run; a runs dir of several runs hard-links
                               the files of the single-run entries)
        <key>.lock             build lock (gtdebug_backend.resources.disk.FileLock: fcntl / msvcrt)
        .build-<key>-<pid>-*   an entry being built (renamed to <key> when complete)

Concurrency: an entry is built in a private temp dir under the per-key file lock and published with one atomic
``os.rename``; readers only ever see complete entries (``.fixture.json`` present). If two processes still race
(locks of different OSes on one share do not see each other), the loser drops its copy and uses the winner's.
Generated runs do not contain absolute paths, so the rename is safe (checked by the guard: the stat manifest).

READ-ONLY: cached runs are shared. A test that changes a run (writes files into it, adds a bundle next to it)
must work on ``private_copy(path)`` / ``private_runs(runs_dir)`` instead. Guard: every entry used in a process is
checked at the end of the session (conftest.py ``pytest_sessionfinish``; atexit for unittest runs): file list, sizes
and mtimes always, sha256 of every file with ``GTWB_FIXTURE_VERIFY=hash``. A changed entry fails the session and is
deleted (the next session regenerates it). ``GTWB_FIXTURE_CACHE=0`` disables the cache (fresh private generation);
``GTWB_FIXTURE_CACHE_DIR`` moves it (tests of this module).
"""
from __future__ import annotations

import atexit
import contextlib
import glob
import hashlib
import inspect
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_ROOT = os.environ.get("GTWB_FIXTURE_CACHE_DIR") or os.path.join(WS, "artifacts", "runs", "_tmp_tests",
                                                                     "_fixture_cache")
FORMAT = 1
_CODE_GLOBS = ("tools/synth/*.py", "backend/gtdebug_backend/writer.py", "backend/gtdebug_backend/geometry.py",
               "backend/gtdebug_backend/matching.py", "adapters/capture/gtdebug_capture/profiles.py",
               "adapters/capture/gtdebug_capture/probe/*.py", "tests/backend/fixture_cache.py", "tests/backend/helpers.py")
PRUNE_AFTER_S = 24 * 3600
MANIFEST = ".fixture.json"

_lock = threading.RLock()
_used: dict[str, dict] = {}          # entry dir -> its manifest (checked at session end)
_memo: dict[str, str] = {}           # key -> entry dir (this process)
_code_version: str | None = None
_pruned = False


def enabled() -> bool:
    return os.environ.get("GTWB_FIXTURE_CACHE", "1").strip().lower() not in ("0", "off", "false", "no")


def code_version() -> str:
    """sha256 over the generator sources (tools/synth/*.py and the modules they import from the workspace)."""
    global _code_version
    if _code_version is None:
        h = hashlib.sha256()
        for pat in _CODE_GLOBS:
            for p in sorted(glob.glob(os.path.join(WS, *pat.split("/")))):
                h.update(os.path.relpath(p, WS).replace(os.sep, "/").encode() + b"\0")
                with open(p, "rb") as f:
                    h.update(f.read().replace(b"\r\n", b"\n"))
        _code_version = h.hexdigest()
    return _code_version


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=repr)


def _source_of(fn: Callable | None) -> str:
    if fn is None:
        return ""
    try:
        return inspect.getsource(fn)
    except (OSError, TypeError):
        return repr(fn)


def entry_key(spec: dict, build: Callable | None = None) -> str:
    return hashlib.sha256(_canon({"format": FORMAT, "spec": spec, "builder": _source_of(build),
                                  "code": code_version()}).encode()).hexdigest()[:32]


# ------------------------------------------------------------------------------------------------ manifest / guard


def _walk(root: str):
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            yield os.path.relpath(p, root).replace(os.sep, "/"), p


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_table(entry: str, hashes: bool = True) -> dict[str, list]:
    out = {}
    for rel, p in _walk(entry):
        if rel == MANIFEST:
            continue
        st = os.stat(p)
        out[rel] = [st.st_size, st.st_mtime_ns, _sha(p) if hashes else None]
    return out


def check_entry(entry: str, manifest: dict | None = None, hashes: bool = False) -> list[str]:
    """Differences between an entry on disk and its manifest ([] = unchanged). ``hashes``: compare sha256 too."""
    if manifest is None:
        try:
            with open(os.path.join(entry, MANIFEST), encoding="utf-8") as f:
                manifest = json.load(f)
        except (OSError, ValueError) as e:
            return [f"manifest unreadable: {e}"]
    want = manifest["files"]
    probs = []
    seen = set()
    for rel, p in _walk(entry):
        if rel == MANIFEST:
            continue
        seen.add(rel)
        if rel not in want:
            probs.append(f"added: {rel}")
            continue
        st = os.stat(p)
        size, mtime, sha = want[rel]
        if st.st_size != size or st.st_mtime_ns != mtime:
            probs.append(f"changed: {rel} (size {size} -> {st.st_size}, mtime {mtime} -> {st.st_mtime_ns})")
        elif hashes and sha and _sha(p) != sha:
            probs.append(f"content changed: {rel}")
    probs += [f"removed: {rel}" for rel in sorted(set(want) - seen)]
    return probs


def verify_used(hashes: bool | None = None) -> dict[str, list[str]]:
    """Check every entry this process used; delete the changed ones (the next session regenerates them)."""
    if hashes is None:
        hashes = os.environ.get("GTWB_FIXTURE_VERIFY", "").strip().lower() in ("hash", "1", "full", "sha256")
    bad = {}
    with _lock:
        used = dict(_used)
    for entry, man in used.items():
        if not os.path.isdir(entry):
            bad[entry] = ["entry removed"]
            continue
        probs = check_entry(entry, man, hashes=hashes)
        if probs:
            bad[entry] = probs
    for entry in bad:
        _remove(entry)
        with _lock:
            _used.pop(entry, None)
            for k in [k for k, v in _memo.items() if v == entry]:
                _memo.pop(k)
    return bad


def report(bad: dict[str, list[str]]) -> str:
    lines = ["FIXTURE CACHE MUTATED: a test changed a shared cached run (they are read-only; use "
             "helpers.private_copy / private_runs). The entries were deleted and are regenerated next session."]
    for entry, probs in bad.items():
        spec = _canon(_used_specs.get(entry, ""))[:300]
        lines.append(f"  {entry} {spec}")
        lines += [f"    {p}" for p in probs[:20]] + ([f"    ... {len(probs) - 20} more"] if len(probs) > 20 else [])
    return "\n".join(lines)


_used_specs: dict[str, dict] = {}
_session_checked = False


def session_check() -> dict[str, list[str]]:
    global _session_checked
    _session_checked = True
    return verify_used()


@atexit.register
def _atexit_check():          # unittest runs (no pytest hook): report loudly, exit status unchanged
    if _session_checked or not _used:
        return
    bad = verify_used()
    if bad:
        print("\n" + report(bad), file=sys.stderr)


# ------------------------------------------------------------------------------------------------ build / publish


def _remove(path: str) -> None:
    def onexc(func, p, _exc):
        with contextlib.suppress(OSError):       # read-only file (Windows): make it writable and retry once
            os.chmod(p, 0o700)
            func(p)
    if os.path.isdir(path):
        shutil.rmtree(path, onexc=onexc)


def _load_manifest(entry: str) -> dict | None:
    try:
        with open(os.path.join(entry, MANIFEST), encoding="utf-8") as f:
            m = json.load(f)
        return m if m.get("format") == FORMAT else None
    except (OSError, ValueError):
        return None


def _valid(entry: str) -> dict | None:
    """The manifest of a complete, unchanged entry (cheap stat check), else None."""
    m = _load_manifest(entry)
    if m is None or check_entry(entry, m):
        return None
    return m


def _file_lock(path: str):
    backend = os.path.join(WS, "backend")
    if backend not in sys.path:
        sys.path.insert(0, backend)
    from gtdebug_backend.resources.disk import FileLock

    return FileLock(path, timeout=1800.0)


def _prune() -> None:
    """Delete entries of other code versions not built in the last day (under the global prune lock)."""
    global _pruned
    if _pruned:
        return
    _pruned = True
    now = time.time()
    try:
        names = os.listdir(CACHE_ROOT)
    except OSError:
        return
    try:
        with _file_lock(os.path.join(CACHE_ROOT, ".prune.lock")):
            for n in names:
                p = os.path.join(CACHE_ROOT, n)
                if n.startswith(".build-"):
                    if now - os.path.getmtime(p) > PRUNE_AFTER_S:
                        _remove(p)                       # left by a killed build
                    continue
                if not os.path.isdir(p):
                    continue
                m = _load_manifest(p)
                if m is not None and m.get("code") == code_version():
                    continue
                if now - os.path.getmtime(p) > PRUNE_AFTER_S:
                    _remove(p)
                    with contextlib.suppress(OSError):
                        os.remove(p + ".lock")
    except (OSError, TimeoutError):
        pass


def cached_dir(spec: dict, build: Callable[[str], object], *, key_builder: Callable | None = None) -> str:
    """Directory ``<entry>/data`` filled once by ``build(data_dir)`` for ``spec`` (shared, READ-ONLY).

    ``build`` may return a JSON-able value; it is stored and available via :func:`cached_result`."""
    key = entry_key(spec, key_builder)
    with _lock:
        hit = _memo.get(key)
        if hit is not None:
            return os.path.join(hit, "data")
        if not enabled():
            d = os.path.join(_private_root(), key[:12], "data")
            res = build(d)
            _results[d] = res
            _memo[key] = os.path.dirname(d)
            return d
        os.makedirs(CACHE_ROOT, exist_ok=True)
        _prune()
        entry = os.path.join(CACHE_ROOT, key)
        man = _valid(entry)
        if man is None:
            with _file_lock(entry + ".lock"):
                man = _valid(entry)
                if man is None:
                    man = _build(entry, key, spec, build)
        _used[entry] = man
        _used_specs[entry] = spec
        _memo[key] = entry
        return os.path.join(entry, "data")


_results: dict[str, object] = {}


def cached_result(data_dir: str) -> Any:
    """The value ``build`` returned for this entry (stored in the manifest)."""
    if data_dir in _results:
        return _results[data_dir]
    m = _load_manifest(os.path.dirname(data_dir))
    return None if m is None else m.get("result")


def _build(entry: str, key: str, spec: dict, build: Callable[[str], object]) -> dict:
    m = _valid(entry)
    if m is not None:                                    # published meanwhile by a process the lock did not see
        return m
    if os.path.exists(entry):
        _remove(entry)                                   # incomplete or changed: rebuild
    tmp = os.path.join(CACHE_ROOT, f".build-{key[:12]}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(tmp)
    try:
        t0 = time.perf_counter()
        res = build(os.path.join(tmp, "data"))
        man = {"format": FORMAT, "key": key, "spec": spec, "code": code_version(), "result": res,
               "built_s": round(time.perf_counter() - t0, 2), "files": _file_table(tmp)}
        with open(os.path.join(tmp, MANIFEST), "w", encoding="utf-8") as f:
            json.dump(man, f, sort_keys=True, default=repr)
        for attempt in range(20):
            try:
                os.rename(tmp, entry)                    # atomic publish of the complete dir
                break
            except OSError:
                if _load_manifest(entry) is not None:    # another process published it first
                    _remove(tmp)
                    return _load_manifest(entry) or man
                if attempt == 19:
                    raise
                time.sleep(0.1 * (attempt + 1))          # Windows: a scanner may hold a file briefly
        return man
    except BaseException:
        _remove(tmp)
        raise


_priv: list = []


def _private_root() -> str:
    base = os.path.dirname(CACHE_ROOT)
    os.makedirs(base, exist_ok=True)
    t = tempfile.TemporaryDirectory(dir=base)
    _priv.append(t)
    return t.name


@atexit.register
def _cleanup_private():
    for t in _priv:
        with contextlib.suppress(OSError):
            t.cleanup()


# ------------------------------------------------------------------------------------------------ public helpers


def _generate(name: str, args: dict) -> Callable[[str], object]:
    def build(data: str):
        import make_synthetic_run as msr
        msr.generate(os.path.join(data, name), **args)
    return build


def _link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:              # another filesystem / no hard links: a real copy
        shutil.copy2(src, dst)


def fixture_run(name: str, **generator_args) -> str:
    """Path of the cached run ``name`` = ``make_synthetic_run.generate(<dir>/name, **generator_args)`` (READ-ONLY)."""
    args = dict(generator_args)
    data = cached_dir({"kind": "msr", "name": name, "args": args}, _generate(name, args))
    return os.path.join(data, name)


def fixture_runs(runs: dict[str, dict], extra: Callable[[str], object] | None = None, tag: str = "") -> str:
    """A cached runs dir holding ``{name: generator_args}`` (each generated once via :func:`fixture_run` and copied)
    plus whatever ``extra(runs_dir)`` adds (crafted bundles; its source is part of the key). READ-ONLY."""
    spec = {"kind": "runs", "runs": {n: dict(a) for n, a in runs.items()}, "tag": tag}

    def build(data: str):
        os.makedirs(data, exist_ok=True)
        for n, a in runs.items():   # hard links to the single-run entries (both read-only): no second copy on disk
            shutil.copytree(fixture_run(n, **a), os.path.join(data, n), copy_function=_link_or_copy)
        if extra is not None:
            return extra(data)
        return None
    return cached_dir(spec, build, key_builder=extra)


def private_copy(path: str, name: str | None = None) -> str:
    """A writable private copy of a cached run (or runs dir) in a temp dir: <tmp>/<name or basename>."""
    root = _private_root()
    dst = os.path.join(root, name or os.path.basename(os.path.normpath(path)))
    shutil.copytree(path, dst)
    return dst


def private_runs(runs_dir: str) -> str:
    """A writable private copy of a cached runs dir (returns the copy's runs dir)."""
    return private_copy(runs_dir, "runs")
