"""Run Control file browser (W34): list the folders of the model machine that Run Control may show, and find the
newest checkpoints, so a checkpoint or data folder is picked in a click instead of pasted.

Safety: only metadata is read (name, size, mtime), never file contents. A folder can be listed only when its real
path is inside one of the allowed roots (BrowseRoots: the folders of env.local.sh values, recent form values, the
``model.checkpoint_roots`` setting, the home folder and <workspace>/artifacts); ``..`` and symlinks that leave the
roots are refused; credential folders (DENY_NAMES) are never listed. Work is bounded: a listing reads at most
LIST_SCAN_MAX entries, the checkpoint scan has a time budget, a depth, a folder cap and a fan-out cap, and runs in
a background thread (CheckpointScanner). A blocked network mount can still hold one listing thread: scandir cannot
be cancelled. Python stdlib only.
"""
from __future__ import annotations

import os
import re
import stat
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any, TypedDict

from .store import BadRequest, Forbidden, NotFound

CKPT_EXTS = (".ckpt", ".pt", ".pth", ".safetensors", ".bin", ".state_dict")
AMBIGUOUS_EXTS = (".bin",)   # also data / cache files: found by the scan only inside a checkpoints folder
CKPT_DIR_RE = re.compile(r"^checkpoints(_qat)?$", re.IGNORECASE)
# credential folders (compared casefolded, any path component): never listed or entered, even with hidden=1
DENY_NAMES = frozenset({".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".password-store", ".netrc", ".pki",
                        ".git-credentials"})
LIST_LIMIT_DEFAULT = 1000
LIST_LIMIT_MAX = 5000
LIST_SCAN_MAX = 20000
SCAN_BUDGET_S = 4.0
SCAN_DEPTH = 6
SCAN_DEPTH_HOME = 4
SCAN_MAX_DIRS = 20000
SCAN_DIR_FANOUT_MAX = 5000      # a folder with more entries is not descended into (a data folder)
SCAN_KEEP = 200
SCAN_TTL_S = 120.0
SCAN_CACHE_MAX = 8
# lightning_logs is not skipped: Lightning's default layout is lightning_logs/version_N/checkpoints/
SCAN_SKIP = frozenset({"__pycache__", "node_modules", ".git", ".venv", "venv", "site-packages", "wandb", "_tmp_tests"})
SORTS = ("name", "mtime", "size")
ONLY = ("", "ckpt", "dirs", "scene", "policy")
EXTS = {"scene": (".scene", ".yaml", ".yml"), "policy": (".toml",)}   # a raw recording or a YAML list of scenes; limits for the data quality
_PATH_MAX = 4096
_FILE_ATTRIBUTE_HIDDEN = 2


class Root(TypedDict):
    path: str
    label: str
    source: str
    exists: bool
    scan_depth: int


class Skipped(TypedDict):
    path: str
    reason: str


class BrowseRoots(TypedDict):
    roots: list[Root]
    skipped: list[Skipped]
    seeds: list[str]


# ------------------------------------------------------------------ paths
def norm(p: str) -> str:
    """Comparison form of a path: symlinks resolved, case folded where the file system is case-insensitive."""
    return os.path.normcase(os.path.realpath(p))


def within(real: str, roots: Iterable[str]) -> bool:
    """True when the normalised path ``real`` is a root or inside one (roots are normalised too)."""
    for r in roots:
        try:
            if os.path.commonpath([real, r]) == r:
                return True
        except ValueError:   # different drives (Windows) or a mix of absolute and relative
            continue
    return False


def expand_user_path(raw: str, ws: str) -> str:
    """``~`` and a relative path (against the workspace) only: environment variables are not expanded, so a request
    cannot make the backend echo a secret from its environment."""
    p = os.path.expanduser(raw)
    if not os.path.isabs(p):
        p = os.path.join(ws, p)
    return os.path.normpath(p)


def real_path(p: str) -> str:
    return os.path.realpath(p)


def _denied(path: str) -> bool:
    return any(part.casefold() in DENY_NAMES for part in re.split(r"[\\/]+", path))


def _depth_below_anchor(path: str) -> int:
    rest = os.path.splitdrive(path)[1]
    return len([x for x in re.split(r"[\\/]+", rest) if x])


def _nearest_existing(path: str) -> str:
    p = path
    while p and not os.path.isdir(p):
        parent = os.path.dirname(p)
        if parent == p:
            return ""
        p = parent
    return p


def derive_roots(value: str, kind: str, ws: str) -> tuple[list[str], list[Skipped]]:
    """The folders a form value points to: a file's folder (plus the experiments folder above a ``checkpoints``
    folder, which holds the sibling runs), a folder itself, or the nearest existing parent of a folder to create.
    Folders with fewer than two components below the drive or ``/`` are too broad to scan and are reported."""
    v = value.strip()
    if not v or any(ch in v for ch in "\0\n\r") or len(v) > _PATH_MAX:
        return [], []
    full = expand_user_path(v, ws)
    cands: list[str] = []
    if kind in ("file", "python"):
        d = _nearest_existing(os.path.dirname(full))
        if d:
            cands.append(d)
            if CKPT_DIR_RE.match(os.path.basename(d)):
                cands.append(os.path.dirname(os.path.dirname(d)))
    else:
        d = _nearest_existing(full)
        if d:
            cands.append(d)
    roots: list[str] = []
    skipped: list[Skipped] = []
    for c in cands:
        if _depth_below_anchor(c) < 2:
            skipped.append({"path": c, "reason": "too broad (fewer than two folders below the top)"})
        elif c not in roots:
            roots.append(c)
    return roots, skipped


def browse_roots(ws: str, candidates: Iterable[tuple[str, str, str]], extra: Iterable[str], home: str) -> BrowseRoots:
    """The allowed roots, deduplicated by real path. ``candidates``: (source label, value, Param kind) from
    env.local.sh and the form's recent values, in priority order; ``extra``: the ``model.checkpoint_roots`` setting.
    ``seeds``: the folders of known checkpoint values (scanned first)."""
    roots: list[Root] = []
    skipped: list[Skipped] = []
    seeds: list[str] = []
    seen: set[str] = set()

    def add(path: str, label: str, source: str, depth: int) -> None:
        key = norm(path)
        if key in seen:
            return
        seen.add(key)
        roots.append({"path": path, "label": label, "source": source, "exists": os.path.isdir(path),
                      "scan_depth": depth})

    for source, value, kind in candidates:
        found, skip = derive_roots(value, kind, ws)
        skipped.extend(skip)
        label = source.split(":", 1)[-1]
        for r in found:
            add(r, label, source, SCAN_DEPTH)
        if kind == "file" and found and found[0] not in seeds:
            seeds.append(found[0])
    for raw in extra:
        v = raw.strip()
        if not v or any(ord(ch) < 32 for ch in v) or len(v) > _PATH_MAX:
            skipped.append({"path": v[:200], "reason": "not a usable path"})
            continue
        full = expand_user_path(v, ws)
        if not os.path.isabs(os.path.expanduser(v)):
            skipped.append({"path": v, "reason": "setting entries must be absolute paths"})
            continue
        if _depth_below_anchor(full) < 2:
            skipped.append({"path": full, "reason": "too broad (fewer than two folders below the top)"})
            continue
        add(full, os.path.basename(full) or full, "settings", SCAN_DEPTH)
    if home and os.path.isdir(home):
        if _depth_below_anchor(os.path.normpath(home)) < 1:
            skipped.append({"path": home, "reason": "the home folder is the top of the file system"})
        else:
            add(os.path.normpath(home), "Home", "home", SCAN_DEPTH_HOME)
    add(os.path.join(ws, "artifacts"), "artifacts", "artifacts", 0)   # listable; not scanned (huge bundle trees)
    return {"roots": roots, "skipped": skipped, "seeds": seeds}


# ------------------------------------------------------------------ listing
def _is_hidden(name: str, st: os.stat_result | None) -> bool:
    if name.startswith("."):
        return True
    return st is not None and bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_HIDDEN)


def _is_ckpt_name(name: str, in_ckpt_dir: bool = True) -> bool:
    """A checkpoint file name. ``.bin`` (also data / cache files) counts only inside a checkpoints folder."""
    low = name.lower()
    return low.endswith(CKPT_EXTS) and (in_ckpt_dir or not low.endswith(AMBIGUOUS_EXTS))


def _is_link(entry: os.DirEntry[str]) -> bool:
    if entry.is_symlink():
        return True
    junction = getattr(entry, "is_junction", None)
    return bool(junction()) if callable(junction) else False


def _entry(entry: os.DirEntry[str], base: str, allowed: list[str], posix: bool, in_ckpt_dir: bool) -> dict[str, Any]:
    name = entry.name
    path = os.path.join(base, name)
    row: dict[str, Any] = {"name": name, "path": path, "kind": "file", "target_kind": None, "size": None,
                           "mtime": None, "ckpt": False, "ckpt_dir": False, "exec": False, "hidden": False,
                           "escapes": False, "error": None}
    st: os.stat_result | None = None
    try:
        st = entry.stat(follow_symlinks=False)
    except OSError:
        row["error"] = "permission denied"
    link = False
    try:
        link = _is_link(entry)
    except OSError:
        link = False
    is_dir = False
    if link:
        row["kind"] = "symlink"
        try:
            is_dir = stat.S_ISDIR(os.stat(entry.path).st_mode)
            row["target_kind"] = "dir" if is_dir else "file"
        except OSError:
            row["target_kind"] = "broken"
        row["escapes"] = not within(norm(entry.path), allowed)
    else:
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            is_dir = False
        row["kind"] = "dir" if is_dir else "file"
    if st is not None:
        row["mtime"] = st.st_mtime
        if not is_dir:
            row["size"] = st.st_size
    row["hidden"] = _is_hidden(name, st)
    if is_dir:
        row["ckpt_dir"] = bool(CKPT_DIR_RE.match(name))
    elif row["target_kind"] != "broken":
        row["ckpt"] = _is_ckpt_name(name, in_ckpt_dir)
        if posix and ("." not in name or name.lower().startswith("python")):   # a Python interpreter: GTVAL_PYTHON
            row["exec"] = os.access(entry.path, os.X_OK)
    return row


def list_dir(path: str, roots: list[str], *, sort: str = "mtime", desc: bool = True, q: str = "", only: str = "",
             hidden: bool = False, offset: int = 0, limit: int = LIST_LIMIT_DEFAULT) -> dict[str, Any]:
    """The entries of one folder (metadata only). ``roots``: the allowed root paths. ``path`` must be absolute.
    Raises BadRequest (bad input), Forbidden (outside the roots, credential folder, permission) or NotFound."""
    if not path or len(path) > _PATH_MAX or any(ch in path for ch in "\0\n\r"):
        raise BadRequest("path: not a usable path")
    if sort not in SORTS:
        raise BadRequest(f"sort: one of {', '.join(SORTS)}")
    if only not in ONLY:
        raise BadRequest("only: '', 'ckpt', 'dirs', 'scene' or 'policy'")
    if not 1 <= limit <= LIST_LIMIT_MAX or offset < 0:
        raise BadRequest(f"limit: 1..{LIST_LIMIT_MAX}; offset: 0 or more")
    allowed = [norm(r) for r in roots]
    real = norm(path)
    if _denied(path) or _denied(real):
        raise Forbidden("credential folders are not listed")
    if not within(real, allowed):
        raise Forbidden("outside the allowed folders")
    if not os.path.exists(path):
        raise NotFound(f"no such folder: {path}")
    if not os.path.isdir(path):
        raise NotFound(f"not a folder: {path}")
    posix = os.name == "posix"
    in_ckpt_dir = bool(CKPT_DIR_RE.match(os.path.basename(os.path.realpath(path))))
    rows: list[dict[str, Any]] = []
    scanned = 0
    capped = False
    hidden_count = 0
    try:
        with os.scandir(path) as it:
            for de in it:
                if de.name.casefold() in DENY_NAMES:
                    continue
                scanned += 1
                if scanned > LIST_SCAN_MAX:
                    capped = True
                    scanned = LIST_SCAN_MAX
                    break
                row = _entry(de, path, allowed, posix, in_ckpt_dir)
                if row["hidden"] and not hidden:
                    hidden_count += 1
                    continue
                rows.append(row)
    except PermissionError as e:
        raise Forbidden(f"permission denied: {path}") from e
    except OSError as e:
        raise NotFound(f"cannot read {path}: {e.strerror or e}") from e
    ql = q.strip().casefold()
    if ql:
        rows = [r for r in rows if ql in r["name"].casefold()]
    if only == "dirs":
        rows = [r for r in rows if r["kind"] == "dir" or r["target_kind"] == "dir"]
    elif only == "ckpt":
        rows = [r for r in rows if r["ckpt"] or r["kind"] == "dir" or r["target_kind"] == "dir"]
    elif only in EXTS:
        rows = [r for r in rows if r["name"].lower().endswith(EXTS[only]) or r["kind"] == "dir" or r["target_kind"] == "dir"]
    if sort == "name":
        rows.sort(key=lambda r: r["name"].casefold(), reverse=desc)
        rows.sort(key=lambda r: not (r["kind"] == "dir" or r["target_kind"] == "dir"))
    elif sort == "mtime":
        rows.sort(key=lambda r: (r["mtime"] is not None, r["mtime"] or 0.0), reverse=desc)
    else:
        rows.sort(key=lambda r: (r["size"] is not None, r["size"] or 0), reverse=desc)
    total = len(rows)
    page = rows[offset:offset + limit]
    parent = os.path.dirname(path)
    parent_ok = parent != path and within(norm(parent), allowed) and not _denied(parent)
    root = next((r for r in roots if within(real, [norm(r)])), "")
    return {"path": path, "real": os.path.realpath(path), "parent": parent if parent_ok else None, "root": root,
            "entries": page, "total": total, "offset": offset, "limit": limit,
            "truncated": offset + len(page) < total, "scanned": scanned, "scan_capped": capped,
            "hidden_count": hidden_count, "sort": sort, "dir": "desc" if desc else "asc"}


# ------------------------------------------------------------------ checkpoint scan
def _checkpoint_item(path: str, name: str, st: os.stat_result, link: bool, root: str) -> dict[str, Any]:
    parent = os.path.dirname(path)
    pname = os.path.basename(parent)
    exp = os.path.basename(os.path.dirname(parent)) if CKPT_DIR_RE.match(pname) else pname
    return {"path": path, "name": name, "dir": parent, "experiment": exp, "size": st.st_size, "mtime": st.st_mtime,
            "link": link, "root": root}


def scan_checkpoints(roots: list[Root], *, budget_s: float = SCAN_BUDGET_S, max_dirs: int = SCAN_MAX_DIRS,
                     keep: int = SCAN_KEEP, seeds: Iterable[str] = (),
                     clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Breadth-first search of the roots for checkpoint files, newest first. ``seeds`` (the folders of known
    checkpoint values) are read first, then each root down to its ``scan_depth`` (0 = not scanned). ``checkpoints``
    folders are read before their siblings (and even one level below the depth limit, for Lightning's
    lightning_logs/version_N/checkpoints). ``.bin`` counts only inside a checkpoints folder. Never follows folder symlinks; skips hidden folders, SCAN_SKIP and
    DENY_NAMES; does not descend into a folder with more than SCAN_DIR_FANOUT_MAX entries. Stops at the time
    budget or the folder cap (``partial``)."""
    t0 = clock()
    allowed = [norm(r["path"]) for r in roots]
    queue: deque[tuple[str, int, str]] = deque()
    best: dict[str, int] = {}   # folder -> the most depth it was read with (a folder comes back with more depth)
    for s in seeds:
        queue.append((s, 0, s))
    for r in roots:
        if r["scan_depth"] > 0 and r["exists"] and r["source"] != "artifacts":
            queue.append((r["path"], r["scan_depth"], r["path"]))
    found: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    dirs_scanned = 0
    partial = False
    why = ""
    while queue:
        if clock() - t0 > budget_s:
            partial, why = True, f"time budget of {budget_s:g} s used"
            break
        if dirs_scanned >= max_dirs:
            partial, why = True, f"folder limit of {max_dirs} reached"
            break
        path, depth, root = queue.popleft()
        key = norm(path)
        if best.get(key, -1) >= depth or _denied(path) or _denied(key):
            continue
        best[key] = depth
        is_ckpt_dir = bool(CKPT_DIR_RE.match(os.path.basename(path)))
        try:
            with os.scandir(path) as it:
                entries: list[os.DirEntry[str]] = []
                for de in it:
                    entries.append(de)
                    if len(entries) > (LIST_SCAN_MAX if is_ckpt_dir else SCAN_DIR_FANOUT_MAX):
                        break
        except OSError:
            continue
        dirs_scanned += 1
        if len(entries) > SCAN_DIR_FANOUT_MAX and not is_ckpt_dir:
            continue   # a data folder, not a place of checkpoints
        for de in entries:
            name = de.name
            try:
                link = _is_link(de)
                if link:
                    if not _is_ckpt_name(name, is_ckpt_dir) or not os.path.isfile(de.path):
                        continue
                    real_link = norm(de.path)
                    if not within(real_link, allowed) or _denied(real_link):
                        continue
                    st = os.stat(de.path)
                elif de.is_dir(follow_symlinks=False):
                    if name.startswith(".") or name in SCAN_SKIP or name.casefold() in DENY_NAMES:
                        continue
                    if CKPT_DIR_RE.match(name) and (depth > 0 or not is_ckpt_dir):
                        # a checkpoints folder is read even one level below the depth limit (not chained)
                        queue.appendleft((de.path, max(depth - 1, 0), root))
                    elif depth > 0 and not CKPT_DIR_RE.match(name):
                        queue.append((de.path, depth - 1, root))
                    continue
                elif _is_ckpt_name(name, is_ckpt_dir):
                    st = de.stat(follow_symlinks=False)
                else:
                    continue
            except OSError:
                continue
            fk = os.path.normcase(de.path)   # not the real path: a link next to its target is its own row
            if fk in seen_files:
                continue
            seen_files.add(fk)
            found.append(_checkpoint_item(de.path, name, st, link, root))
    found.sort(key=lambda x: x["mtime"], reverse=True)
    return {"items": found[:keep], "total_found": len(found), "dirs_scanned": dirs_scanned,
            "elapsed_s": round(clock() - t0, 2), "partial": partial, "why_partial": why,
            "roots": [r["path"] for r in roots if r["scan_depth"] > 0 and r["source"] != "artifacts"]}


class CheckpointScanner:
    """scan_checkpoints in a background thread with a cache. ``get`` never blocks: the first call answers
    ``scanning``; later calls the result (``ready`` or ``error``) for ``ttl_s``; ``refresh`` scans again while still
    showing the previous items. A scan that does not answer within its budget + ``stuck_extra_s`` becomes an
    ``error`` (cached for the ttl) and its thread is never joined by a second one: while a scan thread of a key is
    alive no new one starts. An exception also becomes ``error``: the state never stays ``scanning`` forever."""

    def __init__(self, ttl_s: float = SCAN_TTL_S, budget_s: float = SCAN_BUDGET_S,
                 scan: Callable[..., dict[str, Any]] = scan_checkpoints, stuck_extra_s: float = 30.0) -> None:
        self.ttl_s = ttl_s
        self.budget_s = budget_s
        self.stuck_extra_s = stuck_extra_s
        self._scan = scan
        self._lock = threading.Lock()
        self._cache: dict[tuple[tuple[str, ...], tuple[str, ...]], dict[str, Any]] = {}
        self._threads: dict[tuple[tuple[str, ...], tuple[str, ...]], threading.Thread] = {}

    def get(self, roots: list[Root], seeds: list[str], refresh: bool = False) -> dict[str, Any]:
        key = (tuple(r["path"] for r in roots), tuple(seeds))
        now = time.time()
        with self._lock:
            cur = self._cache.get(key)
            if cur is not None and cur["state"] == "scanning" and now - cur["started"] > self.budget_s + self.stuck_extra_s:
                cur = {**cur, "state": "error", "error": "the scan did not answer", "finished": now}
                self._cache[key] = cur
            if cur is not None and cur["state"] == "scanning":
                return dict(cur)
            fresh = cur is not None and now - float(cur.get("finished", 0.0)) <= self.ttl_s
            if cur is not None and fresh and not refresh:
                return dict(cur)
            th = self._threads.get(key)
            if th is not None and th.is_alive():   # a stuck scan thread of this key: never start another
                if cur is not None:
                    return dict(cur)
                cur = {"items": [], "total_found": 0, "dirs_scanned": 0, "elapsed_s": 0.0, "partial": False,
                       "why_partial": "", "roots": [], "state": "error", "error": "the scan did not answer",
                       "started": now, "finished": now}
                self._cache[key] = cur
                return dict(cur)
            prev = {k: cur[k] for k in ("items", "total_found", "dirs_scanned", "elapsed_s", "partial", "why_partial",
                                        "roots") if cur is not None and k in cur}
            entry: dict[str, Any] = {"items": [], "total_found": 0, "dirs_scanned": 0, "elapsed_s": 0.0,
                                     "partial": False, "why_partial": "", "roots": [], **prev,
                                     "state": "scanning", "started": now}
            self._cache[key] = entry
            while len(self._cache) > SCAN_CACHE_MAX:
                old = next(iter(self._cache))
                self._cache.pop(old)
                t_old = self._threads.get(old)
                if t_old is None or not t_old.is_alive():
                    self._threads.pop(old, None)
            thread = threading.Thread(target=self._run, args=(key, entry, roots, seeds), daemon=True)
            self._threads[key] = thread
        thread.start()
        return dict(entry)

    def _run(self, key: tuple[tuple[str, ...], tuple[str, ...]], entry: dict[str, Any], roots: list[Root],
             seeds: list[str]) -> None:
        try:
            res = self._scan(roots, budget_s=self.budget_s, seeds=seeds)
            out: dict[str, Any] = {**res, "state": "ready", "started": entry["started"]}
        except Exception as e:   # whatever happens, the entry leaves "scanning"
            out = {**entry, "state": "error", "error": f"{type(e).__name__}: {e}"}
        out["finished"] = time.time()
        with self._lock:
            if self._cache.get(key) is entry:
                self._cache[key] = out
            if self._threads.get(key) is threading.current_thread():
                del self._threads[key]
