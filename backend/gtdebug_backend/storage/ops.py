"""The destructive operations, each with its own guard (decision 0011). Everything works on one runs root and nothing else.

- ``trash_run``: atomic rename ``<root>/<id>`` -> ``<root>/_trash/<id>__<UTC time>`` (+ ``trash.json`` inside). Never a copy: a different
  filesystem is refused. ``restore``: the reverse, refused when the target exists. ``empty_trash``: the only permanent delete, only inside
  ``_trash``, only the entries the preview named and only with the token that binds those entries and their freshly measured sizes.
  ``slim_run``: remove tensors/ and images/ (irreversible, same kind of token).
- Run ids are checked with the Store's ``RUN_ID_RE``; every path is resolved and must be the expected direct child of the root (or of
  ``_trash``), and none of them may be a symlink, a junction or another reparse point. The root itself must not be a drive root, a folder in
  ``forbidden`` (home, the workspace, the reference project) or a git checkout. Pinned, referenced (a session names the run) and live (being
  written) runs are refused by trash and slim; the checks run again inside the lock, immediately before the act.
- One module-level lock serialises trash, restore, empty trash and slim.
"""
from __future__ import annotations

import calendar
import contextlib
import copy
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from ..store import RUN_ID_RE, BadRequest, NotFound, SchemaError, StoreError, validate_manifest
from .sizes import is_link_stat, walk_size

TRASH = "_trash"
TRASH_JSON = "trash.json"
TRASH_ID_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.\-]{0,127})__(\d{8}T\d{6})(?:_(\d{1,3}))?$")
SLIM_DIRS = ("tensors", "images")
LIVE_WINDOW_S = 600.0
MEASURE_BUDGET_S = 120.0
MAX_SESSION_READ = 6 * 1024 * 1024
LIVE = "live: "
_LOCK = threading.RLock()


class Conflict(StoreError):
    status = 409
    code = "conflict"


# ---------------------------------------------------------------------------------------------------------------- paths


def _real(p: str) -> str:
    r = os.path.realpath(p)
    if r.startswith("\\\\?\\UNC\\"):      # extended-length prefixes: compare the plain form
        r = "\\\\" + r[8:]
    elif r.startswith("\\\\?\\"):
        r = r[4:]
    return os.path.normcase(r)


def is_link(path: str) -> bool:
    try:
        return is_link_stat(os.lstat(path))
    except OSError:
        return False


@dataclass(frozen=True)
class Guards:
    """Where the runs folder may not be: ``ancestors`` = folders it may not be or contain (home, the workspace, the reference project),
    ``inside`` = folders it may not be inside (the reference project). A root inside ``workspace`` is allowed (the default is artifacts/runs)."""
    ancestors: tuple[str, ...] = ()
    inside: tuple[str, ...] = ()
    workspace: str = ""


def _related(a: str, b: str) -> str:
    """'' unrelated, 'same', 'a_in_b' (a is inside b) or 'b_in_a', by real, case-normalised paths."""
    try:
        c = os.path.commonpath([a, b])
    except ValueError:                                   # another drive
        return ""
    if a == b:
        return "same"
    return "a_in_b" if c == b else "b_in_a" if c == a else ""


def check_root(root: str, forbidden: Iterable[str] | Guards = ()) -> None:
    """Refuse a runs folder that is too dangerous to manage: a drive root, a folder that is or contains home, the workspace or the reference
    project, a folder inside the reference project, or a git checkout (.git directly in it, unless it lies inside the workspace)."""
    g = forbidden if isinstance(forbidden, Guards) else Guards(ancestors=tuple(forbidden))
    r = _real(root)
    if os.path.dirname(r) == r:
        raise BadRequest(f"the runs folder {root!r} is a drive root: refused")
    for f in g.ancestors:
        if f and _related(r, _real(f)) in ("same", "b_in_a"):
            raise BadRequest(f"the runs folder {root!r} is or contains {f!r}, which is never managed here: refused")
    for f in g.inside:
        if f and _related(r, _real(f)) in ("same", "a_in_b"):
            raise BadRequest(f"the runs folder {root!r} is inside {f!r}, which is never managed here: refused")
    in_ws = bool(g.workspace) and _related(r, _real(g.workspace)) == "a_in_b"
    if not in_ws and os.path.exists(os.path.join(r, ".git")):
        raise BadRequest(f"the runs folder {root!r} contains .git (a repository): refused")


def run_dir(root: str, run_id: Any) -> str:
    """The run folder of ``run_id`` under ``root``: id valid, a real directory (no link, no junction), directly below the root."""
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id) or run_id.startswith(("_", ".")):
        raise BadRequest(f"invalid run id {run_id!r}")
    p = os.path.join(root, run_id)
    try:
        st = os.lstat(p)
    except OSError:
        raise NotFound(f"unknown run {run_id!r}") from None
    if is_link_stat(st) or not stat.S_ISDIR(st.st_mode):
        raise BadRequest(f"{run_id!r} is not a plain run folder (a link, a junction or a file): refused")
    if _real(p) != os.path.join(_real(root), os.path.normcase(run_id)) or not os.path.isfile(os.path.join(p, "manifest.json")):
        raise NotFound(f"unknown run {run_id!r}")
    return p


def trash_root(root: str, create: bool = False) -> str:
    """``<root>/_trash``, a plain folder whose real path is exactly that (a link or junction there would point deletes elsewhere)."""
    t = os.path.join(root, TRASH)
    try:
        st = os.lstat(t)
    except FileNotFoundError:
        if create:
            os.makedirs(t, exist_ok=True)
        return t
    if is_link_stat(st) or not stat.S_ISDIR(st.st_mode):
        raise BadRequest(f"{TRASH} is a link, a junction or a file: refused")
    if _real(t) != os.path.join(_real(root), TRASH):
        raise BadRequest(f"{TRASH} does not resolve to the folder below the runs folder: refused")
    return t


def _entry_path(tr: str, name: str) -> str | None:
    """The path of a trash entry when it is a plain folder exactly below ``tr``; None otherwise."""
    p = os.path.join(tr, name)
    try:
        st = os.lstat(p)
    except OSError:
        return None
    if is_link_stat(st) or not stat.S_ISDIR(st.st_mode) or _real(p) != os.path.join(_real(tr), os.path.normcase(name)):
        return None
    return p


def _same_device(a: str, b: str) -> bool:
    return os.stat(a).st_dev == os.stat(b).st_dev


def _rename(src: str, dst: str) -> None:
    """os.rename, retried briefly on a sharing violation (a scan or an antivirus holding a handle); EXDEV is never retried."""
    for attempt in range(4):
        try:
            os.rename(src, dst)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.3)


def _write_json_atomic(path: str, doc: Any) -> None:
    folder = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise


def _rmtree(path: str) -> list[str]:
    if is_link(path):
        return [f"{path}: is a link or junction, not deleted"]
    errors: list[str] = []

    def onerr(func: Callable[..., Any], p: str) -> None:
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError as e:
            errors.append(f"{p}: {e}")

    try:
        shutil.rmtree(path, onexc=lambda f, p, _e: onerr(f, p))
    except OSError as e:
        errors.append(f"{path}: {e}")
    return errors


def validate_bundle(path: str, run_id: str) -> dict:
    """The folder must be a bundle of that name: a manifest the Store would accept, whose run_id is the folder name."""
    try:
        with open(os.path.join(path, "manifest.json"), encoding="utf-8") as fh:
            m = json.load(fh)
        validate_manifest(copy.deepcopy(m), f"{run_id}/manifest.json")        # it normalises in place: never write that copy back
    except (OSError, ValueError) as e:
        raise BadRequest(f"{run_id}: manifest.json cannot be read ({e}); not a valid bundle, nothing was changed") from None
    except SchemaError as e:
        raise BadRequest(f"{run_id}: not a valid bundle ({e.message}); nothing was changed") from None
    if m.get("run_id") != run_id:
        raise BadRequest(f"{run_id}: the manifest says run_id {m.get('run_id')!r}, not the folder name; nothing was changed")
    return m


# ---------------------------------------------------------------------------------------------------------------- protection


def protection(root: str, run_id: str, pins: dict[str, Any], sessions_root: str | None, sessions: dict[str, set[str]] | None = None,
               force: bool = False) -> list[str]:
    """Why ``run_id`` may not be removed or slimmed (empty = free). ``sessions`` = a precomputed {run id: session names} (the inventory).
    ``force`` drops the "live" reasons only (a stalled capture); pins and sessions are never overridden."""
    why: list[str] = []
    if run_id in pins:
        why.append("pinned")
    refs = sessions if sessions is not None else session_refs(sessions_root, {run_id})
    for s in sorted(refs.get(run_id, ())):
        why.append(f"used by session {s}")
    if not force:
        why += live_reasons(os.path.join(root, run_id))
    return why


def session_refs(sessions_root: str | None, run_ids: set[str]) -> dict[str, set[str]]:
    """Which sessions name which runs (a run id as a whole JSON string anywhere in the first 6 MB of the session file). Limits: a session
    that stores the id in another form (a path, a part of a string, an escaped copy) or beyond 6 MB is not seen."""
    out: dict[str, set[str]] = {}
    if not sessions_root or not run_ids or not os.path.isdir(sessions_root):
        return out
    needles = {r: json.dumps(r) for r in run_ids}
    for name in sorted(os.listdir(sessions_root)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(sessions_root, name), encoding="utf-8", errors="replace") as fh:
                text = fh.read(MAX_SESSION_READ)
        except OSError:
            continue
        for r, n in needles.items():
            if n in text:
                out.setdefault(r, set()).add(name[:-5])
    return out


def _own_slim_write(path: str, mtime: float) -> bool:
    """True when the manifest was last written by our own slim (its ``source.slimmed.finished`` time matches the file time): that freshness is not a capture."""
    try:
        with open(os.path.join(path, "manifest.json"), encoding="utf-8") as fh:
            sl = json.load(fh)["source"]["slimmed"]
        t = calendar.timegm(time.strptime(str(sl["finished"]), "%Y-%m-%dT%H:%M:%SZ"))
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return t - 2 <= mtime <= t + 10


def live_reasons(path: str) -> list[str]:
    """Signs of a capture still writing: progress.json says running (at any age: a crashed capture leaves it), manifest.json or the frame folders
    changed within the window (the writer flushes the manifest every 10 frames; a default capture has no progress.json; the writer has no
    'finished' marker in the manifest, so a fresh change is the signal)."""
    why: list[str] = []
    now = time.time()
    try:
        with open(os.path.join(path, "progress.json"), encoding="utf-8") as fh:
            if json.load(fh).get("state") == "running":
                why.append(f"{LIVE}progress.json says running (a crashed capture leaves this; use force if you know it stopped)")
    except (OSError, ValueError, AttributeError):
        pass
    newest = 0.0
    with contextlib.suppress(OSError):
        newest = os.path.getmtime(os.path.join(path, "manifest.json"))
    if now - newest <= LIVE_WINDOW_S and not _own_slim_write(path, newest):
        why.append(f"{LIVE}manifest.json changed in the last {int(LIVE_WINDOW_S // 60)} min")
    fdir = os.path.join(path, "frames")
    newest = 0.0
    with contextlib.suppress(OSError):
        newest = os.path.getmtime(fdir)
        with os.scandir(fdir) as it:
            for e in it:
                with contextlib.suppress(OSError):
                    newest = max(newest, os.stat(e.path).st_mtime)   # not DirEntry.stat(): stale on NTFS (cached in the listing)
    if newest and now - newest <= LIVE_WINDOW_S:
        why.append(f"{LIVE}frame files changed in the last {int(LIVE_WINDOW_S // 60)} min")
    return why


# ---------------------------------------------------------------------------------------------------------------- trash


def trash_run(root: str, run_id: str, why_fn: Callable[[], list[str]], forbidden: Iterable[str] | Guards = ()) -> dict:
    """Move one run to the trash. ``why_fn`` is called again inside the lock, right before the rename."""
    with _LOCK:
        check_root(root, forbidden)
        src = run_dir(root, run_id)
        validate_bundle(src, run_id)
        why = why_fn()
        if why:
            raise Conflict(f"{run_id}: not removed, it is {'; '.join(why)}")
        tr = trash_root(root, create=True)
        if not _same_device(src, tr):
            raise BadRequest(f"{run_id}: the trash folder is on another drive than the run, and the trash never copies: move or delete it yourself")
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        name, n = f"{run_id}__{stamp}", 0
        while os.path.exists(os.path.join(tr, name)):
            n += 1
            name = f"{run_id}__{stamp}_{n}"
        dst = os.path.join(tr, name)
        meta: dict[str, Any] = {"run_id": run_id, "original_path": src, "trashed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "bytes": None, "complete": False}
        meta_path = os.path.join(src, TRASH_JSON)
        _write_json_atomic(meta_path, meta)
        try:
            _rename(src, dst)
        except OSError as e:
            with contextlib.suppress(OSError):
                os.remove(meta_path)
            if e.errno == errno.EXDEV:
                raise BadRequest(f"{run_id}: the trash is on another filesystem, and the trash never copies") from None
            raise Conflict(f"{run_id}: could not be moved ({e.strerror or e}); a file of it may be open (close the run's tabs, stop a running capture)") from None
    w = walk_size(dst, time.monotonic() + MEASURE_BUDGET_S)       # the size is taken after the move, outside the check-and-act window
    meta.update(bytes=w.bytes, complete=w.complete)
    with contextlib.suppress(OSError):
        _write_json_atomic(os.path.join(dst, TRASH_JSON), meta)
    return {"trash_id": name, **meta}


def _trash_entries(root: str) -> list[dict]:
    out: list[dict] = []
    tr = trash_root(root)
    try:
        names = sorted(os.listdir(tr))
    except OSError:
        return out
    for name in names:
        m = TRASH_ID_RE.match(name)
        p = _entry_path(tr, name) if m else None
        if not m or p is None:
            continue
        meta: dict = {}
        try:
            with open(os.path.join(p, TRASH_JSON), encoding="utf-8") as fh:
                d = json.load(fh)
            meta = d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            meta = {}
        size = meta.get("bytes")
        out.append({"trash_id": name, "run_id": m.group(1), "trashed": str(meta.get("trashed") or ""), "bytes": size if isinstance(size, int) else 0,
                    "mtime": os.lstat(p).st_mtime, "has_meta": bool(meta), "recorded_complete": bool(meta.get("complete", True))})
    return out


def list_trash(root: str) -> dict:
    """The entries with the sizes recorded at trash time (for display; deleting re-measures)."""
    try:
        items = _trash_entries(root)
    except BadRequest as e:
        return {"items": [], "count": 0, "bytes": 0, "problem": e.message}
    return {"items": items, "count": len(items), "bytes": sum(i["bytes"] for i in items)}


def restore(root: str, trash_id: Any, forbidden: Iterable[str] | Guards = ()) -> dict:
    m = TRASH_ID_RE.match(trash_id) if isinstance(trash_id, str) else None
    if not m:
        raise BadRequest(f"invalid trash id {trash_id!r}")
    with _LOCK:
        check_root(root, forbidden)
        tr = trash_root(root)
        src = _entry_path(tr, trash_id)
        if src is None:
            raise NotFound(f"no plain trash entry {trash_id!r}")
        run_id = m.group(1)
        dst = os.path.join(root, run_id)
        if os.path.lexists(dst):
            raise Conflict(f"cannot restore {run_id!r}: a run with that name exists again (rename or remove it first)")
        try:
            _rename(src, dst)
        except OSError as e:
            raise Conflict(f"could not restore {run_id!r}: {e.strerror or e}") from None
        with contextlib.suppress(OSError):
            os.remove(os.path.join(dst, TRASH_JSON))
        return {"run_id": run_id, "path": dst}


def _token(entries: list[dict]) -> str:
    h = hashlib.sha256("\n".join(f"{e['trash_id']}:{e['bytes']}" for e in sorted(entries, key=lambda e: e["trash_id"])).encode())
    return h.hexdigest()


def _selection(root: str, body: dict) -> list[dict]:
    items = _trash_entries(root)
    ids = body.get("ids")
    if ids is not None:
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise BadRequest("ids must be a list of trash ids")
        items = [i for i in items if i["trash_id"] in set(ids)]
    older = body.get("older_than_days")
    if older not in (None, ""):
        if isinstance(older, bool) or not isinstance(older, int | float) or older < 0:
            raise BadRequest("older_than_days must be a number >= 0")
        cut = time.time() - float(older) * 86400.0
        items = [i for i in items if i["mtime"] <= cut]
    return items


def _measure(root: str, items: list[dict]) -> tuple[list[dict], bool]:
    """Fresh sizes of the entries (a completed walk each, within one budget); ``complete`` False when any walk was cut."""
    tr = trash_root(root)
    deadline = time.monotonic() + MEASURE_BUDGET_S
    out, ok = [], True
    for i in items:
        p = _entry_path(tr, i["trash_id"])
        w = walk_size(p, deadline) if p else None
        ok = ok and bool(w and w.complete)
        out.append({"trash_id": i["trash_id"], "run_id": i["run_id"], "bytes": w.bytes if w else 0, "complete": bool(w and w.complete)})
    return out, ok


def empty_trash(root: str, body: dict, forbidden: Iterable[str] | Guards = ()) -> dict:
    """Without ``confirm``: the preview {items, count, bytes, complete, token}. With ``confirm`` (that token) and the preview's ``ids``: delete exactly those
    entries, but only when their freshly measured sizes still hash to the token. ``ids == []`` deletes nothing."""
    confirm = body.get("confirm")
    if confirm is not None and body.get("ids") is None:
        raise BadRequest("ids (the entries of the preview) are required with confirm")
    with _LOCK:
        check_root(root, forbidden)
        sel, complete = _measure(root, _selection(root, body))
        token = _token(sel)
        total = sum(i["bytes"] for i in sel)
        if confirm is None:
            return {"deleted": False, "items": sel, "count": len(sel), "bytes": total, "complete": complete, "token": token if complete else ""}
        if not complete:
            raise Conflict("some entries could not be measured completely (time limit or unreadable files): nothing was deleted; empty fewer entries at a time")
        if confirm != token:
            raise Conflict("the confirmation does not match the trash now (entries or sizes changed): nothing was deleted; reload the list")
        tr = trash_root(root)
        done, freed, failed = 0, 0, []
        for i in sel:
            p = _entry_path(tr, i["trash_id"])
            if p is None:
                failed.append(f"{i['trash_id']}: not a plain entry, not deleted")
                continue
            errs = _rmtree(p)
            failed += errs[:3]
            if not os.path.exists(p):
                done += 1
                freed += i["bytes"]
        return {"deleted": True, "count": done, "bytes": freed, "failed": failed}


# ---------------------------------------------------------------------------------------------------------------- slim


def _slim_dirs(p: str) -> list[str]:
    out = []
    for n in sorted(os.listdir(p)):
        full = os.path.join(p, n)
        if is_link(full) or not os.path.isdir(full):
            continue
        if n in SLIM_DIRS or any(n.startswith(f"{d}.__slim_") for d in SLIM_DIRS):
            out.append(n)
    return out


def slim_preview(root: str, run_id: str) -> dict:
    """What a slim would free, counting leftovers of an interrupted slim; ``complete`` False when the walk was cut (then slim refuses)."""
    p = run_dir(root, run_id)
    targets = _slim_dirs(p)
    deadline = time.monotonic() + MEASURE_BUDGET_S
    walks = {t: walk_size(os.path.join(p, t), deadline) for t in targets}
    return {"run_id": run_id, "bytes": sum(w.bytes for w in walks.values()), "complete": all(w.complete for w in walks.values()),
            "dirs": {t: w.bytes for t, w in walks.items()}, "removes": targets, "leftovers": [t for t in targets if ".__slim_" in t]}


def slim_run(root: str, run_id: str, confirm: Any, why_fn: Callable[[], list[str]], forbidden: Iterable[str] | Guards = ()) -> dict:
    with _LOCK:
        check_root(root, forbidden)
        p = run_dir(root, run_id)
        m = validate_bundle(p, run_id)
        why = why_fn()
        if why:
            raise Conflict(f"{run_id}: not slimmed, it is {'; '.join(why)}")
        prev = slim_preview(root, run_id)
        if not prev["removes"]:
            raise BadRequest(f"{run_id}: nothing to remove (no tensors/ or images/ folder)")
        if not prev["complete"]:
            raise Conflict(f"{run_id}: the size could not be measured completely (time limit): not slimmed")
        token = f"{run_id}:{prev['bytes']}"
        if confirm != token:
            raise Conflict(f"confirmation does not match (expected {token!r}): slimming frees {prev['bytes']} bytes and cannot be undone; nothing was removed")
        src = m.get("source")
        if src is not None and not isinstance(src, dict):
            raise BadRequest(f"{run_id}: manifest source block is not an object; not slimmed")
        mpath = os.path.join(p, "manifest.json")
        backup = mpath + ".preslim"
        if not os.path.exists(backup):
            shutil.copyfile(mpath, backup)                   # the original, kept until the slim has finished (a retry keeps it)
        m.setdefault("source", {})["slimmed"] = {"state": "pending", "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                  "removing": [t.split(".__slim_")[0] for t in prev["removes"]], "bytes": prev["bytes"]}
        _write_json_atomic(mpath, m)                        # the marker first: a crash later leaves a run that says it is being slimmed
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        errors: list[str] = []
        for d in prev["removes"]:
            full = os.path.join(p, d)
            if ".__slim_" not in d:
                aside = os.path.join(p, f"{d}.__slim_{stamp}")
                try:
                    _rename(full, aside)
                except OSError as e:
                    errors.append(f"{d}: {e.strerror or e}")
                    continue
                full = aside
            errors += _rmtree(full)
        left = {t.split(".__slim_")[0] for t in _slim_dirs(p)}
        removed = sorted({t.split(".__slim_")[0] for t in prev["removes"]} - left)
        m["source"]["slimmed"] = {"state": "done" if not left else "partial", "time": m["source"]["slimmed"]["time"], "removed": removed,
                                  "bytes": prev["bytes"], "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        _write_json_atomic(mpath, m)
        if not left:
            with contextlib.suppress(OSError):
                os.remove(backup)
        return {"run_id": run_id, "bytes": prev["bytes"], "removed": removed, "failed": errors[:5], "partial": bool(left)}
