"""Run Control form memory (W34): the file ``<command runs>/_launcher/form_memory.json`` and the "Recent setups" in it.

One file, four kinds of memory (all on the workbench machine, shared by every browser):

* ``last[command]``   the form values of the last Start of a command (the form's starting values),
* ``recent[param]``   up to RECENT_MAX recent values per field name (dropdown suggestions),
* ``last_at[command]`` when that Start happened (seconds since the epoch),
* ``source_by_config[config]``  the Source (and local data root) last used with a config,
* ``setups``          the *combinations* (config + checkpoint + source + local data root, with the split and split
  SHAs last used with them): Load fills them into a form in one click; pin keeps one, forget removes one.

This module only knows the file: reading is tolerant (a damaged file is set aside as ``form_memory.json.corrupt-<time>``,
never overwritten blindly, and entries that do not validate are dropped), writing is atomic (temp file in the same
folder, fsync, ``os.replace``) and every change is one read-modify-write under one lock (``MemoryStore.update``).
Two workbench processes on the same runs folder: the last writer wins. Stdlib only.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import queue
import re
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypedDict, TypeVar

log = logging.getLogger(__name__)

RECENT_MAX = 8                 # recent values per field name
SETUPS_MAX = 20                # unpinned setups kept (the oldest are dropped)
SETUPS_PIN_MAX = 10            # pinned setups
SOURCE_MAX = 200               # configs with a remembered Source
SOURCES = ("remote", "local", "mirror", "scene")
MAX_VALUE = 4096               # longest remembered path / value
MAX_LAST_VALUE = 20000         # longest form value kept under "last" (a JSON list parameter can be long)
STATUS_BUDGET_S = 1.5          # all existence checks of one setups request together
STATUS_WORKERS = 4
STATUS_MAX_THREADS = 8         # status threads alive at once, hung ones included
ORPHAN_TMP_AGE_S = 3600.0
STATUS_TTL_S = 10.0
_CONFIG_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,200}$")
_COMMAND_RE = re.compile(r"^[a-z0-9_]{1,64}$")
T = TypeVar("T")


class Setup(TypedDict):
    id: str
    config: str
    checkpoint: str       # absolute path; "" = the default of env.local.sh when checkpoint_role, else none
    checkpoint_role: bool  # the command that ran had a checkpoint field ("" then means: the env.local.sh default)
    source: str           # remote | local | mirror, "" when unknown
    data_root: str        # absolute folder, only for source local ("" = the config's own local path)
    split: str
    split_sha: str
    scene: str            # absolute path of the recording (.scene / YAML), only for source scene
    commands: list[str]
    first_at: float
    last_at: float
    uses: int
    pinned: bool


class SourceMem(TypedDict):
    source: str
    data_root: str
    at: float


class FormMemory(TypedDict):
    last: dict[str, dict[str, str]]
    recent: dict[str, list[str]]
    last_at: dict[str, float]
    source_by_config: dict[str, SourceMem]
    setups: list[Setup]
    migrated: dict[str, bool]


class PinLimitError(Exception):
    """More than SETUPS_PIN_MAX pinned setups."""


class UnknownSetupError(KeyError):
    """No setup with this id."""


def empty() -> FormMemory:
    return {"last": {}, "recent": {}, "last_at": {}, "source_by_config": {}, "setups": [], "migrated": {}}


def setup_id(config: str, checkpoint: str, source: str, data_root: str, checkpoint_role: bool = True,
             scene: str = "") -> str:
    """The identity of a setup: what it is made of, so using it again finds it again. An empty checkpoint of a
    command with a checkpoint field (the default) is not the same setup as one of a command without."""
    ck = checkpoint or ("default" if checkpoint_role else "none")
    key = "\n".join((config, ck, source, data_root if source == "local" else ""))
    if source == "scene" and scene:   # appended only here: the ids of the other sources are unchanged
        key += "\n" + scene
    return hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


# ------------------------------------------------------------------ reading
def _str(v: object, limit: int = MAX_VALUE) -> str | None:
    """A single-line string within the limit, else None (the entry is not trusted)."""
    if not isinstance(v, str) or len(v) > limit or any(ch in v for ch in "\0\n\r"):
        return None
    return v


def _num(v: object, default: float = 0.0) -> float:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else default


def _clean_setup(raw: object) -> Setup | None:
    if not isinstance(raw, dict):
        return None
    fields: dict[str, str] = {}
    for k in ("config", "checkpoint", "source", "data_root", "split", "split_sha", "scene"):
        s = _str(raw.get(k, ""))
        if s is None:
            return None
        fields[k] = s
    if fields["source"] not in ("", *SOURCES) or (not fields["config"] and not fields["checkpoint"]):
        return None
    cmds_raw = raw.get("commands")
    cmds = [c for c in (cmds_raw if isinstance(cmds_raw, list) else []) if isinstance(c, str) and _COMMAND_RE.match(c)]
    uses = raw.get("uses")
    if fields["source"] != "local":
        fields["data_root"] = ""
    if fields["source"] != "scene":
        fields["scene"] = ""
    ck_role = True if fields["checkpoint"] else raw.get("checkpoint_role") is True
    return {"id": setup_id(fields["config"], fields["checkpoint"], fields["source"], fields["data_root"], ck_role,
                            fields["scene"]),
            "config": fields["config"], "checkpoint": fields["checkpoint"], "checkpoint_role": ck_role,
            "source": fields["source"],
            "data_root": fields["data_root"], "split": fields["split"], "split_sha": fields["split_sha"],
            "scene": fields["scene"], "commands": cmds[:SETUPS_MAX], "first_at": _num(raw.get("first_at")), "last_at": _num(raw.get("last_at")),
            "uses": uses if isinstance(uses, int) and not isinstance(uses, bool) and uses >= 1 else 1,
            "pinned": raw.get("pinned") is True}


def _trim(setups: list[Setup]) -> list[Setup]:
    """At most SETUPS_PIN_MAX pinned (the extra ones lose their pin) and SETUPS_MAX others, list order = newest first."""
    pinned = 0
    kept: list[Setup] = []
    others = 0
    for s in setups:
        if s["pinned"]:
            if pinned >= SETUPS_PIN_MAX:
                s["pinned"] = False
            else:
                pinned += 1
        if not s["pinned"]:
            if others >= SETUPS_MAX:
                continue
            others += 1
        kept.append(s)
    return kept


def normalize(raw: Mapping[str, Any]) -> FormMemory:
    """The memory from parsed JSON: what does not validate is dropped, nothing is trusted."""
    mem = empty()
    last = raw.get("last")
    for cid, vals in (last.items() if isinstance(last, dict) else []):
        if isinstance(cid, str) and isinstance(vals, dict):
            clean = {k: v for k, v in vals.items() if isinstance(k, str) and _str(v, MAX_LAST_VALUE) is not None}
            mem["last"][cid] = clean
    recent = raw.get("recent")
    for name, vals in (recent.items() if isinstance(recent, dict) else []):
        if isinstance(name, str) and isinstance(vals, list):
            mem["recent"][name] = [v for v in vals if _str(v) is not None and v][:RECENT_MAX]
    last_at = raw.get("last_at")
    for cid, at in (last_at.items() if isinstance(last_at, dict) else []):
        if isinstance(cid, str) and isinstance(at, int | float) and not isinstance(at, bool):
            mem["last_at"][cid] = float(at)
    sbc = raw.get("source_by_config")
    for cfg, ent in (sbc.items() if isinstance(sbc, dict) else []):
        if not (isinstance(cfg, str) and _CONFIG_RE.match(cfg) and isinstance(ent, dict)):
            continue
        src, root = _str(ent.get("source", "")), _str(ent.get("data_root", ""))
        if src in SOURCES and root is not None and len(mem["source_by_config"]) < SOURCE_MAX:
            mem["source_by_config"][cfg] = {"source": src, "data_root": root if src == "local" else "",
                                            "at": _num(ent.get("at"))}
    seen: set[str] = set()
    setups: list[Setup] = []
    rs = raw.get("setups")
    for item in (rs if isinstance(rs, list) else []):
        s = _clean_setup(item)
        if s is not None and s["id"] not in seen:
            seen.add(s["id"])
            setups.append(s)
    mem["setups"] = _trim(setups)
    mg = raw.get("migrated")
    mem["migrated"] = {k: True for k, v in (mg.items() if isinstance(mg, dict) else []) if isinstance(k, str) and v is True}
    return mem


def _quarantine(path: str) -> None:
    """Set a damaged file aside (rename first, then drop older copies: at most one is kept) instead of letting the next
    save overwrite it. Call it under the store lock. Raises OSError when the file cannot be moved."""
    d, base = os.path.dirname(path), os.path.basename(path)
    dest = f"{path}.corrupt-{time.strftime('%Y%m%dT%H%M%S')}"
    os.replace(path, dest)
    log.warning("form memory %s was damaged; kept as %s, starting empty", path, dest)
    with contextlib.suppress(OSError):
        for n in os.listdir(d):
            if n.startswith(base + ".corrupt-") and os.path.join(d, n) != dest:
                os.remove(os.path.join(d, n))


def load(path: str, *, quarantine: bool = False) -> FormMemory:
    """The memory in ``path``. Empty when the file does not exist; a damaged file also reads as empty, and is set aside
    only with ``quarantine`` (under the store lock). Any other read error (permissions, a hung mount) raises
    OSError: it must never look like an empty memory that a save would then write over the real one."""
    try:
        with open(path, encoding="utf-8") as fh:
            raw: object = json.load(fh)
    except FileNotFoundError:
        return empty()
    except ValueError:   # not JSON (JSONDecodeError) or not UTF-8 (UnicodeDecodeError)
        raw = None
    if not isinstance(raw, dict):
        if quarantine:
            _quarantine(path)
        return empty()
    return normalize(raw)


# ------------------------------------------------------------------ writing
def save(path: str, mem: FormMemory) -> None:
    """Atomic write: a temp file in the same folder, flushed to disk, then renamed over the old file."""
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    _drop_orphans(d)
    fd, tmp = tempfile.mkstemp(prefix=".form_memory.", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(mem, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        _replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise
    if os.name == "posix":   # make the rename itself durable (best effort)
        with contextlib.suppress(OSError):
            dfd = os.open(d, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)


def _drop_orphans(d: str) -> None:
    """Temp files a crashed save left behind (older than an hour, so never one that is being written)."""
    with contextlib.suppress(OSError):
        now = time.time()
        for n in os.listdir(d):
            if n.startswith(".form_memory.") and n.endswith(".tmp"):
                full = os.path.join(d, n)
                if now - os.path.getmtime(full) > ORPHAN_TMP_AGE_S:
                    os.remove(full)


def _replace(tmp: str, path: str) -> None:
    """os.replace; on Windows a virus scanner or indexer can hold the target for a moment (PermissionError)."""
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.02 * (attempt + 1))


class MemoryStore:
    """The memory file behind one lock: every change is one read-modify-write (``update``)."""

    def __init__(self, path_fn: Callable[[], str]) -> None:
        self._path_fn = path_fn
        self._lock = threading.Lock()

    def read(self) -> FormMemory:
        """The memory for a read-only answer: empty (not saved) when it cannot be read right now."""
        try:
            return load(self._path_fn())
        except OSError as e:
            log.warning("form memory unreadable: %s", e)
            return empty()

    def update(self, fn: Callable[[FormMemory], T], *, quiet: bool = False) -> T:
        """Run ``fn`` on the current memory and save it. If ``fn`` raises, nothing is saved. A failed save raises
        OSError, or is only logged with ``quiet`` (a Start must not fail because the memory cannot be written). A memory
        that cannot be read (or a damaged one that cannot be set aside) raises OSError and nothing is saved."""
        with self._lock:
            path = self._path_fn()
            mem = load(path, quarantine=True)
            out = fn(mem)
            try:
                save(path, mem)
            except OSError as e:
                if not quiet:
                    raise
                log.warning("form memory not saved (%s): %s", path, e)
            return out


# ------------------------------------------------------------------ changes (each takes the loaded memory)
def record_setup(mem: FormMemory, *, config: str, checkpoint: str, source: str, data_root: str, split: str,
                 split_sha: str | None, command_id: str, now: float, checkpoint_role: bool = True,
                 scene: str = "") -> Setup:
    """A successful Start used this combination: add it or move it to the top (uses + 1, split updated; the split
    SHAs only when the command has them: ``split_sha`` None keeps the earlier ones)."""
    root = data_root if source == "local" else ""
    ck_role = True if checkpoint else checkpoint_role
    scene = scene if source == "scene" else ""
    sid = setup_id(config, checkpoint, source, root, ck_role, scene)
    found: Setup | None = next((s for s in mem["setups"] if s["id"] == sid), None)
    if found is None:
        found = Setup(id=sid, config=config, checkpoint=checkpoint, checkpoint_role=ck_role, source=source, data_root=root,
                      split=split, split_sha=split_sha or "", scene=scene, commands=[command_id], first_at=now, last_at=now, uses=1, pinned=False)
    else:
        mem["setups"].remove(found)
        found["uses"] += 1
        found["last_at"] = now
        found["split"] = split
        if split_sha is not None:
            found["split_sha"] = split_sha
        if command_id not in found["commands"]:
            found["commands"].append(command_id)
    mem["setups"].insert(0, found)
    mem["setups"] = _trim(mem["setups"])
    return found


def record_source(mem: FormMemory, config: str, source: str, data_root: str, now: float) -> None:
    """The Source last used with a config (the form switches to it when the config is picked)."""
    if not _CONFIG_RE.match(config) or source not in SOURCES:
        return
    mem["source_by_config"][config] = {"source": source, "data_root": data_root if source == "local" else "", "at": now}
    while len(mem["source_by_config"]) > SOURCE_MAX:
        oldest = min(mem["source_by_config"], key=lambda k: mem["source_by_config"][k]["at"])
        del mem["source_by_config"][oldest]


def pin(mem: FormMemory, sid: str, pinned: bool) -> Setup:
    s = next((x for x in mem["setups"] if x["id"] == sid), None)
    if s is None:
        raise UnknownSetupError(sid)
    if pinned and not s["pinned"] and sum(1 for x in mem["setups"] if x["pinned"]) >= SETUPS_PIN_MAX:
        raise PinLimitError(f"at most {SETUPS_PIN_MAX} pinned setups")
    if s["pinned"] and not pinned:   # an unpinned setup goes to the top: it must not be dropped by the cap at once
        mem["setups"].remove(s)
        mem["setups"].insert(0, s)
    s["pinned"] = pinned
    mem["setups"] = _trim(mem["setups"])
    return s


def forget(mem: FormMemory, ids: Iterable[str] | None = None, *, everything: bool = False,
           pinned_too: bool = False) -> int:
    """Remove the setups with these ids, or every unpinned one (``everything``; pinned ones too with ``pinned_too``)."""
    wanted = set(ids or ())
    before = len(mem["setups"])
    mem["setups"] = [s for s in mem["setups"]
                     if not ((everything and (pinned_too or not s["pinned"])) or s["id"] in wanted)]
    return before - len(mem["setups"])


def import_sources(mem: FormMemory, sources: Mapping[str, str], flag: str) -> int:
    """One-time import of a browser's own memory of Source per config: only configs not in the file yet."""
    n = 0
    for cfg, src in sources.items():
        if (isinstance(cfg, str) and _CONFIG_RE.match(cfg) and src in SOURCES and cfg not in mem["source_by_config"]
                and len(mem["source_by_config"]) < SOURCE_MAX):
            mem["source_by_config"][cfg] = {"source": src, "data_root": "", "at": 0.0}
            n += 1
    mem["migrated"][flag] = True
    return n


# ------------------------------------------------------------------ do the files still exist?
class PathStatus:
    """``ok`` / ``missing`` / ``unknown`` for files and folders, checked by a few daemon threads within one time budget
    (a hung network mount costs the budget, not the request); answers are kept for ``ttl_s`` seconds (STATUS_TTL_S).
    A path that is still being checked is not dispatched again (answer ``unknown``) and at most STATUS_MAX_THREADS
    status threads are alive at once, so a hung mount cannot pile up threads."""

    def __init__(self, budget_s: float = STATUS_BUDGET_S, ttl_s: float = STATUS_TTL_S) -> None:
        self.budget_s = budget_s
        self.ttl_s = ttl_s
        self._seen: dict[tuple[str, str], tuple[float, str]] = {}
        self._inflight: set[tuple[str, str]] = set()
        self._live = 0
        self._lock = threading.Lock()

    def check(self, items: Iterable[tuple[str, str]]) -> dict[tuple[str, str], str]:
        """``items``: (kind, path), kind ``file`` or ``dir``. Every item is in the answer."""
        keys = list(dict.fromkeys(items))
        out: dict[tuple[str, str], str] = {}
        answers: dict[tuple[str, str], str] = {}   # this request's checks (also filled by late workers: ignored then)
        todo: queue.SimpleQueue[tuple[str, str]] = queue.SimpleQueue()
        now = time.monotonic()
        threads: list[threading.Thread] = []
        with self._lock:
            for key in [k for k, (at, _st) in self._seen.items() if now - at >= self.ttl_s]:
                del self._seen[key]   # only answers of the last few seconds are kept: bounded by what the setups name
            fresh: list[tuple[str, str]] = []
            for key in keys:
                hit = self._seen.get(key)
                if hit is not None:
                    out[key] = hit[1]
                elif key not in self._inflight:
                    fresh.append(key)
            n = min(STATUS_WORKERS, len(fresh), STATUS_MAX_THREADS - self._live)
            if n > 0:
                for key in fresh:
                    self._inflight.add(key)
                    todo.put(key)
                self._live += n
                threads = [threading.Thread(target=self._work, args=(todo, answers), daemon=True, name="launcher-status")
                           for _ in range(n)]
        for t in threads:
            t.start()
        deadline = time.monotonic() + self.budget_s
        for t in threads:
            t.join(max(0.0, deadline - time.monotonic()))
        with self._lock:
            while True:   # paths no thread has started on: not in flight any more (they were not checked)
                try:
                    self._inflight.discard(todo.get_nowait())
                except queue.Empty:
                    break
            for key in keys:
                out.setdefault(key, answers.get(key, "unknown"))
        return out

    def _work(self, todo: queue.SimpleQueue[tuple[str, str]], answers: dict[tuple[str, str], str]) -> None:
        try:
            while True:
                try:
                    key = todo.get_nowait()
                except queue.Empty:
                    return
                kind, path = key
                result = ""
                with contextlib.suppress(OSError, ValueError):
                    result = "ok" if (os.path.isfile(path) if kind == "file" else os.path.isdir(path)) else "missing"
                with self._lock:   # a late answer still fills the cache for the next request
                    self._inflight.discard(key)
                    if result:
                        answers[key] = result
                        self._seen[key] = (time.monotonic(), result)
        finally:
            with self._lock:
                self._live -= 1
