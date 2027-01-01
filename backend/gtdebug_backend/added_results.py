"""Results folders that were added by hand: nights that ran on another computer and were copied here (routes ``night_add`` / ``night_forget`` of ext/launcher.py).

Only the path is remembered, in ``<command runs>/_launcher/added_results.json``. The folder itself is read and never changed, and nothing here can
delete one: taking it off the list forgets the path. An added folder can be put beside the nights of this computer like one of them (``night_compare.py``).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import night_compare as NC
from . import night_results as NR
from .resources.disk import atomic_write_bytes
from .sensor_state_view import linked as LK
from .store import BadRequest, NotFound

PREFIX = "added:"           # the id of an added folder, where a night has the name of its run
FOLDERS_MAX = 50
FILE_MAX = 1 << 20
SCAN_MAX = 500              # entries looked at below a folder that holds several nights
_lock = threading.Lock()


def _id(folder: str) -> str:
    return PREFIX + hashlib.sha256(os.path.normcase(folder).encode("utf-8", "surrogatepass")).hexdigest()[:12]


def load(path: str) -> dict[str, str]:
    """id -> folder, in the order they were added; a file that is missing or damaged is an empty list."""
    try:
        if os.path.getsize(path) > FILE_MAX:
            return {}
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        folders = doc["folders"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {_id(f): f for f in folders if isinstance(f, str) and os.path.isabs(f)} if isinstance(folders, list) else {}


def _save(path: str, folders: Iterable[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_bytes(path, json.dumps({"version": 1, "folders": list(folders)}, indent=1, ensure_ascii=False).encode("utf-8"))


def _is_results(folder: Path) -> bool:
    """A results folder, or an older store with the results and the scene facts in one."""
    return LK.is_linked(folder) or ((folder / "store.json").is_file() and (folder / "runs").is_dir())


def _results(folder: str) -> list[str]:
    """The folder itself, or the results folders right below it: someone may choose the folder that all nights were copied into."""
    if _is_results(Path(folder)):
        return [folder]
    found = []
    with os.scandir(folder) as it:
        for n, e in enumerate(it):
            if n >= SCAN_MAX:
                break
            if not e.name.startswith(("_", ".")) and e.is_dir(follow_symlinks=False) and _is_results(Path(e.path)):
                found.append(e.path)
    return sorted(found)


def add(path: str, folder: str) -> list[str]:
    """Remember a folder. -> the ids of the results in it; a folder that cannot be used is refused with what to do."""
    folder = os.path.realpath(folder)
    if not os.path.isdir(folder):
        raise BadRequest(f"There is no folder {folder} on this computer")
    try:
        found = _results(folder)
    except OSError as e:
        raise BadRequest(f"The folder {folder} cannot be read: {e.strerror or e}") from None
    if not found:
        raise BadRequest("This is no results folder: there is no store.json with runs in it. Choose the folder of one night (named by date and time), or the folder that holds several of them. "
                         "Copy the whole folder of the night, not only a part of it.")
    bad = {f: why for f in found if (why := NC.refusal(f))}
    good = [f for f in found if f not in bad]
    if not good:
        raise BadRequest(f"This folder cannot be added: {next(iter(bad.values()))}.")
    with _lock:
        have = load(path)
        new = {**have, **{_id(f): f for f in good}}
        if len(new) > FOLDERS_MAX:
            raise BadRequest(f"At most {FOLDERS_MAX} folders can be added: take one off the list first")
        if new != have:
            _save(path, new.values())
    return [_id(f) for f in good]


def forget(path: str, item: str) -> None:
    with _lock:
        have = load(path)
        if have.pop(item, None) is None:
            raise NotFound("this folder is not on the list")
        _save(path, have.values())


def rows(path: str, bases: list[str], taken: set[str]) -> dict[str, dict[str, Any]]:
    """What the lists say about each added folder; one that is a night of this computer too (``taken``: real paths) is left out."""
    out = {}
    for item, folder in load(path).items():
        if os.path.normcase(folder) in taken:
            continue
        why, sums = NC.refusal(folder), NR.summary(folder)
        runs = [] if why else NC.night_runs(folder, sums["models"])
        facts = NC.Facts("", "") if why else NC.facts_of(folder, bases, [r["id"] for r in runs])
        created = [t for r in runs if (t := _seconds(r["created_utc"])) is not None]
        names = list(dict.fromkeys(r["config"] or r["name"] for r in runs))
        out[item] = {**sums, "evaluated": sums["evaluated"] if sums["evaluated"] is not None else max((len(r["recordings"]) for r in runs), default=None),
                     "title": ", ".join(n for n in names if n) or os.path.basename(folder), "started": max(created, default=None),
                     "can_delete": False, "why": "it was added by hand", "compare": {"facts": facts.version if facts.base else "", "why": why}}
    return out


def _seconds(utc: str) -> float | None:
    try:
        t = datetime.fromisoformat(utc.replace("Z", "+00:00"))
    except ValueError:
        return None
    return min((t if t.tzinfo else t.replace(tzinfo=UTC)).timestamp(), time.time())
