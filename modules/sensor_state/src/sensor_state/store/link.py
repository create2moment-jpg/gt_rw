"""Results folders (DR-41): a small store with the runs of one model and a ``link.json`` to the base store with the scene facts.

The base is only read. It is found by a path (a hint: relative to the results folder, or absolute; the caller's ``base`` wins) and
recognised by its dataset version, which is the same in a copy. A results folder works on that one version (the pin) until ``link``
moves it. ``link.json`` can come from anywhere: every field is checked before it is used.
"""

from __future__ import annotations

import contextlib
import json
import ntpath
import os
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pyarrow.fs as pafs

from sensor_state.core.errors import SensorStateError, UsageError
from sensor_state.store.location import Location, open_location
from sensor_state.store.manifest import (
    NAMES_DIR,
    UNIT_DIRS,
    catalog_entries,
    catalog_ids,
    check_layout,
    put_marker,
    read_unit,
)

LINK_FILE = "link.json"
LINK_VERSION = 1
MAX_BYTES = 64 * 1024
LATEST = "latest"
_OWN_FOLDERS = ("catalog", "compact", "objects", "sets", NAMES_DIR, *UNIT_DIRS.values())
_ID = re.compile(r"[0-9a-f]{32}")
_FIELDS: tuple[tuple[str, type], ...] = (("path", str), ("dataset_version", str), ("dataset_name", str), ("label_set", str), ("recordings", int))


class LinkError(UsageError):
    """The link of a results folder cannot be used. ``where``: the full path that was tried (the text of a result has no folders)."""

    code = "LINK"

    def __init__(self, text: str, where: str = "") -> None:
        super().__init__(text)
        self.where = where


class LinkVersionError(LinkError):
    """Written by a newer program."""


def read_link(loc: Location) -> dict[str, Any] | None:
    """The checked ``link.json`` of a folder, or None when it has none (an ordinary store)."""
    path = loc.path(LINK_FILE)
    if not loc.exists(path):
        return None

    def bad(why: str) -> LinkError:
        return LinkError(f"{LINK_FILE} of this results folder cannot be used: {why}. Run link again on the folder; its runs stay", path)

    if not loc.is_file(path) or (loc.size(path) or 0) > MAX_BYTES:
        raise bad(f"it is no file of at most {MAX_BYTES // 1024} KB")
    try:
        doc = json.loads(loc.read_bytes(path).decode("utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise bad("it is not readable JSON") from exc
    version = doc.get("link_version") if isinstance(doc, dict) else None
    if type(version) is not int:
        raise bad("it has no link_version")
    if version != LINK_VERSION:
        raise LinkVersionError(f"{LINK_FILE} has version {version}, this program reads {LINK_VERSION}: update this program", path)
    base = doc.get("base")
    if not isinstance(base, dict):
        raise bad("it names no base")
    for name, kind in _FIELDS:
        if type(base.get(name)) is not kind:
            raise bad(f"base.{name} is missing or has the wrong type")
    if not _ID.fullmatch(base["dataset_version"]):
        raise bad("base.dataset_version is no dataset version id")
    if not base["path"].strip() or "://" in base["path"] or any(ord(c) < 32 for c in base["path"]):
        raise bad("base.path is no path of a folder")
    return doc


def _real(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def is_below(path: str, folder: str) -> bool:
    """Is ``path`` this folder or inside it? Links of the file system are followed, and a folder with two names (two mounts, a share of this
    machine) is recognised."""
    at, root = _real(path), _real(folder)
    with contextlib.suppress(ValueError):  # another drive
        if os.path.commonpath([at, root]) == root:
            return True
    while True:
        with contextlib.suppress(OSError):  # not there (yet)
            if os.path.samefile(at, root):
                return True
        if (parent := os.path.dirname(at)) == at:
            return False
        at = parent


def check_own_folders(loc: Location) -> None:
    """Refuse a store with a folder that leads out of it (a link of the file system): what is written or deleted there would hit other data."""
    if not loc.is_local:
        return
    copies = loc.fs.get_file_info(pafs.FileSelector(loc.path("compact"), allow_not_found=True))
    for path in (*(loc.path(n) for n in _OWN_FOLDERS), *(c.path for c in copies)):
        if not is_below(path, loc.root):
            raise LinkError(f"the folder {path[len(loc.root):].strip('/')} of this store is a link to a place outside it: nothing is written or deleted. "
                            "Put a real folder there", os.path.realpath(path).replace("\\", "/"))


def _open_base(loc: Location, path: str, *, hint: bool = False) -> Location:
    """The base at ``path`` (relative: to the results folder). It must be a store of its own, apart from the results folder. ``hint``: the path
    comes from ``link.json``, which must not make this program contact another machine."""
    where = os.path.normpath(os.path.join(loc.root, path)).replace("\\", "/")
    where = where.encode("utf-8", "replace").decode("utf-8")  # half a character cannot be shown
    if hint and where.startswith("//") and _share(where) != _share(loc.root):
        raise LinkError(f"{LINK_FILE} names a base on a network share or a device ('{where}'), which is only used when the caller names it: give it with --base", where)
    try:
        return _checked_base(loc, path, where)
    except SensorStateError:
        raise
    except (OSError, ValueError) as exc:
        raise LinkError(f"the base '{where}' cannot be read ({type(exc).__name__}): name the folder with --base, or run link again with it", where) from exc


def _share(path: str) -> str:
    return ntpath.normcase(ntpath.splitdrive(path)[0]).replace("\\", "/")  # the same rule on every system: a results folder travels


def _checked_base(loc: Location, path: str, where: str) -> Location:
    fix = "name the folder with --base, or run link again with it"
    if "://" in path or not loc.is_local:
        raise LinkError("a results folder and its base are local folders", where)
    base = open_location(where)
    if not base.exists(base.root):
        raise LinkError(f"the base with the scene facts is not at '{where}': {fix}", where)
    if is_below(loc.root, base.root) or is_below(base.root, loc.root):
        raise LinkError(f"the results folder and its base '{where}' must be apart, not one inside the other: nothing may be written into the base, "
                        "and a results folder can be deleted", where)
    if base.exists(base.path(LINK_FILE)):
        raise LinkError(f"'{where}' is a results folder itself: name the store that has the scene facts", where)
    if not check_layout(base):
        raise LinkError(f"'{where}' is not a store with scene facts: {fix}", where)
    return base


def _given(base: str) -> str:
    """The path the caller named, relative to the working folder."""
    if not base.strip():
        raise UsageError("--base is empty: name the store with the scene facts")
    return base if "://" in base else os.path.abspath(base)


def attach(loc: Location, base: str | None = None) -> Location:
    """``loc`` with its base, when it is a results folder. ``base``: the caller's path, relative to the working folder; it wins over the hint.
    For an ordinary store it may only name the store itself."""
    doc = read_link(loc)
    if doc is None:
        if base is not None and not (loc.is_local and _real(base) == _real(loc.root)):
            raise LinkError(f"--base belongs to a results folder, and this folder has no {LINK_FILE}: use link first", loc.root)
        return loc
    check_own_folders(loc)
    found = _open_base(loc, doc["base"]["path"], hint=True) if base is None else _open_base(loc, _given(base))
    pin = doc["base"]["dataset_version"]
    ids = catalog_ids(found, "dataset")
    if pin not in ids:
        raise LinkError(f"this results folder works on dataset version '{pin}', which is not in the base '{found.root}' (its newest is "
                        f"'{ids[-1] if ids else 'none'}'): name the right base with --base, or move the folder to the newest version with "
                        "link --dataset-version latest and match again (no GPU)", found.root)
    return replace(loc, links=(found,), pinned=pin)


def refuse_link(loc: Location, command: str) -> None:
    """For the commands that make scene facts."""
    if loc.exists(loc.path(LINK_FILE)):
        raise LinkError(f"{command} works on a store with scene facts; this is a results folder, whose base is only read. Run it on the base", loc.root)


def refuse_below_base(loc: Location, target: str, option: str = "--out") -> None:
    """For the commands that write to a folder of the caller's choice."""
    if any(is_below(target, x.root) for x in loc.links):
        raise LinkError(f"the output would be written into the base of this results folder, which is only read: choose another {option}", target)


def _newest(base: Location, like: Mapping[str, Any]) -> str | None:
    """The newest version of the base with the same dataset name and label set."""
    same = [e["id"] for e in catalog_entries(base, "dataset") if all(e.get(k) == like.get(k) for k in ("dataset_name", "label_set"))]
    return same[-1] if same else None


def newer_note(loc: Location) -> str | None:
    """What to do when the base has newer scene facts than the ones this results folder works on; None: nothing."""
    if not loc.links:
        return None
    pinned = next(e for e in catalog_entries(loc, "dataset") if e["id"] == loc.pinned)
    new = _newest(loc.links[0], pinned)
    if new in (None, loc.pinned):
        return None
    return (f"the base has newer scene facts ({str(new)[:8]}); this results folder stays on {str(loc.pinned)[:8]}. To move it: "
            "link --dataset-version latest, then match again (no GPU)")


def version_note(loc: Location, version: str) -> str | None:
    """Of an answer in a results folder: the numbers are on another dataset version than the one the folder works on."""
    if loc.pinned in (None, version):
        return None
    return (f"these numbers are on dataset version {version[:8]}, this results folder works on {str(loc.pinned)[:8]}: use match on the run for numbers "
            "on that version (no GPU)")


def link(store: str, *, base: str | None = None, dataset_version: str | None = None) -> dict[str, Any]:
    """Make ``store`` a results folder of ``base``, or move an existing one to another base or dataset version (its runs stay).

    ``dataset_version``: an id, or ``latest`` (of an existing link: the newest with the same dataset name and label set). Default: the
    version the folder has already, else the newest. A folder with runs whose link was lost or damaged gets the version of its newest match set back;
    ``note`` says so, or that the version is lost. ``base`` may be left out for an existing link."""
    loc = open_location(store)
    if loc.exists(loc.root):
        check_layout(loc)
        if catalog_ids(loc, "dataset"):
            raise LinkError("this store has scene facts of its own, so it cannot be a results folder: name a new folder", loc.root)
        check_own_folders(loc)
    try:
        old = read_link(loc)
    except LinkVersionError:
        raise
    except LinkError:  # damaged: this command is the repair
        old = None
    before = old["base"] if old else None
    if base is None and before is None:
        raise UsageError("link needs --base: the store with the scene facts")
    found = _open_base(loc, _given(base)) if base is not None else _open_base(loc, before["path"], hint=True)  # type: ignore[index]
    runs, note = catalog_ids(loc, "run"), None
    matched = [e["dataset_version"] for e in catalog_entries(loc, "match")] if before is None else []
    if before is None and runs and dataset_version is None:  # the link was lost: what the folder worked on is in its match sets
        if matched and matched[-1] in catalog_ids(found, "dataset"):
            dataset_version = matched[-1]
            note = f"the link of this folder was missing or damaged: it works on dataset version {dataset_version[:8]} again, that of its newest match set"
        else:
            note = "the dataset version this folder worked on is lost: it works on the newest one of the base now. Match its runs again (no GPU)"
    wanted = dataset_version or (before["dataset_version"] if before else LATEST)
    if wanted == LATEST:
        wanted = (_newest(found, before) if before else None) or next(reversed(catalog_ids(found, "dataset")), "")
        if not wanted:
            raise LinkError("the base has no finished dataset version: build one first", found.root)
    elif wanted not in (ids := catalog_ids(found, "dataset")):
        raise LinkError(f"dataset version '{wanted}' is not in the base '{found.root}' (its newest is '{ids[-1] if ids else 'none'}')", found.root)
    _, manifest = read_unit(found, "dataset", wanted)  # type: ignore[misc]
    try:
        hint = os.path.relpath(found.root, loc.root).replace("\\", "/")
    except ValueError:  # another drive
        hint = found.root
    now = {"path": hint, "dataset_version": wanted, "dataset_name": str(manifest["dataset_name"]), "label_set": str(manifest["label_set"]),
           "recordings": int(manifest["recordings"]["n"])}
    if before != now:
        doc = {"link_version": LINK_VERSION, "base": now, "created_utc": datetime.now(UTC).isoformat(timespec="seconds")}
        loc.put_small(loc.path(LINK_FILE), json.dumps(doc, indent=2).encode("utf-8"))
    put_marker(loc)
    status = "nothing_to_do" if before == now else "moved" if before else "linked"
    return {"status": status, "base": now, "previous_dataset_version": before["dataset_version"] if before else None,
            "match_again": bool(runs) and (before["dataset_version"] != wanted if before else wanted not in matched), "note": note}
