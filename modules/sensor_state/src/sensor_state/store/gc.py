"""Garbage collection (explicit only): objects that no manifest names any more. Nothing runs it by itself."""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any

import pyarrow.fs as pafs

from sensor_state.store.compact import COMPACT_DIR
from sensor_state.store.link import check_own_folders
from sensor_state.store.location import Location
from sensor_state.store.manifest import NAMES_DIR, UNIT_DIRS, catalog_ids, check_layout

_OBJECT = re.compile(r"^objects/[^/]+$")


def _referenced(node: Any, out: set[str]) -> None:
    if isinstance(node, str):
        if _OBJECT.match(node):
            out.add(node)
    elif isinstance(node, dict):
        for v in node.values():
            _referenced(v, out)
    elif isinstance(node, list):
        for v in node:
            _referenced(v, out)


def _compact_unused(loc: Location, drop_all: bool) -> list[tuple[str, int]]:
    """Compact copies (folders) that are incomplete (no manifest: a copy that was stopped) or that belong to no dataset
    version of the catalog; with ``drop_all`` every copy. (folder, bytes)."""
    versions = set(catalog_ids(loc, "dataset"))
    out = []
    for d in loc.fs.get_file_info(pafs.FileSelector(loc.path(COMPACT_DIR), allow_not_found=True)):
        if d.type != pafs.FileType.Directory:
            continue
        inside = loc.fs.get_file_info(pafs.FileSelector(d.path, recursive=True))
        size = sum(i.size or 0 for i in inside if i.type == pafs.FileType.File)
        if drop_all or d.base_name not in versions or not loc.is_file(loc.path(COMPACT_DIR, d.base_name, "manifest.json")):
            out.append((d.base_name, size))
    return out


def collect(loc: Location, dry_run: bool, drop_compact: bool = False) -> dict[str, Any]:
    """Delete the objects (data file and small file) that no manifest of any unit lists, and the compact copies that are
    incomplete or have no dataset version (all of them with ``drop_compact``). ``dry_run``: only list them."""
    check_layout(loc)
    check_own_folders(loc)
    copies = _compact_unused(loc, drop_compact)
    if not dry_run:
        for name, _ in copies:
            with contextlib.suppress(OSError):
                loc.fs.delete_dir(loc.path(COMPACT_DIR, name))
    used: set[str] = set()
    for folder in UNIT_DIRS.values():
        for d in loc.fs.get_file_info(pafs.FileSelector(loc.path(folder), allow_not_found=True)):
            manifest = loc.path(folder, d.base_name, "manifest.json")
            if loc.is_file(manifest):
                _referenced(json.loads(loc.read_bytes(manifest).decode("utf-8")), used)
    stems = {rel.rsplit(".", 1)[0] for rel in used}  # the small file of an object has the same stem as its data file
    unused, kept, freed = [], 0, 0
    for info in loc.fs.get_file_info(pafs.FileSelector(loc.path("objects"), allow_not_found=True)):
        stem = f"objects/{info.base_name.rsplit('.', 1)[0]}" if "." in info.base_name else f"objects/{info.base_name}"
        if stem in stems:
            kept += 1
            continue
        unused.append(f"objects/{info.base_name}")
        freed += info.size or 0
        if not dry_run:
            with contextlib.suppress(OSError):
                loc.fs.delete_file(info.path)
    for info in loc.fs.get_file_info(pafs.FileSelector(loc.path(NAMES_DIR), allow_not_found=True)):  # notes that lead to nothing any more
        with contextlib.suppress(OSError, ValueError, AttributeError):
            if any(f"objects/{old}" in stems for old in json.loads(loc.read_bytes(info.path).decode("utf-8")).values()):
                continue
            unused.append(f"{NAMES_DIR}/{info.base_name}")
            freed += info.size or 0
            if not dry_run:
                loc.fs.delete_file(info.path)
    return {"dry_run": dry_run, "unused": sorted(unused), "kept_files": kept, "bytes": freed + sum(b for _, b in copies),
            "compact_unused": sorted(f"{COMPACT_DIR}/{n}" for n, _ in copies)}
