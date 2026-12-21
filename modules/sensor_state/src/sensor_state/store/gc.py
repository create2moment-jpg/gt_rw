"""Garbage collection (explicit only): objects that no manifest names any more. Nothing runs it by itself."""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any

import pyarrow.fs as pafs

from sensor_state.store.location import Location
from sensor_state.store.manifest import UNIT_DIRS, check_layout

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


def collect(loc: Location, dry_run: bool) -> dict[str, Any]:
    """Delete the objects (data file and small file) that no manifest of any unit lists. ``dry_run``: only list them."""
    check_layout(loc)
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
    return {"dry_run": dry_run, "unused": sorted(unused), "kept_files": kept, "bytes": freed}
