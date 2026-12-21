"""Reading the catalog and the manifests of a store (the same for every location)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

import pyarrow as pa

from sensor_state.core.errors import UsageError, VersionMismatch
from sensor_state.core.versions import LAYOUT_VERSION
from sensor_state.store.formats import get_format
from sensor_state.store.location import Location

MARKER = "store.json"
OLD_MANIFEST = "manifest.json"  # the layout of part 1: one file per group
UNIT_DIRS = {"dataset": "datasets", "run": "runs", "match": "matches", "answer": "answers"}
_BAD_PATH = re.compile(r"^/|(^|/)\.\.(/|$)|\\|:")
_ARROW = {"text": pa.string(), "int": pa.int64(), "real": pa.float64(), "bool": pa.bool_()}


def check_layout(loc: Location) -> bool:
    """True when the store has the marker of this layout; False when there is nothing yet. A store of another layout
    major version (or of part 1) is refused: rebuild it, nothing is migrated (DR-15)."""
    if loc.is_file(loc.path(MARKER)):
        version = str(json.loads(loc.read_bytes(loc.path(MARKER))).get("layout_version", ""))
        if version.split(".")[0] != LAYOUT_VERSION.split(".")[0]:
            raise VersionMismatch(
                f"the store has layout version '{version}', this program reads {LAYOUT_VERSION.split('.')[0]}.x; "
                "the data is rebuildable: build it again into an empty location"
            )
        return True
    if loc.is_file(loc.path(OLD_MANIFEST)):
        raise VersionMismatch("this store was written by part 1 of sensor_state (one file per group); "
                              "the data is rebuildable: build it again into an empty location, nothing is migrated")
    return False


def read_json(loc: Location, rel: str) -> dict[str, Any]:
    path = loc.path(safe_rel(rel))
    try:
        doc = json.loads(loc.read_bytes(path).decode("utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        raise UsageError(f"{rel} cannot be read: {exc}") from exc
    return doc


def safe_rel(rel: str) -> str:
    """A path from a manifest, relative to the store; it must stay inside the store."""
    if _BAD_PATH.search(str(rel)):
        raise UsageError(f"a path in the manifest leaves the store: '{rel}'")
    return str(rel)


def catalog_entries(loc: Location, kind: str | None = None) -> list[dict[str, Any]]:
    """The finished units, oldest first. One small file each; nothing is ever rewritten."""
    from pyarrow import fs as pafs

    infos = loc.fs.get_file_info(pafs.FileSelector(loc.path("catalog"), allow_not_found=True))
    out = []
    for info in sorted((i for i in infos if i.base_name.endswith(".json")), key=lambda i: i.base_name):
        entry = json.loads(loc.read_bytes(info.path).decode("utf-8"))
        if kind is None or entry.get("kind") == kind:
            out.append(entry)
    return out


def read_unit(loc: Location, kind: str, unit_id: str | None = None) -> tuple[str, dict[str, Any]] | None:
    """(id, manifest) of a unit: the one named, or the newest of its kind; None when there is none."""
    check_layout(loc)
    entries = catalog_entries(loc, kind)
    if unit_id is None:
        if not entries:
            return None
        unit_id = entries[-1]["id"]
    elif not any(e["id"] == unit_id for e in entries):
        raise UsageError(f"there is no {kind} '{unit_id}' in the catalog of this store")
    return unit_id, read_json(loc, f"{UNIT_DIRS[kind]}/{unit_id}/manifest.json")


def read_group(loc: Location, manifest: Mapping[str, Any], group: str) -> pa.Table:
    """All rows of one group of a dataset version: the files of its recordings, in the order of the recording keys."""
    entry = manifest["files"][group]
    fmt = get_format(manifest.get("store", {}).get("format", "parquet"))
    tables = [fmt.read(loc.fs, loc.path(safe_rel(e["file"]))) for _, e in sorted(entry["recordings"].items())]
    if not tables:
        return pa.table({n: pa.array([], type=_ARROW[t]) for n, t in entry["columns"].items()})
    return pa.concat_tables(tables, promote_options="default")
