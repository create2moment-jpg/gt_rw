"""Reading the catalog and the manifests of a store (the same for every location)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pyarrow as pa

from sensor_state.core.errors import UsageError, VersionMismatch
from sensor_state.core.versions import LAYOUT_VERSION
from sensor_state.store.formats import get_format
from sensor_state.store.location import Location

MARKER = "store.json"
NAMES_DIR = "names"  # notes: new name of an object -> the name it was written with (core/names.py)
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


_CATALOG_FILE = re.compile(r"^\d{8}T\d{6}\d*Z-(?P<kind>[a-z]+)-(?P<id>[^/\\]+)\.json$")


def _catalog_files(loc: Location, kind: str | None) -> list[tuple[str, str, str]]:
    """(kind, id, path) of the finished units, oldest first, from the file names alone: one listing, no file is read."""
    from pyarrow import fs as pafs

    infos = loc.fs.get_file_info(pafs.FileSelector(loc.path("catalog"), allow_not_found=True))
    out = []
    for info in sorted((i for i in infos if i.base_name.endswith(".json")), key=lambda i: i.base_name):
        m = _CATALOG_FILE.match(info.base_name)
        if m is not None and (kind is None or m["kind"] == kind):
            out.append((m["kind"], m["id"], info.path))
    last = {i: path for k, i, path in out if k == "dataset"}  # a dataset version that was entered again counts once, at its newest entry
    return [x for x in out if x[0] != "dataset" or last[x[1]] == x[2]]


def catalog_ids(loc: Location, kind: str) -> list[str]:
    """Ids of the finished units of one kind, oldest first (reads no file)."""
    return [i for _, i, _ in _catalog_files(loc, kind)]


def catalog_entries(loc: Location, kind: str | None = None) -> list[dict[str, Any]]:
    """The finished units, oldest first. One small file each; nothing is ever rewritten."""
    return [json.loads(loc.read_bytes(path).decode("utf-8")) for _, _, path in _catalog_files(loc, kind)]


def append_catalog(loc: Location, kind: str, unit_id: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Write one new catalog entry (``kind``: lower-case letters) and return it. The file name carries the time to the microsecond, so the
    entries sort oldest first; a name that is taken moves on by one, so nothing is ever rewritten. A unit writes its manifest before."""
    now = datetime.now(UTC)
    while loc.exists(loc.path("catalog", name := f"{now.strftime('%Y%m%dT%H%M%S%fZ')}-{kind}-{unit_id}.json")):
        now += timedelta(microseconds=1)
    if _CATALOG_FILE.match(name) is None:
        raise UsageError(f"'{kind}' and '{unit_id}' cannot name a catalog entry")
    entry = {**fields, "kind": kind, "id": unit_id, "created_utc": now.isoformat(timespec="seconds")}
    loc.put_small(loc.path("catalog", name), json.dumps(entry, sort_keys=True).encode("utf-8"))
    return entry


def read_unit(loc: Location, kind: str, unit_id: str | None = None) -> tuple[str, dict[str, Any]] | None:
    """(id, manifest) of a unit: the one named, or the newest of its kind; None when there is none."""
    check_layout(loc)
    ids = catalog_ids(loc, kind)
    if unit_id is None:
        if not ids:
            return None
        unit_id = ids[-1]
    elif unit_id not in ids:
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
