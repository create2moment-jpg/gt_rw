"""Reading the catalog and the manifests of a store (the same for every location)."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterator, Mapping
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


def holder(loc: Location, kind: str) -> Location:
    """Where the units of one kind are: the dataset versions of a results folder are in its base, everything else is its own."""
    return loc.links[0] if loc.links and kind == "dataset" else loc


def home(loc: Location, manifest: Mapping[str, Any]) -> Location:
    """The folder that the file names of this manifest are relative to. A manifest without its id is refused in a results folder: its
    files would be looked for in the wrong place."""
    if not loc.links:
        return loc
    kind = manifest.get("kind", "dataset")
    if kind == "dataset" and not manifest.get("dataset_version"):
        raise ValueError("a manifest without its dataset_version: which folder has its files is not known")
    return holder(loc, kind)


def put_marker(loc: Location) -> None:
    """Make the folder a store of this layout, if it is not one yet."""
    if not check_layout(loc):
        loc.put_small(loc.path(MARKER), json.dumps({"layout_version": LAYOUT_VERSION}).encode("utf-8"))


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


TO_COMPARE = "to_compare"  # field of a catalog entry of kind "match": made only to compare its run with one of a smaller evaluation range (DR-45)
_CATALOG_FILE = re.compile(r"^\d{8}T\d{6}\d*Z-(?P<kind>[a-z]+)-(?P<id>[^/\\]+)\.json$")


def _catalog_files(loc: Location, kind: str | None) -> list[tuple[str, str, str]]:
    """(kind, id, path) of the finished units, oldest first, from the file names alone: one listing, no file is read."""
    from pyarrow import fs as pafs

    if kind == "dataset":
        loc = holder(loc, kind)
    infos = loc.fs.get_file_info(pafs.FileSelector(loc.path("catalog"), allow_not_found=True))
    out = []
    for info in sorted((i for i in infos if i.base_name.endswith(".json")), key=lambda i: i.base_name):
        m = _CATALOG_FILE.match(info.base_name)
        if m is not None and (kind is None or m["kind"] == kind):
            out.append((m["kind"], m["id"], info.path))
    last = {(k, i): path for k, i, path in out}  # a unit that was entered again (made the newest, or by two processes at once) counts once, at its newest entry
    return [x for x in out if x[0] not in UNIT_DIRS or last[x[:2]] == x[2]]


def catalog_ids(loc: Location, kind: str) -> list[str]:
    """Ids of the finished units of one kind, oldest first (reads no file)."""
    return [i for _, i, _ in _catalog_files(loc, kind)]


def catalog_entries(loc: Location, kind: str | None = None) -> list[dict[str, Any]]:
    """The finished units, oldest first. One small file each; nothing is ever rewritten."""
    return [json.loads(loc.read_bytes(path).decode("utf-8")) for _, _, path in _catalog_files(loc, kind)]


def own_matches(loc: Location) -> list[dict[str, Any]]:
    """The catalog entries of the match sets that stand for their run, oldest first: without those made only for a comparison."""
    return [e for e in catalog_entries(loc, "match") if not e.get(TO_COMPARE)]


def newest_match(loc: Location, run_ids: Collection[str] | None = None) -> str | None:
    """The match set that answers when none is named: the newest one (of these runs). In a results folder one on the dataset version it is pinned to
    goes before a newer one on another version; one that was made only for a comparison never answers. None: there is none."""
    if run_ids is None and not loc.pinned:
        for _, ident, path in reversed(_catalog_files(loc, "match")):
            if not json.loads(loc.read_bytes(path).decode("utf-8")).get(TO_COMPARE):
                return ident
        return None
    mine = [e for e in own_matches(loc) if run_ids is None or e["run_id"] in run_ids]
    on_pin = [e for e in mine if loc.pinned and e.get("dataset_version") == loc.pinned]
    return (on_pin or mine)[-1]["id"] if mine else None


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


def nearest_entry(loc: Location, kind: str, run_id: str) -> tuple[str, dict[str, Any]] | None:
    """(run id, newest catalog entry of ``kind``) that holds for a run: its own, else the one of the nearest run it was appended from
    (``add-run --append`` gives a longer run a new id; it is the same model)."""
    of = {e["run_id"]: e for e in catalog_entries(loc, kind) if isinstance(e.get("run_id"), str)}  # oldest first: the newest stays
    return next(((r, of[r]) for r in lineage(loc, run_id) if r in of), None) if of else None


def lineage(loc: Location, run_id: str) -> Iterator[str]:
    """A run and the runs it was appended from, the nearest first."""
    level, seen = [run_id], set()
    while level:
        yield from level
        seen.update(level)
        before = [x for r in level for x in (run_manifest(loc, r).get("appended_from") or []) if isinstance(x, str)]
        level = [x for x in dict.fromkeys(before) if x not in seen]


def run_manifest(loc: Location, run_id: str) -> dict[str, Any]:
    """The manifest of a run; empty when an earlier run is not in this store any more."""
    rel = f"runs/{run_id}/manifest.json"
    return read_json(loc, rel) if loc.is_file(loc.path(rel)) else {}


def read_unit(loc: Location, kind: str, unit_id: str | None = None) -> tuple[str, dict[str, Any]] | None:
    """(id, manifest) of a unit: the one named, or the newest of its kind (in a results folder the dataset version it is pinned to);
    None when there is none."""
    check_layout(loc)
    ids = catalog_ids(loc, kind)
    if unit_id is None and kind == "dataset" and loc.pinned:
        unit_id = loc.pinned
    if unit_id is None:
        if not ids:
            return None
        unit_id = ids[-1]
    elif unit_id not in ids:
        raise UsageError(f"there is no {kind} '{unit_id}' in the catalog of this store")
    return unit_id, read_json(holder(loc, kind), f"{UNIT_DIRS[kind]}/{unit_id}/manifest.json")


def read_group(loc: Location, manifest: Mapping[str, Any], group: str) -> pa.Table:
    """All rows of one group of a dataset version: the files of its recordings, in the order of the recording keys."""
    entry = manifest["files"][group]
    loc = home(loc, manifest)
    fmt = get_format(manifest.get("store", {}).get("format", "parquet"))
    tables = [fmt.read(loc.fs, loc.path(safe_rel(e["file"]))) for _, e in sorted(entry["recordings"].items())]
    if not tables:
        return pa.table({n: pa.array([], type=_ARROW[t]) for n, t in entry["columns"].items()})
    return pa.concat_tables(tables, promote_options="default")
