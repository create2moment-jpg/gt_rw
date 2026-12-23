"""The compact copy of a dataset version (DR-26): a read-optimised copy of the tables, derived data.

The per-recording objects stay the truth (they are what a build, ``combine`` and ``validate`` use). A query over a few
thousand tiny files spends its time opening them; the copy holds each table in a few big files, sorted by recording key
(the order of ``read_group``, rows of a recording in their file order, which is frame order) with row groups of a size
that DuckDB and Spark can skip by key.

* One folder per dataset version: ``compact/<dataset_version>/<table>-<part>.parquet`` and, written last,
  ``compact/<dataset_version>/manifest.json``. No manifest, or a manifest that does not match the version: not complete,
  and ``views`` does not use it.
* Streamed: one recording at a time goes into a buffer of one row group, so memory does not depend on the number of
  recordings.
* ``gc`` removes copies that are incomplete or belong to no version (and, with ``--drop-compact``, all of them).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from sensor_state.core.errors import UsageError
from sensor_state.core.versions import LAYOUT_VERSION
from sensor_state.store.location import Location
from sensor_state.store.manifest import home, safe_rel

COMPACT_DIR = "compact"
DEFAULT_TARGET_MB = 256
ROW_GROUP_ROWS = 1 << 18  # rows in a row group of the copy: big enough to scan fast, small enough to skip by recording key


def compact_rel(version_id: str) -> str:
    return f"{COMPACT_DIR}/{version_id}"


def _read_manifest(loc: Location, version_id: str) -> dict[str, Any] | None:
    path = loc.path(compact_rel(version_id), "manifest.json")
    if not loc.is_file(path):
        return None
    try:
        doc = json.loads(loc.read_bytes(path).decode("utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def complete_files(loc: Location, version_id: str, manifest: Mapping[str, Any]) -> dict[str, list[str]] | None:
    """Table -> files (relative to the store) of the compact copy of this dataset version, or None when there is no
    complete copy: the manifest of the copy is there, names this version, and every table has the rows of the dataset
    manifest in files of the noted size. Nothing is read from the data files."""
    loc = home(loc, manifest)
    doc = _read_manifest(loc, version_id)
    if doc is None or doc.get("dataset_version") != version_id or doc.get("layout_version") != LAYOUT_VERSION:
        return None
    wanted = {g: e["rows"] for g, e in manifest["files"].items() if e["recordings"]}
    tables = doc.get("tables", {})
    if set(tables) != set(wanted):
        return None
    out: dict[str, list[str]] = {}
    for group, rows in wanted.items():
        files = tables[group].get("files", [])
        if tables[group].get("rows") != rows or sum(f["rows"] for f in files) != rows:
            return None
        try:
            rels = [safe_rel(f["file"]) for f in files]
        except UsageError:
            return None
        infos = loc.fs.get_file_info([loc.path(r) for r in rels])
        if any(i.type != pafs.FileType.File or i.size != f["bytes"] for i, f in zip(infos, files, strict=True)):
            return None
        out[group] = rels
    return out


def copy_note(loc: Location, version_id: str, manifest: Mapping[str, Any]) -> str | None:
    """For a results folder: the base has a compact copy of this version that cannot be used, so the originals are read. Said, never repaired:
    nothing is written to the base."""
    if not loc.links or complete_files(loc, version_id, manifest) is not None or not home(loc, manifest).exists(home(loc, manifest).path(compact_rel(version_id))):
        return None
    return ("the compact copy of the scene facts in the base is incomplete or damaged: the original files are read (slower, same numbers). "
            "Its owner should run compact on the base")


def copy_problems(loc: Location, version_id: str, manifest: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """(code, where, text) for a complete-looking copy whose files cannot be trusted: a part whose sha256 differs from the one noted
    when it was written (damage that keeps the size), or a copy written before the hashes were noted. Reads every part of the copy,
    so it belongs to ``validate`` and ``compact``, not to every query. An incomplete copy is not used by anybody: no problem."""
    files = complete_files(loc, version_id, manifest)
    loc = home(loc, manifest)
    doc = _read_manifest(loc, version_id)
    if files is None or doc is None:
        return []
    out: list[tuple[str, str, str]] = []
    for _, entry in sorted(doc["tables"].items()):
        for f in entry["files"]:
            where = f"compact copy, {f['file']}"
            if not f.get("sha256"):
                out.append(("COMPACT_UNVERIFIED", where, "the copy was written without file hashes: run compact again"))
            elif loc.sha256(loc.path(safe_rel(f["file"]))) != f["sha256"]:
                out.append(("HASH_MISMATCH", where, "the file differs from the copy's manifest (damaged): run compact, it makes the copy again"))
    return out


class _TableWriter:
    """Writes one table into parts of about ``target_bytes`` of source data each, one row group at a time."""

    def __init__(self, loc: Location, version_id: str, group: str, schema: pa.Schema, options: Mapping[str, Any],
                 target_bytes: int) -> None:
        self.loc, self.version_id, self.group, self.schema = loc, version_id, group, schema
        self.target = target_bytes
        codec = str(options.get("compression", "zstd")).lower()
        self.codec = codec
        self.level = None if codec in ("none", "snappy", "lz4") else options.get("compression_level", 3)
        self.files: list[dict[str, Any]] = []
        self._writer: pq.ParquetWriter | None = None
        self._buffer: list[pa.Table] = []
        self._buffered = 0
        self._part_rows = 0
        self._part_source = 0
        self._path = ""
        self._rel = ""

    def add(self, table: pa.Table, source_bytes: int) -> None:
        if self._writer is None:
            rel = f"{compact_rel(self.version_id)}/{self.group}-{len(self.files):05d}.parquet"
            self._path = self.loc.path(rel)
            self._rel = rel
            self._writer = pq.ParquetWriter(self._path, self.schema, filesystem=self.loc.fs, compression=self.codec,
                                            compression_level=self.level)
        self._buffer.append(table)
        self._buffered += table.num_rows
        self._part_rows += table.num_rows
        self._part_source += source_bytes
        if self._buffered >= ROW_GROUP_ROWS:
            self._drain(final=False)
        if self._part_source >= self.target:
            self.close_part()

    def _drain(self, final: bool) -> None:
        assert self._writer is not None
        if not self._buffer:
            return
        merged = pa.concat_tables(self._buffer)
        self._buffer, self._buffered = [], 0
        start = 0
        while merged.num_rows - start >= ROW_GROUP_ROWS:
            self._writer.write_table(merged.slice(start, ROW_GROUP_ROWS), row_group_size=ROW_GROUP_ROWS)
            start += ROW_GROUP_ROWS
        rest = merged.slice(start)
        if final and rest.num_rows:
            self._writer.write_table(rest, row_group_size=ROW_GROUP_ROWS)
        elif rest.num_rows:
            self._buffer, self._buffered = [rest], rest.num_rows

    def close_part(self) -> None:
        if self._writer is None:
            return
        self._drain(final=True)
        self._writer.close()
        self._writer = None
        self.files.append({"file": self._rel, "rows": self._part_rows, "bytes": self.loc.size(self._path), "sha256": self.loc.sha256(self._path)})
        self._part_rows = self._part_source = 0


def compact(loc: Location, version_id: str, manifest: Mapping[str, Any], *, target_mb: float = DEFAULT_TARGET_MB,
            force: bool = False) -> dict[str, Any]:
    """Write the compact copy of one dataset version. The same copy that is already complete is left alone (``force``
    writes it again). The files first, the manifest of the copy last."""
    fmt = manifest.get("store", {}).get("format", "parquet")
    if fmt != "parquet":
        raise UsageError(f"compact copies Parquet tables; this dataset version uses table format '{fmt}'")
    if target_mb <= 0:
        raise UsageError("--target-mb must be above 0")
    target_bytes = int(target_mb * (1 << 20))
    done = complete_files(loc, version_id, manifest)
    existing = _read_manifest(loc, version_id)
    if (done is not None and not force and existing is not None and existing.get("target_bytes") == target_bytes
            and not copy_problems(loc, version_id, manifest)):  # a damaged copy, or one without hashes, is made again
        tables = existing["tables"]
        return {"status": "nothing_to_do", "dataset_version": version_id, "dir": compact_rel(version_id),
                "tables": {g: {"files": len(t["files"]), "rows": t["rows"]} for g, t in tables.items()}, "bytes": 0}
    folder = loc.path(compact_rel(version_id))
    if loc.exists(folder):
        loc.fs.delete_dir_contents(folder)  # the old manifest goes first with the rest: the copy is incomplete from here
    loc.fs.create_dir(folder, recursive=True)
    options = manifest.get("store", {}).get("format_options", {})
    tables: dict[str, Any] = {}
    total = 0
    for group, entry in sorted(manifest["files"].items()):
        recs = sorted(entry["recordings"].items())
        if not recs:
            continue
        writer: _TableWriter | None = None
        schema: pa.Schema | None = None
        for rec, f in recs:
            data = loc.read_bytes(loc.path(safe_rel(f["file"])))  # one read: the bytes that are hashed are the bytes that are copied
            if hashlib.sha256(data).hexdigest() != f["sha256"]:
                raise UsageError(f"compact: {group}, recording {rec[:12]} differs from the manifest (damaged or changed); nothing from it is "
                                 "copied. Run validate, rebuild that recording, then compact again")
            table = pq.read_table(pa.BufferReader(data))
            if schema is None:
                schema = table.schema  # column order of the files, not of the sorted manifest
                writer = _TableWriter(loc, version_id, group, schema, options, target_bytes)
            assert writer is not None
            writer.add(table if table.schema.equals(schema) else table.select(schema.names).cast(schema), int(f["bytes"]))
        assert writer is not None
        writer.close_part()
        tables[group] = {"rows": sum(f["rows"] for f in writer.files), "files": writer.files}
        total += sum(f["bytes"] for f in writer.files)
    doc = {"layout_version": LAYOUT_VERSION, "dataset_version": version_id, "target_bytes": target_bytes,
           "row_group_rows": ROW_GROUP_ROWS, "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "tables": tables}
    loc.put_small(loc.path(compact_rel(version_id), "manifest.json"), json.dumps(doc, sort_keys=True).encode("utf-8"))  # last
    return {"status": "compacted", "dataset_version": version_id, "dir": compact_rel(version_id),
            "tables": {g: {"files": len(t["files"]), "rows": t["rows"]} for g, t in tables.items()}, "bytes": total}
