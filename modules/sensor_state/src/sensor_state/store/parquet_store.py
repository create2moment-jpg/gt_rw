"""Parquet implementation of the FactStore port (interface section 3)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from sensor_state.core.errors import UsageError, VersionMismatch
from sensor_state.core.spec import Columns, FactSpec

MANIFEST_NAME = "manifest.json"
SCHEMA_MAJOR = "1"
_ARROW = {"text": pa.string(), "int": pa.int64(), "real": pa.float64(), "bool": pa.bool_()}


def arrow_schema(spec: FactSpec) -> pa.Schema:
    return pa.schema([pa.field(c.name, _ARROW[c.type]) for c in spec.columns])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(root: Path) -> dict[str, Any] | None:
    """The manifest of a finished store; None if there is none (not finished, or not a store)."""
    path = root / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UsageError(f"{MANIFEST_NAME} cannot be read: {exc}") from exc
    major = str(manifest.get("schema_version", "")).split(".")[0]
    if major != SCHEMA_MAJOR:
        raise VersionMismatch(
            f"the store has schema version '{manifest.get('schema_version')}', this program reads {SCHEMA_MAJOR}.x"
        )
    return manifest


class ParquetStore:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.root = Path(path)
        self._building = self.root.with_name(self.root.name + ".building")
        self._previous = self.root.with_name(self.root.name + ".previous")

    # -- FactStore ---------------------------------------------------------------------------------------------
    def previous_manifest(self) -> dict[str, Any] | None:
        if not self.root.exists() and self._previous.exists():  # an earlier swap was interrupted: take the old one back
            os.replace(self._previous, self.root)
        return read_manifest(self.root)

    def group_file_ok(self, group: str, entry: Mapping[str, Any]) -> bool:
        path = self.root / "facts" / f"{group}.parquet"
        return path.is_file() and sha256_file(path) == entry.get("sha256")

    def begin(self) -> _Session:
        return _Session(self)


class _Session:
    def __init__(self, store: ParquetStore) -> None:
        self._store = store
        self._tmp = store._building
        if self._tmp.exists():
            shutil.rmtree(self._tmp)
        (self._tmp / "facts").mkdir(parents=True)
        self._writers: dict[str, pq.ParquetWriter] = {}
        self._rows: dict[str, int] = {}
        self._nulls: dict[str, dict[str, int]] = {}
        self._spans: dict[str, dict[str, list[int]]] = {}
        self._prev_cache: dict[str, tuple[pa.Table, dict[str, tuple[int, int]]]] = {}
        self._stats: dict[str, dict[str, Any]] = {}

    def _file(self, group: str) -> Path:
        return self._tmp / "facts" / f"{group}.parquet"

    def reuse(self, group: str) -> None:
        shutil.copy2(self._store.root / "facts" / f"{group}.parquet", self._file(group))

    def open(self, spec: FactSpec) -> None:
        if spec.name not in self._writers:
            self._writers[spec.name] = pq.ParquetWriter(self._file(spec.name), arrow_schema(spec), compression="zstd")
            self._rows[spec.name] = 0
            self._nulls[spec.name] = dict.fromkeys((c.name for c in spec.columns), 0)

    def append(self, spec: FactSpec, recording_key: str, columns: Columns) -> None:
        self.open(spec)
        table = pa.table({c.name: pa.array(columns[c.name], type=_ARROW[c.type]) for c in spec.columns})
        self._writers[spec.name].write_table(table)
        self._spans.setdefault(spec.name, {})[recording_key] = [self._rows[spec.name], table.num_rows]
        self._rows[spec.name] += table.num_rows
        for name in table.column_names:
            self._nulls[spec.name][name] += table.column(name).null_count

    def read_previous(self, group: str, recording_key: str) -> Columns | None:
        if group not in self._prev_cache:
            manifest = read_manifest(self._store.root) or {}
            spans = manifest.get("files", {}).get(group, {}).get("spans", {})
            table = pq.read_table(self._store.root / "facts" / f"{group}.parquet")
            self._prev_cache[group] = (table, {k: (v[0], v[1]) for k, v in spans.items()})
        table, spans = self._prev_cache[group]
        span = spans.get(recording_key)
        return None if span is None else table.slice(*span).to_pydict()

    def stats(self) -> dict[str, dict[str, Any]]:
        for group, writer in self._writers.items():
            writer.close()
            rows = self._rows[group]
            self._stats[group] = {
                "rows": rows,
                "spans": self._spans.get(group, {}),
                "sha256": sha256_file(self._file(group)),
                "unknown_share": {c: (n / rows if rows else None) for c, n in self._nulls[group].items()},
            }
        self._writers.clear()
        return self._stats

    def commit(self, manifest: Mapping[str, Any]) -> None:
        root = self._store.root
        if root.exists():  # keep what other parts of the store hold (runs, answers) in later versions
            for entry in root.iterdir():
                if entry.name not in {"facts", MANIFEST_NAME}:
                    dest = self._tmp / entry.name
                    shutil.copytree(entry, dest) if entry.is_dir() else shutil.copy2(entry, dest)
        tmp_manifest = self._tmp / (MANIFEST_NAME + ".partial")
        tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_manifest, self._tmp / MANIFEST_NAME)  # the manifest comes last
        previous = self._store._previous
        if previous.exists():
            shutil.rmtree(previous)
        if root.exists():
            os.replace(root, previous)
        os.replace(self._tmp, root)
        if previous.exists():
            shutil.rmtree(previous)

    def abort(self) -> None:
        for writer in self._writers.values():
            with contextlib.suppress(Exception):
                writer.close()
        self._writers.clear()
        shutil.rmtree(self._tmp, ignore_errors=True)
