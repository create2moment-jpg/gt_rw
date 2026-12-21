"""The Delta tables of one Loomy split: recordings, streams and samples, and the files of the data lake."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from sensor_state_loomy import delta
from sensor_state_loomy.paths import is_dir, listdir, resolve_link

TABLE_RE = re.compile(r"^(recording|sample|stream)_([A-Za-z0-9]+)_([0-9a-f]{64})$")
_EXT = {"PointCloudData": "pcd", "JsonData": "json"}


class CatalogError(ValueError):
    pass


class Catalog:
    def __init__(self, data: str, split: str) -> None:
        base = Path(data)
        split_root = resolve_link(base / split) if is_dir(base / split) or (base / split).exists() else base
        if not is_dir(split_root / "dataset"):
            raise CatalogError(f"no 'dataset' folder in the data folder (split '{split}')")
        dataset_dir = next(
            (resolve_link(split_root / "dataset" / n) for n in listdir(split_root / "dataset") if n.endswith(f"_{split}_v1")),
            None,
        )
        if dataset_dir is None:
            raise CatalogError(f"no dataset folder for split '{split}'")
        self.lake = split_root / "data_lake"
        if not is_dir(self.lake):
            raise CatalogError("no data_lake folder")
        self._tables: dict[tuple[str, str, str], Path] = {}
        for name in listdir(dataset_dir):
            m = TABLE_RE.match(name)
            if m and is_dir(dataset_dir / name / "_delta_log"):
                self._tables[(m.group(1), m.group(2), m.group(3))] = dataset_dir / name
        self._rows: dict[Path, list[dict[str, Any]]] = {}
        self._samples: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}

    def fingerprint(self) -> str:
        """Identifies the content of the tables read: the files of the newest version of each table."""
        digest = hashlib.sha256()
        for key in sorted(self._tables):
            files, _, _ = delta.active_files(self._tables[key])
            digest.update(f"{key}|{[(f['path'], f.get('size'), f.get('modificationTime')) for f in files]}\n".encode())
        return digest.hexdigest()

    def _read(self, key: tuple[str, str, str]) -> list[dict[str, Any]]:
        path = self._tables.get(key)
        if path is None:
            raise CatalogError(f"table {key[0]}_{key[1]} not found")
        if path not in self._rows:
            self._rows[path] = delta.read_rows(path)
        return self._rows[path]

    def recordings(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key in sorted(self._tables):
            if key[0] == "recording":
                rows.extend(self._read(key))
        return sorted(rows, key=lambda r: (r.get("start_timestamp") or 0, r.get("split_hash") or ""))

    def stream(self, recording: dict[str, Any], name: str) -> dict[str, Any] | None:
        info = (recording.get("streams_info") or {}).get(name)
        if not info:
            return None
        key = ("stream", info["stream_type"], info["schema_hash"])
        rows = [r for r in self._read(key) if r["processor_hash"] == info["processor_hash"]]
        return rows[0] if rows else None

    def samples(self, stream: dict[str, Any]) -> list[dict[str, Any]]:
        """Samples of a stream sorted by time (rows of the table with the stream's processor hash)."""
        tkey = (stream["sample_type"], stream["sample_schema_hash"])
        if tkey not in self._samples:
            groups: dict[str, list[dict[str, Any]]] = {}
            for r in self._read(("sample", *tkey)):
                groups.setdefault(r["processor_hash"], []).append(r)
            for rows in groups.values():
                rows.sort(key=lambda r: int(r["timestamp"]))
            self._samples[tkey] = groups
        return self._samples[tkey].get(stream["processor_hash"], [])

    def datum_path(self, datum: dict[str, Any]) -> Path:
        ext = _EXT.get(datum.get("data_type") or "")
        if ext is None:
            raise CatalogError(f"unknown data type '{datum.get('data_type')}'")
        return self.lake / f"{datum['digest']}.{ext}"
