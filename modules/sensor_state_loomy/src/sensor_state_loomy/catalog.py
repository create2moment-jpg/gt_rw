"""The Delta tables of one Loomy split: recordings, streams and samples, and the files of the data lake."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from sensor_state_loomy import delta
from sensor_state_loomy.paths import is_dir, is_file, listdir, resolve_link

TABLE_RE = re.compile(r"^(recording|sample|stream)_([A-Za-z0-9]+)_([0-9a-f]{64})$")
_EXT = {"PointCloudData": "pcd", "JsonData": "json"}
_FILE_COLUMN = {"AdaImage": "image", "AdaLidar": "point_cloud", "AdaRadar": "point_cloud", "AdaDYO": "annotation"}  # start of the sample type -> column with the file


class CatalogError(ValueError):
    pass


def _parse_map(text: str):
    """``OLD=NEW``: a stored path that starts with OLD is read from NEW instead (a mount of the data under another folder).
    Several pairs are separated by ``;``. Nothing is guessed: no pair, no change."""
    pairs = []
    for item in (text or "").split(";"):
        if item.strip():
            old, sep, new = item.partition("=")
            if not sep or not old.strip():
                raise CatalogError(f"path_map '{item}' is not OLD=NEW")
            pairs.append((old.strip().replace("\\", "/"), new.strip()))
    if not pairs:
        return None

    def mapped(p: Path) -> Path:
        s = p.as_posix()
        for old, new in pairs:
            if s.startswith(old):
                return Path(new + s[len(old):])
        return p

    return mapped


def _stored_path(datum: dict[str, Any]) -> Path | None:
    """The file location the catalog stores for a datum (``{"file_path": ...}``), absolute or relative; never printed."""
    try:
        loc = json.loads(datum.get("storage_location") or "")
        path = loc.get("file_path") if isinstance(loc, dict) else None
    except (TypeError, ValueError):
        return None
    return Path(path) if isinstance(path, str) and path else None


class Catalog:
    def __init__(self, data: str, split: str, name: str = "", version: int = 0, lake_dir: str = "", path_map: str = "") -> None:
        self._map = _parse_map(path_map)
        base = Path(data)
        split_root = resolve_link(base / split) if is_dir(base / split) or (base / split).exists() else base
        if not is_dir(split_root / "dataset"):
            raise CatalogError(f"no 'dataset' folder in the data folder (split '{split}')")
        dataset_dir = self._find_dataset(split_root, split, name, version)
        if dataset_dir is None:
            raise CatalogError(f"no dataset folder for usage '{split}'"
                               + (f", name '{name}'" if name else "") + (f", version {version}" if version else ""))
        self._split_root = split_root
        # Raw data: the lake of the usage folder (a plain dataset), or the lake at the root of a local mirror, where the
        # catalog stores absolute paths; ``datum_path`` prefers the location stored in the catalog.
        lakes = [*([Path(lake_dir)] if lake_dir else []), split_root / "data_lake", split_root.parent / "data_lake"]
        found = [p for p in lakes if is_dir(p)]
        self.lake = found[0] if found else lakes[0]
        self._lakes = found
        if not found:
            raise CatalogError("no data_lake folder")

        self._tables: dict[tuple[str, str, str], Path] = {}
        for name in listdir(dataset_dir):
            m = TABLE_RE.match(name)
            if m and is_dir(dataset_dir / name / "_delta_log"):
                self._tables[(m.group(1), m.group(2), m.group(3))] = dataset_dir / name
        self._rows: dict[Path, list[dict[str, Any]]] = {}
        self._times: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        self._digests: dict[tuple[str, str], dict[str, list[str]]] = {}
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

    def sample_times(self, stream: dict[str, Any]) -> np.ndarray:
        """Times (ns) of the samples of a stream, sorted. Reads and keeps only the times: image tables are big."""
        tkey = (stream["sample_type"], stream["sample_schema_hash"])
        if tkey not in self._times:
            path = self._tables.get(("sample", *tkey))
            if path is None:
                raise CatalogError(f"table sample_{tkey[0]} not found")
            groups: dict[str, list[int]] = {}
            for r in delta.read_rows(path, ["timestamp", "processor_hash"]):
                groups.setdefault(r["processor_hash"], []).append(int(r["timestamp"]))
            self._times[tkey] = {h: np.sort(np.array(t, dtype=np.int64)) for h, t in groups.items()}
        return self._times[tkey].get(stream["processor_hash"], np.array([], dtype=np.int64))

    def sample_digests(self, stream: dict[str, Any]) -> list[str]:
        """Names (without extension) of the files of a stream; [] = its samples have no file of their own. Reads and keeps only the names."""
        tkey = (stream["sample_type"], stream["sample_schema_hash"])
        column = next((c for start, c in _FILE_COLUMN.items() if tkey[0].startswith(start)), "")
        if not column:
            return []
        if tkey not in self._digests:
            path = self._tables.get(("sample", *tkey))
            if path is None:
                raise CatalogError(f"table sample_{tkey[0]} not found")
            groups: dict[str, list[str]] = {}
            for r in delta.read_rows(path, ["processor_hash", column]):
                if r[column]:
                    groups.setdefault(r["processor_hash"], []).append(str(r[column]["digest"]))
            self._digests[tkey] = groups
        return self._digests[tkey].get(stream["processor_hash"], [])

    @staticmethod
    def _find_dataset(split_root: Path, split: str, name: str, version: int) -> Path | None:
        """``dataset/<name>_<usage>_v<N>``: the given name and version, else any name and the newest version."""
        pattern = re.compile(rf"^(?P<name>.+)_{re.escape(split)}_v(?P<v>\d+)$")
        found = []
        for n in listdir(split_root / "dataset"):
            m = pattern.match(n)
            if m and (not name or m["name"] == name) and (not version or int(m["v"]) == version):
                found.append((int(m["v"]), n))
        return resolve_link(split_root / "dataset" / max(found)[1]) if found else None

    def datum_path(self, datum: dict[str, Any]) -> Path:
        ext = _EXT.get(datum.get("data_type") or "")
        if ext is None:
            raise CatalogError(f"unknown data type '{datum.get('data_type')}'")
        stored = _stored_path(datum)
        if stored is not None and self._map:
            mapped = self._map(stored)
            if is_file(mapped):
                return mapped
        if stored is not None and is_file(stored):
            return stored
        digest = str(datum["digest"])
        for lake in self._lakes or [self.lake]:
            if is_file(lake / f"{digest}.{ext}"):
                return lake / f"{digest}.{ext}"
            nested = lake.joinpath(*digest[:4], f"{digest}.{ext}")  # the offline conversion nests the lake by the first 4 characters
            if len(digest) >= 4 and is_file(nested):
                return nested
        if stored is not None:  # a relative location is read against the folders above the data
            for parent in self._split_root.parents:
                if is_file(parent / stored):
                    return parent / stored
        return self.lake / f"{datum['digest']}.{ext}"
