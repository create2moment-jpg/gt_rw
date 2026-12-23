"""The FactStore port on a filesystem (DR-01 to DR-03): objects written once and named by their fingerprint, one
manifest per unit written last, an append-only catalog. One approach for every location; no lock, no rename of data."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from typing import Any

import pyarrow as pa

from sensor_state.core.errors import UsageError
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.store.formats import TableFormat, get_format
from sensor_state.store.link import LINK_FILE, attach, check_own_folders
from sensor_state.store.location import Location, open_location
from sensor_state.store.manifest import NAMES_DIR, UNIT_DIRS, append_catalog, catalog_ids, check_layout, put_marker

_ARROW = {"text": pa.string(), "int": pa.int64(), "real": pa.float64(), "bool": pa.bool_()}


def arrow_schema(spec: FactSpec) -> pa.Schema:
    return pa.schema([pa.field(c.name, _ARROW[c.type]) for c in spec.columns])


def _array(column_type: str, values: list[Any]) -> pa.Array:
    if column_type == "real":  # NaN and infinity are not values: they are unknown (and counted as unknown)
        values = [None if v is not None and not math.isfinite(v) else v for v in values]
    return pa.array(values, type=_ARROW[column_type])


def _layout(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """A manifest of a big dataset is written compact: it lists every recording, and indentation would triple its size."""
    big = sum(len(e.get("recordings", ())) for e in manifest.get("files", {}).values()) > 2000
    return {"separators": (",", ":")} if big else {"indent": 2}


class FsStore:
    def __init__(self, loc: Location, fmt: TableFormat, options: Any) -> None:
        self.loc, self.fmt, self.options = loc, fmt, options
        self._dirs_made = False

    def describe(self) -> dict[str, Any]:
        """What the manifest says about the store: the redacted location and the table format with its options."""
        return {"location": self.loc.redacted, "format": self.fmt.name, "format_options": dataclasses.asdict(self.options)}

    # -- objects -----------------------------------------------------------------------------------------------
    def _file(self, fp: str) -> str:
        return self.loc.path("objects", f"{fp}.{self.fmt.extension}")

    def _meta(self, fp: str) -> str:
        return self.loc.path("objects", f"{fp}.json")

    def object_info(self, fingerprint: str) -> dict[str, Any] | None:
        """The object is finished when its small file exists and the data file has the size noted in it."""
        meta = self._meta(fingerprint)
        if not self.loc.is_file(meta):
            return None
        try:
            info = json.loads(self.loc.read_bytes(meta).decode("utf-8"))
        except (OSError, ValueError):
            return None
        return info if self.loc.size(self._file(fingerprint)) == info.get("bytes") else None

    def prepare(self, spec: FactSpec, columns: Columns) -> pa.Table:
        return pa.table({c.name: _array(c.type, columns[c.name]) for c in spec.columns})

    def write(self, spec: FactSpec, fingerprint: str, recording_key: str, prepared: pa.Table,
              extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        table = prepared
        path = self._file(fingerprint)
        if not self._dirs_made:
            self.loc.fs.create_dir(self.loc.path("objects"), recursive=True)
            self._dirs_made = True
        writer = self.fmt.writer(self.loc.fs, path, arrow_schema(spec), self.options)
        try:
            writer.write(table)
        finally:
            writer.close()
        rows = table.num_rows
        info = {
            "group": spec.name,
            "recording_key": recording_key,
            "fp": fingerprint,
            "file": f"objects/{fingerprint}.{self.fmt.extension}",
            "rows": rows,
            "bytes": self.loc.size(path),
            "sha256": self.loc.sha256(path),
            "unknown_share": {n: (table.column(n).null_count / rows if rows else None) for n in table.column_names},
        }
        info.update({k: v for k, v in (extra or {}).items() if k not in info})
        self.loc.put_small(self._meta(fingerprint), json.dumps(info, sort_keys=True).encode("utf-8"))  # last
        return info

    def amend(self, fingerprint: str, extra: Mapping[str, Any]) -> dict[str, Any]:
        info = self.object_info(fingerprint)
        if info is None:
            raise ValueError("amend: the object is not finished")
        info.update({k: v for k, v in extra.items() if k not in ("group", "recording_key", "fp", "file", "rows", "bytes", "sha256", "unknown_share")})
        self.loc.put_small(self._meta(fingerprint), json.dumps(info, sort_keys=True).encode("utf-8"))
        return info

    def load(self, fingerprint: str) -> Columns:
        return self.fmt.read(self.loc.fs, self._file(fingerprint)).to_pydict()

    def old_names(self, note: str) -> dict[str, str]:
        path = self.loc.path(NAMES_DIR, f"{note}.json")
        try:
            if not self.loc.is_file(path):
                return {}
            doc = json.loads(self.loc.read_bytes(path).decode("utf-8"))
        except (OSError, ValueError):
            return {}
        return {k: v for k, v in doc.items() if isinstance(v, str)} if isinstance(doc, dict) else {}

    def note_old_names(self, note: str, names: Mapping[str, str]) -> None:
        self.loc.put_small(self.loc.path(NAMES_DIR, f"{note}.json"), json.dumps(dict(names), sort_keys=True).encode("utf-8"))

    # -- units and catalog -------------------------------------------------------------------------------------
    def catalog_has(self, kind: str, unit_id: str) -> bool:
        return check_layout(self.loc) and unit_id in catalog_ids(self.loc, kind)

    def commit(self, kind: str, unit_id: str, manifest: Mapping[str, Any], summary: Mapping[str, Any]) -> None:
        """Manifest first, then the catalog entry: only then is the unit visible. Nothing is rewritten."""
        put_marker(self.loc)
        rel = f"{UNIT_DIRS[kind]}/{unit_id}/manifest.json"
        self.loc.put_small(self.loc.path(rel), json.dumps(manifest, sort_keys=True, **_layout(manifest)).encode("utf-8"))
        append_catalog(self.loc, kind, unit_id, {"manifest": rel, **summary})


def open_store(location: str | Location, *, fmt: str, options: Any) -> FsStore:
    """The store for a build. Nothing is created before the first object is written. Of a results folder: the folder alone, so
    nothing that writes knows the base."""
    table_format = get_format(fmt)
    table_format.check(options)
    loc = location.own if isinstance(location, Location) else open_location(location)
    check_layout(loc)
    if loc.exists(loc.path(LINK_FILE)):
        check_own_folders(loc)
    return FsStore(loc, table_format, options)


def open_existing(location: str | Location, *, base: str | None = None, linked: bool = True) -> Location:
    """A store that must exist, for everything that reads. A results folder (``link.json``) is opened with its base; ``base`` wins over the
    path in that file. ``linked=False``: the folder alone (``gc``). A location that is open already is returned as it is."""
    if isinstance(location, Location):
        return location
    loc = open_location(location)
    if not loc.exists(loc.root):
        raise UsageError(f"store location '{loc.redacted}' does not exist")
    check_layout(loc)
    return attach(loc, base) if linked else loc
