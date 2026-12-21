"""Checks of a finished store (used by the `validate` command)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import duckdb

from sensor_state.core.errors import Problem
from sensor_state.core.spec import FactSpec
from sensor_state.store.formats import get_format
from sensor_state.store.location import Location
from sensor_state.store.manifest import MANIFEST_NAME, entry_path, read_manifest, store_block
from sensor_state.store.store import arrow_schema

_STATUS = {"ok", "no_sensor", "no_track", "out_of_path", "not_computed", "error"}
_FORBIDDEN_WORDS = {"lat", "lon", "lng", "latitude", "longitude", "vin", "name", "street", "city", "state", "gps", "file"}
# columns that contain `name`, `file` or `state` as a word but are not personal data
_ALLOWED_COLUMNS = {"source_class", "class", "label_kind"}


def _ident(name: str) -> str:
    """A column name as an SQL identifier (the names come from files and must not change the statement)."""
    return '"' + name.replace('"', '""') + '"'


def validate_store(loc: Location, specs: Mapping[str, FactSpec]) -> tuple[list[Problem], dict[str, Any]]:
    problems: list[Problem] = []
    manifest = read_manifest(loc)
    if manifest is None:
        return [Problem("UNFINISHED_STORE", "store", f"there is no {MANIFEST_NAME}: the store was never finished")], {
            "finished": False
        }
    files = manifest.get("files", {})
    fmt = get_format(store_block(manifest).get("format", "parquet"))
    con = duckdb.connect()
    checked: dict[str, int] = {}
    object_keys: set[str] | None = None
    for group, entry in files.items():
        path = entry_path(loc, group, entry)
        if not loc.is_file(path):
            problems.append(Problem("MISSING_FILE", group, "the file listed in the manifest does not exist"))
            continue
        if loc.sha256(path) != entry["sha256"]:
            problems.append(Problem("HASH_MISMATCH", group, "the file differs from the manifest (changed or half written)"))
            continue
        tbl = fmt.read(loc.fs, path)
        con.register("t", tbl)
        names = tbl.schema.names
        rows = tbl.num_rows
        checked[group] = rows
        if rows != entry["rows"]:
            problems.append(Problem("ROW_COUNT", group, f"file has {rows} rows, manifest says {entry['rows']}"))
        if not entry.get("complete", True):
            problems.append(Problem("GROUP_INCOMPLETE", group, f"{len(entry.get('failed_recordings', []))} recording(s) have no rows"))
        spec = specs.get(group)
        if spec is not None and tbl.schema != arrow_schema(spec):
            problems.append(Problem("SCHEMA", group, "columns or types differ from the schema of this program"))
        for n in names:
            if n not in _ALLOWED_COLUMNS and set(n.lower().split("_")) & _FORBIDDEN_WORDS:
                problems.append(Problem("PRIVACY", group, f"column '{n}' looks like personal data"))
        key = _ident(names[0])
        dup = con.execute(f"select count(*) - count(distinct {key}) from t").fetchall()[0][0]
        if dup:
            problems.append(Problem("DUPLICATE_KEY", group, f"{dup} repeated value(s) in '{key}'"))
        status_cols = [n for n in names if n.endswith("_status")]
        for name in status_cols:
            sc = _ident(name)
            bad = con.execute(
                f"select count(*) from t where {sc} is null or {sc} not in "
                f"({', '.join(repr(s) for s in sorted(_STATUS))})"
            ).fetchall()[0][0]
            if bad:
                problems.append(Problem("STATUS", group, f"{bad} row(s) with an empty or unknown value in '{name}'"))
        if group == "object" and "object_key" in names:
            object_keys = {r[0] for r in con.execute("select object_key from t").fetchall()}
    if object_keys is not None:
        for group, entry in files.items():
            if group == "object" or group not in checked or "object_key" not in entry.get("columns", {}):
                continue
            other = fmt.read(loc.fs, entry_path(loc, group, entry))
            if "object_key" not in other.schema.names:
                continue
            con.register("t", other)
            got = {r[0] for r in con.execute("select object_key from t").fetchall()}
            if entry.get("complete", True) and got != object_keys:
                problems.append(Problem("OBJECT_SET", group, f"{len(object_keys ^ got)} object key(s) differ from the object table"))
    summary = {"finished": True, "tables": checked, "dataset_name": manifest["dataset_name"]}
    return problems, summary
