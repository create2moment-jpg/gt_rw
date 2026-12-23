"""Checks of a finished dataset version (used by the `validate` command): every file listed in the manifest."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import duckdb
import pyarrow as pa

from sensor_state.core.errors import Problem
from sensor_state.core.levels import levels
from sensor_state.core.spec import FactSpec
from sensor_state.store.compact import copy_problems
from sensor_state.store.duckdb_compat import connect
from sensor_state.store.formats import get_format
from sensor_state.store.location import Location
from sensor_state.store.manifest import home, read_unit, safe_rel
from sensor_state.store.store import arrow_schema

_STATUS = {"ok", "no_sensor", "no_track", "out_of_path", "not_computed", "error"}
_FORBIDDEN_WORDS = {"lat", "lon", "lng", "latitude", "longitude", "vin", "name", "street", "city", "state", "gps", "file"}
# columns that contain `name`, `file` or `state` as a word but are not personal data
_ALLOWED_COLUMNS = {"source_class", "class", "label_kind"}


def _ident(name: str) -> str:
    """A column name as an SQL identifier (the names come from files and must not change the statement)."""
    return '"' + name.replace('"', '""') + '"'


def _part_problems(con: duckdb.DuckDBPyConnection, tbl: pa.Table, row_key: tuple[str, ...], parents: set[Any] | None,
                   where: str) -> list[Problem]:
    """A table with several rows per object (DR-34), one file at a time because these are the biggest tables: the key columns are never
    empty, no row twice, and every key is a row of the parent table (``parents``; None: that table is not there to compare)."""
    lost = [c for c in row_key if c not in tbl.schema.names]
    if lost:
        return [Problem("SCHEMA", where, f"key column(s) missing: {', '.join(lost)}")]
    out: list[Problem] = []
    if any(tbl.column(c).null_count for c in row_key):
        out.append(Problem("EMPTY_KEY", where, f"row(s) without a value in {', '.join(row_key)}"))
    con.register("p", tbl.select(list(row_key)))
    listed = ", ".join(_ident(c) for c in row_key)
    dup = con.execute(f"select count(*) - (select count(*) from (select distinct {listed} from p)) from p").fetchall()[0][0]
    con.unregister("p")
    if dup:
        out.append(Problem("DUPLICATE_KEY", where, f"{dup} repeated row(s) for {', '.join(row_key)}"))
    if parents is not None:
        strange = set(tbl.column(row_key[0]).unique().to_pylist()) - parents
        if strange:
            out.append(Problem("ROW_SET", where, f"{len(strange)} key(s) are not in the table of the parent level"))
    return out


def validate_store(loc: Location, specs: Mapping[str, FactSpec], version: str | None = None
                   ) -> tuple[list[Problem], dict[str, Any]]:
    problems: list[Problem] = []
    unit = read_unit(loc, "dataset", version)
    if unit is None:
        return [Problem("UNFINISHED_STORE", "store", "there is no finished dataset version in the catalog")], {"finished": False}
    version_id, manifest = unit
    fmt = get_format(manifest.get("store", {}).get("format", "parquet"))
    con = connect()
    checked: dict[str, int] = {}
    keys_of: dict[str, set[Any]] = {}
    key_columns: dict[str, str] = {}
    spines = {e.get("level"): (g, e.get("complete", True)) for g, e in manifest["files"].items() if e.get("spine")}
    for group, entry in sorted(manifest["files"].items(), key=lambda x: not x[1].get("spine")):  # spines first: others are compared with them
        level = levels().get(entry.get("level", ""))
        many = level if level is not None and level.within else None
        parent, parent_complete = spines.get(many.parent, ("", False)) if many is not None else ("", False)
        rows_seen = 0
        parts: list[pa.Table] = []
        spec = specs.get(group)
        for rec, f in sorted(entry["recordings"].items()):
            where = f"{group}, recording {rec[:12]}"
            path = home(loc, manifest).path(safe_rel(f["file"]))
            if not loc.is_file(path):
                problems.append(Problem("MISSING_FILE", where, "the file listed in the manifest does not exist"))
                continue
            if loc.sha256(path) != f["sha256"]:
                problems.append(Problem("HASH_MISMATCH", where, "the file differs from the manifest (changed or half written)"))
                continue
            tbl = fmt.read(loc.fs, path)
            if tbl.num_rows != f["rows"]:
                problems.append(Problem("ROW_COUNT", where, f"file has {tbl.num_rows} rows, manifest says {f['rows']}"))
            if spec is not None and tbl.schema != arrow_schema(spec):
                problems.append(Problem("SCHEMA", where, "columns or types differ from the schema of this program"))
            rows_seen += tbl.num_rows
            if many is not None:
                problems += _part_problems(con, tbl, many.row_key, keys_of.get(parent) if parent_complete else None, where)
                tbl = tbl.schema.empty_table()  # only the columns are needed below; a slice would keep the whole file in memory
            parts.append(tbl)
        if not entry.get("complete", True):
            problems.append(Problem("GROUP_INCOMPLETE", group, f"{len(entry.get('failed_recordings', []))} recording(s) have no rows"))
        if not parts:
            checked[group] = 0
            continue
        tbl = pa.concat_tables(parts, promote_options="default")
        con.register("t", tbl)
        names = tbl.schema.names
        checked[group] = rows_seen
        for n in names:
            if n not in _ALLOWED_COLUMNS and set(n.lower().split("_")) & _FORBIDDEN_WORDS:
                problems.append(Problem("PRIVACY", group, f"column '{n}' looks like personal data"))
        key = entry.get("key") or names[0]
        key_columns[group] = key
        if key in names and many is None:
            dup = con.execute(f"select count(*) - count(distinct {_ident(key)}) from t").fetchall()[0][0]
            if dup:
                problems.append(Problem("DUPLICATE_KEY", group, f"{dup} repeated value(s) in '{key}'"))
            keys_of[group] = {r[0] for r in con.execute(f"select {_ident(key)} from t").fetchall()}
        for name in (n for n in names if n.endswith("_status")):
            sc = _ident(name)
            bad = con.execute(
                f"select count(*) from t where {sc} is null or {sc} not in ({', '.join(repr(s) for s in sorted(_STATUS))})"
            ).fetchall()[0][0]
            if bad:
                problems.append(Problem("STATUS", group, f"{bad} row(s) with an empty or unknown value in '{name}'"))
    for group, entry in manifest["files"].items():  # a group on a level has the rows of that level, no others
        level = entry.get("level")
        spine = next((g for g, e in manifest["files"].items() if e.get("level") == level and e.get("spine")), None)
        if spine is None or group == spine or not entry.get("complete", True) or group not in keys_of or spine not in keys_of:
            continue
        if keys_of[group] != keys_of[spine]:
            problems.append(Problem("ROW_SET", group, f"{len(keys_of[group] ^ keys_of[spine])} key(s) differ from the rows of '{spine}'"))
    owner = " (on the base, by its owner: a results folder never changes it)" if loc.links else ""
    problems += [Problem(code, where, text + owner) for code, where, text in copy_problems(loc, version_id, manifest)]
    summary = {"finished": True, "dataset_version": version_id, "tables": checked, "dataset_name": manifest["dataset_name"]}
    return problems, summary
