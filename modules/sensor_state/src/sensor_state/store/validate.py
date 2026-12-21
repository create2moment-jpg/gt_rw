"""Checks of a finished store (used by the `validate` command)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq

from sensor_state.core.errors import Problem
from sensor_state.core.spec import FactSpec
from sensor_state.store.parquet_store import MANIFEST_NAME, arrow_schema, read_manifest, sha256_file

_STATUS = {"ok", "no_sensor", "no_track", "out_of_path", "not_computed", "error"}
_FORBIDDEN_WORDS = {"lat", "lon", "lng", "latitude", "longitude", "vin", "name", "street", "city", "state", "gps", "file"}
# columns that contain `name`, `file` or `state` as a word but are not personal data
_ALLOWED_COLUMNS = {"source_class", "class", "label_kind"}


def _q(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def validate_store(root: Path, specs: Mapping[str, FactSpec]) -> tuple[list[Problem], dict[str, Any]]:
    problems: list[Problem] = []
    manifest = read_manifest(root)
    if manifest is None:
        return [Problem("UNFINISHED_STORE", "store", f"there is no {MANIFEST_NAME}: the store was never finished")], {
            "finished": False
        }
    files = manifest.get("files", {})
    con = duckdb.connect()
    checked: dict[str, int] = {}
    object_keys: set[str] | None = None
    for group, entry in files.items():
        path = root / entry["path"]
        if not path.is_file():
            problems.append(Problem("MISSING_FILE", group, "the file listed in the manifest does not exist"))
            continue
        if sha256_file(path) != entry["sha256"]:
            problems.append(Problem("HASH_MISMATCH", group, "the file differs from the manifest (changed or half written)"))
            continue
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        rows = pf.metadata.num_rows
        checked[group] = rows
        if rows != entry["rows"]:
            problems.append(Problem("ROW_COUNT", group, f"file has {rows} rows, manifest says {entry['rows']}"))
        if not entry.get("complete", True):
            problems.append(Problem("GROUP_INCOMPLETE", group, f"{len(entry.get('failed_recordings', []))} recording(s) have no rows"))
        spec = specs.get(group)
        if spec is not None and pf.schema_arrow != arrow_schema(spec):
            problems.append(Problem("SCHEMA", group, "columns or types differ from the schema of this program"))
        for n in names:
            if n not in _ALLOWED_COLUMNS and set(n.lower().split("_")) & _FORBIDDEN_WORDS:
                problems.append(Problem("PRIVACY", group, f"column '{n}' looks like personal data"))
        key = names[0]
        dup = con.execute(f"select count(*) - count(distinct {key}) from read_parquet({_q(path)})").fetchone()[0]
        if dup:
            problems.append(Problem("DUPLICATE_KEY", group, f"{dup} repeated value(s) in '{key}'"))
        status_cols = [n for n in names if n.endswith("_status")]
        for sc in status_cols:
            bad = con.execute(
                f"select count(*) from read_parquet({_q(path)}) where {sc} is null or {sc} not in "
                f"({', '.join(repr(s) for s in sorted(_STATUS))})"
            ).fetchone()[0]
            if bad:
                problems.append(Problem("STATUS", group, f"{bad} row(s) with an empty or unknown value in '{sc}'"))
        if group == "object":
            object_keys = {r[0] for r in con.execute(f"select object_key from read_parquet({_q(path)})").fetchall()}
    if object_keys is not None:
        for group, entry in files.items():
            if group == "object" or group not in checked or "object_key" not in entry.get("columns", {}):
                continue
            path = root / entry["path"]
            got = {r[0] for r in con.execute(f"select object_key from read_parquet({_q(path)})").fetchall()}
            if entry.get("complete", True) and got != object_keys:
                problems.append(Problem("OBJECT_SET", group, f"{len(object_keys ^ got)} object key(s) differ from the object table"))
    summary = {"finished": True, "tables": checked, "dataset_name": manifest["dataset_name"]}
    return problems, summary
