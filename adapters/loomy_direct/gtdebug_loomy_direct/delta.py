"""Delta Lake log replay (reader protocol 1): the active parquet files of a table, then its rows.

Replays ``_delta_log/<version>.json`` commits in order (``add`` / ``remove`` actions; ``metaData`` for the
partition columns). Checkpoint parquet files are not needed while every JSON commit is present (they are here);
if the log starts at a checkpoint (JSON 0 missing) :class:`DeltaError` is raised. Deletion vectors / column mapping
(reader protocol >= 2) are refused.
"""
from __future__ import annotations

import itertools
import json
import os
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

from . import parquet
from .paths import is_dir, listdir, read_bytes


class DeltaError(ValueError):
    pass


@dataclass
class DeltaTable:
    root: str
    version: int
    files: list[dict] = field(default_factory=list)  # add actions (path, partitionValues, size)
    partition_columns: list[str] = field(default_factory=list)
    schema: dict | None = None


def load_log(root: str) -> DeltaTable:
    log = os.path.join(root, "_delta_log")
    if not is_dir(log):
        raise DeltaError(f"{root}: no _delta_log (not a Delta table)")
    commits = sorted(int(n[:-5]) for n in listdir(log) if n.endswith(".json") and n[:-5].isdigit())
    if not commits or commits[0] != 0:
        raise DeltaError(f"{root}: log does not start at version 0 (checkpoint-only logs are not supported)")
    for a, b in itertools.pairwise(commits):
        if b != a + 1:
            raise DeltaError(f"{root}: missing commit between {a} and {b}")
    active: dict[str, dict] = {}
    table = DeltaTable(root=root, version=commits[-1])
    for v in commits:
        text = read_bytes(os.path.join(log, f"{v:020d}.json")).decode("utf-8")
        for line in text.splitlines():
            if not line.strip():
                continue
            act = json.loads(line)
            if "protocol" in act and int(act["protocol"].get("minReaderVersion", 1)) > 1:
                raise DeltaError(f"{root}: reader protocol {act['protocol']['minReaderVersion']} not supported")
            if "metaData" in act:
                md = act["metaData"]
                table.partition_columns = list(md.get("partitionColumns") or [])
                table.schema = json.loads(md["schemaString"]) if md.get("schemaString") else None
            elif "add" in act:
                a = act["add"]
                if a.get("deletionVector"):
                    raise DeltaError(f"{root}: deletion vectors not supported")
                active[a["path"]] = a
            elif "remove" in act:
                active.pop(act["remove"]["path"], None)
    table.files = [active[k] for k in sorted(active)]
    return table


def _partition_value(raw: str | None, col: str, schema: dict | None) -> Any:
    if raw is None:
        return None
    typ = None
    for f in (schema or {}).get("fields", []):
        if f["name"] == col:
            typ = f["type"]
    if typ in ("long", "integer", "short", "byte"):
        return int(raw)
    if typ in ("double", "float"):
        return float(raw)
    if typ == "boolean":
        return raw.lower() == "true"
    return raw


def read_rows(root: str, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """Rows of the table's active files; partition columns are filled from the add actions."""
    t = load_log(root)
    rows: list[dict[str, Any]] = []
    for a in t.files:
        path = os.path.join(root, *urllib.parse.unquote(a["path"]).split("/"))
        file_cols = None if columns is None else [c for c in columns if c not in t.partition_columns]
        part_rows = parquet.read_table(path, file_cols)
        pv = a.get("partitionValues") or {}
        for r in part_rows:
            for col in t.partition_columns:
                if col not in r or r[col] is None:
                    r[col] = _partition_value(pv.get(col), col, t.schema)
            r["_file"] = a["path"]
        rows.extend(part_rows)
    return rows
