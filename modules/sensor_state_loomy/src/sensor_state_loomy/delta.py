"""Delta Lake tables read with pyarrow only: the transaction log (last checkpoint, then the JSON commits after it).

Supported: reader protocol 1, single-file checkpoints, partition columns. Anything else is refused with a clear message.
Adapted in idea from the workspace's ``gtdebug_loomy_direct.delta``.
"""

from __future__ import annotations

import io
import json
import urllib.parse
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from sensor_state_loomy.paths import is_file, listdir, read_bytes


class DeltaError(ValueError):
    pass


def _check_protocol(p: dict[str, Any] | None) -> None:
    if p and int(p.get("minReaderVersion", 1)) > 1:
        raise DeltaError(f"Delta reader protocol {p['minReaderVersion']} is not supported")


def active_files(root: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, str]]:
    """The files of the newest table version: add actions, partition column names, partition column types."""
    log = root / "_delta_log"
    names = listdir(log)
    commits = sorted(int(n[:-5]) for n in names if n.endswith(".json") and n[:-5].isdigit())
    if not commits:
        raise DeltaError("table has no commits")
    active: dict[str, dict[str, Any]] = {}
    partitions: list[str] = []
    types: dict[str, str] = {}
    after: int | None = None  # the checkpoint's version when one is used

    def meta(md: dict[str, Any]) -> None:
        nonlocal partitions, types
        partitions = list(md.get("partitionColumns") or [])
        schema = json.loads(md["schemaString"]) if md.get("schemaString") else {}
        types = {f["name"]: f["type"] for f in schema.get("fields", []) if isinstance(f.get("type"), str)}

    if "_last_checkpoint" in names:
        info = json.loads(read_bytes(log / "_last_checkpoint"))
        version = int(info["version"])
        ck = log / f"{version:020d}.checkpoint.parquet"
        if info.get("parts"):
            raise DeltaError("multi-part checkpoints are not supported")
        if is_file(ck):
            table = pq.read_table(pa.BufferReader(read_bytes(ck)))
            for action in table.column("protocol").to_pylist() if "protocol" in table.column_names else []:
                _check_protocol(action)
            for md in table.column("metaData").to_pylist() if "metaData" in table.column_names else []:
                if md:
                    meta(md)
            for a in table.column("add").to_pylist():
                if a:
                    a["partitionValues"] = dict(a.get("partitionValues") or [])
                    active[a["path"]] = a
            after = version
    if after is None and commits[0] != 0:
        raise DeltaError("the log does not start at version 0 and there is no usable checkpoint")
    wanted = [v for v in commits if after is None or v > after]
    if wanted and wanted != list(range(wanted[0], wanted[0] + len(wanted))):
        raise DeltaError("the log has a gap between commits")
    for v in wanted:
        for line in read_bytes(log / f"{v:020d}.json").decode("utf-8").splitlines():
            if not line.strip():
                continue
            act = json.loads(line)
            if "protocol" in act:
                _check_protocol(act["protocol"])
            elif "metaData" in act:
                meta(act["metaData"])
            elif "add" in act:
                if act["add"].get("deletionVector"):
                    raise DeltaError("deletion vectors are not supported")
                active[act["add"]["path"]] = act["add"]
            elif "remove" in act:
                active.pop(act["remove"]["path"], None)
    return [active[k] for k in sorted(active)], partitions, types


def read_rows(root: Path, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """All rows of the table as dicts (only ``columns`` when given). Partition columns are filled from the add actions."""
    files, partitions, types = active_files(root)
    rows: list[dict[str, Any]] = []
    for a in files:
        path = root.joinpath(*urllib.parse.unquote(a["path"]).split("/"))
        table = pq.read_table(io.BytesIO(read_bytes(path)), columns=columns)
        # timestamp columns (creation times) are not needed and would need a time zone database to convert
        table = table.select([n for n, t in zip(table.column_names, table.schema.types, strict=True) if not pa.types.is_timestamp(t)])
        part = a.get("partitionValues") or {}
        for r in table.to_pylist(maps_as_pydicts="lossy"):
            for col in partitions if columns is None else [c for c in partitions if c in columns]:
                if r.get(col) is None:
                    raw = part.get(col)
                    r[col] = int(raw) if raw is not None and types.get(col) in {"long", "integer", "short"} else raw
            rows.append(r)
    return rows
