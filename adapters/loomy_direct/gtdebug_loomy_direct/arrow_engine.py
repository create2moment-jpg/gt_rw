"""Library engines for Parquet and Delta (decision 0003 §7, step U1): pyarrow and deltalake.

These are the libraries the reference's own Loomy stack uses. They replace the hand-written decoders where they are
installed, and keep exactly the stdlib reader's output contract so callers do not change:

- rows are ``dict``s of top-level columns, with nested STRUCT -> ``dict``, LIST -> ``list`` and MAP -> ``dict``;
- values stay *physical*: timestamps, dates and times are integers in the file's unit, and INT96 is nanoseconds
  since the epoch;
- UTF8/STRING, ENUM and JSON columns are ``str``; other BYTE_ARRAY / FIXED_LEN_BYTE_ARRAY columns are ``bytes``.

Parquet is decoded from bytes obtained through ``paths.read_bytes``, so the pluggable IO layer (including the W24
disk cache) still sees every read. deltalake is used only for Delta tables whose log needs features the stdlib log
replay does not implement (deletion vectors, reader protocol > 1, checkpoint-only logs). Those reads go straight to
the table files and bypass the IO layer; this is logged.

Engine choice: ``$GTDEBUG_PARQUET_ENGINE`` = ``auto`` (default: library if importable), ``arrow`` (require it) or
``stdlib`` (force the hand-written reader, for comparison and fallback).
"""
from __future__ import annotations

import importlib.util
import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pyarrow as pa

log = logging.getLogger(__name__)
ENGINE_ENV = "GTDEBUG_PARQUET_ENGINE"
# Optional: the stdlib readers are the fallback. Imported lazily inside the functions below.
HAVE_ARROW = importlib.util.find_spec("pyarrow") is not None
HAVE_DELTALAKE = importlib.util.find_spec("deltalake") is not None


class ArrowReadError(ValueError):
    """pyarrow could not read the file (the caller turns this into its own error type)."""


def engine() -> str:
    """``"arrow"`` or ``"stdlib"``, from ``$GTDEBUG_PARQUET_ENGINE`` and what is installed."""
    want = os.environ.get(ENGINE_ENV, "auto").strip().lower() or "auto"
    if want not in ("auto", "arrow", "stdlib"):
        raise ValueError(f"${ENGINE_ENV} must be auto, arrow or stdlib, not {want!r}")
    if want == "stdlib":
        return "stdlib"
    if not HAVE_ARROW:
        if want == "arrow":
            raise ImportError(f"${ENGINE_ENV}=arrow but pyarrow is not installed (uv sync)")
        return "stdlib"
    return "arrow"


def delta_library_available() -> bool:
    return HAVE_DELTALAKE and engine() == "arrow"


# ---------------------------------------------------------------- type mapping to the stdlib contract

def _physical(t: pa.DataType) -> pa.DataType:
    """The Arrow type whose Python values equal the stdlib reader's (temporal -> integers, recursively)."""
    import pyarrow as pa
    if pa.types.is_timestamp(t) or pa.types.is_date64(t) or pa.types.is_time64(t) or pa.types.is_duration(t):
        return pa.int64()
    if pa.types.is_date32(t) or pa.types.is_time32(t):
        return pa.int32()
    if pa.types.is_struct(t):
        return pa.struct([pa.field(f.name, _physical(f.type), f.nullable) for f in t])
    if pa.types.is_large_list(t):
        return pa.large_list(pa.field(t.value_field.name, _physical(t.value_type), t.value_field.nullable))
    if pa.types.is_list(t):
        return pa.list_(pa.field(t.value_field.name, _physical(t.value_type), t.value_field.nullable))
    if pa.types.is_map(t):
        return pa.map_(_physical(t.key_type), _physical(t.item_type))
    if pa.types.is_dictionary(t):
        return _physical(t.value_type)
    return t


def _has_map(t: pa.DataType) -> bool:
    import pyarrow as pa
    if pa.types.is_map(t):
        return True
    if pa.types.is_struct(t):
        return any(_has_map(f.type) for f in t)
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return _has_map(t.value_type)
    return False


def _fix_maps(t: pa.DataType, v: Any) -> Any:
    """pyarrow returns MAP values as lists of (key, value) tuples; the stdlib contract is a dict."""
    import pyarrow as pa

    if v is None:
        return None
    if pa.types.is_map(t):
        return {_fix_maps(t.key_type, k): _fix_maps(t.item_type, x) for k, x in v}
    if pa.types.is_struct(t):
        return {f.name: _fix_maps(f.type, v.get(f.name)) for f in t}
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return [_fix_maps(t.value_type, x) for x in v]
    return v


def table_to_rows(table: pa.Table) -> list[dict[str, Any]]:
    import pyarrow as pa
    target = pa.schema([pa.field(f.name, _physical(f.type), f.nullable) for f in table.schema])
    if target != table.schema:
        table = table.cast(target)
    rows = table.to_pylist()
    map_cols = [f for f in table.schema if _has_map(f.type)]
    for r in rows:
        for f in map_cols:
            r[f.name] = _fix_maps(f.type, r[f.name])
    return rows


# ---------------------------------------------------------------- readers

def read_parquet_bytes(buf: bytes, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """Rows of one Parquet file given its bytes. Unknown column names are ignored, as in the stdlib reader."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        names = pq.ParquetFile(pa.BufferReader(buf)).schema_arrow.names
        cols = None if columns is None else [c for c in names if c in set(columns)]
        # INT96 keeps nanoseconds (the stdlib reader's unit); plain values, no dictionary-encoded Arrow arrays.
        table = pq.read_table(pa.BufferReader(buf), columns=cols, coerce_int96_timestamp_unit="ns")
    except (pa.ArrowException, OSError, ValueError) as exc:
        raise ArrowReadError(str(exc)) from exc
    return table_to_rows(table)


def read_delta_table(root: str, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """Rows of a Delta table through deltalake (deletion vectors, checkpoints, newer protocols).

    The stdlib path adds ``_file`` (the add-action path) to each row. deltalake does not expose it per row after
    deletion vectors are applied, so it is ``None`` here.
    """
    log.warning("delta table %s needs deltalake (features beyond the stdlib log replay); "
                "these reads bypass the workbench IO layer and its disk cache", root)
    import deltalake

    dt = deltalake.DeltaTable(root)
    names = [f.name for f in dt.schema().fields]
    cols = None if columns is None else [c for c in names if c in set(columns)]
    rows = table_to_rows(dt.to_pyarrow_table(columns=cols, engine="datafusion"))  # pyarrow engine is deprecated
    for r in rows:
        r["_file"] = None
    return rows
