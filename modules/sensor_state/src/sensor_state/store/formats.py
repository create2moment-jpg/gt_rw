"""Table formats: how one fact table is written to and read from a filesystem. Parquet is built in.

A format is registered under a name (``[store] format = "..."``); its options come from the config section
``[store.<name>]``, described by a dataclass. A plug-in (for example Delta) adds itself with :func:`register_format`
and may bring its own library; the core never imports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from sensor_state.core.errors import UsageError


class TableWriter(Protocol):
    def write(self, table: pa.Table) -> None: ...

    def close(self) -> None: ...


class TableFormat(Protocol):
    name: str
    extension: str
    options: type

    def check(self, options: Any) -> None:
        """Raise UsageError when the options cannot work."""

    def writer(self, fs: pafs.FileSystem, path: str, schema: pa.Schema, options: Any) -> TableWriter: ...

    def read(self, fs: pafs.FileSystem, path: str) -> pa.Table: ...


@dataclass(frozen=True)
class ParquetOptions:
    compression: str = "zstd"
    compression_level: int = 3
    row_group_rows: int = 131072


class _ParquetWriter:
    def __init__(self, inner: pq.ParquetWriter, row_group_rows: int) -> None:
        self._inner, self._rows = inner, row_group_rows

    def write(self, table: pa.Table) -> None:
        self._inner.write_table(table, row_group_size=self._rows)

    def close(self) -> None:
        self._inner.close()


def _codec_available(name: str) -> bool:
    try:
        return pa.Codec.is_available(name)
    except ValueError:
        return False


class ParquetFormat:
    name = "parquet"
    extension = "parquet"
    options = ParquetOptions

    def check(self, options: ParquetOptions) -> None:
        if options.compression.lower() != "none" and not _codec_available(options.compression):
            raise UsageError(f"store.parquet.compression: '{options.compression}' is not available in this pyarrow")
        if options.row_group_rows < 1:
            raise UsageError("store.parquet.row_group_rows must be at least 1")

    def writer(self, fs: pafs.FileSystem, path: str, schema: pa.Schema, options: ParquetOptions) -> _ParquetWriter:
        codec = options.compression.lower()
        level = None if codec in ("none", "snappy", "lz4") else options.compression_level
        inner = pq.ParquetWriter(path, schema, filesystem=fs, compression=codec, compression_level=level)
        return _ParquetWriter(inner, options.row_group_rows)

    def read(self, fs: pafs.FileSystem, path: str) -> pa.Table:
        return pq.read_table(path, filesystem=fs)


_FORMATS: dict[str, TableFormat] = {}


def register_format(fmt: TableFormat) -> None:
    _FORMATS[fmt.name] = fmt


def known_formats() -> list[str]:
    return sorted(_FORMATS)


def get_format(name: str) -> TableFormat:
    if name not in _FORMATS:
        raise UsageError(f"unknown table format '{name}' (store.format); known formats: {', '.join(known_formats())}")
    return _FORMATS[name]


def option_sections() -> dict[str, type]:
    """Config section (``store.<format>``) -> dataclass of its options, for the config loader."""
    return {f"store.{n}": f.options for n, f in _FORMATS.items()}


register_format(ParquetFormat())
