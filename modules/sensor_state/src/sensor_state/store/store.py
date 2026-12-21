"""The FactStore port on a filesystem: location + commit strategy + table format, chosen by config."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import secrets
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa

from sensor_state.core.errors import UsageError
from sensor_state.core.spec import Columns, FactSpec
from sensor_state.store.commit import CommitStrategy, Work, choose
from sensor_state.store.formats import TableFormat, TableWriter, get_format
from sensor_state.store.location import Location, open_location
from sensor_state.store.manifest import entry_path, entry_rel, read_manifest, store_block

_ARROW = {"text": pa.string(), "int": pa.int64(), "real": pa.float64(), "bool": pa.bool_()}


def arrow_schema(spec: FactSpec) -> pa.Schema:
    return pa.schema([pa.field(c.name, _ARROW[c.type]) for c in spec.columns])


def new_build_id() -> str:
    """Sorts by time (microseconds); the random tail keeps two builds of the same instant apart."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + secrets.token_hex(3)


def _array(column_type: str, values: list[Any]) -> pa.Array:
    if column_type == "real":  # NaN and infinity are not values: they are unknown (and counted as unknown)
        values = [None if v is not None and not math.isfinite(v) else v for v in values]
    return pa.array(values, type=_ARROW[column_type])


class FsStore:
    def __init__(self, loc: Location, strategy: CommitStrategy, fmt: TableFormat, options: Any,
                 lock_timeout_s: float = 3600.0) -> None:
        self.loc, self.strategy, self.fmt, self.options = loc, strategy, fmt, options
        self.lock_timeout_s = lock_timeout_s
        self._previous_format = fmt.name

    # -- lock: two builds into one store must not delete each other's work ------------------------------------
    @property
    def _lock(self) -> str:
        return self.loc.root + ".lock"

    def acquire_lock(self, build_id: str) -> str | None:
        """Take the lock; returns a note when a stale lock (older than ``lock_timeout_s``) was taken over."""
        note = None
        if self.loc.exists(self._lock):
            try:
                started = float(json.loads(self.loc.read_bytes(self._lock)).get("started_s", 0.0))
            except (OSError, ValueError, AttributeError):
                started = 0.0
            age = time.time() - started
            if age < self.lock_timeout_s:
                raise UsageError(
                    f"another build is writing into this store (lock {self._lock.rsplit('/', 1)[-1]}, started "
                    f"{int(age)} s ago). Wait for it, or remove the lock file if that build is gone "
                    f"(it is taken over after store.lock_timeout_s = {int(self.lock_timeout_s)} s)"
                )
            note = f"the lock of an earlier build ({int(age)} s old) was taken over"
        parent = self._lock.rsplit("/", 1)[0]
        self.loc.fs.create_dir(parent, recursive=True)
        self.loc.write_bytes(self._lock, json.dumps({"build_id": build_id, "started_s": time.time()}).encode())
        return note

    def release_lock(self) -> None:
        with contextlib.suppress(Exception):
            if self.loc.exists(self._lock):
                self.loc.fs.delete_file(self._lock)

    def describe(self) -> dict[str, Any]:
        """What the manifest says about the store: the redacted location, the commit strategy, the format."""
        return {"location": self.loc.redacted, "commit": self.strategy.name, "format": self.fmt.name,
                "format_options": dataclasses.asdict(self.options)}

    # -- FactStore ---------------------------------------------------------------------------------------------
    def previous_manifest(self) -> dict[str, Any] | None:
        manifest = read_manifest(self.strategy.view(self.loc))  # reading only: nothing is restored or written here
        self._previous_format = store_block(manifest or {}).get("format", "parquet")
        return manifest

    def group_file_ok(self, group: str, entry: Mapping[str, Any]) -> bool:
        if self._previous_format != self.fmt.name:
            return False  # another format: every table is written again
        loc = self.strategy.view(self.loc)
        path = entry_path(loc, group, dict(entry))
        return loc.is_file(path) and loc.sha256(path) == entry.get("sha256")

    def repair(self) -> None:
        """Put back an interrupted swap (writes: only for a build that does nothing else, under the lock)."""
        self.acquire_lock("repair")
        try:
            self.strategy.recover(self.loc)
        finally:
            self.release_lock()

    def begin(self) -> _Session:
        build_id = new_build_id()
        note = self.acquire_lock(build_id)
        try:
            session = _Session(self, build_id)
        except BaseException:
            self.release_lock()
            raise
        session.notes = [("STALE_LOCK", note)] if note else []
        return session


class _Session:
    def __init__(self, store: FsStore, build_id: str) -> None:
        self._s = store
        self._loc = store.loc
        self.build_id = build_id
        self.notes: list[tuple[str, str]] = []
        store.strategy.recover(store.loc)  # an interrupted swap is put back before anything is read or written
        self._previous = read_manifest(self._loc)
        self._prev_fmt = get_format(store_block(self._previous or {}).get("format", "parquet"))
        self._work: Work = store.strategy.begin(self._loc, self.build_id)
        self._writers: dict[str, TableWriter] = {}
        self._rows: dict[str, int] = {}
        self._nulls: dict[str, dict[str, int]] = {}
        self._spans: dict[str, dict[str, list[int]]] = {}
        self._prev_cache: dict[str, tuple[pa.Table, dict[str, tuple[int, int]]]] = {}
        self._stats: dict[str, dict[str, Any]] = {}

    def _rel(self, group: str) -> str:
        return f"{self._work.rel}facts/{group}.{self._s.fmt.extension}"

    def _file(self, group: str) -> str:
        return f"{self._work.physical}/facts/{group}.{self._s.fmt.extension}"

    def reuse(self, group: str) -> str:
        entry = ((self._previous or {}).get("files") or {})[group]
        return self._s.strategy.reuse(self._loc, self._work, group, entry_rel(group, entry), self._s.fmt.extension)

    def open(self, spec: FactSpec) -> None:
        if spec.name not in self._writers:
            self._writers[spec.name] = self._s.fmt.writer(self._loc.fs, self._file(spec.name), arrow_schema(spec),
                                                         self._s.options)
            self._rows[spec.name] = 0
            self._nulls[spec.name] = dict.fromkeys((c.name for c in spec.columns), 0)

    def prepare(self, spec: FactSpec, columns: Columns) -> pa.Table:
        return pa.table({c.name: _array(c.type, columns[c.name]) for c in spec.columns})

    def append(self, spec: FactSpec, recording_key: str, table: pa.Table) -> None:
        self.open(spec)
        self._writers[spec.name].write(table)
        self._spans.setdefault(spec.name, {})[recording_key] = [self._rows[spec.name], table.num_rows]
        self._rows[spec.name] += table.num_rows
        for name in table.column_names:
            self._nulls[spec.name][name] += table.column(name).null_count

    def read_previous(self, group: str, recording_key: str) -> Columns | None:
        if group not in self._prev_cache:
            entry = ((self._previous or {}).get("files") or {}).get(group, {})
            table = self._prev_fmt.read(self._loc.fs, entry_path(self._loc, group, entry))
            self._prev_cache[group] = (table, {k: (v[0], v[1]) for k, v in entry.get("spans", {}).items()})
        table, spans = self._prev_cache[group]
        span = spans.get(recording_key)
        return None if span is None else table.slice(*span).to_pydict()

    def stats(self) -> dict[str, dict[str, Any]]:
        for group, writer in self._writers.items():
            writer.close()
            rows = self._rows[group]
            self._stats[group] = {
                "path": self._rel(group),
                "rows": rows,
                "spans": self._spans.get(group, {}),
                "sha256": self._loc.sha256(self._file(group)),
                "unknown_share": {c: (n / rows if rows else None) for c, n in self._nulls[group].items()},
            }
        self._writers.clear()
        return self._stats

    def commit(self, manifest: Mapping[str, Any]) -> None:
        try:
            self._s.strategy.commit(self._loc, self._work, dict(manifest), self._previous)
        finally:
            self._s.release_lock()

    def abort(self) -> None:
        for writer in self._writers.values():
            with contextlib.suppress(Exception):
                writer.close()
        self._writers.clear()
        self._s.strategy.abort(self._loc, self._work)
        self._s.release_lock()


def open_store(location: str, *, commit: str, fmt: str, keep_builds: int, options: Any,
               lock_timeout_s: float = 3600.0) -> FsStore:
    """The store for a build. Nothing is created before ``begin``."""
    if keep_builds < 0:
        raise UsageError("store.keep_builds must be 0 or more")
    table_format = get_format(fmt)
    table_format.check(options)
    loc = open_location(location)
    return FsStore(loc, choose(commit, loc, keep_builds), table_format, options, lock_timeout_s)


def open_existing(location: str) -> Location:
    """A store that must exist (for ``list`` and ``validate``)."""
    loc = open_location(location)
    if not loc.exists(loc.root):
        raise UsageError(f"store location '{loc.redacted}' does not exist")
    return loc
