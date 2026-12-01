"""DuckDB + Parquet implementation of the evidence stores and of the read-only QueryEngine (W32 item 2).

It implements the same interface as ``SQLiteEvidenceStore`` / ``ReadOnlySQLQueryEngine`` in stores.py, which picks
the implementation (``stores.open_writer`` / ``stores.open_query_engine``). Extraction, matching, evaluation,
enrichment and analysis are unchanged.

Layout (one directory per dataset version, next to manifest.json and cohorts/):

    <evidence_dir>/<dataset_version>/parquet/
        _catalog.json                          committed snapshot: tables, columns, partitions -> files, views
        .lock                                  writer lock (one materialiser per dataset version at a time)
        <table>/<partition>/part-*.parquet     zstd Parquet files

Partitions follow the materialisation stages, so a stage rewrites only its own files:
  scene_state, frame_state, object_state, track_state     one partition (the dataset stage)
  prediction, model_frame                                 one partition per model (pred:<model>)
  match, evaluation_record, fp_forensics, fp_signature    one partition per (model, match config) (eval: / sig:)
  model, match_config, stage_cache, provenance            one small partition, rewritten on change

Writes: a stage writes new files, then replaces ``_catalog.json`` atomically (write, fsync, rename). A crash leaves
either the old or the new stage, the same guarantee as the SQLite transaction. Files that the catalog no longer lists
(replaced stages, crashed writers) are deleted by the next writer. A reader that loses that race re-reads the catalog
and retries once.

Reads: DuckDB, in memory, one database per dataset version, cached per catalog version and registered with the RAM
registry. Each table is a view over its Parquet files, plus the schema views (pred_as_object, gt_eval).
Read-only enforcement for user SQL (four independent layers, like the SQLite engine):
1. the same text check (one statement, first keyword SELECT or WITH, bounded length);
2. DuckDB's own parser must see exactly one statement of type SELECT;
3. the database is in memory and only holds views over the Parquet files; file access outside the dataset's parquet
   directory, extension loading and configuration changes are switched off (``enable_external_access = false``,
   ``allowed_directories``, ``lock_configuration = true``), so nothing on disk can be written;
4. a timer interrupts statements that run past the timeout, and at most ``limit`` rows are fetched.
SQLite compatibility: integer division of integers, NULLs first in ascending order, comparison results as 0/1.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import re
import secrets
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from decimal import Decimal
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .domain import EvidenceError, MatchConfig, QueryRejected, QueryResult, canonical_json
from .schema import DatasetSchema
from .stores import DEFAULT_LIMIT, DEFAULT_TIMEOUT_S, MAX_LIMIT, MAX_TIMEOUT_S, check_read_only_sql, utcnow

PARQUET_DIR = "parquet"
CATALOG = "_catalog.json"
FORMAT = "gtdebug.evidence.parquet"
FORMAT_VERSION = 1
LOCK_TIMEOUT_S = 60.0
ROW_GROUP_ROWS = 128 * 1024
FILE_ROWS = 1_000_000              # rows per Parquet file (larger partitions are split)
MEMORY_ENV = "GTWB_EVIDENCE_DUCKDB_MEMORY_MB"

# Partition columns per table (tables not listed have one partition).
PART_COLUMNS: dict[str, tuple[str, ...]] = {
    "prediction": ("model_id",), "model_frame": ("model_id",),
    "match": ("model_id", "match_config_id"), "evaluation_record": ("model_id", "match_config_id"),
    "fp_forensics": ("model_id", "match_config_id"), "fp_signature": ("model_id", "match_config_id"),
}
_ARROW = {"INTEGER": pa.int64(), "REAL": pa.float64(), "TEXT": pa.string()}
_DUCK = {"INTEGER": "BIGINT", "REAL": "DOUBLE", "TEXT": "VARCHAR"}
_FROM_DUCK = {"BIGINT": "INTEGER", "INTEGER": "INTEGER", "SMALLINT": "INTEGER", "TINYINT": "INTEGER",
              "HUGEINT": "INTEGER", "BOOLEAN": "INTEGER", "DOUBLE": "REAL", "FLOAT": "REAL", "VARCHAR": "TEXT"}


def catalog_path(root: str) -> str:
    return os.path.join(root, CATALOG)


def parquet_root(dataset_dir: str) -> str:
    return os.path.join(dataset_dir, PARQUET_DIR)


def read_catalog(root: str) -> dict | None:
    """The committed catalog of a parquet store, or None when there is none yet."""
    p = catalog_path(root)
    try:
        with open(p, encoding="utf-8") as f:
            cat = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise EvidenceError(f"unreadable evidence catalog {p}: {e}") from e
    if not isinstance(cat, dict) or cat.get("format") != FORMAT:
        raise EvidenceError(f"{p} is not an evidence parquet catalog")
    if int(cat.get("format_version") or 0) > FORMAT_VERSION:
        raise EvidenceError(f"{p} has format version {cat.get('format_version')}; this workbench reads "
                            f"<= {FORMAT_VERSION} (update the workspace or re-materialise)")
    return cat


def _new_catalog() -> dict:
    return {"format": FORMAT, "format_version": FORMAT_VERSION, "generation": 0, "updated": None,
            "tables": {}, "views": []}


def _write_catalog(root: str, cat: dict) -> None:
    p = catalog_path(root)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cat, f, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    if sys.platform != "win32":          # make the rename durable (Linux); Windows has no directory fsync
        with contextlib.suppress(OSError):
            fd = os.open(root, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def catalog_files(cat: dict, table: str | None = None) -> list[str]:
    """Relative paths (POSIX) of the files of one table, or of every table, in scan order."""
    out = []
    for name, ent in cat.get("tables", {}).items():
        if table is None or name == table:
            for part in ent.get("partitions", {}).values():
                out.extend(part.get("files", []))
    return out


def _abs(root: str, rel: str) -> str:
    return os.path.join(root, *rel.split("/"))


def _posix(path: str) -> str:
    return os.path.abspath(path).replace("\\", "/")


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _ident(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def _part_dir(values: dict) -> str:
    """Directory of a partition: a short readable prefix of the model id plus a hash of all partition values.
    Kept short on purpose (Windows path length); the catalog, not the path, says what a file holds."""
    if not values:
        return "all"
    key = json.dumps([str(v) for v in values.values()])
    head = re.sub(r"[^A-Za-z0-9._-]", "_", str(next(iter(values.values()))))[:16]
    return f"{head}-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:10]}"


def memory_limit_mb() -> int:
    """DuckDB buffer budget per database: $GTWB_EVIDENCE_DUCKDB_MEMORY_MB, else 25 % of RAM within [512, 8192] MB.
    DuckDB spills larger joins and sorts to a temp directory instead of failing."""
    env = os.environ.get(MEMORY_ENV, "").strip()
    if env:
        with contextlib.suppress(ValueError):
            return max(64, int(float(env)))
    total = None
    with contextlib.suppress(Exception):
        from ..resources.registry import system_memory
        m = system_memory()
        total = (m or {}).get("total_bytes")
    total = total or 8 * 2 ** 30
    return int(min(8192, max(512, total * 0.25 / 2 ** 20)))


def _configure(con: duckdb.DuckDBPyConnection) -> None:
    """Settings shared by the writer and the reader: SQLite semantics where they differ, bounded memory."""
    spill = os.path.join(tempfile.gettempdir(), "gtwb_duckdb_spill")
    for stmt in ("SET GLOBAL default_null_order = 'nulls_first_on_asc_last_on_desc'",   # SQLite: NULL is the smallest
                 "SET GLOBAL integer_division = true",                                   # SQLite: 7 / 2 = 3
                 f"SET memory_limit = '{memory_limit_mb()}MB'",
                 f"SET temp_directory = {_sql_str(_posix(spill))}",
                 "SET autoinstall_known_extensions = false",
                 "SET autoload_known_extensions = false"):
        con.execute(stmt)


def _cell_writer(typ: str):
    """Python value -> the value SQLite would store in a column of this declared type (stores._sql_value + affinity)."""
    if typ == "INTEGER":
        def to_int(v):
            if v is None:
                return None
            if isinstance(v, bool):
                return int(v)
            if isinstance(v, int):
                return v
            if isinstance(v, float):
                if v != v:
                    return None
                if v.is_integer():
                    return int(v)
                raise EvidenceError(f"non-integer value {v!r} for an INTEGER column")
            if isinstance(v, str):
                return int(v)
            return int(v)
        return to_int
    if typ == "REAL":
        def to_float(v):
            if v is None:
                return None
            f = float(v)
            return None if f != f else f
        return to_float

    def to_text(v):
        if v is None or isinstance(v, str):
            return v
        if isinstance(v, (dict, list)):
            return json.dumps(v, separators=(",", ":"))
        if isinstance(v, bool):
            return str(int(v))
        if isinstance(v, float) and v != v:
            return None
        return str(v)
    return to_text


def _json_cell(v: Any) -> Any:
    """DuckDB value -> the JSON value the SQLite engine returns for the same query."""
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return None if (v != v or math.isinf(v)) else v
    if isinstance(v, Decimal):
        f = float(v)
        return None if (f != f or math.isinf(f)) else f
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v).hex()
    if isinstance(v, (list, tuple)):
        return [_json_cell(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _json_cell(x) for k, x in v.items()}
    return str(v)


class _WriterLock:
    """Exclusive, bounded-wait lock on ``parquet/.lock`` (fcntl on Linux, msvcrt on Windows)."""

    def __init__(self, path: str):
        self.path = path
        self.fd: int | None = None

    def acquire(self, timeout_s: float) -> None:
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.fd = fd
                return
            except OSError:
                if time.monotonic() > deadline:
                    os.close(fd)
                    raise EvidenceError(f"evidence store {os.path.dirname(self.path)} is being written by another "
                                        f"process (waited {timeout_s:g} s)") from None
                time.sleep(0.1)

    def release(self) -> None:
        fd, self.fd = self.fd, None
        if fd is None:
            return
        with contextlib.suppress(OSError):
            if sys.platform == "win32":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ---------------------------------------------------------------- writer


class ParquetEvidenceStore:
    """Implements the store protocols of domain.py (same methods as SQLiteEvidenceStore) on Parquet files.

    Every mutating call inside ``stage()`` changes a pending copy of the catalog; the stage commits by replacing the
    catalog file. Calls outside a stage commit on their own (like SQLite's autocommit). Reads made by the
    materialiser (keys, objects by frame, ...) run on DuckDB over the pending catalog, so they see the stage's own
    writes, as in a SQLite transaction."""

    kind = "duckdb"

    def __init__(self, dataset_dir: str, schema: DatasetSchema):
        self.dataset_dir = dataset_dir
        self.root = parquet_root(dataset_dir)
        self.path = self.root
        self.schema = schema
        os.makedirs(self.root, exist_ok=True)
        self._lock = _WriterLock(os.path.join(self.root, ".lock"))
        self._lock.acquire(LOCK_TIMEOUT_S)
        try:
            self._cat = read_catalog(self.root) or _new_catalog()
            self._con = duckdb.connect(":memory:")
            _configure(self._con)
        except BaseException:
            self._lock.release()
            raise
        self._pending: dict | None = None
        self._txn_files: list[str] = []
        self._version = 0
        self._views_version = -1
        self._seq = 0
        self._columns: dict[str, list[str]] = {}
        self._types: dict[str, list[str]] = {}
        self._gc()

    def close(self) -> None:
        if self._pending is not None:
            self._rollback()
        with contextlib.suppress(Exception):
            self._con.close()
        self._lock.release()

    # ---- catalog state and transactions
    def _state(self) -> dict:
        return self._pending if self._pending is not None else self._cat

    def _begin(self) -> None:
        if self._pending is not None:
            raise EvidenceError("nested evidence store transaction")
        self._pending = copy.deepcopy(self._cat)
        self._txn_files = []

    def _commit(self) -> None:
        pend, self._pending = self._pending, None
        if pend is not None and pend != self._cat:
            pend["generation"] = int(self._cat.get("generation") or 0) + 1
            pend["updated"] = utcnow()
            _write_catalog(self.root, pend)
            self._cat = pend
        self._txn_files = []
        self._version += 1
        self._gc()

    def _rollback(self) -> None:
        self._pending = None
        for rel in self._txn_files:
            with contextlib.suppress(OSError):
                os.remove(_abs(self.root, rel))
        self._txn_files = []
        self._version += 1

    @contextlib.contextmanager
    def _auto(self):
        if self._pending is not None:
            yield
            return
        self._begin()
        try:
            yield
        except BaseException:
            self._rollback()
            raise
        self._commit()

    def stage(self):
        return _Txn(self)

    def _gc(self) -> None:
        """Delete Parquet files no catalog lists (replaced stages, crashed writers). Only the lock holder runs this.
        Files still open by a reader (Windows) stay until the next run."""
        keep = set(catalog_files(self._cat)) | set(self._txn_files)
        if self._pending is not None:
            keep |= set(catalog_files(self._pending))
        for dirpath, dirnames, filenames in os.walk(self.root, topdown=False):
            for fn in filenames:
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, self.root).replace("\\", "/")
                stale_tmp = fn.startswith(CATALOG + ".tmp")
                if (fn.endswith(".parquet") and rel not in keep) or stale_tmp:
                    with contextlib.suppress(OSError):
                        os.remove(full)
            if dirpath != self.root and not dirnames:
                with contextlib.suppress(OSError):
                    os.rmdir(dirpath)        # only succeeds when empty

    # ---- schema
    def ensure_schema(self) -> None:
        with self._auto():
            st = self._state()
            for t in self.schema.tables():
                if t.kind != "table":
                    continue
                cols = [[c.name, c.type] for c in t.columns]
                ent = st["tables"].get(t.name)
                if ent is None:
                    st["tables"][t.name] = {"columns": cols, "partitions": {}}
                elif [c[0] for c in ent["columns"]] != [c[0] for c in cols]:
                    raise EvidenceError(f"existing table {t.name} has columns {[c[0] for c in ent['columns']]}, "
                                        f"expected {[c[0] for c in cols]} (schema changed: re-materialise with "
                                        "--force or a new dataset version)")
                self._columns[t.name] = [c[0] for c in cols]
                self._types[t.name] = [c[1] for c in cols]
            if not st.get("views"):
                st["views"] = self.schema.view_ddl()
            self._version += 1

    # ---- low-level row operations (all inside _auto)
    def _insert(self, table: str, rows: Iterable[dict]) -> int:
        cols = self._columns[table]
        keys = PART_COLUMNS.get(table, ())
        groups: dict[str, tuple[dict, list[dict]]] = {}
        n = 0
        for r in rows:
            values = {k: r.get(k) for k in keys}
            pk = json.dumps([values[k] for k in keys])
            groups.setdefault(pk, (values, []))[1].append(r)
            n += 1
        if not n:
            return 0
        conv = [_cell_writer(t) for t in self._types[table]]
        schema = pa.schema([(c, _ARROW[t]) for c, t in zip(cols, self._types[table], strict=True)])
        with self._auto():
            st = self._state()
            parts = st["tables"][table]["partitions"]
            for pk, (values, rs) in groups.items():
                ent = parts.setdefault(pk, {"values": values, "files": [], "rows": 0})
                for i in range(0, len(rs), FILE_ROWS):
                    chunk = rs[i:i + FILE_ROWS]
                    arrays = [pa.array([cv(r.get(c)) for r in chunk], type=_ARROW[t])
                              for c, t, cv in zip(cols, self._types[table], conv, strict=True)]
                    ent["files"].append(self._write_file(table, values, pa.Table.from_arrays(arrays, schema=schema)))
                    ent["rows"] += len(chunk)
            self._version += 1
        return n

    def _write_file(self, table: str, values: dict, tbl: pa.Table) -> str:
        self._seq += 1
        gen = int(self._cat.get("generation") or 0) + 1
        rel = f"{table}/{_part_dir(values)}/part-{gen:06d}-{self._seq:05d}-{secrets.token_hex(4)}.parquet"
        path = _abs(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._txn_files.append(rel)
        pq.write_table(tbl, path, compression="zstd", row_group_size=ROW_GROUP_ROWS)
        return rel

    def _drop(self, table: str, **match) -> None:
        with self._auto():
            parts = self._state()["tables"].get(table, {}).get("partitions", {})
            for pk in [pk for pk, ent in parts.items()
                       if all(ent.get("values", {}).get(k) == v for k, v in match.items())]:
                del parts[pk]
            self._version += 1

    def _rewrite(self, table: str, keep) -> list[dict]:
        """Rewrite a small table: rows for which keep(row) is true stay (in order). Returns the kept rows."""
        rows = [r for r in self.select_dicts(f"SELECT * FROM {_ident(table)}") if keep(r)]
        with self._auto():
            self._drop(table)
            self._insert(table, rows)
        return rows

    def _upsert(self, table: str, key: str, row: dict) -> None:
        """INSERT OR REPLACE on a small table: the old row with the same key goes, the new one is appended."""
        with self._auto():
            self._rewrite(table, lambda r: r[key] != row[key])
            self._insert(table, [row])

    # ---- reads (DuckDB over the pending catalog)
    def _ensure_views(self) -> None:
        if self._views_version == self._version:
            return
        st = self._state()
        for name, ent in st["tables"].items():
            cols = ent["columns"]
            files = catalog_files(st, name)
            if files:
                src = "read_parquet([" + ", ".join(_sql_str(_posix(_abs(self.root, f))) for f in files) + "], hive_partitioning = false)"
                sel = ", ".join(_ident(c) for c, _t in cols)
                self._con.execute(f"CREATE OR REPLACE VIEW {_ident(name)} AS SELECT {sel} FROM {src}")
            else:
                sel = ", ".join(f"CAST(NULL AS {_DUCK[t]}) AS {_ident(c)}" for c, t in cols)
                self._con.execute(f"CREATE OR REPLACE VIEW {_ident(name)} AS SELECT {sel} WHERE false")
        self._views_version = self._version

    def select(self, sql: str, params: Sequence[Any] = ()) -> list[tuple]:
        """Internal SQL for the materialiser (manifest, keys); not for user input."""
        self._ensure_views()
        return [tuple(r) for r in self._con.execute(sql, list(params)).fetchall()]

    def select_dicts(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        self._ensure_views()
        cur = self._con.execute(sql, list(params))
        names = [d[0] for d in cur.description or []]
        return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    # ---- stage cache
    def stage_fingerprints(self) -> dict[str, str]:
        if "stage_cache" not in self._state()["tables"]:
            return {}
        try:
            return {r[0]: r[1] for r in self.select("SELECT stage, fingerprint FROM stage_cache")}
        except duckdb.Error:
            return {}

    def record_stage(self, stage: str, kind: str, fp: str, rows: int, details: dict | None = None) -> None:
        self._upsert("stage_cache", "stage", {"stage": stage, "kind": kind, "fingerprint": fp, "computed_at": utcnow(),
                                              "rows": rows, "details_json": canonical_json(details or {})})

    def drop_stage(self, stage: str) -> None:
        self._rewrite("stage_cache", lambda r: r["stage"] != stage)

    # ---- SensorStateStore / ObjectStateStore (dataset stage)
    def replace_dataset(self, state: dict[str, list[dict]]) -> dict[str, int]:
        with self._auto():
            for t in ("scene_state", "frame_state", "object_state", "track_state"):
                self._drop(t)
            return {"scene_state": self.write_scene_state(state["scene_state"]),
                    "frame_state": self.write_frame_state(state["frame_state"]),
                    "object_state": self.write_object_state(state["object_state"]),
                    "track_state": self.write_track_state(state["track_state"])}

    def write_scene_state(self, rows: list[dict]) -> int:
        return self._insert("scene_state", rows)

    def write_frame_state(self, rows: list[dict]) -> int:
        return self._insert("frame_state", rows)

    def write_object_state(self, rows: list[dict]) -> int:
        return self._insert("object_state", rows)

    def write_track_state(self, rows: list[dict]) -> int:
        return self._insert("track_state", rows)

    def frame_hashes(self) -> dict[tuple[str, int], str]:
        return {(r[0], r[1]): r[2] for r in self.select("SELECT seq_id, frame_index, scene_hash FROM frame_state")}

    def object_keys(self) -> dict[tuple[str, int, int], int]:
        return {(r[0], r[1], r[2]): r[3] for r in self.select("SELECT seq_id, frame_index, gt_id, obj_key FROM object_state")}

    def objects_by_frame(self) -> dict[tuple[str, int], list[dict]]:
        out: dict[tuple[str, int], list[dict]] = {}
        for d in self.select_dicts("SELECT * FROM object_state ORDER BY seq_id, frame_index, gt_id"):
            out.setdefault((d["seq_id"], d["frame_index"]), []).append(d)
        return out

    def frames(self) -> dict[tuple[str, int], dict]:
        return {(d["seq_id"], d["frame_index"]): d for d in self.select_dicts("SELECT * FROM frame_state")}

    def next_key(self, table: str, key: str) -> int:
        v = self.select(f"SELECT MAX({_ident(key)}) FROM {_ident(table)}")[0][0]
        return (v or 0) + 1

    # ---- PredictionStore
    def write_model(self, row: dict) -> None:
        self._upsert("model", "model_id", row)

    def delete_model_outputs(self, model_id: str) -> None:
        with self._auto():
            for t in ("fp_signature", "fp_forensics", "evaluation_record", "match", "prediction", "model_frame"):
                self._drop(t, model_id=model_id)
            self._rewrite("stage_cache", lambda r: not str(r["stage"]).startswith((f"eval:{model_id}:", f"sig:{model_id}:")))

    def replace_predictions(self, model_id: str, rows: list[dict], frames: list[dict]) -> int:
        with self._auto():
            self.delete_model_outputs(model_id)
            self._insert("model_frame", frames)
            return self._insert("prediction", rows)

    def prediction_keys(self, model_id: str) -> dict[tuple[str, int, int], int]:
        return {(r[0], r[1], r[2]): r[3] for r in self.select(
            "SELECT seq_id, frame_index, det_id, pred_key FROM prediction WHERE model_id = ?", (model_id,))}

    def predictions_by_frame(self, model_id: str) -> dict[tuple[str, int], list[dict]]:
        out: dict[tuple[str, int], list[dict]] = {}
        for d in self.select_dicts("SELECT * FROM prediction WHERE model_id = ? ORDER BY seq_id, frame_index, det_id",
                                   (model_id,)):
            out.setdefault((d["seq_id"], d["frame_index"]), []).append(d)
        return out

    def model_frames(self, model_id: str) -> list[tuple[str, int]]:
        return [(r[0], r[1]) for r in self.select(
            "SELECT seq_id, frame_index FROM model_frame WHERE model_id = ? ORDER BY seq_id, frame_index", (model_id,))]

    # ---- EvaluationStore
    def write_match_config(self, cfg: MatchConfig) -> None:
        vals = (cfg.id, cfg.strategy, cfg.dist_thr_m, cfg.score_thr, int(cfg.class_aware), cfg.matcher_version,
                canonical_json(cfg.to_dict()))
        self._upsert("match_config", "match_config_id", dict(zip(self._columns["match_config"], vals, strict=True)))

    def delete_evaluation(self, model_id: str, match_config_id: str) -> None:
        with self._auto():
            for t in ("fp_forensics", "evaluation_record", "match"):
                self._drop(t, model_id=model_id, match_config_id=match_config_id)

    def replace_evaluation(self, model_id: str, match_config_id: str, matches: list[dict],
                           records: list[dict], forensics: list[dict]) -> dict[str, int]:
        with self._auto():
            self.delete_evaluation(model_id, match_config_id)
            return {"match": self._insert("match", matches), "evaluation_record": self._insert("evaluation_record", records),
                    "fp_forensics": self._insert("fp_forensics", forensics)}

    # ---- FP signatures
    def delete_signatures(self, model_id: str, match_config_id: str) -> None:
        with self._auto():
            self._drop("fp_signature", model_id=model_id, match_config_id=match_config_id)
            self.drop_stage(f"sig:{model_id}:{match_config_id}")

    def replace_signatures(self, model_id: str, match_config_id: str, rows: list[dict]) -> dict[str, int]:
        with self._auto():
            self._drop("fp_signature", model_id=model_id, match_config_id=match_config_id)
            return {"fp_signature": self._insert("fp_signature", rows)}

    def fp_records(self, model_id: str, match_config_id: str) -> list[dict]:
        return self.select_dicts(
            "SELECT eval_key, pred_key, det_id, seq_id, frame_index, score FROM evaluation_record "
            "WHERE model_id = ? AND match_config_id = ? AND status = 'FP' ORDER BY seq_id, frame_index, det_id",
            (model_id, match_config_id))

    # ---- provenance and bookkeeping
    def write_provenance(self, manifest: dict) -> None:
        with self._auto():
            self._drop("provenance")
            self._insert("provenance", [{"key": k, "value_json": canonical_json(v)} for k, v in sorted(manifest.items())])

    def table_counts(self) -> dict[str, int]:
        st = self._state()["tables"]
        return {t.name: sum(p.get("rows", 0) for p in st.get(t.name, {}).get("partitions", {}).values())
                for t in self.schema.tables() if t.kind == "table"}

    def storage_info(self) -> dict:
        return {"engine": "duckdb+parquet", "dir": PARQUET_DIR, "catalog": CATALOG, "format_version": FORMAT_VERSION,
                "duckdb_version": duckdb.__version__, "pyarrow_version": pa.__version__}


class _Txn:
    def __init__(self, store: ParquetEvidenceStore):
        self.store = store

    def __enter__(self):
        self.store._begin()
        return self

    def __exit__(self, et, ev, tb):
        if et:
            self.store._rollback()
        else:
            self.store._commit()
        return False


def iter_table_rows(root: str, table: str, batch_rows: int = 50_000) -> Iterator[list[dict]]:
    """Rows of one table of a committed parquet store, in scan order (used to migrate a store to SQLite)."""
    cat = read_catalog(root)
    if cat is None or table not in cat["tables"]:
        return
    cols = [c for c, _t in cat["tables"][table]["columns"]]
    for rel in catalog_files(cat, table):
        f = pq.ParquetFile(_abs(root, rel))
        try:
            for b in f.iter_batches(batch_size=batch_rows, columns=cols):
                yield b.to_pylist()
        finally:
            f.close()


def table_columns(root: str) -> dict[str, list[str]]:
    cat = read_catalog(root) or _new_catalog()
    return {t: [c for c, _t in ent["columns"]] for t, ent in cat["tables"].items()}


# ---------------------------------------------------------------- read-only query engine


class _MissingFile(Exception):
    pass


class _Database:
    """One in-memory DuckDB database with views over a catalog version (shared by the queries; one cursor each)."""

    def __init__(self, root: str, cat: dict):
        self.root = root
        self.catalog = cat
        con = duckdb.connect(":memory:")
        try:
            _configure(con)
            for name, ent in cat["tables"].items():
                cols = ent["columns"]
                files = catalog_files(cat, name)
                if files:
                    src = "read_parquet([" + ", ".join(_sql_str(_posix(_abs(root, f))) for f in files) + "], hive_partitioning = false)"
                    con.execute(f"CREATE VIEW {_ident(name)} AS SELECT {', '.join(_ident(c) for c, _t in cols)} FROM {src}")
                else:
                    con.execute(f"CREATE TABLE {_ident(name)} ("
                                + ", ".join(f"{_ident(c)} {_DUCK[t]}" for c, t in cols) + ")")
            for ddl in cat.get("views") or []:
                con.execute(ddl)
            allowed = _posix(root).rstrip("/") + "/"
            con.execute(f"SET allowed_directories = [{_sql_str(allowed)}]")
            con.execute("SET enable_external_access = false")
            con.execute("SET lock_configuration = true")
        except BaseException:
            con.close()
            raise
        self.con = con
        self.lock = threading.Lock()

    def cursor(self) -> duckdb.DuckDBPyConnection:
        with self.lock:
            return self.con.cursor()

    def cost(self) -> int:
        try:
            cur = self.cursor()
            try:
                v = cur.execute("SELECT COALESCE(SUM(memory_usage_bytes), 0) FROM duckdb_memory()").fetchone()
            finally:
                cur.close()
            return int(v[0] if v else 0) + (1 << 20)
        except Exception:
            return 8 << 20


_DB_LOCK = threading.RLock()
_DBS: dict[str, tuple[tuple, _Database]] = {}
_DB_CACHE: Any = None
MAX_DATABASES = 8


def _registered_cache():
    global _DB_CACHE
    if _DB_CACHE is None:
        try:
            from ..resources.registry import MappingCache
            _DB_CACHE = MappingCache("evidence.duckdb", _DBS, max_items=MAX_DATABASES,
                                     sizer=lambda v: v[1].cost(), lock=_DB_LOCK)
        except Exception:
            _DB_CACHE = False
    return _DB_CACHE or None


def _catalog_signature(root: str) -> tuple | None:
    try:
        st = os.stat(catalog_path(root))
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _database(root: str, refresh: bool = False) -> _Database:
    sig = _catalog_signature(root)
    if sig is None:
        raise EvidenceError(f"no evidence store at {root}")
    cache = _registered_cache()
    with _DB_LOCK:
        hit = _DBS.get(root)
        if hit and hit[0] == sig and not refresh:
            if cache:
                cache.touch(True)
            return hit[1]
    cat = read_catalog(root)
    if cat is None:
        raise EvidenceError(f"no evidence store at {root}")
    db = _Database(root, cat)
    with _DB_LOCK:
        _DBS.pop(root, None)
        _DBS[root] = (sig, db)
    if cache:
        cache.touch(False)
        cache.added(root)
    return db


def drop_cached(root: str) -> None:
    with _DB_LOCK:
        _DBS.pop(root, None)


_COLUMN_RE = re.compile(r'Referenced column "?([^"\s]+)"? not found')
_TABLE_RE = re.compile(r"Table with name (\S+) does not exist")


def _error_message(e: Exception) -> str:
    """DuckDB error text; missing columns and tables in SQLite's wording (analysis.py relies on "no such column")."""
    msg = str(e)
    m = _COLUMN_RE.search(msg)
    if m:
        return f"no such column: {m.group(1)}"
    m = _TABLE_RE.search(msg)
    if m:
        return f"no such table: {m.group(1)}"
    return msg


class DuckDBQueryEngine:
    """QueryEngine over one dataset's parquet store, read-only. Thread-safe: one cursor per call."""

    kind = "duckdb"

    def __init__(self, path: str, default_limit: int = DEFAULT_LIMIT, default_timeout_s: float = DEFAULT_TIMEOUT_S,
                 max_limit: int = MAX_LIMIT):
        root = path if os.path.basename(os.path.normpath(path)) == PARQUET_DIR else parquet_root(path)
        if not os.path.isfile(catalog_path(root)):
            raise EvidenceError(f"no evidence store at {root}")
        self.root = root
        self.path = root
        self.default_limit = default_limit
        self.default_timeout_s = default_timeout_s
        self.max_limit = max_limit

    def execute(self, sql: str, params: Sequence[Any] = (), limit: int | None = None,
                timeout_s: float | None = None) -> QueryResult:
        body = check_read_only_sql(sql)
        limit = self.default_limit if limit is None else int(limit)
        if not 1 <= limit <= self.max_limit:
            raise QueryRejected(f"limit must be in [1, {self.max_limit}]")
        timeout_s = self.default_timeout_s if timeout_s is None else float(timeout_s)
        if not 0 < timeout_s <= MAX_TIMEOUT_S:
            raise QueryRejected(f"timeout_s must be in (0, {MAX_TIMEOUT_S}]")
        t0 = time.perf_counter()
        try:
            cols, rows = self._run(_database(self.root), body, params, limit, timeout_s)
        except _MissingFile:
            # a writer replaced files between our catalog read and the scan: once more on the new catalog
            cols, rows = self._run(_database(self.root, refresh=True), body, params, limit, timeout_s, retry=False)
        truncated = len(rows) > limit
        rows = rows[:limit]
        return QueryResult(cols, [[_json_cell(v) for v in r] for r in rows], truncated,
                           (time.perf_counter() - t0) * 1000.0, limit)

    @staticmethod
    def _run(db: _Database, body: str, params: Sequence[Any], limit: int, timeout_s: float,
             retry: bool = True) -> tuple[list[str], list]:
        cur = db.cursor()
        timer = None
        try:
            try:
                stmts = cur.extract_statements(body)
            except duckdb.Error as e:
                raise EvidenceError(f"SQL error: {_error_message(e)}") from e
            if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
                raise QueryRejected("only one SELECT / WITH statement is allowed (read-only evidence store)")
            timer = threading.Timer(timeout_s, cur.interrupt)
            timer.daemon = True
            timer.start()
            try:
                res = cur.execute(body, list(params))
                cols = [d[0] for d in (res.description or [])]
                rows = res.fetchmany(limit + 1)
            except duckdb.InterruptException:
                raise QueryRejected(f"query exceeded the timeout of {timeout_s:g} s", {"timeout_s": timeout_s}) from None
            except duckdb.PermissionException as e:
                raise QueryRejected(f"not allowed (read-only evidence store): {e}") from e
            except duckdb.IOException as e:
                if retry and os.path.isfile(catalog_path(db.root)):
                    raise _MissingFile(str(e)) from e
                raise EvidenceError(f"SQL error: {e}") from e
            except duckdb.InvalidInputException as e:
                if "parameter" in str(e).lower():
                    raise QueryRejected(f"SQL rejected: {e}") from e
                raise EvidenceError(f"SQL error: {_error_message(e)}") from e
            except duckdb.Error as e:
                raise EvidenceError(f"SQL error: {_error_message(e)}") from e
            return cols, rows
        finally:
            if timer is not None:
                timer.cancel()
            with contextlib.suppress(Exception):
                cur.close()

    def tables(self) -> list[dict]:
        db = _database(self.root)
        cat = db.catalog
        out = []
        for name, ent in cat["tables"].items():
            out.append({"name": name, "kind": "table",
                        "rows": sum(p.get("rows", 0) for p in ent.get("partitions", {}).values()),
                        "columns": [{"name": c, "type": t} for c, t in ent["columns"]]})
        cur = db.cursor()
        try:
            views = [r[0] for r in cur.execute(
                "SELECT view_name FROM duckdb_views() WHERE NOT internal AND schema_name = 'main'").fetchall()]
            for v in [v for v in views if v not in cat["tables"]]:
                cols = cur.execute("SELECT column_name, data_type FROM duckdb_columns() WHERE table_name = ? "
                                   "AND schema_name = 'main' ORDER BY column_index", [v]).fetchall()
                out.append({"name": v, "kind": "view", "rows": None,
                            "columns": [{"name": c, "type": _FROM_DUCK.get(str(t).upper(), str(t))} for c, t in cols]})
        finally:
            cur.close()
        return sorted(out, key=lambda t: t["name"])
