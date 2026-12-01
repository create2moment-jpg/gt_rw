"""Evidence stores and read-only QueryEngines (brief §11), and the choice between the two implementations.

Two implementations of the same interface (the store protocols and ``QueryEngine`` in domain.py):
* ``SQLiteEvidenceStore`` / ``ReadOnlySQLQueryEngine`` (this module): one ``evidence.sqlite`` per dataset version,
  stdlib only. The fallback.
* ``ParquetEvidenceStore`` / ``DuckDBQueryEngine`` (parquet_store.py): Parquet files per table and stage partition
  under ``parquet/``, queried with DuckDB. The default when duckdb and pyarrow are importable (W32 item 2).
Extraction, matching, evaluation, enrichment and analysis only see the interface.

Choice (``configured_store``): ``$GTWB_EVIDENCE_STORE`` = ``auto`` (default: duckdb when importable, else sqlite) |
``duckdb`` | ``sqlite``, or ``MaterializeRequest.store``. A query uses the store that exists on disk (the configured
kind when both exist); a materialisation into a dataset version stored in the other format first copies it over
(``open_writer``), so the stage caches carry over.

Read-only enforcement for user SQL on SQLite (four independent layers):
1. text check: one statement, first keyword SELECT or WITH, bounded length;
2. the database file is opened with the URI ``mode=ro`` and ``PRAGMA query_only = ON``;
3. ``sqlite3.Connection.set_authorizer`` allows only SELECT/READ/FUNCTION/RECURSIVE (and a few read
   pragmas); INSERT/UPDATE/DELETE/CREATE/DROP/ALTER/ATTACH/DETACH/TRANSACTION/PRAGMA writes are denied;
4. a progress handler aborts statements that run past the timeout, and at most `limit` rows are fetched.
The DuckDB engine has the equivalent layers (parquet_store.py).
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sqlite3
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Any, Iterable, Protocol, Sequence

from .domain import EvidenceError, MatchConfig, NotFoundError, QueryEngine, QueryRejected, QueryResult, canonical_json
from .schema import DatasetSchema

DB_NAME = "evidence.sqlite"
MAX_SQL_CHARS = 20000
DEFAULT_LIMIT = 1000
MAX_LIMIT = 50000
DEFAULT_TIMEOUT_S = 10.0
MAX_TIMEOUT_S = 60.0
ALL_ROWS = 2_000_000_000            # "no limit" for internal reads (fits the C int of fetchmany)


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------- writer


class SQLiteEvidenceStore:
    """Implements SensorStateStore, ObjectStateStore, PredictionStore and EvaluationStore on one SQLite file.

    Every `replace_*`/`write_*` call of a stage runs inside one transaction (via `stage()`), so a crash leaves
    either the old or the new stage, and the stage_cache row is written in the same transaction.
    """

    kind = "sqlite"

    def __init__(self, path: str, schema: DatasetSchema):
        self.path = path
        self.schema = schema
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=30.0, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode = DELETE")
        self.conn.execute("PRAGMA foreign_keys = OFF")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self._columns: dict[str, list[str]] = {}

    def close(self) -> None:
        self.conn.close()

    # ---- schema
    def ensure_schema(self) -> None:
        self.conn.execute("BEGIN")
        try:
            for stmt in self.schema.ddl():
                self.conn.execute(stmt)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        for t in self.schema.tables():
            if t.kind == "table":
                self._columns[t.name] = [c.name for c in t.columns]
        self._check_columns()

    def _check_columns(self) -> None:
        for name, cols in self._columns.items():
            have = [r[1] for r in self.conn.execute(f'PRAGMA table_info("{name}")')]
            if have != cols:
                raise EvidenceError(f"existing table {name} has columns {have}, expected {cols} "
                                    "(schema changed: re-materialise with --force or a new dataset version)")

    # ---- stage transactions
    def stage(self):
        return _Txn(self.conn)

    def stage_fingerprints(self) -> dict[str, str]:
        try:
            return {r[0]: r[1] for r in self.conn.execute("SELECT stage, fingerprint FROM stage_cache")}
        except sqlite3.OperationalError:
            return {}

    def record_stage(self, stage: str, kind: str, fp: str, rows: int, details: dict | None = None) -> None:
        self.conn.execute("INSERT OR REPLACE INTO stage_cache VALUES (?, ?, ?, ?, ?, ?)",
                          (stage, kind, fp, utcnow(), rows, canonical_json(details or {})))

    def drop_stage(self, stage: str) -> None:
        self.conn.execute("DELETE FROM stage_cache WHERE stage = ?", (stage,))

    # ---- generic insert
    def _insert(self, table: str, rows: Iterable[dict]) -> int:
        cols = self._columns[table]
        sql = f'INSERT INTO "{table}" ({", ".join(chr(34) + c + chr(34) for c in cols)}) VALUES ({", ".join("?" * len(cols))})'
        n = 0
        batch = []
        for r in rows:
            batch.append(tuple(_sql_value(r.get(c)) for c in cols))
            if len(batch) >= 2000:
                self.conn.executemany(sql, batch)
                n += len(batch)
                batch = []
        if batch:
            self.conn.executemany(sql, batch)
            n += len(batch)
        return n

    # ---- SensorStateStore / ObjectStateStore (dataset stage)
    def replace_dataset(self, state: dict[str, list[dict]]) -> dict[str, int]:
        for t in ("scene_state", "frame_state", "object_state", "track_state"):
            self.conn.execute(f'DELETE FROM "{t}"')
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
        return {(r[0], r[1]): r[2] for r in self.conn.execute("SELECT seq_id, frame_index, scene_hash FROM frame_state")}

    def object_keys(self) -> dict[tuple[str, int, int], int]:
        return {(r[0], r[1], r[2]): r[3] for r in
                self.conn.execute("SELECT seq_id, frame_index, gt_id, obj_key FROM object_state")}

    def objects_by_frame(self) -> dict[tuple[str, int], list[dict]]:
        cur = self.conn.execute("SELECT * FROM object_state ORDER BY seq_id, frame_index, gt_id")
        names = [d[0] for d in cur.description]
        out: dict[tuple[str, int], list[dict]] = {}
        for r in cur:
            d = dict(zip(names, r))
            out.setdefault((d["seq_id"], d["frame_index"]), []).append(d)
        return out

    def frames(self) -> dict[tuple[str, int], dict]:
        cur = self.conn.execute("SELECT * FROM frame_state")
        names = [d[0] for d in cur.description]
        return {(r[0], r[1]): dict(zip(names, r)) for r in cur}

    def next_key(self, table: str, key: str) -> int:
        v = self.conn.execute(f'SELECT MAX("{key}") FROM "{table}"').fetchone()[0]
        return (v or 0) + 1

    # ---- PredictionStore
    def write_model(self, row: dict) -> None:
        self.conn.execute("DELETE FROM model WHERE model_id = ?", (row["model_id"],))
        self._insert("model", [row])

    def delete_model_outputs(self, model_id: str) -> None:
        for t in ("fp_signature", "fp_forensics", "evaluation_record", "match", "prediction", "model_frame"):
            self.conn.execute(f'DELETE FROM "{t}" WHERE model_id = ?', (model_id,))
        self.conn.execute("DELETE FROM stage_cache WHERE stage LIKE ?", (f"eval:{model_id}:%",))
        self.conn.execute("DELETE FROM stage_cache WHERE stage LIKE ?", (f"sig:{model_id}:%",))

    def replace_predictions(self, model_id: str, rows: list[dict], frames: list[dict]) -> int:
        self.delete_model_outputs(model_id)
        self._insert("model_frame", frames)
        return self._insert("prediction", rows)

    def prediction_keys(self, model_id: str) -> dict[tuple[str, int, int], int]:
        return {(r[0], r[1], r[2]): r[3] for r in self.conn.execute(
            "SELECT seq_id, frame_index, det_id, pred_key FROM prediction WHERE model_id = ?", (model_id,))}

    def predictions_by_frame(self, model_id: str) -> dict[tuple[str, int], list[dict]]:
        cur = self.conn.execute("SELECT * FROM prediction WHERE model_id = ? ORDER BY seq_id, frame_index, det_id",
                                (model_id,))
        names = [d[0] for d in cur.description]
        out: dict[tuple[str, int], list[dict]] = {}
        for r in cur:
            d = dict(zip(names, r))
            out.setdefault((d["seq_id"], d["frame_index"]), []).append(d)
        return out

    def model_frames(self, model_id: str) -> list[tuple[str, int]]:
        return [(r[0], r[1]) for r in self.conn.execute(
            "SELECT seq_id, frame_index FROM model_frame WHERE model_id = ? ORDER BY seq_id, frame_index", (model_id,))]

    # ---- EvaluationStore
    def write_match_config(self, cfg: MatchConfig) -> None:
        self.conn.execute("INSERT OR REPLACE INTO match_config VALUES (?, ?, ?, ?, ?, ?, ?)",
                          (cfg.id, cfg.strategy, cfg.dist_thr_m, cfg.score_thr, int(cfg.class_aware),
                           cfg.matcher_version, canonical_json(cfg.to_dict())))

    def replace_evaluation(self, model_id: str, match_config_id: str, matches: list[dict],
                           records: list[dict], forensics: list[dict]) -> dict[str, int]:
        for t in ("fp_forensics", "evaluation_record", "match"):
            self.conn.execute(f'DELETE FROM "{t}" WHERE model_id = ? AND match_config_id = ?',
                              (model_id, match_config_id))
        return {"match": self._insert("match", matches), "evaluation_record": self._insert("evaluation_record", records),
                "fp_forensics": self._insert("fp_forensics", forensics)}

    # ---- FP signatures (sig:<model>:<match_config> stage; derived from that evaluation stage)
    def delete_signatures(self, model_id: str, match_config_id: str) -> None:
        self.conn.execute('DELETE FROM "fp_signature" WHERE model_id = ? AND match_config_id = ?', (model_id, match_config_id))
        self.drop_stage(f"sig:{model_id}:{match_config_id}")

    def replace_signatures(self, model_id: str, match_config_id: str, rows: list[dict]) -> dict[str, int]:
        self.conn.execute('DELETE FROM "fp_signature" WHERE model_id = ? AND match_config_id = ?', (model_id, match_config_id))
        return {"fp_signature": self._insert("fp_signature", rows)}

    def fp_records(self, model_id: str, match_config_id: str) -> list[dict]:
        cur = self.conn.execute(
            "SELECT eval_key, pred_key, det_id, seq_id, frame_index, score FROM evaluation_record "
            "WHERE model_id = ? AND match_config_id = ? AND status = 'FP' ORDER BY seq_id, frame_index, det_id",
            (model_id, match_config_id))
        names = [d[0] for d in cur.description]
        return [dict(zip(names, r)) for r in cur]

    # ---- provenance
    def write_provenance(self, manifest: dict) -> None:
        self.conn.execute("DELETE FROM provenance")
        self.conn.executemany("INSERT INTO provenance VALUES (?, ?)",
                              [(k, canonical_json(v)) for k, v in sorted(manifest.items())])

    def table_counts(self) -> dict[str, int]:
        return {t.name: self.conn.execute(f'SELECT COUNT(*) FROM "{t.name}"').fetchone()[0]
                for t in self.schema.tables() if t.kind == "table"}

    # ---- implementation-neutral helpers for the materialiser
    def delete_evaluation(self, model_id: str, match_config_id: str) -> None:
        for t in ("fp_forensics", "evaluation_record", "match"):
            self.conn.execute(f'DELETE FROM "{t}" WHERE model_id = ? AND match_config_id = ?', (model_id, match_config_id))

    def select(self, sql: str, params: Sequence[Any] = ()) -> list[tuple]:
        """Internal SQL for the materialiser (manifest, keys); not for user input."""
        return [tuple(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def select_dicts(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        cur = self.conn.execute(sql, tuple(params))
        names = [d[0] for d in cur.description or []]
        return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    def storage_info(self) -> dict:
        return {"engine": "sqlite", "file": DB_NAME, "sqlite_version": sqlite3.sqlite_version}


class _Txn:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        self.conn.execute("BEGIN IMMEDIATE")
        return self

    def __exit__(self, et, ev, tb):
        self.conn.execute("ROLLBACK" if et else "COMMIT")
        return False


def _sql_value(v: Any):
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float) and v != v:  # NaN -> NULL
        return None
    if isinstance(v, (dict, list)):
        return json.dumps(v, separators=(",", ":"))
    return v


# ---------------------------------------------------------------- read-only query engine

_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                    getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
_READ_PRAGMAS = {"table_info", "table_xinfo", "index_list", "index_info", "foreign_key_list"}
_DENIED_FUNCTIONS = {"load_extension", "zeroblob", "randomblob", "readfile", "writefile", "edit", "fts3_tokenizer"}
_LEADING = re.compile(r"^(\s+|--[^\n]*(\n|$)|/\*.*?\*/)+", re.S)


def check_read_only_sql(sql: str) -> str:
    """Text-level check (layer 1). Returns the statement without a trailing ';'."""
    if not isinstance(sql, str) or not sql.strip():
        raise QueryRejected("empty query")
    if len(sql) > MAX_SQL_CHARS:
        raise QueryRejected(f"query longer than {MAX_SQL_CHARS} characters")
    if "\x00" in sql:
        raise QueryRejected("NUL character in query")
    body = _LEADING.sub("", sql).strip()
    while body.endswith(";"):
        body = body[:-1].rstrip()
    m = re.match(r"^([A-Za-z]+)", body)
    first = m.group(1).upper() if m else ""
    if first not in ("SELECT", "WITH"):
        raise QueryRejected(f"only SELECT / WITH queries are allowed (got {first or body[:20]!r})")
    if not sqlite3.complete_statement(body + "\n;"):
        raise QueryRejected("incomplete SQL statement (unbalanced quotes or parentheses?)")
    return body


def _authorizer(action, arg1, arg2, dbname, source):
    if action in _ALLOWED_ACTIONS:
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and dbname not in (None, "main"):
            return sqlite3.SQLITE_DENY   # temp/attached schemas
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in _READ_PRAGMAS:  # introspection only
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class ReadOnlySQLQueryEngine:
    """QueryEngine over one evidence.sqlite, read-only. A fresh connection per call (thread-safe, no locks held)."""

    def __init__(self, path: str, default_limit: int = DEFAULT_LIMIT, default_timeout_s: float = DEFAULT_TIMEOUT_S,
                 max_limit: int = MAX_LIMIT):
        if not os.path.isfile(path):
            raise EvidenceError(f"no evidence database at {path}")
        self.path = path
        self.default_limit = default_limit
        self.default_timeout_s = default_timeout_s
        self.max_limit = max_limit

    def _connect(self) -> sqlite3.Connection:
        uri = "file:" + _uri_path(self.path) + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
        if not _sqlite_has_trunc():   # SQLite built without math functions: the examples use trunc() (DuckDB has it)
            conn.create_function("trunc", 1, _trunc, deterministic=True)
        conn.set_authorizer(_authorizer)
        return conn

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
        deadline = t0 + timeout_s
        conn = self._connect()
        conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 2000)
        try:
            try:
                cur = conn.execute(body, tuple(params))
                cols = [d[0] for d in (cur.description or [])]
                rows = cur.fetchmany(limit + 1)
            except (sqlite3.ProgrammingError, sqlite3.Warning) as e:
                raise QueryRejected(f"SQL rejected: {e}")
            except sqlite3.DatabaseError as e:
                msg = str(e)
                if "interrupted" in msg:
                    raise QueryRejected(f"query exceeded the timeout of {timeout_s:g} s", {"timeout_s": timeout_s})
                if "not authorized" in msg or "prohibited" in msg:
                    raise QueryRejected(f"not allowed (read-only evidence store): {msg}")
                raise EvidenceError(f"SQL error: {msg}")
        finally:
            conn.close()
        truncated = len(rows) > limit
        rows = rows[:limit]
        return QueryResult(cols, [[_json_cell(v) for v in r] for r in rows], truncated,
                           (time.perf_counter() - t0) * 1000.0, limit)

    def tables(self) -> list[dict]:
        conn = sqlite3.connect("file:" + _uri_path(self.path) + "?mode=ro", uri=True, timeout=5.0)
        try:
            out = []
            for name, kind in conn.execute(
                    "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                    "ORDER BY name"):
                cols = [{"name": r[1], "type": r[2]} for r in conn.execute(f'PRAGMA table_info("{name}")')]
                rows = conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0] if kind == "table" else None
                out.append({"name": name, "kind": kind, "rows": rows, "columns": cols})
            return out
        finally:
            conn.close()


_has_trunc: bool | None = None


def _sqlite_has_trunc() -> bool:
    global _has_trunc
    if _has_trunc is None:
        c = sqlite3.connect(":memory:")
        try:
            c.execute("SELECT trunc(1.5)")
            _has_trunc = True
        except sqlite3.Error:
            _has_trunc = False
        finally:
            c.close()
    return _has_trunc


def _trunc(v):
    if v is None:
        return None
    try:
        return float(int(float(v)))
    except (TypeError, ValueError, OverflowError):
        return None


def _json_cell(v):
    if isinstance(v, bytes):
        return v.hex()
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return None
    return v


def _uri_path(path: str) -> str:
    p = os.path.abspath(path).replace("\\", "/")
    p = p.replace("%", "%25").replace("?", "%3F").replace("#", "%23")
    return ("/" + p) if re.match(r"^[A-Za-z]:", p) else p


# ---------------------------------------------------------------- choice of the implementation

STORE_ENV = "GTWB_EVIDENCE_STORE"
STORE_KINDS = ("sqlite", "duckdb")
_duckdb_ok: bool | None = None


class EvidenceWriter(Protocol):
    """What the materialiser needs from a store (both implementations provide it)."""
    kind: str
    path: str

    def close(self) -> None: ...
    def ensure_schema(self) -> None: ...
    def stage(self) -> Any: ...
    def stage_fingerprints(self) -> dict[str, str]: ...
    def record_stage(self, stage: str, kind: str, fp: str, rows: int, details: dict | None = None) -> None: ...
    def drop_stage(self, stage: str) -> None: ...
    def replace_dataset(self, state: dict[str, list[dict]]) -> dict[str, int]: ...
    def objects_by_frame(self) -> dict[tuple[str, int], list[dict]]: ...
    def frames(self) -> dict[tuple[str, int], dict]: ...
    def next_key(self, table: str, key: str) -> int: ...
    def write_model(self, row: dict) -> None: ...
    def delete_model_outputs(self, model_id: str) -> None: ...
    def replace_predictions(self, model_id: str, rows: list[dict], frames: list[dict]) -> int: ...
    def predictions_by_frame(self, model_id: str) -> dict[tuple[str, int], list[dict]]: ...
    def model_frames(self, model_id: str) -> list[tuple[str, int]]: ...
    def write_match_config(self, cfg: MatchConfig) -> None: ...
    def delete_evaluation(self, model_id: str, match_config_id: str) -> None: ...
    def replace_evaluation(self, model_id: str, match_config_id: str, matches: list[dict],
                           records: list[dict], forensics: list[dict]) -> dict[str, int]: ...
    def delete_signatures(self, model_id: str, match_config_id: str) -> None: ...
    def replace_signatures(self, model_id: str, match_config_id: str, rows: list[dict]) -> dict[str, int]: ...
    def fp_records(self, model_id: str, match_config_id: str) -> list[dict]: ...
    def write_provenance(self, manifest: dict) -> None: ...
    def table_counts(self) -> dict[str, int]: ...
    def select(self, sql: str, params: Sequence[Any] = ()) -> list[tuple]: ...
    def select_dicts(self, sql: str, params: Sequence[Any] = ()) -> list[dict]: ...
    def storage_info(self) -> dict: ...


def duckdb_available() -> bool:
    """True when the DuckDB + Parquet store can be used (duckdb and pyarrow importable)."""
    global _duckdb_ok
    if _duckdb_ok is None:
        try:
            from . import parquet_store  # noqa: F401
            _duckdb_ok = True
        except ImportError:
            _duckdb_ok = False
    return _duckdb_ok


def store_errors() -> tuple[type[BaseException], ...]:
    """Driver exceptions of the available implementations (the materialiser reports them as EvidenceError)."""
    errs: list[type[BaseException]] = [sqlite3.Error]
    if duckdb_available():
        import duckdb
        errs.append(duckdb.Error)
    return tuple(errs)


def configured_store(explicit: str | None = None) -> str:
    """'duckdb' or 'sqlite': ``explicit`` or $GTWB_EVIDENCE_STORE (auto | duckdb | sqlite). auto, and duckdb when
    it is not importable, fall back to sqlite."""
    v = (explicit or os.environ.get(STORE_ENV) or "auto").strip().lower()
    if v == "auto":
        return "duckdb" if duckdb_available() else "sqlite"
    if v not in STORE_KINDS:
        raise EvidenceError(f"evidence store must be one of auto, duckdb, sqlite (got {v!r}; ${STORE_ENV})")
    return "sqlite" if v == "duckdb" and not duckdb_available() else v


def _parquet_dir(dataset_dir: str) -> str:
    return os.path.join(dataset_dir, "parquet")        # = parquet_store.PARQUET_DIR (duckdb is optional here)


def stored_kinds(dataset_dir: str) -> list[str]:
    """Implementations with a committed store in this dataset directory."""
    out = []
    if os.path.isfile(os.path.join(_parquet_dir(dataset_dir), "_catalog.json")):
        out.append("duckdb")
    if os.path.isfile(os.path.join(dataset_dir, DB_NAME)):
        out.append("sqlite")
    return out


def has_store(dataset_dir: str) -> bool:
    return bool(stored_kinds(dataset_dir))


def store_location(dataset_dir: str, kind: str) -> str:
    return os.path.join(dataset_dir, DB_NAME) if kind == "sqlite" else _parquet_dir(dataset_dir)


def _read_kind(dataset_dir: str, kind: str | None = None) -> str:
    present = stored_kinds(dataset_dir)
    if not present:
        raise NotFoundError(f"no evidence store in {dataset_dir}")
    pref = configured_store(kind)
    k = pref if pref in present else present[0]
    if k == "duckdb" and not duckdb_available():
        raise EvidenceError(f"the evidence store in {dataset_dir} is Parquet and needs duckdb + pyarrow "
                            f"(uv sync), or re-materialise it with {STORE_ENV}=sqlite")
    return k


def open_query_engine(dataset_dir: str, kind: str | None = None, **kw) -> QueryEngine:
    """Read-only QueryEngine over the store of one dataset version (keyword args as ReadOnlySQLQueryEngine)."""
    if _read_kind(dataset_dir, kind) == "sqlite":
        return ReadOnlySQLQueryEngine(os.path.join(dataset_dir, DB_NAME), **kw)
    from .parquet_store import DuckDBQueryEngine
    return DuckDBQueryEngine(dataset_dir, **kw)


def existing_state(dataset_dir: str) -> dict | None:
    """Stage fingerprints, frame scene hashes and GT provenance of an existing store (None: none / unreadable)."""
    try:
        q = open_query_engine(dataset_dir, max_limit=ALL_ROWS, default_timeout_s=MAX_TIMEOUT_S)

        def rows(sql: str) -> list[list]:
            return q.execute(sql, limit=ALL_ROWS).rows
        stages = {r[0]: r[1] for r in rows("SELECT stage, fingerprint FROM stage_cache")}
        if "dataset" not in stages:
            return None
        fh = {(r[0], r[1]): r[2] for r in rows("SELECT seq_id, frame_index, scene_hash FROM frame_state")}
        prov = {r[0]: json.loads(r[1]) for r in rows("SELECT key, value_json FROM provenance")}
    except (EvidenceError, ValueError, *store_errors()):
        return None
    gt = prov.get("gt") or {}
    return {"stages": stages, "frame_hashes": fh, "gt_source": gt.get("source_model"),
            "classes": gt.get("classes") or [], "camera_ids": gt.get("camera_ids") or []}


def remove_store(dataset_dir: str) -> None:
    """Delete both implementations' files of a dataset version (materialise --force)."""
    p = os.path.join(dataset_dir, DB_NAME + ".migrating")
    if os.path.exists(p):
        os.remove(p)
    for kind in STORE_KINDS:
        _remove_kind(dataset_dir, kind)


def open_writer(dataset_dir: str, schema: DatasetSchema, kind: str | None = None) -> EvidenceWriter:
    """The writable store of one dataset version in the configured implementation. A store that exists only in the
    other format is copied over first (one transaction, then the old files are deleted), so the stage caches
    carry over; a leftover copy in the other format (crash after a copy) is deleted."""
    k = configured_store(kind)
    present = stored_kinds(dataset_dir)
    other = "sqlite" if k == "duckdb" else "duckdb"
    if other in present and k not in present:
        _migrate(dataset_dir, schema, other, k)
    elif other in present:
        _remove_kind(dataset_dir, other)
    return _open_kind(dataset_dir, schema, k)


def _open_kind(dataset_dir: str, schema: DatasetSchema, kind: str, path: str | None = None) -> EvidenceWriter:
    if kind == "sqlite":
        return SQLiteEvidenceStore(path or os.path.join(dataset_dir, DB_NAME), schema)
    from .parquet_store import ParquetEvidenceStore
    return ParquetEvidenceStore(dataset_dir, schema)


def _remove_kind(dataset_dir: str, kind: str) -> None:
    if kind == "sqlite":
        for p in (os.path.join(dataset_dir, DB_NAME), os.path.join(dataset_dir, DB_NAME + "-journal")):
            with contextlib.suppress(FileNotFoundError):
                os.remove(p)
        return
    pdir = _parquet_dir(dataset_dir)
    with contextlib.suppress(FileNotFoundError):
        os.remove(os.path.join(pdir, "_catalog.json"))   # first: without a catalog the directory is no store
    shutil.rmtree(pdir, ignore_errors=True)               # files a reader still holds open (Windows) may stay
    if duckdb_available():
        from .parquet_store import drop_cached
        drop_cached(pdir)


def _iter_rows(dataset_dir: str, kind: str, table: str) -> tuple[list[str] | None, Iterator[list[dict]]]:
    """(columns, batches of row dicts) of one table of a committed store; columns None when the table is absent."""
    if kind == "duckdb":
        from .parquet_store import iter_table_rows, parquet_root, table_columns
        root = parquet_root(dataset_dir)
        return table_columns(root).get(table), iter_table_rows(root, table)
    conn = sqlite3.connect("file:" + _uri_path(os.path.join(dataset_dir, DB_NAME)) + "?mode=ro", uri=True)
    names = [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]
    if not names:
        conn.close()
        return None, iter(())

    def gen() -> Iterator[list[dict]]:
        try:
            cur = conn.execute(f'SELECT * FROM "{table}"')
            while True:
                batch = cur.fetchmany(50_000)
                if not batch:
                    break
                yield [dict(zip(names, r, strict=True)) for r in batch]
        finally:
            conn.close()
    return names, gen()


def _migrate(dataset_dir: str, schema: DatasetSchema, src: str, dst: str) -> None:
    """Copy every table of the ``src`` store into a new ``dst`` store in one transaction, then delete ``src``.
    The destination becomes visible only when complete: SQLite is written to a side file and renamed, the Parquet
    catalog is written once, at the commit."""
    tmp = os.path.join(dataset_dir, DB_NAME + ".migrating")
    if dst == "sqlite" and os.path.exists(tmp):
        os.remove(tmp)
    store: Any = _open_kind(dataset_dir, schema, dst, path=tmp if dst == "sqlite" else None)
    try:
        if dst == "sqlite":
            store.ensure_schema()
        with store.stage():
            if dst == "duckdb":
                store.ensure_schema()
            for t in schema.tables():
                if t.kind != "table":
                    continue
                cols, batches = _iter_rows(dataset_dir, src, t.name)
                if cols is None:
                    continue
                want = [c.name for c in t.columns]
                if cols != want:
                    raise EvidenceError(f"existing table {t.name} has columns {cols}, expected {want} "
                                        "(schema changed: re-materialise with --force or a new dataset version)")
                for batch in batches:
                    store._insert(t.name, batch)
    finally:
        store.close()
    if dst == "sqlite":
        os.replace(tmp, os.path.join(dataset_dir, DB_NAME))
    _remove_kind(dataset_dir, src)
