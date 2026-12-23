"""What this program needs from DuckDB, by feature and not by version number: the same code runs on the DuckDB of a newer
workspace and on an older one (the target project asks for ``duckdb>=1.2.2``). Each feature is looked for where it is used, and
``doctor`` (and the trial) say which one is missing.

Features and the first version known to have them (from the DuckDB documentation and release notes, from memory: **not checked
on a DuckDB older than the one in the workspace**; the probes below are the real test on the machine):

* ``to_arrow_table``: ``relation.to_arrow_table()`` (1.4); older: ``fetch_arrow_table()`` / ``arrow()``. :func:`arrow_table` takes
  whichever exists.
* ``allowed_directories``: ``SET allowed_directories=[...]`` (believed 1.1). Without it a read-only lock of the connection to the
  store folder is not possible, so ``metrics`` refuses to run a selection (it never runs user text unlocked).
* ``lock_configuration`` (long before 1.0), ``enable_external_access`` (long before 1.0).
* ``json_serialize_sql`` (the json extension, built into the Python wheel).
"""

from __future__ import annotations

import os
import secrets
import tempfile
from typing import Any

import duckdb

from sensor_state.core.errors import UsageError


def connect(**config: Any) -> duckdb.DuckDBPyConnection:
    """A connection in memory. What does not fit goes to a new folder in the temp folder of the system (DuckDB makes it when needed and removes it
    on close), not to the working folder, which can be a store. The lock of ``metrics`` lets a query into that folder, so it is never shared."""
    return duckdb.connect(config={"temp_directory": os.path.join(tempfile.gettempdir(), f"duckdb_{os.getpid()}_{secrets.token_hex(4)}"), **config})


def arrow_table(result: Any) -> Any:
    """The Arrow table of a relation (``con.sql(...)``) or of a connection that just ran a query (``con.execute(...)``)."""
    for name in ("to_arrow_table", "fetch_arrow_table", "arrow"):
        fn = getattr(result, name, None)
        if fn is not None:
            return fn()
    raise UsageError(f"this DuckDB ({duckdb.__version__}) cannot return an Arrow table: use duckdb>=1.2.2")


def _probe_lock() -> tuple[bool, str]:
    con = duckdb.connect()
    try:
        con.execute("SET allowed_directories=['.']")
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
        return True, "ok"
    except duckdb.Error as exc:
        return False, str(exc).splitlines()[0][:160]
    finally:
        con.close()


def _probe_json() -> tuple[bool, str]:
    con = duckdb.connect()
    try:
        con.execute("SELECT json_serialize_sql('SELECT 1')").fetchall()
        return True, "ok"
    except duckdb.Error as exc:
        return False, str(exc).splitlines()[0][:160]
    finally:
        con.close()


def _probe_arrow() -> tuple[bool, str]:
    con = duckdb.connect()
    try:
        rel = con.sql("SELECT 1 AS a")
        t = arrow_table(rel)
        return t.num_rows == 1, next(n for n in ("to_arrow_table", "fetch_arrow_table", "arrow") if hasattr(rel, n))
    except Exception as exc:
        return False, str(exc).splitlines()[0][:160]
    finally:
        con.close()


def probe() -> dict[str, dict[str, Any]]:
    """Every feature the program needs, tried on a throw-away connection: ``{name: {"ok": bool, "detail": text, "needed_for": text}}``."""
    out: dict[str, dict[str, Any]] = {}
    for name, fn, why in (
        ("allowed_directories", _probe_lock, "metrics: lock the connection to the store folder before it runs a selection (SET allowed_directories, enable_external_access, lock_configuration)"),
        ("json_serialize_sql", _probe_json, "metrics: check that a selection text is one plain condition"),
        ("arrow_table", _probe_arrow, "questions and metrics: read query results as Arrow tables"),
    ):
        ok, detail = fn()
        out[name] = {"ok": ok, "detail": detail, "needed_for": why}
    return out


def lock_unavailable_message(exc: Exception) -> str:
    return (f"this DuckDB ({duckdb.__version__}) cannot lock a connection to the store folder ({str(exc).splitlines()[0][:120]}): "
            "metrics does not run a selection without that lock. Use a newer duckdb (duckdb>=1.2.2 is asked for); "
            "`doctor` shows which feature is missing")
