"""The facts of one object under a sensor set, for the facts card of the player (docs/architecture/SENSOR_SETS.md, "Contract of the mask").

The SQL of the mask comes from one place: the module's command ``views --sensor-set NAME --recording KEY --json`` (started as a process, never imported).
Its statements are run in the order the module gives, on one connection per (dataset version, recording, set) that may read nothing but the store
folder. ``sensor_view`` has one row per object with the masked columns, ``sensor_lines`` one row per object and sensor.
"""
from __future__ import annotations

import contextlib
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .. import procrun
from ..api.errors import BadRequest, StoreError
from . import linked as LK
from . import metrics_cli as CLI
from .catalog import ID_RE, set_stamp
from .metrics_run import parse
from .sets import TIMEOUT_S, check_name

KEEP = 4                      # connections kept (one per recording and set the owner looked at)
MAX_STATEMENTS = 64


class Prepared:
    """One connection with the views of a recording under a set."""

    def __init__(self, con: Any, info: dict[str, Any], lines: bool) -> None:
        self.con, self.info, self.lines = con, info, lines
        self.lock = threading.Lock()          # one cursor at a time per connection: the views are small, a request takes milliseconds

    def row(self, object_key: str) -> dict[str, Any] | None:
        with self.lock:
            cur = self.con.execute("SELECT * FROM sensor_view WHERE object_key = ?", [object_key])
            names = [d[0] for d in cur.description]
            r = cur.fetchone()
        return None if r is None else dict(zip(names, r, strict=True))

    def all_rows(self) -> dict[str, dict[str, Any]]:
        """Every object of the recording: object_key -> masked columns."""
        with self.lock:
            cur = self.con.execute("SELECT * FROM sensor_view")
            names = [d[0] for d in cur.description]
            return {r[0]: dict(zip(names, r, strict=True)) for r in cur.fetchall()}

    def sensor_lines(self, object_key: str) -> list[dict[str, Any]]:
        if not self.lines:
            return []
        with self.lock:
            cur = self.con.execute("SELECT * FROM sensor_lines WHERE object_key = ? ORDER BY sensor_kind, sensor", [object_key])
            names = [d[0] for d in cur.description]
            return [dict(zip(names, r, strict=True)) for r in cur.fetchall()]

    def close(self) -> None:
        with contextlib.suppress(Exception):           # closing must never raise
            self.con.close()


def plain_set(info: dict[str, Any]) -> dict[str, Any]:
    """The set of an answer with the ids of cameras and radars as text, whatever the file wrote (1 or "1"): the player compares them with the ids of its clouds."""
    out = dict(info)
    for k in ("cameras", "radars"):
        if isinstance(out.get(k), list):
            out[k] = [str(x) for x in out[k]]
    return out


class MaskedViews:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kept: OrderedDict[tuple, Prepared] = OrderedDict()

    def get(self, root: Path, version: str, recording: str, name: str, run_id: str) -> Prepared:
        """The views of ``recording`` under set ``name`` (``own``: the set of run ``run_id``). Started once, then kept; a change of the catalog
        (another set assigned) starts it again."""
        name = check_name(name)
        if not ID_RE.match(version) or not ID_RE.match(recording) or (run_id and not ID_RE.match(run_id)):
            raise BadRequest("version, recording and run are plain keys")
        key = (str(root), version, recording, name, run_id if name == "own" else "", set_stamp(root))
        with self._lock:
            hit = self._kept.get(key)
            if hit is not None:
                self._kept.move_to_end(key)
                return hit
        made = self._make(root, version, recording, name, run_id)
        with self._lock:
            self._kept[key] = made
            while len(self._kept) > KEEP:
                self._kept.popitem(last=False)[1].close()
        return made

    def _make(self, root: Path, version: str, recording: str, name: str, run_id: str) -> Prepared:
        import duckdb
        CLI.module_source()
        args = [*LK.store_args(root), f"--version={version}", f"--sensor-set={name}", f"--recording={recording}", "--json"]
        if name == "own":
            if not run_id:
                raise BadRequest("the set of the model's own needs the run: run_id")
            args.append(f"--run={run_id}")
        try:
            done = procrun.run(CLI.command(CLI.VIEWS, *args), timeout=TIMEOUT_S, env=CLI.environment(), text=False)
        except procrun.TimeoutExpired:
            raise StoreError(f"The sensor view of this recording was not ready after {TIMEOUT_S:g} s.") from None
        doc = parse(done.returncode, done.stdout, done.stderr)
        statements, order = (doc.get("statements"), doc.get("order")) if isinstance(doc, dict) else (None, None)
        if not isinstance(statements, dict) or not isinstance(order, list) or len(order) > MAX_STATEMENTS \
                or not all(isinstance(n, str) and isinstance(statements.get(n), str) for n in order):
            raise StoreError("The sensor_state module did not give the statements of the sensor view. Is its version older than the workbench?")
        con = duckdb.connect(":memory:", config={"threads": 1, "memory_limit": "256MB", "autoinstall_known_extensions": False, "autoload_known_extensions": False})
        try:
            con.execute("SET allowed_directories = ?", [[p.resolve().as_posix() for p in LK.folders(root)]])
            con.execute("SET enable_external_access = false")
            for n in order:
                con.execute(statements[n])
            have = {r[0] for r in con.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()}
            if "sensor_view" not in have:
                raise StoreError("The statements of the module hold no sensor_view.")
        except duckdb.Error as e:
            con.close()
            raise StoreError(f"The sensor view of this recording cannot be read: {str(e).splitlines()[0][:200]}") from e
        except StoreError:
            con.close()
            raise
        return Prepared(con, plain_set(doc.get("sensor_set") or {}), "sensor_lines" in have)

    def close(self) -> None:
        with self._lock:
            for p in self._kept.values():
                p.close()
            self._kept.clear()
