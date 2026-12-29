"""Selections of ``metrics``: plain SQL files (a condition, or a complete SELECT), the safety rules and the messages.

A **condition** is one yes/no expression on the columns of the views ``label_v``, ``box_v`` and ``frame_v``; the metrics are
computed for the objects and boxes it selects. A **complete SELECT** is shown as a table. Both are plain SQL, no own language.
A file starts with comment lines ``-- title:``, ``-- purpose:``, optional ``-- by:``, ``-- needs:`` and ``-- read:``.

Safety (METRICS.md section 2): the DuckDB connection is locked to the store folder before any user text runs; the text of a
condition must serialize as ``SELECT 1 FROM v WHERE (<text>)`` with nothing else (no sub-query, grouping, order, limit, second
statement); each part is bound to the three views, which tells its kind; the closing bracket stands on its own line, so that a
comment at the end of the text cannot remove it.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import duckdb

from sensor_state.core.errors import UsageError
from sensor_state.sets.apply import NOT_READY, SensorFacts
from sensor_state.store.duckdb_compat import lock_unavailable_message

CONDITION, SELECT = "condition", "select"
SCENE, OBJECT, LABEL_ONLY = "scene", "object", "label_only"
_KEYS = ("title", "purpose", "by", "needs", "read")
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_FIRST_WORDS = ("select", "with", "from", "values")
# What exists only with the facts per second (table frame_scene): the message says so instead of "unknown column".
LATER_COLUMNS = (*(f"{p}_{w}_s" for p in ("roundabout", "intersection", "ramp", "tunnel") for w in ("in", "ago")), "recording_left_s",
                 "scene_source", "scene_reason", "clock_shift_s", "clock_corr")


@dataclass(frozen=True)
class Selection:
    """One part of a selection: a named filter, a file or a ``--where`` text."""

    text: str  # the condition, or the complete SELECT, without comment lines
    kind: str = CONDITION  # condition | select
    name: str = ""  # name of the filter or file; '' for --where
    title: str = ""
    purpose: str = ""
    by: str = ""
    needs: str = ""
    read: str = ""
    notes: tuple[str, ...] = ()
    source: str = "where"  # shipped | folder | file | where

    @property
    def label(self) -> str:
        return self.name or self.text.strip()

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "title": self.title or self.label, "purpose": self.purpose, "by": self.by, "kind": self.kind,
                "needs": self.needs, "read": self.read, "source": self.source, "text": self.text}


@dataclass(frozen=True)
class Bound:
    """A part after binding: which of the three views it fits, so what kind of fact it uses."""

    part: Selection
    fact_kind: str  # scene | object | label_only
    missing_for_boxes: str = ""  # first column that boxes do not have (label_only)
    uses_path_facts: bool = False
    uses_class: bool = False
    mixes_scene: bool = False  # an object part that also names a scene column

    def describe(self) -> dict[str, Any]:
        return {**self.part.describe(), "fact_kind": self.fact_kind, "missing_for_boxes": self.missing_for_boxes,
                "mixes_scene": self.mixes_scene}


@dataclass
class Views:
    """The columns of the three views, to bind against and to name the closest ones in messages."""

    columns: dict[str, dict[str, str]] = field(default_factory=dict)  # view -> column -> type
    scene: tuple[str, ...] = ()
    path_columns: tuple[str, ...] = ()
    has_frame_scene: bool = False
    notes: list[str] = field(default_factory=list)  # things people should know about this store (shown in the answer)

    def all_names(self) -> list[str]:
        return sorted({c for cols in self.columns.values() for c in cols})


# --------------------------------------------------------------------------------------------------------------------- files
def parse_file(text: str, name: str = "", source: str = "file") -> Selection:
    """A selection file: the comment header and the body. A body that starts with SELECT / WITH is a complete SELECT."""
    meta: dict[str, str] = {}
    notes: list[str] = []
    body: list[str] = []
    last: str | None = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("--"):
            content = s[2:]
            m = re.match(r"\s*(" + "|".join(_KEYS) + r")\s*:\s*(.*)$", content, re.I)
            if m and not body:
                last = m[1].lower()
                meta[last] = m[2].strip()
            elif last and not body and re.match(r"^\s{2,}\S", content):
                meta[last] = (meta[last] + " " + content.strip()).strip()
            else:
                last = None
                if content.strip():
                    notes.append(content.strip())
            continue
        if s:
            body.append(line.rstrip())
    sql = "\n".join(body).strip()
    first = re.match(r"\(*\s*([A-Za-z_][A-Za-z0-9_]*)", sql)
    kind = SELECT if first and first[1].lower() in _FIRST_WORDS else CONDITION
    if kind == SELECT:
        sql = sql.rstrip().rstrip(";").rstrip()
    if not sql:
        raise UsageError(f"'{name or 'the selection'}' has no condition or SELECT, only comments")
    return Selection(sql, kind, name, meta.get("title", ""), meta.get("purpose", ""), meta.get("by", ""), meta.get("needs", ""),
                     meta.get("read", ""), tuple(notes), source)


def from_where(text: str) -> Selection:
    """A ``--where`` text: always a condition (a SELECT is refused here, a complete SELECT comes from a file)."""
    s = parse_file(text, "", "where")
    if s.kind == SELECT:
        raise UsageError("--where takes a condition (a yes/no expression), not a SELECT; put a complete SELECT in a file of the queries folder")
    return s


def _shipped_dir() -> Any:
    return resources.files("sensor_state.metrics").joinpath("filters")


def shipped_names() -> list[str]:
    return sorted(p.name[:-4] for p in _shipped_dir().iterdir() if p.name.endswith(".sql"))


def load_named(name: str, dirs: Sequence[str | Path] = ()) -> Selection:
    """The named filter: a file ``NAME.sql`` of one of ``dirs`` (the first that has it), else the one shipped with the module."""
    if not _NAME.match(name):
        raise UsageError(f"'{name}' is not a filter name (small letters, digits and _); use --where for a condition")
    for d in dirs:
        p = Path(d) / f"{name}.sql"
        if p.is_file():
            return parse_file(p.read_text(encoding="utf-8"), name, "folder")
    f = _shipped_dir().joinpath(f"{name}.sql")
    if f.is_file():
        return parse_file(f.read_text(encoding="utf-8"), name, "shipped")
    have = sorted({*shipped_names(), *(p.stem for d in dirs if Path(d).is_dir() for p in Path(d).glob("*.sql"))})
    close = difflib.get_close_matches(name, have, n=3)
    raise UsageError(f"there is no filter '{name}'" + (f"; closest: {', '.join(close)}" if close else "") + f". Filters: {', '.join(have)}")


def list_files(dirs: Sequence[str | Path] = (), *, shipped: bool = True) -> list[Selection]:
    """Every selection file, for a list in the shell script or the GUI: the shipped filters, then the files of ``dirs``."""
    out: dict[str, Selection] = {}
    if shipped:
        for n in shipped_names():
            out[n] = load_named(n)
    for d in dirs:
        for p in sorted(Path(d).glob("*.sql")):
            out[p.stem] = parse_file(p.read_text(encoding="utf-8"), p.stem, "folder")
    return list(out.values())


# ---------------------------------------------------------------------------------------------------------------------- lock
def lock(con: duckdb.DuckDBPyConnection, *folders: str | Path) -> None:
    """Allow the store folder only (of a results folder: also its base), switch off the rest of the file system and the network, then freeze the settings.
    The views of the store keep reading; reading or writing elsewhere and unlocking are refused."""
    roots = ", ".join("'" + Path(f).resolve().as_posix().replace("'", "''") + "'" for f in folders)
    try:
        con.execute(f"SET allowed_directories=[{roots}]")
        con.execute("SET enable_external_access=false")
        con.execute("SET lock_configuration=true")
    except duckdb.Error as exc:
        raise UsageError(lock_unavailable_message(exc)) from exc


# ------------------------------------------------------------------------------------------------------------- text checks
def _walk(node: Any) -> bool:
    """True when the tree holds a sub-query or a star (``COLUMNS(...)`` / ``*`` would hide which columns a condition reads)."""
    if isinstance(node, dict):
        return node.get("class") in ("SUBQUERY", "STAR") or any(_walk(v) for v in node.values())
    if isinstance(node, list):
        return any(_walk(v) for v in node)
    return False


def _serialize(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    doc = json.loads(con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])  # type: ignore[index]
    if doc.get("error"):
        raise UsageError("the text is not valid SQL here: " + str(doc.get("error_message", "")).splitlines()[0])
    return doc


def _closing(text: str) -> str:
    return text + "\n"


def check_condition(con: duckdb.DuckDBPyConnection, text: str) -> None:
    """The text must be one plain condition: ``SELECT 1 FROM v WHERE (<text>)`` is one SELECT on ``v`` with no sub-query,
    grouping, order, limit, set operation or second statement."""
    doc = _serialize(con, f"SELECT 1 FROM v WHERE ({_closing(text)})")
    statements = doc.get("statements", [])
    node = statements[0]["node"] if len(statements) == 1 else {}
    ok = (node.get("type") == "SELECT_NODE" and not node.get("modifiers") and not node.get("group_expressions")
          and not node.get("group_sets") and not node.get("cte_map", {}).get("map") and node.get("having") is None
          and node.get("qualify") is None and (node.get("from_table") or {}).get("type") == "BASE_TABLE"
          and (node.get("from_table") or {}).get("table_name") == "v")
    if not ok:
        raise UsageError("a condition is one yes/no expression: no second statement, UNION, GROUP BY, ORDER BY or LIMIT")
    if _walk(node.get("where_clause")):
        raise UsageError("a condition cannot contain a sub-query (SELECT inside the text) or COLUMNS(...) / *: name the columns; "
                         "a complete SELECT file can do the first")


def check_select(con: duckdb.DuckDBPyConnection, text: str) -> str:
    """A complete SELECT: exactly one SELECT statement (``json_serialize_sql`` accepts nothing else). Returns the text."""
    try:
        doc = _serialize(con, text)
    except UsageError as exc:
        raise UsageError(str(exc)) from exc
    if len(doc.get("statements", [])) != 1:
        raise UsageError("a complete SELECT is one statement; there is more than one")
    return text


# --------------------------------------------------------------------------------------------------------------------- bind
def _missing_column(message: str) -> str:
    m = re.search(r'column "([^"]+)"', message)
    return m[1] if m else ""


def _try_bind(con: duckdb.DuckDBPyConnection, view: str, text: str) -> tuple[str, str, str]:
    """(ok, type, error) of ``SELECT (<text>) FROM view``: ``ok`` is 'yes' or 'no'. Reads no file: ``<view>_columns`` has the columns of the view."""
    source = f"{view}_columns AS {view}"
    try:
        con.execute(f"SELECT 1 FROM {source} WHERE ({_closing(text)}) LIMIT 0")  # the WHERE clause itself refuses aggregates and windows
        rows = con.execute(f"DESCRIBE SELECT ({_closing(text)}) AS c FROM {source}").fetchall()
    except duckdb.Error as exc:
        return "no", "", str(exc)
    return "yes", str(rows[0][1]), ""


def closest(name: str, views: Views, n: int = 4) -> list[str]:
    return difflib.get_close_matches(name, views.all_names(), n=n, cutoff=0.45)


def mentions(text: str, names: Sequence[str]) -> bool:
    return any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])", text, re.IGNORECASE) for n in names)


def bind(con: duckdb.DuckDBPyConnection, part: Selection, views: Views) -> Bound:
    """Check a condition and bind it to the three views. Returns its kind; refuses it with a message for people otherwise."""
    check_condition(con, part.text)
    res = {v: _try_bind(con, v, part.text) for v in ("label_v", "box_v", "frame_v")}  # a WHERE clause refuses aggregates and windows
    ok_l, ok_b, ok_f = (res[v][0] == "yes" for v in ("label_v", "box_v", "frame_v"))
    where = f"'{part.label}'" + (f" ({part.title})" if part.title and part.name else "")
    if not ok_l and not ok_b:
        bad = _missing_column(res["label_v"][2]) or _missing_column(res["box_v"][2])
        if bad:
            if bad in LATER_COLUMNS and not views.has_frame_scene:
                raise UsageError(f"{where} uses '{bad}', a fact per second of the scene; this store has facts per recording only "
                                 "(it has no table frame_scene: build the dataset version again with this version of the tool, "
                                 "the group is built by default)" + (f". It needs: {part.needs}" if part.needs else ""))
            near = closest(bad, views)
            raise UsageError(f"{where}: unknown column '{bad}'" + (f"; closest: {', '.join(near)}" if near else "")
                             + (f". It needs: {part.needs}" if part.needs else ""))
        raise UsageError(f"{where} cannot be used: " + (res["label_v"][2].splitlines() or [""])[0].replace("Binder Error: ", ""))
    if ok_b and not ok_l:
        bad = _missing_column(res["label_v"][2])
        raise UsageError(f"{where}: '{bad or 'a column'}' is a fact of the boxes only; to set a score limit use --score "
                         "(a label has no score, so it cannot select labels)")
    typ = res["label_v"][1]
    if typ != "BOOLEAN":
        raise UsageError(f"{where} must be a yes/no condition, but it gives a value of type {typ}; write a comparison such as "
                         f"{part.text.strip()[:30]} > 1")
    fact = SCENE if ok_f else OBJECT if ok_b else LABEL_ONLY
    missing = "" if ok_b else _missing_column(res["box_v"][2])
    uses_scene = mentions(part.text, views.scene)
    return Bound(part, fact, missing, mentions(part.text, views.path_columns), mentions(part.text, ("class",)),
                 mixes_scene=fact == OBJECT and uses_scene)


def explain_label_only(bound: Sequence[Bound]) -> str:
    """The message when precision, F1, FP and AP cannot be given: a part uses a fact only labels have."""
    col = next((b.missing_for_boxes for b in bound if b.fact_kind == LABEL_ONLY), "")
    return f"precision not defined: a false box has no {col or 'such fact'}"


def run_select(con: duckdb.DuckDBPyConnection, text: str, limit: int = 1000, sensor: SensorFacts | None = None) -> dict[str, Any]:
    """Run a complete SELECT (read-only, locked to the store) and return its table, at most ``limit`` rows. ``sensor``: computes the
    sensor set when the text reads such a column."""
    check_select(con, text)
    if sensor is not None:
        sensor.ensure(text)
    sql = f"SELECT * FROM (\n{text}\n) AS answer LIMIT {int(limit) + 1}"
    try:
        try:
            cur = con.execute(sql)
        except duckdb.Error as exc:
            if sensor is None or NOT_READY not in str(exc):
                raise
            sensor.ensure()  # the text reads the columns in a way its words do not show
            cur = con.execute(sql)
    except duckdb.Error as exc:
        raise UsageError("the SELECT cannot run on this store: " + (str(exc).splitlines() or [""])[0].replace("Binder Error: ", "")) from exc
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    return {"columns": cols, "rows": [[_plain(v) for v in r] for r in rows[:limit]], "n_rows": min(len(rows), limit), "truncated": len(rows) > limit}


def _plain(v: Any) -> Any:
    if v is None or isinstance(v, bool | int | str):
        return v
    if isinstance(v, float):
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    return str(v)


def combine(parts: Sequence[Selection | Bound]) -> str:
    """The parts joined with AND, each in brackets with a line break before the closing one (comments stay harmless)."""
    texts = [p.part.text if isinstance(p, Bound) else p.text for p in parts]
    return " AND ".join(f"({_closing(t)})" for t in texts) if texts else "TRUE"

