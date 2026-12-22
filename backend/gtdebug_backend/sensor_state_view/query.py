"""Filters, sorting and paging of the table as bound parameters, never as free SQL. Stdlib only.

A filter is the text ``column:op:value`` (``f=`` repeated in the request). The column must be a column of the store's
manifest (the whitelist); the operator one of ``OPS``; the value is converted to the column's type and sent as a bound
parameter. Column names are put into the statement only after the whitelist check, double-quoted with ``"`` doubled.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..api.errors import BadRequest

OPS = ("eq", "ne", "lt", "le", "gt", "ge", "in", "contains", "unknown", "known")
MAX_FILTERS = 12
MAX_IN = 50
MAX_TEXT = 200
MAX_LIMIT = 500
DEFAULT_LIMIT = 100
MAX_OFFSET = 50_000_000
NUMERIC = ("int", "real")


@dataclass(frozen=True)
class Filter:
    column: str
    op: str
    value: Any = None          # None for unknown / known; a list for in


def quote(name: str) -> str:
    """A whitelisted column name as an SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def _convert(text: str, typ: str, column: str) -> Any:
    if typ in NUMERIC:
        try:
            v = float(text)
        except ValueError:
            raise BadRequest(f"filter on {column}: {text[:40]!r} is not a number") from None
        if not math.isfinite(v):
            raise BadRequest(f"filter on {column}: {text[:40]!r} is not a finite number")
        return int(v) if typ == "int" and v == int(v) else v
    if typ == "bool":
        low = text.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        raise BadRequest(f"filter on {column}: use true or false, not {text[:40]!r}")
    if len(text) > MAX_TEXT or "\0" in text:
        raise BadRequest(f"filter on {column}: the text is too long or not text")
    return text


def parse_filters(raw: Sequence[str], types: Mapping[str, str]) -> list[Filter]:
    """``types``: the whitelist, column -> text | int | real | bool. Unknown column or operator: ``BadRequest`` naming the choices."""
    if len(raw) > MAX_FILTERS:
        raise BadRequest(f"at most {MAX_FILTERS} filters")
    out: list[Filter] = []
    for item in raw:
        parts = str(item).split(":", 2)
        if len(parts) < 2:
            raise BadRequest(f"filter {str(item)[:60]!r}: write column:op:value (ops: {', '.join(OPS)})")
        col, op = parts[0], parts[1]
        val = parts[2] if len(parts) == 3 else ""
        if col not in types:
            raise BadRequest(f"filter: there is no column {col[:60]!r} in this store (see the columns route)")
        if op not in OPS:
            raise BadRequest(f"filter on {col}: unknown operator {op[:20]!r} (use {', '.join(OPS)})")
        typ = types[col]
        if op in ("unknown", "known"):
            out.append(Filter(col, op))
        elif op == "in":
            items = [x for x in val.split(",") if x != ""]
            if not items or len(items) > MAX_IN:
                raise BadRequest(f"filter on {col}: in needs 1 to {MAX_IN} comma separated values")
            out.append(Filter(col, op, [_convert(x, typ, col) for x in items]))
        elif op == "contains":
            if typ != "text":
                raise BadRequest(f"filter on {col}: contains works on text columns only")
            out.append(Filter(col, op, _convert(val, typ, col)))
        else:
            if op in ("lt", "le", "gt", "ge") and typ == "bool":
                raise BadRequest(f"filter on {col}: {op} does not apply to a yes/no column")
            out.append(Filter(col, op, _convert(val, typ, col)))
    return out


_CMP = {"eq": "=", "ne": "<>", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}


def where_sql(filters: Sequence[Filter], ref: Callable[[str], str]) -> tuple[str, list[Any]]:
    """``(" WHERE ...", params)`` or ``("", [])``. ``ref(column)`` gives the qualified identifier of a whitelisted column.
    A value that is unknown (NULL) matches no comparison; ask for it with ``unknown``."""
    clauses: list[str] = []
    params: list[Any] = []
    for f in filters:
        c = ref(f.column)
        if f.op == "unknown":
            clauses.append(f"{c} IS NULL")
        elif f.op == "known":
            clauses.append(f"{c} IS NOT NULL")
        elif f.op == "in":
            clauses.append(f"{c} IN ({', '.join('?' for _ in f.value)})")
            params.extend(f.value)
        elif f.op == "contains":
            esc = str(f.value).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append(f"{c} ILIKE ? ESCAPE '\\'")
            params.append(f"%{esc}%")
        else:
            clauses.append(f"{c} {_CMP[f.op]} ?")
            params.append(f.value)
    return (" WHERE " + " AND ".join(clauses), params) if clauses else ("", [])


def page(offset: str | None, limit: str | None) -> tuple[int, int]:
    def num(text: str | None, default: int, hi: int, name: str) -> int:
        if text in (None, ""):
            return default
        try:
            v = int(str(text))
        except ValueError:
            raise BadRequest(f"{name} must be a whole number") from None
        if v < 0:
            raise BadRequest(f"{name} must not be negative")
        return min(v, hi)
    lim = num(limit, DEFAULT_LIMIT, MAX_LIMIT, "limit")
    return num(offset, 0, MAX_OFFSET, "offset"), max(1, lim)


def order_sql(sort: str | None, direction: str | None, types: Mapping[str, str], ref: Callable[[str], str], tie: str) -> str:
    """``" ORDER BY ..."`` with the sort column checked against the whitelist; unknown values last; ``tie`` makes it stable."""
    parts = []
    if sort:
        if sort not in types:
            raise BadRequest(f"sort: there is no column {sort[:60]!r} in this store")
        d = (direction or "asc").lower()
        if d not in ("asc", "desc"):
            raise BadRequest("dir must be asc or desc")
        parts.append(f"{ref(sort)} {d.upper()} NULLS LAST")
    if tie and tie != sort:
        parts.append(ref(tie))
    return " ORDER BY " + ", ".join(parts) if parts else ""
