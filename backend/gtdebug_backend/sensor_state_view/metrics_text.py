"""Text of a selection: condition or complete SELECT, the comment header of a query file, and the parts of a condition. Pure, stdlib only.

What the text may do is decided by the sensor_state module (locked, read-only DuckDB); nothing here is a safety check.
"""
from __future__ import annotations

import re

KEYS = ("title", "purpose", "by", "needs", "read", "saved")
MAX_TEXT = 8000                  # characters: a condition travels as one argument of a process (Windows: 32 K for the whole line)
MAX_PARTS = 20
_KEY = re.compile(r"\s*(" + "|".join(KEYS) + r")\s*:\s*(.*)$", re.I)
_TOKEN = re.compile(r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|--[^\n]*|/\*.*?\*/|->|[A-Za-z_][A-Za-z0-9_]*|.""", re.S)
_SELECT = re.compile(r"\(*\s*(select|with|from|values)\b", re.I)
_WHOLE = {"or", "case", "select", "lambda", "->", "$", "'", '"', ";"}      # with one of these the text stays one part


def read_header(text: str) -> tuple[dict[str, str], str]:
    """The ``-- key: value`` lines in front of a query and the query itself (its own comments stay)."""
    meta: dict[str, str] = {}
    last = ""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        if not s.startswith("--"):
            return meta, "\n".join(lines[i:]).strip()
        m = _KEY.match(s[2:])
        if m:
            last = m[1].lower()
            meta[last] = m[2].strip()
        elif last and re.match(r"\s{2,}\S", s[2:]):
            meta[last] = f"{meta[last]} {s[2:].strip()}".strip()
        else:
            last = ""
    return meta, ""


def is_select(text: str) -> bool:
    """A complete SELECT (its table is shown), not a condition (metrics are computed). Comments in front do not count."""
    return bool(_SELECT.match(re.sub(r"^(\s*(--[^\n]*(\n|$)|/\*.*?\*/))+", "", text, flags=re.S).lstrip()))


def condition_parts(text: str) -> list[str]:
    """``a AND b AND c`` as its parts, so that the module sees scene conditions on their own: it then counts only the frames they hold
    in and can say "0 of 2 recordings are on_highway". The parts are joined with AND again, so the meaning is the same. Whenever the
    text is not plainly a chain of ANDs (OR, CASE, comments, open brackets ...) it stays one part."""
    whole = [text.strip()]
    parts, start, depth, between = [], 0, 0, 0
    for m in _TOKEN.finditer(text):
        t = m[0].lower()
        if t.startswith(("--", "/*")):
            return whole
        if t in "([{":
            depth += 1
        elif t in ")]}":
            depth -= 1
            if depth < 0:
                return whole
        elif t in _WHOLE and (depth == 0 or t in ("'", '"', "$", ";")):
            return whole
        elif depth:
            continue
        elif t == "between":
            between += 1
        elif t == "and":
            if between:
                between -= 1
            else:
                parts.append(text[start:m.start()].strip())
                start = m.end()
    parts.append(text[start:].strip())
    return whole if depth or between or not all(parts) or len(parts) > MAX_PARTS else parts
