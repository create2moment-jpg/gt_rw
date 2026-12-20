"""The layout document: schema, validation and TOML text. Stdlib only, no I/O.

A layout (TOML on disk, a plain dict in memory)::

    schema = "gtwb.layout/1"
    id = "focused"                       # = the file name without .toml
    title = "Focused analysis"
    description = "Run control, recompute and a few plots"
    tabs = ["launcher", "overview"]      # tabs shown, in this order; omitted = every tab; Settings is always shown
    start_tab = "launcher"
    based_on = "focused"                 # local copy of a repo layout (copy-on-write) ...
    based_on_sha = "<sha256 of the repo file when copied>"
    [values]                             # only appearance / camera / plot settings that are not per-run and not read-only
    "appearance.density" = "compact"
    [tab.player]
    panels = { side = false }            # panel name -> shown
    splits = { main = 0.7 }              # split name -> fraction of the first pane (0.05 .. 0.95)
    gadgets = ["camera:m", "bev_mini:s"]  # gadgets docked on the tab's right rail: "<id>[:s|m|l]", at most 4, no duplicates

``validate`` never trusts its input: unknown keys, bad names and out-of-range values are dropped with a warning; only a bad id or a
non-table document is an error.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Callable
from typing import Any

SCHEMA = "gtwb.layout/1"
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
TAB_RE = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_BYTES = 64 * 1024
MAX_TABS = 64
MAX_VALUES = 64
MAX_TAB_TABLES = 64
MAX_NAMES = 32
GADGET_RE = re.compile(r"^([a-z][a-z0-9_]{0,31})(?::([sml]))?$")
MAX_GADGETS = 4
SPLIT_MIN = 0.05
SPLIT_MAX = 0.95
ALLOWED_GROUPS = ("appearance", "camera", "plot")
NEVER_PREFIXES = ("layouts.", "ui.layout.")
TOP_KEYS = ("schema", "id", "title", "description", "tabs", "start_tab", "based_on", "based_on_sha", "values", "tab")

#: ``check_value(key, value) -> (clean value, None)`` or ``(None, reason)``; supplied by the extension (it knows the settings registry).
ValueCheck = Callable[[str, Any], "tuple[Any, str | None]"]


class LayoutError(ValueError):
    """A layout that cannot be used at all (bad id, not a table, too large, not TOML)."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def valid_id(v: Any) -> bool:
    return isinstance(v, str) and bool(ID_RE.fullmatch(v))


def allowed_group(group: str) -> bool:
    return group in ALLOWED_GROUPS


def key_allowed(key: str) -> bool:
    return not key.startswith(NEVER_PREFIXES)


def _text(v: Any, limit: int) -> str:
    return v.strip()[:limit] if isinstance(v, str) else ""


def validate(raw: Any, check_value: ValueCheck) -> tuple[dict, list[str]]:
    """(clean document, warnings). Raises LayoutError for an unusable document."""
    if not isinstance(raw, dict):
        raise LayoutError("a layout must be a table")
    warns: list[str] = []
    lid = raw.get("id")
    if not valid_id(lid):
        raise LayoutError(f"id must match {ID_RE.pattern} (lower case letters, digits, - and _; at most 40), got {lid!r}")
    for k in raw:
        if k not in TOP_KEYS:
            warns.append(f"unknown key {str(k)[:40]!r} ignored")
    doc: dict[str, Any] = {"schema": SCHEMA, "id": lid, "title": _text(raw.get("title"), 80) or lid,
                           "description": _text(raw.get("description"), 400)}
    tabs: list[str] | None = None
    if "tabs" in raw:
        src = raw["tabs"]
        if not isinstance(src, list):
            warns.append("tabs must be a list: every tab is shown")
        else:
            tabs = []
            for t in src[:MAX_TABS + 1]:
                if not isinstance(t, str) or not TAB_RE.fullmatch(t):
                    warns.append(f"tabs: {str(t)[:40]!r} is not a tab id, ignored")
                elif t in tabs:
                    warns.append(f"tabs: {t} listed twice, ignored")
                elif len(tabs) >= MAX_TABS:
                    warns.append(f"tabs: more than {MAX_TABS}, the rest ignored")
                    break
                else:
                    tabs.append(t)
    doc["tabs"] = tabs
    start = raw.get("start_tab", "")
    if start in (None, ""):
        start = ""
    elif not isinstance(start, str) or not TAB_RE.fullmatch(start):
        warns.append(f"start_tab {str(start)[:40]!r} is not a tab id, ignored")
        start = ""
    elif tabs is not None and start not in tabs and start != "settings":
        warns.append(f"start_tab {start} is not in tabs, ignored")
        start = ""
    doc["start_tab"] = start
    based = raw.get("based_on", "")
    if based and not valid_id(based):
        warns.append("based_on is not a layout id, ignored")
        based = ""
    sha = raw.get("based_on_sha", "")
    if sha and (not isinstance(sha, str) or not SHA_RE.fullmatch(sha)):
        warns.append("based_on_sha is not a sha256, ignored")
        sha = ""
    doc["based_on"] = based or ""
    doc["based_on_sha"] = sha if based else ""
    doc["values"] = _values(raw.get("values"), check_value, warns)
    doc["tab"] = _tab_tables(raw.get("tab"), warns)
    return doc, warns


def _values(src: Any, check_value: ValueCheck, warns: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if src is None:
        return out
    if not isinstance(src, dict):
        warns.append("values must be a table, ignored")
        return out
    for k, v in list(src.items())[:MAX_VALUES * 2]:
        if len(out) >= MAX_VALUES:
            warns.append(f"values: more than {MAX_VALUES}, the rest ignored")
            break
        if not isinstance(k, str) or len(k) > 80 or not key_allowed(k):
            warns.append(f"values: {str(k)[:40]!r} may not be set by a layout, ignored")
            continue
        clean, err = check_value(k, v)
        if err:
            warns.append(f"values: {k}: {err}, ignored")
            continue
        out[k] = clean
    return out


def _tab_tables(src: Any, warns: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if src is None:
        return out
    if not isinstance(src, dict):
        warns.append("tab must be a table, ignored")
        return out
    for tid, body in list(src.items())[:MAX_TAB_TABLES + 1]:
        if not isinstance(tid, str) or not TAB_RE.fullmatch(tid) or not isinstance(body, dict):
            warns.append(f"tab.{str(tid)[:40]}: not a tab table, ignored")
            continue
        if len(out) >= MAX_TAB_TABLES:
            warns.append(f"tab: more than {MAX_TAB_TABLES} tables, the rest ignored")
            break
        panels: dict[str, bool] = {}
        splits: dict[str, float] = {}
        for k in body:
            if k not in ("panels", "splits", "gadgets"):
                warns.append(f"tab.{tid}.{str(k)[:40]}: unknown key ignored")
        for name, v in _names(body.get("panels"), tid, "panels", warns):
            if isinstance(v, bool):
                panels[name] = v
            else:
                warns.append(f"tab.{tid}.panels.{name}: must be true or false, ignored")
        for name, v in _names(body.get("splits"), tid, "splits", warns):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not SPLIT_MIN <= v <= SPLIT_MAX:
                warns.append(f"tab.{tid}.splits.{name}: must be a number from {SPLIT_MIN} to {SPLIT_MAX}, ignored")
            else:
                splits[name] = round(float(v), 4)
        gadgets = _gadgets(body.get("gadgets"), tid, warns)
        if panels or splits or gadgets is not None:
            entry: dict[str, Any] = {"panels": panels, "splits": splits}
            if gadgets is not None:       # an empty list is kept: "no gadgets here", so a re-base does not bring back a repo layout's gadgets
                entry["gadgets"] = gadgets
            out[tid] = entry
    return out


def _gadgets(src: Any, tid: str, warns: list[str]) -> list[str] | None:
    """Clean list of ``"<id>[:s|m|l]"`` strings: bad entries, duplicate ids and more than MAX_GADGETS are dropped with a warning.
    None = no (usable) ``gadgets`` key; [] = an explicit empty list."""
    if src is None:
        return None
    if not isinstance(src, list):
        warns.append(f"tab.{tid}.gadgets must be a list, ignored")
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in src[:MAX_GADGETS * 4]:
        m = GADGET_RE.fullmatch(item) if isinstance(item, str) else None
        if m is None:
            warns.append(f"tab.{tid}.gadgets: {str(item)[:40]!r} is not a gadget (id[:s|m|l]), ignored")
        elif m.group(1) in seen:
            warns.append(f"tab.{tid}.gadgets: {m.group(1)} listed twice, ignored")
        elif len(out) >= MAX_GADGETS:
            warns.append(f"tab.{tid}.gadgets: more than {MAX_GADGETS}, the rest ignored")
            break
        else:
            seen.add(m.group(1))
            out.append(item)
    return out


def _names(src: Any, tid: str, what: str, warns: list[str]) -> list[tuple[str, Any]]:
    if src is None:
        return []
    if not isinstance(src, dict):
        warns.append(f"tab.{tid}.{what} must be a table, ignored")
        return []
    out: list[tuple[str, Any]] = []
    for name, v in src.items():
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            warns.append(f"tab.{tid}.{what}: {str(name)[:40]!r} is not a name, ignored")
        elif len(out) >= MAX_NAMES:
            warns.append(f"tab.{tid}.{what}: more than {MAX_NAMES} entries, the rest ignored")
            break
        else:
            out.append((name, v))
    return out


# ---------------------------------------------------------------------------------------------------------------- TOML text


def _val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise LayoutError(f"non-finite number {v!r} cannot be stored")
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)          # a JSON string is a valid TOML basic string
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_val(x) for x in v) + "]"
    raise LayoutError(f"cannot store {type(v).__name__} values")


def _inline(d: dict) -> str:
    return "{ " + ", ".join(f"{k} = {_val(d[k])}" for k in sorted(d)) + " }"


def dumps(doc: dict) -> str:
    """TOML text of a clean document (``validate`` output). Reads back to the same document."""
    lines = ["# GT Workbench layout (Settings > Layouts). Editing by hand is fine; invalid entries are ignored with a warning.",
             f"schema = {_val(SCHEMA)}", f"id = {_val(doc['id'])}", f"title = {_val(doc.get('title') or doc['id'])}"]
    if doc.get("description"):
        lines.append(f"description = {_val(doc['description'])}")
    if doc.get("tabs") is not None:
        lines.append(f"tabs = {_val(list(doc['tabs']))}")
    if doc.get("start_tab"):
        lines.append(f"start_tab = {_val(doc['start_tab'])}")
    if doc.get("based_on"):
        lines.append(f"based_on = {_val(doc['based_on'])}")
        if doc.get("based_on_sha"):
            lines.append(f"based_on_sha = {_val(doc['based_on_sha'])}")
    vals = doc.get("values") or {}
    if vals:
        lines += ["", "[values]"] + [f"{json.dumps(k)} = {_val(vals[k])}" for k in sorted(vals)]
    for tid in sorted(doc.get("tab") or {}):
        t = doc["tab"][tid]
        lines += ["", f"[tab.{tid}]"]
        if t.get("panels"):
            lines.append(f"panels = {_inline(t['panels'])}")
        if t.get("splits"):
            lines.append(f"splits = {_inline(t['splits'])}")
        if t.get("gadgets") is not None:
            lines.append(f"gadgets = {_val(list(t['gadgets']))}")
    text = "\n".join(lines) + "\n"
    tomllib.loads(text)               # never produce text that does not read back
    return text


def loads(text: str | bytes, check_value: ValueCheck) -> tuple[dict, list[str]]:
    """Parse + validate TOML text (size capped)."""
    data = text.encode("utf-8") if isinstance(text, str) else text
    if len(data) > MAX_BYTES:
        raise LayoutError(f"layout file larger than {MAX_BYTES // 1024} KiB")
    try:
        raw = tomllib.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise LayoutError(f"not valid TOML: {str(e)[:200]}") from e
    except Exception as e:        # RecursionError of deeply nested tables, or anything else the parser does not expect: never a 500
        raise LayoutError(f"cannot read the TOML ({type(e).__name__})") from e
    return validate(raw, check_value)
