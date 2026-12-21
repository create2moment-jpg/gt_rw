"""A solution file: parsing, validation and writing. Pure data, no settings and no plugin code here.

    [solution]
    id = "my_solution"                 # equals the file name
    title = "One line"
    description = "One line"           # optional
    plugins = ["task.det3d"]           # plugins this solution needs (optional)

    [config]                           # setting keys, any plugin; dotted or quoted
    aeb.vehicle_classes = ["car"]
    "eval.score_thr" = 0.4

Whether a key exists and its value is valid is decided by the settings registry, not here.
"""
from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..plugins.manifest import ID_RE as PLUGIN_ID_RE
from ..settings.userfile import toml_value

MAX_BYTES = 64 * 1024
MAX_KEYS = 500
MAX_ID = 48
MAX_DEPTH = 8          # segments of a setting key
ID_RE = re.compile(r"[a-z][a-z0-9_]{0,47}")


class SolutionError(ValueError):
    """The file is not a valid solution; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Solution:
    id: str
    title: str
    description: str = ""
    plugins: tuple[str, ...] = ()
    config: Mapping[str, Any] = field(default_factory=dict)     # setting key -> raw value


def _scalar(v: Any) -> bool:
    """A value that can be written back to a file and into a run record."""
    if isinstance(v, float):
        return math.isfinite(v)
    return isinstance(v, (bool, str)) or (isinstance(v, int) and abs(v) < 2 ** 63)


def _flatten(table: Mapping[str, Any], prefix: str, out: dict[str, Any], bad: list[str], depth: int = 0) -> None:
    for k, v in table.items():
        key = prefix + k
        if isinstance(v, dict):
            if depth >= MAX_DEPTH:
                bad.append(f"[config] {key[:80]}: nested too deeply")
            else:
                _flatten(v, key + ".", out, bad, depth + 1)
        elif not (all(map(_scalar, v)) if isinstance(v, list) else _scalar(v)):
            bad.append(f"[config] {key[:80]}: only finite numbers, text, true / false and lists of them are supported")
        elif key in out:
            bad.append(f"[config] {key}: set twice")
        else:
            out[key] = v


def _line(t: Mapping[str, Any], key: str, limit: int, bad: list[str], required: bool) -> str:
    v = t.get(key, "")
    if not isinstance(v, str) or len(v) > limit or (v and not v.isprintable()) or (required and not v.strip()):
        bad.append(f"[solution].{key}: expected one line of text (at most {limit} characters)")
        return ""
    return v.strip()


def validate(sid: str, meta: Mapping[str, Any], config: Any) -> Solution:
    """A Solution from its parts; :class:`SolutionError` lists every problem."""
    bad: list[str] = []
    if not isinstance(sid, str) or not ID_RE.fullmatch(sid):
        bad.append(f"[solution].id: must match {ID_RE.pattern}")
    title, desc = _line(meta, "title", 100, bad, True), _line(meta, "description", 500, bad, False)
    plugins = meta.get("plugins", [])
    if not isinstance(plugins, (list, tuple)) or any(not isinstance(p, str) or not PLUGIN_ID_RE.fullmatch(p) for p in plugins):
        bad.append("[solution].plugins: expected a list of plugin ids")
        plugins = []
    flat: dict[str, Any] = {}
    if isinstance(config, Mapping):
        _flatten(config, "", flat, bad)
    else:
        bad.append("[config]: expected a table")
    if len(flat) > MAX_KEYS:
        bad.append(f"[config]: more than {MAX_KEYS} keys")
    if bad:
        raise SolutionError(bad)
    return Solution(sid, title, desc, tuple(dict.fromkeys(plugins)), flat)


def parse(data: bytes, stem: str) -> Solution:
    """The solution in the file ``<stem>.toml``."""
    if len(data) > MAX_BYTES:
        raise SolutionError([f"larger than {MAX_BYTES} bytes"])
    try:
        doc = tomllib.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as e:      # also a plain ValueError: an integer with thousands of digits
        raise SolutionError([f"not valid TOML: {e}"]) from e
    bad = [f"unknown table or key {k!r}" for k in sorted(set(doc) - {"solution", "config"})]
    meta = doc.get("solution")
    if not isinstance(meta, dict):
        raise SolutionError([*bad, "[solution]: missing"])
    bad += [f"[solution]: unknown key {k!r}" for k in sorted(set(meta) - {"id", "title", "description", "plugins"})]
    if meta.get("id") != stem:
        bad.append(f"[solution].id: {str(meta.get('id'))[:MAX_ID]!r} differs from the file name {stem[:MAX_ID]!r}")
    try:
        sol = validate(stem, meta, doc.get("config", {}))
    except SolutionError as e:
        raise SolutionError([*bad, *e.problems]) from e
    if bad:
        raise SolutionError(bad)
    return sol


def dumps(sol: Solution) -> str:
    lines = ["# GT Workbench solution (features/solutions.md). Your own settings and GTWB_* variables win over these values.",
             "[solution]", f"id = {toml_value(sol.id)}", f"title = {toml_value(sol.title)}",
             f"description = {toml_value(sol.description)}", f"plugins = {toml_value(sol.plugins)}", "", "[config]"]
    lines += [f"{toml_value(k)} = {toml_value(sol.config[k])}" for k in sorted(sol.config)]
    return "\n".join(lines) + "\n"
