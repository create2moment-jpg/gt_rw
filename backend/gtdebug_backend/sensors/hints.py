"""Interpretation hints: knowledge/sensor_hints.json (curated, cited) as rules over point / box context.

Entry shape::

    {"id": "R-GHOST-MIRROR", "sensor": "radar|lidar|any", "scope": "point|box", "title": "...",
     "when": [{"f": "behind_static_boundary", "op": "true"}, {"f": "abs_vr_og", "op": ">", "v": 1.0}],
     "any": [[cond, ...], [cond, ...]]            (optional OR of AND-groups, combined with "when" by AND)
     "hint": "...", "physics": "...", "distinguish": "...", "source": "docs/sensors/radar.md#34-ghost-targets",
     "section": "radar.md 3.4", "confidence": "low|medium|high", "tags": [...]}

Operators: < <= > >= == != between outside abs< abs> in true false exists missing.
A condition on a field that is missing (None) is false, except ``missing``. Every match is a hint/hypothesis,
never a classification (docs/architecture/EVIDENCE_PLATFORM_DESIGN.md section 1).
"""
from __future__ import annotations

import json
import math
import os
import threading

from ..resources.registry import MappingCache
from .fields import canonical

OPS = ("<", "<=", ">", ">=", "==", "!=", "between", "outside", "abs<", "abs>", "in", "true", "false", "exists",
       "missing")
SCOPES = ("point", "box")
SENSORS = ("radar", "lidar", "any")
LABEL = "hint (hypothesis, not a classification)"
_lock = threading.Lock()
_cache: dict = {}
_reg = MappingCache("sensors.hints", _cache, max_items=8, lock=_lock)


def kb_path(workspace_root: str) -> str:
    return os.path.join(workspace_root, "knowledge", "sensor_hints.json")


def validate(kb: dict) -> list[str]:
    p: list[str] = []
    if not isinstance(kb, dict) or not isinstance(kb.get("entries"), list):
        return ["top level: expected {entries: [...]}"]
    seen = set()
    for i, e in enumerate(kb["entries"]):
        where = f"entries[{i}]"
        if not isinstance(e, dict):
            p.append(f"{where}: expected object")
            continue
        eid = e.get("id")
        where = f"entries[{i}] ({eid})"
        if not isinstance(eid, str) or not eid:
            p.append(f"{where}.id: expected string")
        elif eid in seen:
            p.append(f"{where}.id: duplicate")
        seen.add(eid)
        if e.get("scope") not in SCOPES:
            p.append(f"{where}.scope: expected one of {SCOPES}")
        if e.get("sensor") not in SENSORS:
            p.append(f"{where}.sensor: expected one of {SENSORS}")
        for k in ("title", "hint", "physics", "distinguish", "source"):
            if not isinstance(e.get(k), str) or not e[k].strip():
                p.append(f"{where}.{k}: expected non-empty string")
        if isinstance(e.get("source"), str) and not e["source"].startswith("docs/"):
            p.append(f"{where}.source: expected a docs/ path")
        groups = [e.get("when") or []] + list(e.get("any") or [])
        if not e.get("when") and not e.get("any"):
            p.append(f"{where}: needs 'when' or 'any' conditions")
        for g in groups:
            if not isinstance(g, list):
                p.append(f"{where}: condition group must be a list")
                continue
            for c in g:
                if not isinstance(c, dict) or not isinstance(c.get("f"), str) or c.get("op") not in OPS:
                    p.append(f"{where}: bad condition {c!r} (ops {OPS})")
                elif c["op"] in ("between", "outside") and not (isinstance(c.get("v"), list) and len(c["v"]) == 2):
                    p.append(f"{where}: {c['op']} needs v: [lo, hi]")
                elif c["op"] == "in" and not isinstance(c.get("v"), list):
                    p.append(f"{where}: in needs a list")
    return p


def load(workspace_root: str) -> dict:
    """{"kb": dict, "problems": [...], "path": str}; re-read when the file changes."""
    path = kb_path(workspace_root)
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return {"kb": {"entries": []}, "problems": [f"{path}: missing"], "path": path}
    with _lock:
        hit = _cache.get(path)
        if hit and hit["mtime"] == mtime:
            _reg.hits += 1
            return hit
    try:
        with open(path, "r", encoding="utf-8") as f:
            kb = json.load(f)
        problems = validate(kb)
    except (OSError, json.JSONDecodeError) as e:
        kb, problems = {"entries": []}, [f"{path}: {e}"]
    res = {"kb": kb, "problems": problems, "path": path, "mtime": mtime}
    with _lock:
        _cache[path] = res
    _reg.added(path)
    return res


def _num(v):
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    return None


def _lookup(ctx: dict, f: str):
    if f in ctx:
        return ctx[f]
    return ctx.get(canonical(f))


def cond_true(c: dict, ctx: dict) -> bool:
    op = c["op"]
    raw = _lookup(ctx, c["f"])
    if op == "missing":
        return raw is None
    if op == "exists":
        return raw is not None
    if raw is None:
        return False
    if op == "true":
        return bool(raw) is True
    if op == "false":
        return bool(raw) is False
    if op == "in":
        return raw in c["v"] or (_num(raw) is not None and _num(raw) in [_num(x) for x in c["v"]])
    if isinstance(raw, str):
        if op == "==":
            return raw == c.get("v")
        if op == "!=":
            return raw != c.get("v")
        return False
    x = _num(raw)
    if x is None:
        return False
    v = c.get("v")
    if op in ("between", "outside"):
        lo, hi = float(v[0]), float(v[1])
        inside = lo <= x <= hi
        return inside if op == "between" else not inside
    y = float(v)
    return {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y, "==": x == y, "!=": x != y,
            "abs<": abs(x) < y, "abs>": abs(x) > y}[op]


def _group_true(g: list, ctx: dict) -> bool:
    return all(cond_true(c, ctx) for c in g)


def matches(entry: dict, ctx: dict) -> bool:
    if entry.get("when") and not _group_true(entry["when"], ctx):
        return False
    if entry.get("any"):
        return any(_group_true(g, ctx) for g in entry["any"])
    return True


def evaluate(kb: dict, ctx: dict, scope: str, sensor_kind: str | None) -> list[dict]:
    """Matching entries (in file order) with the evidence values of their condition fields."""
    out = []
    for e in kb.get("entries", []):
        if e.get("scope") != scope:
            continue
        if e.get("sensor") not in ("any", sensor_kind) and not (scope == "box" and e.get("sensor") in SENSORS):
            continue
        if not matches(e, ctx):
            continue
        fields = []
        for g in [e.get("when") or []] + list(e.get("any") or []):
            for c in g:
                if c["f"] not in fields:
                    fields.append(c["f"])
        ev = {}
        for f in fields:
            v = _lookup(ctx, f)
            ev[f] = round(v, 4) if isinstance(v, float) and math.isfinite(v) else v
        out.append({"id": e["id"], "title": e["title"], "hint": e["hint"], "physics": e["physics"],
                    "distinguish": e["distinguish"], "source": e["source"], "section": e.get("section"),
                    "confidence": e.get("confidence", "low"), "tags": e.get("tags", []), "evidence": ev,
                    "label": LABEL})
    return out
