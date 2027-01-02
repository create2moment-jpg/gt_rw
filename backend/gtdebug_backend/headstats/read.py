"""One recorded training -> columns a chart can draw (standard library only).

A look holds sums and counts of one batch. Looks are put together in up to ``bins`` stretches of equal length and their
sums are added, so every label weighs the same and a stretch without any label is a gap, not a zero.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

SCHEMA, VERSION = "gtdebug.head_stats", 1
ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,80}$")
MAX_BYTES = 200 * 1024 * 1024
STALE_S = 1800        # no news for so long: the training is not running any more


class Unreadable(ValueError):
    """The recording cannot be read; the text says why."""


def _meta(folder: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("schema") == SCHEMA else None


def status(meta: dict[str, Any], folder: Path, now: float | None = None) -> str:
    s = str(meta.get("status", "?"))
    if s != "running":
        return s
    try:
        age = (time.time() if now is None else now) - (folder / "meta.json").stat().st_mtime
    except OSError:
        return s
    return s if age < STALE_S else "stopped without an end"


def list_runs(root: Path) -> list[dict[str, Any]]:
    out = []
    if not root.is_dir():
        return out
    for d in root.iterdir():
        meta = _meta(d / "head") if ID.match(d.name) else None
        if meta:
            out.append({"id": d.name, "status": status(meta, d / "head"), "step": meta.get("step", 0), "looks": meta.get("looks", 0),
                        "started": str(meta.get("started", "")), "note": str(meta.get("note", "")), "problems": len(meta.get("problems") or [])})
    return sorted(out, key=lambda r: r["started"], reverse=True)


def _lines(path: Path) -> list[dict[str, Any]]:
    """All whole lines; the last one of a running training may be cut off."""
    if not path.is_file():
        return []
    if path.stat().st_size > MAX_BYTES:
        raise Unreadable(f"{path.name} is larger than {MAX_BYTES // 2**20} MB")
    out = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("step"), int):
                out.append(row)
    return out


def _bins(rows: list[dict[str, Any]], n: int) -> list[list[dict[str, Any]]]:
    if not rows:
        return []
    lo, hi = rows[0]["step"], max(r["step"] for r in rows)
    width = max(1.0, (hi - lo + 1) / n)
    groups: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(int((r["step"] - lo) / width), []).append(r)
    return [groups[k] for k in sorted(groups)]


def columns(rows: list[dict[str, Any]], kind: str, bins: int) -> dict[str, Any]:
    """{"x": last step of each stretch, "series": {name: {"v": [value | None], "n": [count]}}}."""
    groups = _bins([r for r in rows if r.get("kind") == kind], bins)
    names = sorted({k for g in groups for r in g for k in (r.get("values") or {})})
    series: dict[str, Any] = {}
    for name in names:
        vals, ns = [], []
        for g in groups:
            total = count = 0.0
            for r in g:
                v = r["values"].get(name)
                if v is None:
                    continue
                if kind == "look":
                    total, count = total + v[0], count + v[1]
                else:
                    total, count = total + v[0] * v[2], count + v[2]
            value = total / count if count > 0 else None
            if value is not None and name.startswith("move2/"):
                value = max(0.0, value) ** 0.5
            vals.append(None if value is None else float(f"{value:.5g}"))
            ns.append(round(count, 3))
        series[name.replace("move2/", "move/")] = {"v": vals, "n": ns}
    return {"x": [max(r["step"] for r in g) for g in groups], "series": series}


def load(root: Path, run: str, bins: int = 30) -> dict[str, Any]:
    if not ID.match(run):
        raise Unreadable("not a training name")
    folder = root / run / "head"
    meta = _meta(folder)
    if meta is None:
        raise FileNotFoundError(run)
    if int(meta.get("version", 0)) > VERSION:
        raise Unreadable("recorded by a newer version of the recorder: update the workbench")
    rows, pts = _lines(folder / "head_stats.jsonl"), _lines(folder / "points.jsonl")
    meta = {**meta, "status": status(meta, folder)}
    saved = root / run / "checkpoints"
    return {"id": run, "meta": meta, "look": columns(rows, "look", bins), "all": columns(rows, "all", bins),
            "points": {"start": pts[0], "now": pts[-1]} if pts else None,
            "checkpoints": sorted(f for f in os.listdir(saved) if f.endswith(".ckpt")) if saved.is_dir() else []}
