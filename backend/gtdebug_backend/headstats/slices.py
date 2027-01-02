"""Loss and hits by class, distance and size, from ``<training>/ledger/slices.jsonl`` (standard library only).

One line per flush holds sums since the last one: ``{"b0", "b1", "kinds": {kind: {"c": [cell], "fb": [...]}}}`` with
cell = ``[class, range bin, length bin, labels, objects loss sum, found, distance sum m, recordings in this flush]`` and
``fb`` = ``[class, range bin of the predicted centre, false boxes]``. Only the last half of the run is added up. The
recordings of a cell over several flushes cannot be told apart: the largest count of one flush is a lower bound.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import read as R
from .ledger_checks import div, finite

MAX_BYTES = 400 * 1024 * 1024
GREY_LABELS = 200
BINS = {"range": [30, 60, 100], "length": [1.5, 6]}
CELL = 8


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    if path.stat().st_size > MAX_BYTES:
        raise R.Unreadable(f"{path.name} is larger than {MAX_BYTES // 2**20} MB")
    out = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and finite(row.get("b0")) and finite(row.get("b1")) and isinstance(row.get("kinds"), dict):
                out.append(row)
    return out


def _numbers(items: Any, size: int) -> list[list[float]]:
    return [x for x in items if isinstance(x, list) and len(x) >= size and all(map(finite, x[:size]))] if isinstance(items, list) else []


def _add(total: dict[tuple, list[float]], key: tuple, values: list[float], most: float) -> None:
    s = total.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0])          # labels, loss, found, distance, recordings
    for i in range(4):
        s[i] += values[i]
    s[4] = max(s[4], most)


def _rows(total: dict[tuple, list[float]], name: str, false: dict[tuple, float] | None) -> list[dict[str, Any]]:
    out = []
    for (kind, cls, b), (labels, loss, found, dist, recordings) in sorted(total.items()):
        row = {"kind": kind, "class": cls, name: b, "labels": int(labels), "obj": div(loss, labels), "found": div(found, labels), "dist": div(dist, labels),
               "recordings_at_least": int(recordings), "grey": labels < GREY_LABELS}
        if false is not None:
            row["false"] = int(false.get((kind, cls, b), 0))
        out.append(row)
    return out


def read(folder: Path) -> dict[str, Any]:
    """{"rows": class x distance, "length": class x size} over the last half; empty lists when nothing was written."""
    lines = _lines(folder / "slices.jsonl")
    half = max((r["b1"] for r in lines), default=0) / 2
    by_range: dict[tuple, list[float]] = {}
    by_length: dict[tuple, list[float]] = {}
    false: dict[tuple, float] = {}
    for row in lines:
        if (row["b0"] + row["b1"]) / 2 <= half:
            continue
        for kind, part in row["kinds"].items():
            if not isinstance(part, dict):
                continue
            here: dict[tuple, float] = {}                            # recordings of a (class, distance) cell in this flush
            cells = _numbers(part.get("c"), CELL)
            for c in cells:
                here[int(c[0]), int(c[1])] = max(here.get((int(c[0]), int(c[1])), 0), c[7])
            for cls, rng, length, labels, loss, found, dist, recordings in (c[:CELL] for c in cells):
                _add(by_range, (kind, int(cls), int(rng)), [labels, loss, found, dist], here[int(cls), int(rng)])
                _add(by_length, (kind, int(cls), int(length)), [labels, loss, found, dist], recordings)
            for cls, rng, count in (f[:3] for f in _numbers(part.get("fb"), 3)):
                false[kind, int(cls), int(rng)] = false.get((kind, int(cls), int(rng)), 0) + count
    return {"rows": _rows(by_range, "range", false), "length": _rows(by_length, "length", None)}


def answer(data: dict[str, Any], start: dict[str, Any]) -> dict[str, Any]:
    """With the names of the classes and the edges of the bins of ``start.json``."""
    names = [str(c) for c in start.get("classes") or []]
    bins = start.get("bins") if isinstance(start.get("bins"), dict) else {}
    assert isinstance(bins, dict)
    edges = {k: [x for x in bins.get(k) or v if finite(x)] for k, v in BINS.items()}
    return {"classes": names, "bins": edges, **data}
