"""The check on unseen recordings of one training (standard library only).

Input is ``<training>/heldout/result.json`` (``gtdebug.train_heldout`` 1, written by ``tools/training_recorder/heldout.py``).
The file is checked and bounded before it is handed on: size, types, no NaN.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SCHEMA, VERSION = "gtdebug.train_heldout", 1
MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS, MAX_GROUPS, MAX_LINES, MAX_TEXT = 200, 100, 100, 600
STATUS = ("running", "finished", "partly")
STATES = ("ok", "too_few", "failed", "waiting", "captured")
NEVER = "This training has not been checked on unseen recordings yet."


class _Bad(ValueError):
    pass


def _no_constant(name: str) -> float:
    raise _Bad(f"the file holds {name}")


def _number(v: Any, what: str) -> float | int | None:
    if v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)):
        return v
    raise _Bad(f"{what} is not a number")


def _count(v: Any, what: str) -> int:
    if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
        return v
    raise _Bad(f"{what} is not a count")


def _text(v: Any, what: str) -> str:
    if isinstance(v, str) and len(v) <= MAX_TEXT:
        return v
    raise _Bad(f"{what} is not a text of at most {MAX_TEXT} characters")


def _list(v: Any, what: str, most: int) -> list[Any]:
    if isinstance(v, list) and len(v) <= most:
        return v
    raise _Bad(f"{what} is not a list of at most {most}")


def _group(v: Any) -> dict[str, Any]:
    if not isinstance(v, dict):
        raise _Bad("a group is not an object")
    return {"found": _count(v.get("found"), "found"), "labels": _count(v.get("labels"), "labels"),
            **{k: _number(v.get(k), k) for k in ("share", "change", "low", "high")}}


def _row(v: Any) -> dict[str, Any]:
    if not isinstance(v, dict) or v.get("state") not in STATES:
        raise _Bad("a step has no known state")
    groups = v.get("groups")
    if groups is not None and (not isinstance(groups, dict) or len(groups) > MAX_GROUPS):
        raise _Bad("the groups of a step are not usable")
    return {"step": _count(v.get("step"), "step"), "run": _text(v.get("run"), "run"), "state": v["state"], "why": _text(v.get("why"), "why"),
            "limit": _number(v.get("limit"), "limit"), "false_per_frame": _number(v.get("false_per_frame"), "false_per_frame"),
            "groups": None if groups is None else {_text(k, "group"): _group(g) for k, g in groups.items()}}


def _document(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise _Bad("the file is not a check on unseen recordings")
    if doc.get("version") != VERSION:
        raise _Bad(f"the file has version {str(doc.get('version'))[:20]}, this workbench reads version {VERSION}: update it")
    if doc.get("status") not in STATUS:
        raise _Bad("the file has no known status")
    ref = doc.get("reference_step")
    return {"schema": SCHEMA, "version": VERSION, "status": doc["status"], "rehearsal": bool(doc.get("rehearsal")),
            **{k: _text(doc.get(k), k) for k in ("training", "config", "dataset", "split", "updated")},
            **{k: _count(doc.get(k), k) for k in ("dataset_version", "recordings", "recordings_asked", "frames", "frames_per_recording")},
            "reference_step": None if ref is None else _count(ref, "reference_step"),
            "false_per_frame": _number(doc.get("false_per_frame"), "false_per_frame"),
            "rows": [_row(r) for r in _list(doc.get("rows"), "rows", MAX_ROWS)],
            **{k: [_text(s, k) for s in _list(doc.get(k), k, MAX_LINES)] for k in ("sentences", "notes")}}


def read(folder: Path) -> dict[str, Any]:
    """``folder``: one recorded training. Returns {"heldout": document, "why": ""} or {"heldout": None, "why": reason}."""
    path = folder / "heldout" / "result.json"
    try:
        if path.stat().st_size > MAX_BYTES:
            return {"heldout": None, "why": f"The result is larger than {MAX_BYTES // 2**20} MB and is not read."}
        doc = json.loads(path.read_text(encoding="utf-8"), parse_constant=_no_constant)
        return {"heldout": _document(doc), "why": ""}
    except FileNotFoundError:
        return {"heldout": None, "why": NEVER}
    except _Bad as e:
        return {"heldout": None, "why": f"The result cannot be shown: {e}."}
    except (OSError, ValueError, RecursionError):
        return {"heldout": None, "why": "The result cannot be read. Start the check again."}
