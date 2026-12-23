"""What is noted about a run beside it (catalog entries of kind ``label``, written by the module's command ``label``): the training run its checkpoint is
from, the name of the checkpoint file, tags and a remark. Names are for people: the hash of the checkpoint stays what identifies a model, so two files
with one training run id and one name (``last.ckpt`` of a training that went on) are told apart here (``other_file``).
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

from ..api.errors import BadRequest, NotFound
from ..sensor_state_view import results as R

FIELDS = ("training_run", "checkpoint_name", "tags", "remark")
NOTHING: dict[str, Any] = {**dict.fromkeys(FIELDS), "other_file": False}
MAX_TEXT = 300


def _text(v: Any) -> str | None:
    if isinstance(v, list):
        v = ", ".join(x for x in v if isinstance(x, str) and x.strip())
    if not isinstance(v, str):
        return None
    return "".join(c for c in v if c.isprintable()).strip()[:MAX_TEXT] or None


def _nearest(newest: dict[str, dict[str, Any]], runs: dict[str, dict[str, Any]], rid: str) -> dict[str, Any] | None:
    """The note of the run, else of the nearest run it was appended from (as ``nearest_entry`` of the module)."""
    level, seen = [rid], set()
    while level:
        for r in level:
            if r in newest:
                return newest[r]
        seen.update(level)
        level = [x for r in level for x in runs.get(r, {}).get("appended_from") or [] if isinstance(x, str) and x not in seen]
    return None


def notes(catalog: list[dict[str, Any]], runs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """run id -> {``training_run``, ``checkpoint_name``, ``tags``, ``remark``: text or None, ``other_file``: another checkpoint file of this store has the
    same training run id and name}. ``runs``: the manifests by id; ``catalog``: every entry, oldest first."""
    newest = {e["id"]: e for e in catalog if e.get("kind") == "label"}
    out: dict[str, dict[str, Any]] = {}
    hashes: dict[tuple[str, str], set[str]] = {}
    for rid, run in runs.items():
        found = _nearest(newest, runs, rid) or {}
        out[rid] = {**{k: _text(found.get(k)) for k in FIELDS}, "other_file": False}
        sha = run.get("checkpoint_sha256")
        if out[rid]["training_run"] and out[rid]["checkpoint_name"] and isinstance(sha, str) and sha:
            hashes.setdefault(_key(out[rid]), set()).add(sha)
    for said in out.values():
        said["other_file"] = len(hashes.get(_key(said), ())) > 1
    return out


def notes_of(root: Path) -> dict[str, dict[str, Any]]:
    """``notes`` of every readable run of a store."""
    catalog = R._catalog(root)
    runs: dict[str, dict[str, Any]] = {}
    for e in R._entries(root, "run", catalog):
        with contextlib.suppress(BadRequest, NotFound):         # a damaged run hides only itself
            runs[e["id"]] = R.brief(root, e, "run")
    return notes(catalog, runs)


def _key(said: dict[str, Any]) -> tuple[str, str]:
    """A training run with and without its workspace in front is the same one."""
    return str(said["training_run"]).rpartition(":")[2], str(said["checkpoint_name"])
