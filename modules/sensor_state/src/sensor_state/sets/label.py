"""``label``: notes about a run that are not part of it (DR-44): which training made the checkpoint, the name of the checkpoint file, tags, a remark.

The identity of the model stays the sha256 in the manifest of the run. A label is one small catalog entry of kind ``label`` with everything that is
noted; it is never rewritten: a later entry holds the whole note again, and the latest one counts. The run, its id and its files stay as they are.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from sensor_state.core.errors import UsageError
from sensor_state.sets.resolve import find_run
from sensor_state.store import append_catalog
from sensor_state.store.location import Location
from sensor_state.store.manifest import catalog_entries, nearest_entry

KIND = "label"
FIELDS = ("training_run", "checkpoint_name", "tags", "remark")
MAX_TAGS = 16
_TRAINING_RUN = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_.-]{0,63}:)?[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_CHECKPOINT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.=+-]{0,191}")
_TEXT = re.compile(r"[^\x00-\x1f\x7f]*")


def _checked(training_run: str | None, checkpoint_name: str | None, tags: Sequence[str] | None, remark: str | None) -> dict[str, Any]:
    """The given values, checked. A value that is not given is not in the answer."""
    if (training_run is None) != (checkpoint_name is None):
        raise UsageError("--training-run and --checkpoint-name belong together: a training has several checkpoints")
    given: dict[str, Any] = {}
    if training_run is not None and checkpoint_name is not None:
        if not _TRAINING_RUN.fullmatch(training_run):
            raise UsageError("--training-run: letters, digits, _ . - (optionally <workspace>:<run id>), starting with a letter or digit")
        if not _CHECKPOINT.fullmatch(checkpoint_name):
            raise UsageError("--checkpoint-name: the name of a file without its folder (letters, digits, _ . = + -)")
        given.update(training_run=training_run, checkpoint_name=checkpoint_name)
    if tags is not None:
        clean = list(dict.fromkeys(t.strip() for t in tags if t.strip()))
        if len(clean) > MAX_TAGS or any(len(t) > 64 or "," in t or not _TEXT.fullmatch(t) for t in clean):
            raise UsageError(f"--tag: at most {MAX_TAGS} tags of at most 64 characters, without commas or line breaks")
        given["tags"] = clean
    if remark is not None:
        if len(remark) > 300 or not _TEXT.fullmatch(remark):
            raise UsageError("--remark: one line of at most 300 characters")
        given["remark"] = remark.strip()
    if not given:
        raise UsageError("nothing to note: give --training-run with --checkpoint-name, --tag or --remark")
    return given


def short_run(training_run: str | None) -> str:
    """The id of a training run as it is shown: without its workspace, a long one cut (a uuid to its first part)."""
    ident = (training_run or "").rpartition(":")[2]
    if re.fullmatch(r"[0-9a-f]{8}-?[0-9a-f-]{20,}", ident):
        return ident[:8]
    return ident if len(ident) <= 24 else ident[:23] + "\u2026"


def label_of(loc: Location, run_id: str) -> dict[str, Any]:
    """What is noted about a run: ``training_run``, ``checkpoint_name``, ``tags``, ``remark``; None and [] where nothing is. A run that continues an
    earlier one (``add-run --append``) is the same model: without a label of its own it has the one of the earlier run."""
    found = nearest_entry(loc, KIND, run_id)
    e = found[1] if found else {}
    tags = e.get("tags")
    text = {k: e[k] if isinstance(e.get(k), str) and e[k] else None for k in ("training_run", "checkpoint_name", "remark")}
    return {"training_run": text["training_run"], "checkpoint_name": text["checkpoint_name"], "tags": [t for t in tags if isinstance(t, str)] if isinstance(tags, list) else [],
            "remark": text["remark"]}


def label_lines(said: Mapping[str, Any]) -> list[str]:
    """The label in words, one line per part; empty without one. The tool's own files only: a tag or a remark is free text."""
    out = [f"Training run {said['training_run']}, checkpoint file {said['checkpoint_name']}."] if said.get("training_run") else []
    out += [f"Tags: {', '.join(said['tags'])}."] if said.get("tags") else []
    return out + ([f"Remark: {said['remark']}"] if said.get("remark") else [])


def label(loc: Location, run: str, *, training_run: str | None = None, checkpoint_name: str | None = None, tags: Sequence[str] | None = None,
          remark: str | None = None) -> dict[str, Any]:
    """Note something about a run (id, start of an id or name). A given value replaces the earlier one (no tags, an empty remark: removed), the others
    stay. The same again writes nothing."""
    given = _checked(training_run, checkpoint_name, tags, remark)
    run_id, _ = find_run(loc, run)
    before = label_of(loc, run_id)
    after = {**before, **given, "remark": given.get("remark", before["remark"]) or None}
    own = any(e["id"] == run_id for e in catalog_entries(loc, KIND))
    changed = after != before or not own
    if changed:
        append_catalog(loc, KIND, run_id, {"run_id": run_id, **after})
    return {"status": "written" if changed else "nothing_to_do", "run_id": run_id, "label": after}


def take_label(src: Location, dst: Location, run_id: str) -> bool:
    """Give ``dst`` what ``src`` has noted about the run. What ``dst`` has noted itself stays. True: something was written."""
    found = nearest_entry(src, KIND, run_id)
    if found is None or nearest_entry(dst, KIND, run_id) is not None:
        return False
    append_catalog(dst, KIND, run_id, {"run_id": run_id, **label_of(src, run_id)})
    return True
