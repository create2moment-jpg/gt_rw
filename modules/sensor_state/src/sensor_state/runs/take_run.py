"""``take-run``: copy a run with its match sets from any store into a results folder (DR-43). Same ids, the source is only read.

Order: the files of the run (hash checked), its sensor set, its manifest and catalog entry; then every match set on its own in the same way. A copy
that was stopped shows nothing of the run, or the whole run; the next call continues it. The boxes of a run cost a GPU, a match set only a CPU: one
that is damaged, or whose dataset version the base does not have, stays behind and never keeps the run back.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from sensor_state.core.errors import Problem, SensorStateError, UsageError
from sensor_state.core.redact import safe_error
from sensor_state.store import append_catalog, catalog_entries, read_unit
from sensor_state.store.combine import Objects, copy_object
from sensor_state.store.location import Location
from sensor_state.store.manifest import TO_COMPARE, UNIT_DIRS, catalog_ids

_OBJECT = re.compile(r"objects/[0-9A-Za-z_]+\.[0-9A-Za-z]+")
_DAMAGED = "the file {file} of the source differs from its manifest (damaged)"
_RUN_STAYS = "{why}: the run was not taken. Copy the source again, or import the saved boxes again"


def _copy_files(manifest: Mapping[str, Any], src: Location, dst: Location, here: Objects) -> int:
    """Copy the files of a unit that ``dst`` does not have. One that is missing or points out of ``objects/`` is refused before any is copied."""
    todo = []
    for entry in manifest["files"].values():
        for f in entry["recordings"].values():
            rel = str(f.get("file"))
            if not _OBJECT.fullmatch(rel):
                raise UsageError(f"the manifest names '{rel}', which is no file of objects/")
            if here.finished(rel, f["bytes"]):
                continue
            if not src.is_file(src.path(rel)) or not src.is_file(src.path(rel.rsplit(".", 1)[0] + ".json")):
                raise UsageError(f"the file {rel} of the source is missing")
            todo.append(f)
    return sum(copy_object(src, dst, f, here, refusal=_DAMAGED) for f in todo)


def _show(src: Location, dst: Location, kind: str, entry: Mapping[str, Any]) -> bool:
    """Make a unit visible whose files are there: its manifest as it is, then the catalog entry. False: it was visible already."""
    rel = f"{UNIT_DIRS[kind]}/{entry['id']}/manifest.json"
    there = next((e for e in catalog_entries(dst, kind) if e["id"] == entry["id"]), None)
    if there is not None and not (there.get(TO_COMPARE) and not entry.get(TO_COMPARE)):  # one that was only for a comparison here stands for the run there
        return False
    if there is None:
        dst.put_small(dst.path(rel), src.read_bytes(src.path(rel)))
    append_catalog(dst, kind, entry["id"], {**{k: v for k, v in entry.items() if k not in ("kind", "id", "created_utc")}, "manifest": rel})
    return True


def _older_note(dst: Location, run: Mapping[str, Any], before: str | None) -> str | None:
    """The run that came last answers when none is named; say so when it was made before the one that answered until now."""
    if before is None:
        return None
    other = read_unit(dst, "run", before)[1]  # type: ignore[index]
    if not str(run.get("created_utc", "")) < str(other.get("created_utc", "")):
        return None
    return (f"this run is older than run {before[:8]} ({other.get('run_name') or 'no name'}), which was here before. A command without --run uses the run "
            "that came last, so now this one: name the run you mean")


def take_run(src: Location, dst: Location, run_entry: Mapping[str, Any], put_set: Callable[[], bool] = lambda: False) -> tuple[dict[str, Any], list[Problem]]:
    """Copy the run of ``run_entry`` (its catalog entry in ``src``) into the results folder ``dst`` (opened with its base). ``put_set`` writes the
    sensor set of the run; it is called when the files of the run are there and before the run can be seen."""
    run_id = run_entry["id"]
    run = read_unit(src, "run", run_id)[1]  # type: ignore[index]
    before = next(reversed(catalog_ids(dst, "run")), None)
    here = Objects(dst)
    try:
        copied = _copy_files(run, src, dst, here)
    except UsageError as exc:
        raise UsageError(_RUN_STAYS.format(why=exc)) from exc
    changed = put_set()
    new = _show(src, dst, "run", run_entry)
    changed |= new

    known, there = set(catalog_ids(dst, "dataset")), set(catalog_ids(dst, "match"))
    taken: dict[str, str] = {}  # match set -> dataset version
    missing: set[str] = set()
    bad: dict[str, str] = {}
    for entry in [e for e in catalog_entries(src, "match") if e.get("run_id") == run_id]:  # oldest first, so the newest stays the newest
        ident = entry["id"]
        try:
            manifest = read_unit(dst if ident in there else src, "match", ident)[1]  # type: ignore[index]
            version = str(manifest["dataset_version"])
            if version not in known:
                missing.add(version)
                continue
            copied += _copy_files(manifest, src, dst, here)
            changed |= _show(src, dst, "match", entry)
            taken[ident] = version
        except Exception as exc:  # whatever is wrong with a match set of the source, the run is there
            bad[ident] = str(exc) if isinstance(exc, SensorStateError) else safe_error(exc)

    left = []
    if missing:
        left.append(f"the base does not have dataset version {', '.join(v[:8] for v in sorted(missing))}, which the run was matched to: the match sets on it "
                    "stay behind")
    left += [f"match set {i[:8]} stays behind: {why}" for i, why in bad.items()]
    notes = [n for n in (_older_note(dst, run, before) if new else None,) if n]
    problems: list[Problem] = []
    if dst.pinned in taken.values():
        notes += left
    elif left:
        problems = [Problem("MATCH_NOT_TAKEN", "", f"{text}. Use match on this folder (no GPU, no new evaluation)") for text in left]
    else:
        notes.append(f"the run has no match set on dataset version {str(dst.pinned)[:8]}, which this folder works on: use match on it (no GPU)")
    return {"status": "taken" if changed or copied else "nothing_to_do", "run_id": run_id, "run_name": run_entry.get("run_name", ""),
            "recordings": run["recordings"]["n"], "copied_files": copied, "match_sets": sorted(taken), "dataset_versions_missing": sorted(missing),
            "notes": notes}, problems
