"""The results folders of the overnight runs: what is in each, and a trash for them (routes in ext/launcher.py; contract: worklog/run_menu.md).

A folder is only ever touched when a run in Run Control says that it wrote it (``results_folder.json``) and it looks like one: named by date and time, with
``night/state.json``. A rehearsal has no such name: its folder is the one the driver makes for it, ``<results>..._rehearsal`` with ``store.json`` and its state. So scene facts, datasets and folders someone chose by hand cannot be deleted here. Moving to the trash is one rename to ``_trash`` beside
the folder; only ``empty`` deletes, and only what its preview named.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterable
from typing import Any

from .store import BadRequest

STAMP = re.compile(r"(?:\d{4}_\d\d_\d\d|\d{8})_\d{6}")  # tools/sensor_state/run_folder.py
_TRASHED = re.compile(r"([^/\\]+)__(\d{8}T\d{6})(?:_\d+)?")
REHEARSAL = "_rehearsal"
_WORK = "_work_beside"  # in the trash: the work folder of a rehearsal that stood beside its store
TRASH = "_trash"
STATE_MAX = 64 << 20


def work_folders(folder: str, facts: dict[str, str]) -> list[str]:
    """Where the state of a run can be (``settings_from_env`` of tools/sensor_state/overnight.py): in its results folder, or beside the chosen one
    when the run has no folder of its own (``<results>.night``, with the name of the run and ``_rehearsal``)."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", facts.get("run", "")).strip("._")
    named, rehearsal = f"_{name}" if name not in ("", "night") else "", "_rehearsal" if facts.get("mode") == "rehearse" else ""
    chosen = facts.get("store", "").strip().rstrip("/\\")
    out = [os.path.join(folder, "night" + n) for n in ("", named)] if folder else []
    for own in (facts.get("folder", ""), chosen):   # a run of before the run folders says the results folder itself
        if own:
            out.append(f"{own}.night{named}{rehearsal}")
    return list(dict.fromkeys(out))


def _state(work: str) -> dict[str, Any]:
    path = os.path.join(work, "state.json")
    try:
        if os.path.getsize(path) > STATE_MAX:
            return {}
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def summary(folder: str, facts: dict[str, str] | None = None) -> dict[str, Any]:
    """What a night has evaluated; None where it is not known, then ``note`` says why."""
    places = work_folders(folder, facts or {})
    st = next((s for s in map(_state, places) if s), {})
    chunks = [c for c in (st.get("chunks") or {}).values() if isinstance(c, dict)]
    good = {h for c in chunks if c.get("frames") for h in c.get("hashes") or [] if h not in (c.get("missing") or [])}
    good |= {h for kept in (st.get("kept") or {}).values() for h in kept}
    note = "" if st else "The numbers of this run are not known: no readable state.json in " + ", ".join(places)
    return {"folder": folder, "note": note, "recordings": st.get("n_recordings"), "evaluated": len(good) if chunks or good else None, "left_out": len(st.get("left_out") or {}),
            "frames": sum(int(c.get("frames") or 0) for c in chunks) if chunks else None, "boxes": sum(int(c.get("boxes") or 0) for c in chunks) if chunks else None,
            "models": [str(m.get("run_name")) for m in (st.get("models") or {}).values() if isinstance(m, dict) and m.get("run_name")]}


def work_beside(facts: dict[str, str]) -> str:
    """The work folder of a rehearsal that is not inside its store ("" = it is inside, or there is none). Both go together: with its work alone the next
    rehearsal would take everything for done."""
    if facts.get("mode") != "rehearse" or facts.get("base", "").strip():   # a results folder of one model holds its work folder
        return ""
    last = work_folders("", facts)[-1:]
    return last[0] if last and last[0].endswith(REHEARSAL) and os.path.isdir(last[0]) and not os.path.islink(last[0]) else ""


def rehearsal_refusal(folder: str, facts: dict[str, str]) -> str:
    """As ``refusal``, of the folder of a rehearsal."""
    if not folder or not os.path.isdir(folder):
        return "its results folder is not there"
    if os.path.islink(folder) or facts.get("mode") != "rehearse" or not os.path.normpath(folder).endswith(REHEARSAL) or not os.path.isfile(os.path.join(folder, "store.json")):
        return "the folder does not look like the one of a rehearsal: delete it by hand"
    if not any(_state(w) for w in (*work_folders(folder, facts)[:2], work_beside(facts)) if w):
        return "the folder does not look like the results of a night"
    return ""


def refusal(folder: str) -> str:
    """Why this folder is not deleted from here; "" = it can be."""
    if not folder or not os.path.isdir(folder):
        return "its results folder is not there"
    if os.path.islink(folder) or not STAMP.fullmatch(os.path.basename(os.path.normpath(folder))):
        return "its results are not in a folder of their own (named by date and time): delete them by hand"
    if not os.path.isfile(os.path.join(folder, "night", "state.json")):
        return "the folder does not look like the results of a night"
    return ""


def measure(folder: str) -> tuple[int, bool]:
    """(bytes, everything could be read). Links are not followed."""
    total, bad = 0, []
    for root, _dirs, files in os.walk(folder, onerror=bad.append, followlinks=False):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError as exc:
                bad.append(exc)
    return total, not bad


def trash(folder: str, dry_run: bool, beside: str = "") -> dict[str, Any]:
    """``folder``: one that ``refusal`` or ``rehearsal_refusal`` allows. ``beside``: the work folder that goes with it."""
    size, complete = measure(folder)
    if beside:
        more, all_of_it = measure(beside)
        size, complete = size + more, complete and all_of_it
    out: dict[str, Any] = {"folder": folder, "bytes": size, "complete": complete, "dry_run": dry_run}
    if dry_run:
        return out
    folder = os.path.normpath(folder)
    bin_ = os.path.join(os.path.dirname(folder), TRASH)
    if os.path.islink(bin_):
        raise BadRequest(f"{bin_} is a link: nothing was moved")
    name = f"{os.path.basename(folder)}__{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"
    try:
        os.makedirs(bin_, exist_ok=True)
        tries = [name, *(f"{name}_{i}" for i in range(1, 10))]
        name = next(n for n in tries if not os.path.lexists(os.path.join(bin_, n)))
        os.rename(folder, os.path.join(bin_, name))
        if beside:
            try:
                os.rename(beside, os.path.join(bin_, name, _WORK))
            except OSError:
                os.rename(os.path.join(bin_, name), folder)   # both or none
                raise
    except (OSError, StopIteration) as exc:
        raise BadRequest(f"the folder could not be moved: {getattr(exc, 'strerror', None) or exc}") from exc
    return {**out, "trash_id": name}


def restore(folder: str, trash_id: str, beside: str = "") -> dict[str, Any]:
    """Back to where the run says it was. ``beside``: where its work folder stood."""
    folder = os.path.normpath(folder)
    m = _TRASHED.fullmatch(trash_id)
    if not m or m[1] != os.path.basename(folder):
        raise BadRequest("this entry of the trash does not belong to this run")
    source = os.path.join(os.path.dirname(folder), TRASH, trash_id)
    if os.path.lexists(folder):
        raise BadRequest(f"{folder} exists already")
    if not os.path.isdir(source) or os.path.islink(source):
        raise BadRequest("it is not in the trash any more")
    work = os.path.join(source, _WORK)
    if os.path.isdir(work) and (not beside or os.path.lexists(beside)):
        raise BadRequest(f"{beside or 'its work folder'} exists already or is not known")
    try:
        if os.path.isdir(work):
            os.rename(work, beside)
        try:
            os.rename(source, folder)
        except OSError:
            if beside and os.path.isdir(beside):
                os.rename(beside, work)   # both or none
            raise
    except OSError as exc:
        raise BadRequest(f"the folder could not be moved back: {exc.strerror or exc}") from exc
    return {"folder": folder}


def listing(folders: Iterable[tuple[str, str]]) -> list[dict[str, Any]]:
    """The trashed folders of these runs [(run, its results folder)], newest first."""
    of = {os.path.normpath(f): run for run, f in folders if f and (STAMP.fullmatch(os.path.basename(os.path.normpath(f))) or os.path.normpath(f).endswith(REHEARSAL))}
    out = []
    for parent in {os.path.dirname(f) for f in of}:
        bin_ = os.path.join(parent, TRASH)
        try:
            names = [] if os.path.islink(bin_) else os.listdir(bin_)
        except OSError:
            continue
        for name in names:
            m, path = _TRASHED.fullmatch(name), os.path.join(bin_, name)
            home = os.path.join(parent, m[1]) if m else ""
            if m and home in of and os.path.isdir(path) and not os.path.islink(path):
                size, complete = measure(path)
                out.append({"trash_id": name, "run": of[home], "folder": home, "bytes": size, "complete": complete,
                            "trashed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.strptime(m[2], "%Y%m%dT%H%M%S"))})
    return sorted(out, key=lambda x: x["trashed"], reverse=True)


def empty(folders: Iterable[tuple[str, str]], confirm: str = "", remove: Callable[[str], None] = shutil.rmtree) -> dict[str, Any]:
    """Without ``confirm`` the preview with its token; with it exactly these entries are deleted for good."""
    items = listing(folders)
    token = hashlib.sha256("\n".join(sorted(f"{x['folder']}|{x['trash_id']}:{x['bytes']}" for x in items)).encode()).hexdigest()
    out = {"items": items, "count": len(items), "bytes": sum(x["bytes"] for x in items), "complete": all(x["complete"] for x in items), "token": token}
    if not confirm:
        return out
    if confirm != token or not out["complete"]:
        raise BadRequest("the trash changed or could not be measured completely: nothing was deleted, look at it again")
    failed = []
    for x in items:
        try:
            remove(os.path.join(os.path.dirname(x["folder"]), TRASH, x["trash_id"]))
        except OSError as exc:
            failed.append(f"{x['trash_id']}: {exc.strerror or exc}")
    return {"deleted": len(items) - len(failed), "bytes": out["bytes"], "failed": failed}
