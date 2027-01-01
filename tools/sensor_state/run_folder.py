"""Which folder an overnight run writes to: one per run, named by date and time, below the chosen results folder.

A stopped run goes on in its folder when its settings are the same; else a new folder is made. The scene facts are shared by all runs. The
driver (``overnight.py``) decides with ``choose``; the form of Run Control asks ``forecast``, which knows less and says so. Standard library
only, nothing is written here except by ``create``. Plan and reasons: worklog/run_folders.md.

    p = places("/data/results", "")               # facts=/data/results/scene_facts, runs=/data/results
    c = choose(p, "resume", sig, eval_range=[])   # c.folder=None: a new one is needed, c.reason says why
    folder = c.folder or create(p.runs)
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STAMP = re.compile(r"(?:\d{4}_\d\d_\d\d|\d{8})_\d{6}")  # 2026_12_30_174639; older runs have the date in one piece. By name, the new ones come after the old
FACTS = "scene_facts"
MAX_RUNS = 300  # newest first: older ones are not looked at
NAMES = {"data": "dataset folder", "config": "config", "hashes": "recordings", "batch": "batch", "chunk": "recordings per evaluator run", "cameras": "cameras",
         "split": "split", "version": "dataset version", "labels": "labels", "ckpts": "checkpoint", "asked": "evaluator options", "environment": "environment",
         "input": "input folder", "max_boxes": "box limit"}


class FolderProblem(Exception):
    """The chosen folder cannot be used; the text names the field to change."""


@dataclass(frozen=True)
class Places:
    facts: str  # the store with the scene facts
    runs: str  # the folder the run folders are in; "" = ``root`` is the folder of one run, as before this module
    build: bool  # may missing facts be computed in ``facts``


@dataclass(frozen=True)
class Choice:
    folder: Path | None  # None = a new one
    reason: str
    done: tuple[int, int] = (0, 0)  # chunks done, chunks started


def read_json(path: Path) -> dict[str, Any]:
    """The object in a file; {} when it is missing, damaged or something else."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _entries(folder: Path) -> list[Path]:
    try:
        return sorted(folder.iterdir(), key=lambda p: p.name, reverse=True) if folder.is_dir() else []
    except OSError as exc:
        raise FolderProblem(f"the results folder {folder} cannot be read: {exc.strerror or exc}") from None


def places(root: str, base: str) -> Places:
    """Where the facts and the runs of the chosen results folder ``root`` are. ``base``: the store given as "Sensor state, read-only"."""
    r = Path(root)
    if (r / "link.json").exists():
        return Places(base, "", False)
    if base:
        return Places(base, str(r), False)
    if (r / "store.json").is_file():
        return Places(str(r), str(r) + "_results", True)
    own = r / FACTS
    if not (own / "store.json").is_file():
        for x in _entries(r):
            if x.name == FACTS or x.name.startswith((".", "_")):  # _trash, _compare: made by the workbench
                continue
            there = str((read_json(x / "link.json").get("base") or {}).get("path") or "")
            if there:
                raise FolderProblem(f"the runs in {root} use other scene facts: choose their store in the field Sensor state, read-only (it was {(x / there).resolve()})")
            if (x / "store.json").is_file():
                raise FolderProblem(f"{root} holds the store {x.name}: choose that folder as Results folder, or a new one")
            if not STAMP.fullmatch(x.name):
                raise FolderProblem(f"{root} holds other files ({x.name}): choose a new or empty Results folder")
    return Places(str(own), str(r), True)


def comparable(sig: dict[str, Any], state: dict[str, Any] | None = None) -> dict[str, Any]:
    """The settings that must be the same. A checkpoint counts by its content: its name in ``sig`` is the name of the run folder."""
    out = {**sig, "labels": sig.get("labels", "auto"), "ckpts": [c[1] for c in sig.get("ckpts", [])]}
    if state is not None and "asked" not in out:  # a run from before this module: its chunks know it
        asked = {c.get("asked") for c in (state.get("chunks") or {}).values()} - {None}
        if len(asked) == 1:
            out["asked"] = asked.pop()
    return out


def differs(sig: dict[str, Any], state: dict[str, Any]) -> list[str]:
    """Names of the settings that are not as in the first start of the run. What an older run did not note is no difference."""
    old, new = comparable(state.get("sig") or {}, state), comparable(sig)
    return [NAMES.get(k, k) for k in new if k in old and old[k] != new[k]]


def finished(work: Path, state: dict[str, Any]) -> bool:
    """Did the run come to its end, with nothing that another start would evaluate again?"""
    try:
        said = (work / "status.txt").read_text(encoding="utf-8").split(maxsplit=2)[2]
    except (OSError, IndexError, ValueError):
        return False

    def again(c: dict[str, Any]) -> bool:
        if c.get("mixed"):  # the same settings give the same
            return False
        return c.get("status") not in ("done", "incomplete") or (c.get("status") == "incomplete" and c.get("attempts", 1) < 2)

    return said.startswith("finished") and not any(again(c) for c in (state.get("chunks") or {}).values())


def runs_of(folder: str) -> list[tuple[Path, Path, dict[str, Any]]]:
    """(run folder, its work folder, its state), newest first; only folders with a readable state."""
    found = [x for x in _entries(Path(folder)) if STAMP.fullmatch(x.name) and x.is_dir()][:MAX_RUNS]
    return [(x, x / "night", st) for x in found if (st := read_json(x / "night" / "state.json")).get("sig")]


def _done(state: dict[str, Any]) -> tuple[int, int]:
    chunks = (state.get("chunks") or {}).values()
    return sum(c.get("status") == "done" for c in chunks), len(chunks)


def choose(p: Places, mode: str, sig: dict[str, Any], eval_range: list[str]) -> Choice:
    """The run that goes on, or ``folder=None`` for a new one. ``mode``: resume | new."""
    if mode == "new":
        return Choice(None, "from the beginning, as chosen")
    why = "no earlier run here"
    for i, (folder, work, state) in enumerate(runs_of(p.runs)):
        diff, ended = differs(sig, state), finished(work, state)
        if not diff and not ended:
            return Choice(folder, "it was not finished and its settings are the same", _done(state))
        if not diff and eval_range and state.get("range", []) != eval_range:
            return Choice(folder, "it is finished; only the matching is done again with the other evaluation range, without the GPU", _done(state))
        if i == 0:
            why = f"the newest run {folder.name} " + (f"has another {', '.join(diff)}" if diff else "is finished")
    return Choice(None, why)


def old_run(work: str, sig: dict[str, Any], eval_range: list[str]) -> bool:
    """Does a run with these settings go on that keeps facts and results in one store (made before there were run folders)? When it is finished only
    for an evaluation range: it is matched again without the GPU (which range it had is not noted there; the same one again costs nothing)."""
    state = read_json(Path(work) / "state.json")
    return bool(state.get("sig")) and not differs(sig, state) and (bool(eval_range) or not finished(Path(work), state))


def create(runs: str) -> Path:
    """A new, empty run folder named by the time of now. Two starts in one second get two folders."""
    Path(runs).mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        folder = Path(runs) / time.strftime("%Y_%m_%d_%H%M%S")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            time.sleep(1.0)
    raise FolderProblem(f"no new folder could be made in {runs}")


def forecast(values: dict[str, str]) -> dict[str, str]:
    """What the form can say before the start: ``{"kind": "resume" | "new" | "same" | "problem", "text": ..., "folder": ...}``. ``values``: the NIGHT_
    settings of the form. The driver decides: only it reads the dataset, the content of the checkpoint and the settings of the terminal."""
    root, mode = values.get("NIGHT_STORE", "").strip().rstrip("/\\"), values.get("NIGHT_RUNS", "")
    if not root or not mode or values.get("NIGHT_MODE") in ("rehearse", "tune"):
        return {}
    try:
        p = places(root, values.get("NIGHT_BASE", "").strip())
        if not p.runs:
            return {"kind": "same", "folder": root, "text": f"Results go to {root}, the folder of one run"}
        given = values.get("NIGHT_RUN_NAME", "").strip()
        old = Path(root + ".night" + (f"_{given}" if given not in ("", "night") else ""))
        old_state = read_json(old / "state.json") if not values.get("NIGHT_BASE", "").strip() else {}
        runs = [*runs_of(p.runs), *([(Path(root), old, old_state)] if old_state.get("sig") else [])]
    except FolderProblem as exc:
        return {"kind": "problem", "folder": "", "text": str(exc)}
    new = {"kind": "new", "folder": p.runs, "text": f"Results go to a new folder in {p.runs}, named by date and time"}
    if mode == "new":
        return new
    keys = {"data": "NIGHT_DATA", "config": "NIGHT_CONFIG", "batch": "NIGHT_BATCH", "chunk": "NIGHT_CHUNK", "version": "NIGHT_DATASET_VERSION"}
    asked = values.get("NIGHT_EVAL_RANGE", "").strip()
    for folder, work, state in runs:
        sig = state["sig"]
        path = str(state.get("checkpoint_path") or "")
        if any(k in sig and values.get(v, "").strip() not in ("", "auto", str(sig[k])) for k, v in keys.items()):  # auto: it keeps its own; not noted = no difference, as in ``differs``
            continue
        if path and values.get("NIGHT_CHECKPOINT", "").strip() not in ("", path):
            continue
        done, _ = _done(state)
        name = folder.name if folder != Path(root) else f"{root}, with the run started before"
        if finished(work, state):
            if asked and state.get("range", []) != [asked]:
                return {"kind": "resume", "folder": str(folder), "text": f"Will only match again in {name}, without the GPU, if checkpoint, data and settings are unchanged; else in a new folder"}
            continue
        return {"kind": "resume", "folder": str(folder), "text": f"Will go on in {name} ({done} part{"" if done == 1 else "s"} done), if checkpoint, data and settings are unchanged; else in a new folder"}
    return new
