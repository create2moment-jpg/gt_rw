"""Results of several nights in one folder, so that the Scorecard and the player can show them together (route ``night_compare`` of ext/launcher.py).

Every night writes a results folder of its own, and a comparison needs its models in one. ``collect`` copies the model runs of one night into
``_compare/<dataset version>`` beside the nights: no GPU, the night is only read, and what was copied before is not copied again. The folder holds
copies only, so it can be deleted at any time. Read are only folders that a run of Run Control says it wrote, and those someone added by hand (``added_results.py``).
"""
from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import procrun
from .sensor_state_view import linked as LK
from .sensor_state_view import metrics_cli as CLI
from .sensor_state_view import metrics_run as RUN
from .store import BadRequest

FOLDER = "_compare"
TIMEOUT_S = 1800.0          # one night of hundreds of recordings on a slow disk
_lock = threading.Lock()    # one copy at a time: two would only slow each other down

Call = Callable[..., Any]


def refusal(folder: str) -> str:
    """Why the results of this night cannot be put beside others; "" = they can. Every layout will do: a results folder that is linked to its scene facts,
    or an older store that holds both. Scene facts that are missing or different are no reason: the boxes are matched again with those of the others."""
    if not folder or not os.path.isdir(folder):
        return "its results folder is not there"
    return "" if any(Path(folder).glob("runs/*/manifest.json")) else "it has no results"


@dataclass(frozen=True)
class Facts:
    """The scene facts a night was judged with: the version, and the store that has it ("" = not on this computer)."""

    version: str
    base: str


def facts_of(folder: str, bases: Iterable[str] = (), run_ids: Collection[str] = ()) -> Facts:
    """bases: where they can be when the folder is only linked to them; run_ids: the runs of this night, for an older store that holds many."""
    root = Path(folder)
    if LK.is_linked(root):
        try:
            pin = LK.pinned(root) or ""
        except BadRequest:
            return Facts("", "")
        return Facts(pin, next((b for b in bases if b and LK.belongs(root, Path(b))), ""))
    for entry in _catalog(root, "match"):
        if entry.get("run_id") in run_ids and _has(root, entry.get("dataset_version")):
            return Facts(str(entry["dataset_version"]), folder)
    newest = next((str(e["id"]) for e in _catalog(root, "dataset") if _has(root, e.get("id"))), "")
    return Facts(newest, folder if newest else "")


def _has(root: Path, version: object) -> bool:
    return isinstance(version, str) and version.isalnum() and (root / "datasets" / version / "manifest.json").is_file()


def _catalog(root: Path, kind: str) -> Iterator[dict[str, Any]]:
    """The entries of one kind, newest first (their file names begin with the time)."""
    for f in sorted((root / "catalog").glob(f"*-{kind}-*.json"), reverse=True):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict):
            yield doc


@lru_cache(maxsize=256)
def _manifest(path: str, mtime_ns: int) -> dict[str, Any] | None:
    """What is needed of the manifest of a model run (a megabyte for hundreds of recordings); ``mtime_ns`` only tells a new file from an old one."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict):
        return None
    boxes = (doc.get("files") or {}).get("prediction") or {}
    return {"name": str(doc.get("run_name") or ""), "config": str(doc.get("config_name") or ""), "created_utc": str(doc.get("created_utc") or ""),
            "older": frozenset(x for x in doc.get("appended_from") or [] if isinstance(x, str)), "recordings": frozenset(boxes.get("recordings") or {})}


def runs_of(folder: Path) -> list[dict[str, Any]]:
    """The model runs of a night, oldest first: ``id, name, config, created_utc, recordings``. A night that was continued has one run per start; the last
    holds the recordings of all."""
    runs: dict[str, dict[str, Any]] = {}
    for f in folder.glob("runs/*/manifest.json"):
        try:
            doc = _manifest(str(f), f.stat().st_mtime_ns)
        except OSError:
            continue
        if doc is not None:
            runs[f.parent.name] = doc
    older = {x for m in runs.values() for x in m["older"]}
    return sorted(({"id": i, **m} for i, m in runs.items() if i not in older), key=lambda m: m["created_utc"])


def night_runs(folder: str, names: Collection[str] = ()) -> list[dict[str, Any]]:
    """The model runs of this night. A linked folder holds only them; an older store holds those of every night that was written into it: then the newest one of
    each of ``names`` (how the night called its runs), and the newest of all when none is known. An id among ``names`` means exactly that run."""
    runs = runs_of(Path(folder))
    if exact := [r for r in runs if r["id"] in names]:
        return exact
    if LK.is_linked(Path(folder)) or not runs:
        return runs
    named = {r["name"]: r for r in runs if r["name"] in names}
    return list(named.values()) or runs[-1:]


def _module(what: str, *args: str) -> dict[str, Any]:
    """A command of the module; its refusal becomes the error. ``take-run`` ends with 1 when a match set stayed behind: the run is there."""
    try:
        p = procrun.run(CLI.command(("-m", "sensor_state", what), "--json", *args), timeout=TIMEOUT_S, env=CLI.environment(), text=False)
    except procrun.TimeoutExpired:
        raise BadRequest(f"Copying took longer than {TIMEOUT_S / 60:g} minutes and was stopped. Press Compare again: it goes on where it stopped.") from None
    if p.returncode == 1 and what == "take-run":
        try:
            result = json.loads(p.stdout)["result"]
        except (ValueError, KeyError, TypeError):
            result = None
        if isinstance(result, dict) and result.get("run_id"):
            return result
    got = RUN.parse(p.returncode, p.stdout, p.stderr)
    return got if isinstance(got, dict) else {}


def collect(folder: str, names: Collection[str], target: str, facts: Facts, module: Call = _module) -> dict[str, Any]:
    """Copy the model runs of one night. -> ``{"store", "base", "run_ids"}``: the settings that show them, and which runs are of this night.
    target: the folder of the night all are compared with, the copies go beside it; facts: what they are judged with."""
    if why := refusal(folder):
        raise BadRequest(f"This night cannot be compared: {why}")
    if not facts.version or not facts.base:
        raise BadRequest("The scene facts of these nights are not on this computer. Tick a night that has them too: the others are matched with its labels")
    beside = Path(os.path.normpath(target)).parent
    bin_ = beside if beside.name == FOLDER else beside / FOLDER     # what is open can be copies already
    store = bin_ / facts.version[:12]
    if bin_.is_symlink() or store.is_symlink():
        raise BadRequest(f"{bin_} is a link: nothing was copied")
    ids = [r["id"] for r in night_runs(folder, names)]
    with _lock:
        module("link", f"--store={store}", f"--base={facts.base}", f"--dataset-version={facts.version}")
        for run_id in ids if Path(os.path.normpath(folder)) != store else []:
            module("take-run", f"--from={os.path.normpath(folder)}", f"--run={run_id}", f"--store={store}", f"--base={facts.base}")
    return {"store": str(store), "base": facts.base, "run_ids": ids}
