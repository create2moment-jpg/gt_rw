"""Results of several nights in one folder, so that the Scorecard and the player can show them together (route ``night_compare`` of ext/launcher.py).

Every night writes a results folder of its own, and a comparison needs its models in one. ``collect`` copies the model runs of one night into
``_compare/<dataset version>`` beside the nights: no GPU, the night is only read, and what was copied before is not copied again. The folder holds
copies only, so it can be deleted at any time. Read are only folders that a run of Run Control says it wrote, and those someone added by hand (``added_results.py``).
"""
from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import procrun
from .night_results import STAMP
from .sensor_state_view import linked as LK
from .sensor_state_view import metrics_cli as CLI
from .sensor_state_view import metrics_run as RUN
from .store import BadRequest

FOLDER = "_compare"
TIMEOUT_S = 1800.0          # one night of hundreds of recordings on a slow disk
_lock = threading.Lock()    # one copy at a time: two would only slow each other down

Call = Callable[..., Any]


def refusal(folder: str, base: str, named: bool = True) -> str:
    """Why the results of this night cannot be put beside others; "" = they can. named: its folder must have the name of a night (one added by hand may have any)."""
    if not folder or not os.path.isdir(folder):
        return "its results folder is not there"
    if os.path.islink(folder) or (named and not STAMP.fullmatch(os.path.basename(os.path.normpath(folder)))) or not LK.is_linked(Path(folder)):
        return "its results are not in a folder of their own"
    if not base or not LK.belongs(Path(folder), Path(base)):
        return "its scene facts are not there any more"
    if not facts_id(folder):
        return "the note in its folder that names its scene facts (link.json) cannot be read"
    return "" if any(Path(folder).glob("runs/*/manifest.json")) else "it has no results"


def facts_id(folder: str) -> str:
    """Which scene facts a night was judged with: only nights with the same can be compared. "" = not known."""
    try:
        return LK.pinned(Path(folder)) or ""
    except BadRequest:
        return ""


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


def heads(folder: Path) -> list[str]:
    """Ids of the model runs of a night, oldest first."""
    return [m["id"] for m in runs_of(folder)]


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


def collect(folder: str, base: str, module: Call = _module, *, beside: str = "", named: bool = True) -> dict[str, Any]:
    """Copy the model runs of one night. -> ``{"store", "base", "run_ids"}``: the settings that show them, and which runs are of this night.
    beside: the folder of another night; the copy goes next to that one, so that nights of several places end in one folder."""
    if why := refusal(folder, base, named):
        raise BadRequest(f"This night cannot be compared: {why}")
    night = Path(os.path.normpath(folder))
    pin = facts_id(folder)
    bin_ = Path(os.path.normpath(beside or folder)).parent / FOLDER
    store = bin_ / pin[:12]
    if bin_.is_symlink() or store.is_symlink():
        raise BadRequest(f"{bin_} is a link: nothing was copied")
    ids = heads(night)
    with _lock:
        module("link", f"--store={store}", f"--base={base}", f"--dataset-version={pin}")
        for run_id in ids:
            module("take-run", f"--from={night}", f"--run={run_id}", f"--store={store}", f"--base={base}")
    return {"store": str(store), "base": base, "run_ids": ids}
