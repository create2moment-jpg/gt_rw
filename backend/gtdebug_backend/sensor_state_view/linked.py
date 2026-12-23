"""Results folders: the runs and match sets of one model are in its own folder, the scene facts in another store that is only read.

A results folder holds ``link.json`` (written by ``sensor_state link``). It names the dataset version the folder works on and, as a hint, where the
scene facts were. The hint is never followed: the store of the scene facts is always the setting ``sensor_state.store_folder``, so a folder that
came from elsewhere cannot make the workbench read another place. Stdlib only, nothing is written.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..api.errors import BadRequest
from .settings import value

LINK = "link.json"
MAX_LINK_BYTES = 64 * 1024
_VERSION = re.compile(r"[0-9a-f]{32}")
_FIX = "Open it with 'Show results' of its run in Run Control, or correct both folders in the Sensor state settings of the player."


def is_linked(root: Path) -> bool:
    return (root / LINK).is_file()


def facts_root(root: Path) -> Path:
    """The store that holds the scene facts for ``root``: ``root`` itself, or for a results folder the store of the settings."""
    if not is_linked(root):
        return root
    folder = str(value("sensor_state.store_folder") or "").strip()
    base = Path(folder) if folder else root
    if base.resolve() == root.resolve() or is_linked(base):
        raise BadRequest(f"{root.name} is the results folder of one model and has no scene facts itself: the sensor state store folder must be the store they "
                         f"were built into. {_FIX}", {"fix": "set sensor_state.store_folder"})
    if not base.is_dir():
        raise BadRequest(f"The sensor state store folder {folder!r} does not exist here, and the results folder {root.name} needs its scene facts. {_FIX}",
                         {"fix": "set sensor_state.store_folder"})
    return base


def pinned(root: Path) -> str | None:
    """The dataset version a results folder works on; None for a store with its own scene facts."""
    if not is_linked(root):
        return None
    try:
        if (root / LINK).stat().st_size > MAX_LINK_BYTES:
            raise ValueError("too large")
        pin = json.loads((root / LINK).read_text(encoding="utf-8"))["base"]["dataset_version"]
        if not isinstance(pin, str) or not _VERSION.fullmatch(pin):
            raise ValueError("no dataset version")
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise BadRequest(f"The link of the results folder {root.name} to its scene facts is damaged. Start its run again in Run Control: that writes the link "
                         "again and repeats nothing that is finished.", {"fix": "run it again"}) from e
    return pin


def belongs(results: Path, store: Path) -> bool:
    """Has ``store`` the scene facts this results folder works on? (The ids of dataset versions are made from their content.)"""
    try:
        pin = pinned(results)
        return pin is not None and (store / "datasets" / pin / "manifest.json").is_file()
    except (BadRequest, OSError):
        return False


def folders(root: Path) -> list[Path]:
    """Every folder whose files belong to ``root``: what a reader of data files may open."""
    return list(dict.fromkeys([root, facts_root(root)]))


def store_args(root: Path) -> list[str]:
    """``--store`` and, for a results folder, ``--base`` for a command of the module."""
    base = facts_root(root)
    return [f"--store={root}", *([f"--base={base}"] if base is not root else [])]


def link_stamp(root: Path) -> int:
    """Changes when the folder is linked again or the settings name another store; 0 for a store with its own scene facts."""
    try:
        return hash(((root / LINK).stat().st_mtime_ns, str(value("sensor_state.store_folder") or "")))
    except OSError:
        return 0


__all__ = ["belongs", "facts_root", "folders", "is_linked", "link_stamp", "pinned", "store_args"]
