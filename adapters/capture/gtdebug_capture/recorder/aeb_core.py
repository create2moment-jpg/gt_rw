"""Loads the pure-stdlib AEB surrogate core (``backend/gtdebug_backend/aeb``) for the capture process. Pure stdlib.

Direction of the dependency: capture -> backend core, never the other way. The capture runs in the model environment where
the backend package need not be installed, so the core files are imported BY PATH under the private package name
``gtwb_aeb`` (the way ``adapters/live/gtdebug_live/timing.py`` shares ``stages.py``). Only ``model``, ``params``,
``corridor``, ``predict``, ``gates`` and ``simulator`` are used: they import nothing outside their package
(tests/backend/test_aeb_isolation.py enforces it), so no backend module is dragged in. ``GTDEBUG_AEB_DIR`` overrides the
folder. A missing folder raises :class:`AebCoreUnavailable`; the AEB trigger turns that into an "unavailable" note in the
manifest instead of failing the capture.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import os
import sys
from pathlib import Path
from types import ModuleType

ALIAS = "gtwb_aeb"
DEFAULT_DIR = Path(__file__).resolve().parents[4] / "backend" / "gtdebug_backend" / "aeb"


class AebCoreUnavailable(ImportError):
    """The AEB core folder is not there or does not import."""


def _folder() -> Path:
    return Path(os.environ.get("GTDEBUG_AEB_DIR") or DEFAULT_DIR)


def load() -> tuple[ModuleType, ModuleType, ModuleType]:
    """(model, params, simulator) modules of the core. Idempotent."""
    folder = _folder()
    if ALIAS not in sys.modules:
        if not (folder / "simulator.py").is_file():
            raise AebCoreUnavailable(f"AEB core not found in {folder} (set GTDEBUG_AEB_DIR)")
        pkg = ModuleType(ALIAS)
        pkg.__path__ = [str(folder)]
        pkg.__spec__ = importlib.machinery.ModuleSpec(ALIAS, None, is_package=True)
        sys.modules[ALIAS] = pkg
    try:
        return (importlib.import_module(f"{ALIAS}.model"), importlib.import_module(f"{ALIAS}.params"),
                importlib.import_module(f"{ALIAS}.simulator"))
    except Exception as e:
        raise AebCoreUnavailable(f"AEB core in {folder} does not import: {type(e).__name__}: {e}") from e


__all__ = ["ALIAS", "AebCoreUnavailable", "load"]
