"""Registry of the job kinds: every provider module lists its Spec classes in a module-level ``JOB_KINDS`` list.

The provider modules are named in :data:`PROVIDERS` (a static list; phase 2 of the plugin migration replaces it with
discovery). They are imported by name, so this module imports no feature package statically. A provider that fails to
import is skipped and reported by :func:`errors`; the other kinds stay available.

    from gtdebug_backend.jobs import registry
    registry.load()                         # imports the providers (registers their persistence producers)
    registry.kinds()["summary"]             # kind name -> Spec class
"""
from __future__ import annotations

import importlib
import logging
import threading
from types import ModuleType

from .core import Spec

log = logging.getLogger("gtdebug.jobs")

PROVIDERS = (
    "gtdebug_backend.det3d_jobs",
    "gtdebug_backend.aeb.job",
)

_lock = threading.Lock()
_modules: list[ModuleType] = []
_kinds: dict[str, type[Spec]] = {}
_errors: dict[str, str] = {}
_loaded = False


def load() -> None:
    """Import every provider once and collect its ``JOB_KINDS`` (idempotent)."""
    global _loaded
    with _lock:
        if _loaded:
            return
        modules: list[ModuleType] = []
        kinds_: dict[str, type[Spec]] = {}
        errors_: dict[str, str] = {}
        for name in PROVIDERS:
            try:
                mod = importlib.import_module(name)
                found = list(mod.JOB_KINDS)
            except Exception as e:      # a broken provider must not take the other kinds down
                errors_[name] = f"{type(e).__name__}: {e}"
                log.warning("job kind provider %s not loaded: %s", name, errors_[name])
                continue
            modules.append(mod)
            for cls in found:
                if cls.kind in kinds_:
                    raise ValueError(f"job kind {cls.kind!r} is provided twice ({kinds_[cls.kind].__module__}, {name})")
                kinds_[cls.kind] = cls
        _modules[:] = modules        # published only when complete: a failed load leaves no partial state
        _kinds.clear()
        _kinds.update(kinds_)
        _errors.clear()
        _errors.update(errors_)
        _loaded = True


def kinds() -> dict[str, type[Spec]]:
    """Kind name -> Spec class of every loaded provider (registration order)."""
    load()
    return dict(_kinds)


def errors() -> dict[str, str]:
    """Provider module -> why it was not loaded."""
    load()
    return dict(_errors)


def provider_modules() -> list[ModuleType]:
    """The loaded provider modules (registration order)."""
    load()
    return list(_modules)
