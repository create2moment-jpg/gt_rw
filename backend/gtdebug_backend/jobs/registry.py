"""Registry of the job kinds: every provider module lists its Spec classes in a module-level ``JOB_KINDS`` list.

The providers are the ``[provides].jobs`` targets of the plugin manifests. A provider that fails to import, or that
repeats a kind another one has, is skipped and reported by :func:`errors`; the other kinds stay available.

    from gtdebug_backend.jobs import registry
    registry.load()                         # imports the providers (registers their persistence producers)
    registry.kinds()["summary"]             # kind name -> Spec class
"""
from __future__ import annotations

import sys
import threading
from types import ModuleType

from ..plugins import registry as plugin_registry
from .core import Spec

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
        reg = plugin_registry()
        for p, target in [(p, t) for p, m in reg.valid() for t in m.jobs]:
            name = target.partition(":")[0]
            found = reg.load(p, target)
            if not isinstance(found, (list, tuple)) or not all(isinstance(c, type) and issubclass(c, Spec) for c in found):
                errors_[name] = p.runtime.get(target) or p.runtime.get(name) or f"{target} is not a list of Spec classes"
            elif twice := [c.kind for c in found if c.kind in kinds_]:
                errors_[name] = f"job kind {twice[0]!r} is already provided by {kinds_[twice[0]].__module__}"
            elif len({c.kind for c in found}) != len(found):
                errors_[name] = f"{target} lists a job kind twice"
            else:
                modules.append(sys.modules[name])
                kinds_.update({c.kind: c for c in found})
                continue
            reg.report(p, target, errors_[name])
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
