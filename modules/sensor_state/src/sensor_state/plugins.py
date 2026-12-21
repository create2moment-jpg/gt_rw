"""Plug-ins: importable modules that add readers, fact groups and profiles, so the module itself names no supplier.

A plug-in module may expose ``READER`` or ``READERS`` (``ReaderSpec``), ``SPEC`` or ``SPECS`` (``FactSpec``) and
``PROFILES`` (profile name -> TOML text). They are loaded from ``--plugin NAME``, from ``[plugins] modules`` of the
config file, or found through the entry-point groups ``sensor_state.readers`` and ``sensor_state.facts``.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Iterable
from typing import Any

from sensor_state import config, facts, readers
from sensor_state.core.errors import UsageError
from sensor_state.core.redact import safe_error
from sensor_state.core.spec import FactSpec, ReaderSpec

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


def _each(module: Any, one: str, many: str, kind: type) -> list[Any]:
    found = [getattr(module, one, None), *(getattr(module, many, None) or ())]
    return [x for x in found if isinstance(x, kind)]


def load(modules: Iterable[str]) -> list[str]:
    """Import the plug-in modules and register what they offer. Returns the names that were loaded."""
    loaded: list[str] = []
    for name in dict.fromkeys(modules):
        if not _NAME.match(name):
            raise UsageError(f"plug-in '{name}' is not a module name")
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            raise UsageError(f"plug-in '{name}' cannot be imported: {safe_error(exc)}") from exc
        for spec in _each(module, "READER", "READERS", ReaderSpec):
            readers.register(spec)
        for fact in _each(module, "SPEC", "SPECS", FactSpec):
            facts.register(fact)
        for profile, text in dict(getattr(module, "PROFILES", None) or {}).items():
            config.register_profile(profile, text)
        loaded.append(name)
    return loaded
