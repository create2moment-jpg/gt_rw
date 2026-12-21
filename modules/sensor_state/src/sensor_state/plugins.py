"""Plug-ins (DR-16): modules that add readers, fact groups and profiles, so the module itself names no supplier.

Nothing is switched on just because it is installed: a plug-in runs only when it is in ``[plugins] enabled`` of the
config, or named with ``--plugin``. A name is an entry-point name (groups ``sensor_state.readers`` and
``sensor_state.facts``) or an importable module. A module exposes ``PLUGIN_API`` (the range ``(low, high)`` of plug-in API
versions it supports; required), ``READER`` or ``READERS``, ``SPEC`` or ``SPECS``, and ``PROFILES`` (name -> TOML text).
A plug-in that fails to load, or supports another API, is left out and reported (``doctor``); the others still work.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re
import types
from collections.abc import Iterable
from typing import Any

from sensor_state import config, facts, readers
from sensor_state.core.errors import UsageError
from sensor_state.core.redact import safe_error
from sensor_state.core.spec import FactSpec, ReaderSpec
from sensor_state.core.versions import PLUGIN_API

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")
_GROUPS = ("sensor_state.readers", "sensor_state.facts")
_LOADED: list[str] = []
_FAILED: dict[str, str] = {}


def _check_api(name: str, declared: Any) -> None:
    if (not isinstance(declared, tuple | list) or len(declared) != 2
            or not all(isinstance(v, int) for v in declared)):
        raise UsageError(f"plug-in '{name}' does not declare PLUGIN_API = (low, high)")
    if not declared[0] <= PLUGIN_API <= declared[1]:
        raise UsageError(f"plug-in '{name}' supports plug-in API {declared[0]}..{declared[1]}, this program has {PLUGIN_API}")


def _each(module: Any, one: str, many: str, kind: type) -> list[Any]:
    found = [getattr(module, one, None), *(getattr(module, many, None) or ())]
    return [x for x in found if isinstance(x, kind)]


def _register(name: str, specs: list[Any]) -> None:
    for spec in specs:
        _check_api(name, spec.plugin_api)
    for spec in specs:
        (readers if isinstance(spec, ReaderSpec) else facts).register(spec)


def _load_one(name: str) -> None:
    if not _NAME.match(name):
        raise UsageError(f"plug-in '{name}' is not a module or entry-point name")
    eps = [ep for g in _GROUPS for ep in importlib.metadata.entry_points(group=g) if ep.name == name]
    objects = [ep.load() for ep in eps]
    if objects and not any(isinstance(o, types.ModuleType) for o in objects):  # entry points that name the specs directly
        _register(name, [o for o in objects if isinstance(o, ReaderSpec | FactSpec)])
        return
    module = next((o for o in objects if isinstance(o, types.ModuleType)), None) or importlib.import_module(name)
    _check_api(name, getattr(module, "PLUGIN_API", None))
    _register(name, [*_each(module, "READER", "READERS", ReaderSpec), *_each(module, "SPEC", "SPECS", FactSpec)])
    for profile, text in dict(getattr(module, "PROFILES", None) or {}).items():
        config.register_profile(profile, text)


def load(names: Iterable[str]) -> None:
    """Switch the named plug-ins on. A failing one is recorded (``failures()``) and does not stop the others."""
    for name in dict.fromkeys(names):
        if name in _LOADED:
            continue
        try:
            _load_one(name)
        except Exception as exc:
            _FAILED[name] = safe_error(exc)
        else:
            _LOADED.append(name)
            _FAILED.pop(name, None)


def loaded() -> list[str]:
    return list(_LOADED)


def failures() -> dict[str, str]:
    return dict(_FAILED)
