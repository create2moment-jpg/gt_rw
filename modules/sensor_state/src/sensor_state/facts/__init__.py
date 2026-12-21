"""Fact groups: one file per group, each exposing ``SPEC`` (a FactSpec). Adding a file needs no edit elsewhere.

``discover()`` scans this package, then the entry-point group ``sensor_state.facts``, then specs added with
``register``. Files whose name starts with ``_`` are helpers and are not scanned.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import pkgutil

from sensor_state.core.spec import FactSpec

_EXTRA: dict[str, FactSpec] = {}


def register(spec: FactSpec) -> None:
    """Add a fact group for this process (tests, notebooks)."""
    _EXTRA[spec.name] = spec


def unregister(name: str) -> None:
    _EXTRA.pop(name, None)


def discover() -> dict[str, FactSpec]:
    found: dict[str, FactSpec] = {}

    def add(spec: FactSpec, origin: str) -> None:
        if spec.name in found and found[spec.name] is not spec:
            raise ValueError(f"fact group '{spec.name}' defined twice ({origin})")
        found[spec.name] = spec

    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{info.name}")
        spec = getattr(module, "SPEC", None)
        if isinstance(spec, FactSpec):
            add(spec, f"module {info.name}")
    for ep in importlib.metadata.entry_points(group="sensor_state.facts"):
        loaded = ep.load()
        if isinstance(loaded, FactSpec):
            add(loaded, f"entry point {ep.name}")
    for spec in _EXTRA.values():
        add(spec, "register()")
    return found
