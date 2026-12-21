"""Readers: one module or package per data format, each exposing ``READER`` (a ReaderSpec).

``discover()`` scans this package, the entry-point group ``sensor_state.readers`` and the readers of loaded plug-ins
(``plugins.load``, ``register``). A reader is chosen by name.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import pkgutil

from sensor_state.core.spec import ReaderSpec

_EXTRA: dict[str, ReaderSpec] = {}


def register(spec: ReaderSpec) -> None:
    """Add a reader for this process (plug-ins, tests, notebooks)."""
    _EXTRA[spec.name] = spec


def unregister(name: str) -> None:
    _EXTRA.pop(name, None)


def discover() -> dict[str, ReaderSpec]:
    found: dict[str, ReaderSpec] = {}

    def add(spec: ReaderSpec, origin: str) -> None:
        if spec.name in found and found[spec.name] is not spec:
            raise ValueError(f"reader '{spec.name}' defined twice ({origin})")
        found[spec.name] = spec

    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_"):
            continue
        spec = getattr(importlib.import_module(f"{__name__}.{info.name}"), "READER", None)
        if isinstance(spec, ReaderSpec):
            add(spec, f"module {info.name}")
    for ep in importlib.metadata.entry_points(group="sensor_state.readers"):
        loaded = ep.load()
        if isinstance(loaded, ReaderSpec):
            add(loaded, f"entry point {ep.name}")
    for spec in _EXTRA.values():
        add(spec, "plug-in")
    return found
