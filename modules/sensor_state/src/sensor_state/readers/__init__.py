"""Readers: one module or package per data format, each exposing ``READER`` (a ReaderSpec).

``discover()`` scans this package and the entry-point group ``sensor_state.readers``. A reader is chosen by name.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import pkgutil

from sensor_state.core.spec import ReaderSpec


def discover() -> dict[str, ReaderSpec]:
    found: dict[str, ReaderSpec] = {}
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_"):
            continue
        spec = getattr(importlib.import_module(f"{__name__}.{info.name}"), "READER", None)
        if isinstance(spec, ReaderSpec):
            found[spec.name] = spec
    for ep in importlib.metadata.entry_points(group="sensor_state.readers"):
        loaded = ep.load()
        if isinstance(loaded, ReaderSpec):
            if loaded.name in found:
                raise ValueError(f"reader '{loaded.name}' defined twice (entry point {ep.name})")
            found[loaded.name] = loaded
    return found
