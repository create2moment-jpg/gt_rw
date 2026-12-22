"""Prediction readers: one module per format, each exposing ``READER`` (a ``PredictionReaderSpec``).

``discover()`` scans this package and the readers of plug-ins that were named (``register``). A reader is chosen by name.
"""

from __future__ import annotations

import importlib
import pkgutil

from sensor_state.runs.port import PredictionReaderSpec

_EXTRA: dict[str, PredictionReaderSpec] = {}


def register(spec: PredictionReaderSpec) -> None:
    """Add a prediction reader for this process (plug-ins, tests, notebooks)."""
    _EXTRA[spec.name] = spec


def unregister(name: str) -> None:
    _EXTRA.pop(name, None)


def discover() -> dict[str, PredictionReaderSpec]:
    found: dict[str, PredictionReaderSpec] = {}
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_"):
            continue
        spec = getattr(importlib.import_module(f"{__name__}.{info.name}"), "READER", None)
        if isinstance(spec, PredictionReaderSpec):
            found[spec.name] = spec
    found.update(_EXTRA)
    return found
