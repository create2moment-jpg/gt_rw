"""Optional numpy acceleration for the sensor-point paths (decoding, derived columns, grids, statistics).

numpy is used when importable and not disabled; every caller keeps a stdlib path that gives the same results
within float tolerance (tests/backend/test_vec_equivalence.py runs both). The capture / live adapters run in other
environments, so nothing outside the sensor player may *require* numpy.

    from . import vec
    if vec.enabled(): np = vec.np; ...

Disable for a process with ``GTWB_NO_NUMPY=1`` (tests switch at runtime with ``vec.set_enabled(False)``).
Byte order is explicit (``<f4`` etc.): bundles are little-endian on every platform.
"""
from __future__ import annotations

import os
from typing import Any

np: Any = None                 # the numpy module once loaded (callers use it only after enabled() is True)
_np: Any = None
_tried = False
_env_off = os.environ.get("GTWB_NO_NUMPY", "") in ("1", "true", "yes")
_enabled: bool | None = None   # decided on first use: numpy is imported lazily (the capture adapter's tests assert
                               # that importing workbench modules does not pull numpy into the process)

LE_DTYPES = {"u8": "<u1", "i32": "<i4", "f16": "<f2", "f32": "<f4"}


def _load():
    global _np, np, _tried
    if not _tried:
        _tried = True
        try:
            import numpy as m
        except ImportError:  # pragma: no cover - depends on the environment
            m = None
        _np = np = m
    return _np


def available() -> bool:
    return _load() is not None


def enabled() -> bool:
    global _enabled
    if _enabled is None:
        _enabled = not _env_off and _load() is not None
    return _enabled


def set_enabled(on: bool) -> bool:
    """Switch the numpy paths on / off (tests). Returns the previous state. Caches built under the other mode keep
    their column types, so callers clear the player caches when switching."""
    global _enabled
    prev = enabled()
    _enabled = bool(on) and _load() is not None
    return prev


def is_array(x) -> bool:
    return _np is not None and isinstance(x, _np.ndarray)


def f64(col):
    """float64 numpy view / copy of an indexable column (numpy array or array.array)."""
    if isinstance(col, np.ndarray):
        return col.astype(np.float64, copy=False)
    return np.asarray(col, dtype=np.float64)


def to_list(x) -> list:
    """Python list (of Python scalars) from a numpy array or any sequence."""
    if _np is not None and isinstance(x, _np.ndarray):
        return x.tolist()
    return list(x)
