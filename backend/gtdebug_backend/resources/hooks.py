"""Kernel registry of background warmers (card P1.2).

A module that warms data in the background (today ``sensors.warm``) registers itself here at import time; the
kernel (memory/hang guard, derived-tier writer) dispatches through the registry on every call, so it never
imports a feature module and never holds a stale binding. No registered warmer means no-op / zero foreground.
"""
from __future__ import annotations

import logging
import threading

from ..api.protocols import Warmer

log = logging.getLogger("gtdebug.hooks")

_lock = threading.Lock()
_warmers: dict[str, Warmer] = {}
_pressure: tuple[int | None, bool] = (None, False)   # the last pressure, replayed to a warmer that registers later
_failed: set[tuple[str, str]] = set()   # (warmer name, operation) already logged: log each failure once


def register_warmer(name: str, warmer: Warmer) -> None:
    """Register (or replace, by name) a warmer. Thread-safe; idempotent for module re-imports."""
    if not isinstance(warmer, Warmer):
        raise TypeError(f"warmer {name!r} does not satisfy api.protocols.Warmer")
    with _lock:
        _warmers[name] = warmer
        pressure = _pressure
    seen: tuple[int | None, bool] = (None, False)   # a new warmer starts unrestricted
    while pressure != seen:                         # again if the guard changed the pressure meanwhile
        _apply(name, warmer, *pressure)
        seen = pressure
        with _lock:
            pressure = _pressure


def unregister_warmer(name: str) -> None:
    with _lock:
        _warmers.pop(name, None)


def warmer_names() -> list[str]:
    with _lock:
        return sorted(_warmers)


def _snapshot() -> list[tuple[str, Warmer]]:
    with _lock:
        return list(_warmers.items())


def _log_once(name: str, op: str, exc: BaseException) -> None:
    with _lock:
        if (name, op) in _failed:
            return
        _failed.add((name, op))
    log.warning("warmer %r %s failed (further failures of this kind are not logged): %s: %s",
                name, op, type(exc).__name__, exc)


def _apply(name: str, warmer: Warmer, depth_cap: int | None, paused: bool) -> None:
    try:
        warmer.set_pressure(depth_cap, paused)
    except Exception as e:
        _log_once(name, "set_pressure", e)


def set_pressure(depth_cap: int | None = None, paused: bool = False) -> None:
    """Forward memory pressure to every registered warmer; one failing warmer does not stop the others."""
    global _pressure
    with _lock:
        _pressure = (depth_cap, paused)
    for name, w in _snapshot():
        _apply(name, w, depth_cap, paused)


def foreground_count() -> int:
    """Sum of foreground requests in flight over all registered warmers (0 when none are registered)."""
    total = 0
    for name, w in _snapshot():
        try:
            total += max(0, int(w.foreground_count()))
        except Exception as e:
            _log_once(name, "foreground_count", e)
    return total


__all__ = ["foreground_count", "register_warmer", "set_pressure", "unregister_warmer", "warmer_names"]
