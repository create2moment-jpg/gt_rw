"""Extension Protocols of the workbench (decision 0013, PRODUCT_ARCHITECTURE §4.2).

Added card by card, each with the seam that uses it and a contract check in ``api.testing``; a Protocol is not added
before something implements and consumes it.

- ``Warmer`` (card P1.2): a background frame warmer the kernel throttles under memory pressure and yields to while
  foreground requests run. Implemented today by ``sensors.warm`` (module-level functions satisfy it).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Warmer(Protocol):
    def set_pressure(self, depth_cap: int | None = None, paused: bool = False) -> None:
        """Limit the warm-ahead depth (None = configured depth) or pause warming entirely. Must not block."""
        ...

    def foreground_count(self) -> int:
        """Foreground requests in flight right now; the kernel's background work waits while this is > 0."""
        ...


__all__ = ["Warmer"]
