"""Contract test kit (decision 0013, card P0.5): reusable checks every implementation of an ``api.protocols``
Protocol must pass, whoever ships it (built-in package or plugin).

Usage: subclass the contract in a test module, implement ``make()`` (and ``cleanup()`` when the implementation has
process-wide state), and let pytest collect it::

    class TestSensorsWarm(WarmerContract):
        def make(self):
            from gtdebug_backend.sensors import warm
            return warm

Stdlib only, plain ``assert``: works under pytest and unittest. Grown card by card with each new Protocol; the
capture-side kit (``DataSource``, ``Tap`` with detach bit-identity, ``Intervention`` with uninstall bit-identity)
arrives with the capture Protocols (P5.1).
"""
from __future__ import annotations

import threading
import time
from typing import Any

from .protocols import Warmer

PROMPT_S = 1.0  # a hook the kernel calls under pressure must return within this


def _returns_within(fn: Any, seconds: float) -> tuple[bool, BaseException | None]:
    """Run fn() in a daemon thread; (finished in time, exception raised or None)."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            fn()
        except BaseException as e:  # reported to the caller
            box["e"] = e

    t = threading.Thread(target=run, daemon=True, name="contract-probe")
    t.start()
    t.join(seconds)
    return not t.is_alive(), box.get("e")


class WarmerContract:
    """``api.protocols.Warmer``: conforms, never blocks the caller, restores cleanly, counts foreground requests."""

    def make(self) -> Any:
        raise NotImplementedError("return the Warmer under test")

    def cleanup(self, warmer: Any) -> None:
        """Restore process-wide state. The default lifts any pressure (a module-level warmer such as ``sensors.warm``
        is process-wide: run the contract where no real guard pressure is in force, i.e. in tests, never in the
        server; pausing also drops that warmer's pending queue)."""
        warmer.set_pressure(None, False)

    def _with(self, check: Any) -> None:
        w = self.make()
        try:
            check(w)
        finally:
            self.cleanup(w)

    def test_conforms_to_the_protocol(self) -> None:
        self._with(lambda w: _assert(isinstance(w, Warmer), f"{w!r} lacks set_pressure / foreground_count"))

    def test_foreground_count_is_a_non_negative_int(self) -> None:
        def check(w: Any) -> None:
            n = w.foreground_count()
            _assert(isinstance(n, int) and not isinstance(n, bool) and n >= 0, f"foreground_count() = {n!r}")
        self._with(check)

    def test_set_pressure_returns_promptly_in_every_state(self) -> None:
        def check(w: Any) -> None:
            for args in ((0, False), (None, True), (3, True), (None, False)):
                t0 = time.monotonic()
                done, err = _returns_within(lambda a=args: w.set_pressure(*a), PROMPT_S)
                _assert(done, f"set_pressure{args} blocked for more than {PROMPT_S} s")
                _assert(err is None, f"set_pressure{args} raised {err!r}")
                _assert(time.monotonic() - t0 < PROMPT_S + 0.5, f"set_pressure{args} too slow")
        self._with(check)

    def test_keyword_call_matches_the_protocol(self) -> None:
        self._with(lambda w: _assert(w.set_pressure(depth_cap=None, paused=False) is None,
                                     "set_pressure must return None"))


def _assert(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


__all__ = ["PROMPT_S", "WarmerContract"]
