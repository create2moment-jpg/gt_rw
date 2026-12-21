"""Kernel warmer registry (card P1.2): dispatch at call time, fan-out / sum, failure isolation, thread safety,
and guard memory pressure reaching ``sensors.warm`` right after boot without any player request."""
from __future__ import annotations

import logging
import threading

import pytest
from gtdebug_backend import guard as G
from gtdebug_backend.api.testing import WarmerContract
from gtdebug_backend.resources import hooks
from gtdebug_backend.resources import persist as P
from gtdebug_backend.sensors import warm as W


class FakeWarmer:
    def __init__(self, fg: int = 0) -> None:
        self.fg = fg
        self.calls: list[tuple[int | None, bool]] = []

    def set_pressure(self, depth_cap: int | None = None, paused: bool = False) -> None:
        self.calls.append((depth_cap, paused))

    def foreground_count(self) -> int:
        return self.fg


class Boom:
    def set_pressure(self, depth_cap: int | None = None, paused: bool = False) -> None:
        raise RuntimeError("boom")

    def foreground_count(self) -> int:
        raise RuntimeError("boom")


@pytest.fixture
def clean():
    """Run with only the test's own warmers (the built-in one is restored afterwards)."""
    saved = {n: hooks._warmers[n] for n in hooks.warmer_names()}
    hooks._warmers.clear()
    hooks._failed.clear()
    hooks._pressure = (None, False)
    yield
    hooks._pressure = (None, False)
    hooks._warmers.clear()
    hooks._warmers.update(saved)
    hooks._failed.clear()


def test_empty_registry_is_a_noop(clean):
    hooks.set_pressure(2, True)
    assert hooks.foreground_count() == 0


def test_set_pressure_goes_to_all_and_foreground_sums(clean):
    a, b = FakeWarmer(2), FakeWarmer(3)
    hooks.register_warmer("a", a)
    hooks.register_warmer("b", b)
    hooks.set_pressure(depth_cap=1, paused=False)
    assert a.calls == [(1, False)] and b.calls == [(1, False)]
    assert hooks.foreground_count() == 5
    hooks.unregister_warmer("a")
    assert hooks.foreground_count() == 3 and hooks.warmer_names() == ["b"]


def test_register_replaces_by_name_and_rejects_non_warmers(clean):
    a1, a2 = FakeWarmer(1), FakeWarmer(7)
    hooks.register_warmer("a", a1)
    hooks.register_warmer("a", a2)
    assert hooks.foreground_count() == 7
    with pytest.raises(TypeError):
        hooks.register_warmer("bad", object())  # type: ignore[arg-type]


def test_failing_warmer_is_isolated_and_logged_once(clean, caplog):
    good = FakeWarmer(4)
    hooks.register_warmer("boom", Boom())
    hooks.register_warmer("good", good)
    with caplog.at_level(logging.WARNING, logger="gtdebug.hooks"):
        for _ in range(3):
            hooks.set_pressure(1, True)
            assert hooks.foreground_count() == 4
    assert good.calls == [(1, True)] * 3
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("set_pressure" in m for m in msgs) == 1 and sum("foreground_count" in m for m in msgs) == 1


def test_lookup_is_at_call_time(clean):
    a = FakeWarmer()
    hooks.set_pressure(1, False)          # nothing registered yet: no-op
    hooks.register_warmer("late", a)      # registered after a hook function was already handed out
    hooks.set_pressure(2, False)
    assert a.calls == [(1, False), (2, False)]


def test_concurrent_register_and_dispatch(clean):
    stop = threading.Event()
    errors: list[BaseException] = []

    def churn(i: int) -> None:
        try:
            for k in range(300):
                hooks.register_warmer(f"w{i}-{k % 5}", FakeWarmer(1))
                hooks.unregister_warmer(f"w{i}-{(k + 2) % 5}")
        except BaseException as e:
            errors.append(e)

    def dispatch() -> None:
        try:
            while not stop.is_set():
                hooks.set_pressure(1, False)
                assert 0 <= hooks.foreground_count() <= 20
        except BaseException as e:
            errors.append(e)

    ds = [threading.Thread(target=dispatch) for _ in range(2)]
    cs = [threading.Thread(target=churn, args=(i,)) for i in range(4)]
    for t in ds + cs:
        t.start()
    for t in cs:
        t.join(30)
    stop.set()
    for t in ds:
        t.join(30)
    assert not errors and not any(t.is_alive() for t in ds + cs)


def test_persist_yield_uses_registry(clean):
    w = FakeWarmer(1)
    hooks.register_warmer("w", w)
    import time
    t0 = time.monotonic()
    P._yield_to_foreground(0.05)           # bounded wait while foreground > 0
    assert 0.04 <= time.monotonic() - t0 < 2.0
    w.fg = 0
    t0 = time.monotonic()
    P._yield_to_foreground(5.0)
    assert time.monotonic() - t0 < 1.0


def test_a_warmer_registered_under_pressure_receives_it(clean):
    hooks.set_pressure(1, True)
    calls: list[tuple] = []

    class Late:
        def set_pressure(self, depth_cap=None, paused=False):
            calls.append((depth_cap, paused))

        def foreground_count(self):
            return 0

    hooks.register_warmer("late", Late())
    assert calls == [(1, True)]
    hooks.set_pressure(None, False)
    hooks.register_warmer("later", Late())
    assert calls == [(1, True), (None, False)]      # no pressure in force: nothing to replay


def test_warm_module_registers_itself_at_import():
    assert "sensors.warm" in hooks.warmer_names()


def test_guard_pressure_reaches_warmer_right_after_boot():
    """A freshly built real guard (production hooks) pauses / caps sensors.warm with no player request ever made."""
    prev = G.set_guard(None)
    try:
        g = G._build()
        hook = g.hooks["warm"]
        try:
            hook(depth_cap=0, paused=True)
            assert W._PRESSURE == {"depth_cap": 0, "paused": True}
            hook(depth_cap=None, paused=False)
            assert W._PRESSURE == {"depth_cap": None, "paused": False}
        finally:
            W.set_pressure(None, False)
        g.pool.close() if hasattr(g.pool, "close") else None
    finally:
        G.set_guard(prev)


class TestRegistryDispatchesAsWarmer(WarmerContract):
    """The registry itself is a Warmer to the kernel (module-level functions)."""

    def make(self):
        return hooks
