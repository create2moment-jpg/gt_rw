"""Memory + hang guard and adaptive controller: levels, admission (503), deadlines (504), single-flight, worker pool,
controller escalation / restore / pinning / no oscillation, shed path, advisor predictors, actions, hang watchdog,
health under saturation. Fake clocks and fake loads throughout."""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from gtdebug_backend import guard as G
from gtdebug_backend.guard import actions as A
from gtdebug_backend.guard import deadline as DL
from gtdebug_backend.guard import http as GH
from gtdebug_backend.guard.admission import Admission
from gtdebug_backend.guard.advisor import Advisories, Trend
from gtdebug_backend.guard.core import DEFAULTS, Guard
from gtdebug_backend.guard.pool import WorkerPool
from gtdebug_backend.guard.singleflight import SingleFlight
from gtdebug_backend.resources import prefetch as PF
from gtdebug_backend.sensors import warm as W

MB = 1024 ** 2
GB = 1024 ** 3


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class Load:
    """Fake sampler: RSS / available set by the test."""

    def __init__(self, rss=1 * GB, total=16 * GB, available=10 * GB) -> None:
        self.rss, self.total, self.available = rss, total, available
        self.extra: dict = {}

    def __call__(self) -> dict:
        return {"rss": self.rss, "total": self.total, "available": self.available, **self.extra}


class FakeRegistry:
    def __init__(self, budget=2 * GB) -> None:
        self.budget_bytes = budget
        self.pressure_scale = 1.0
        self.cleared: list[str] = []
        self.enforced = 0

    def enforce(self) -> int:
        self.enforced += 1
        return 10 * MB

    def clear(self, scope="all", dry_run=False) -> dict:
        if not dry_run:
            self.cleared.append(scope)
        return {"scope": scope, "dry_run": dry_run, "freed_bytes": 123 * MB, "caches": []}


def make_guard(mode="auto", **cfg_over) -> tuple[Guard, Clock, Load, FakeRegistry, dict]:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    cfg["mode"] = mode
    for k, v in cfg_over.items():
        if isinstance(v, dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    clock, load, reg = Clock(), Load(), FakeRegistry()
    pushed: dict = {"prefetch": [], "warm": [], "replay": [], "prefetch_clear": 0}

    def pf(ahead_cap=None, paused=False):
        pushed["prefetch"].append((ahead_cap, paused))

    def wm(depth_cap=None, paused=False):
        pushed["warm"].append((depth_cap, paused))

    def clear():
        pushed["prefetch_clear"] += 1

    g = Guard(cfg, sampler=load, clock=clock, registry=reg, log_path=os.path.join(tempfile.mkdtemp(), "hang.log"),
              hooks={"prefetch": pf, "warm": wm, "prefetch_clear": clear,
                     "replay_batch": lambda v: pushed["replay"].append(v)})
    return g, clock, load, reg, pushed


def step(g: Guard, clock: Clock, n: int = 1, dt: float = 1.5) -> None:
    for _ in range(n):
        clock.advance(dt)
        g.tick()


# ---------------------------------------------------------------------------------------------------- levels


def test_thresholds_and_levels_with_hysteresis():
    g, clock, load, _reg, _ = make_guard(mode="advise")
    g.tick()
    th = g.thresholds
    # 16 GB total: reserve max(2 GB, 10 %) = 2 GB -> hard 14 GB, high 85 % of that, soft = baseline 1 GB + 2 GB budget
    assert th["hard"] == 14 * GB and th["high"] == int(14 * GB * 0.85) and th["soft"] == 3 * GB
    assert g.level == "ok"
    load.rss = int(3.5 * GB)
    step(g, clock)
    assert g.level == "soft"
    load.rss = 13 * GB
    step(g, clock)
    assert g.level == "high"
    load.rss = 15 * GB
    step(g, clock)
    assert g.level == "shed"
    load.rss = int(13.5 * GB)            # below hard but within the 10 % margin: stays shed
    step(g, clock, 5)
    assert g.level == "shed"
    load.rss = 1 * GB                    # clearly ok: one level down per dwell (5 s)
    step(g, clock, 2)
    assert g.level == "shed"
    step(g, clock, 3)
    assert g.level == "high"
    step(g, clock, 12)
    assert g.level == "ok"
    load.available = 300 * MB            # available memory alone can shed
    step(g, clock)
    assert g.level == "shed"


def test_cgroup_ceiling():
    g, _clock, load, _r, _ = make_guard(mode="advise")
    load.extra = {"cgroup_limit": 8 * GB}
    g.tick()
    assert g.thresholds["hard"] == 6 * GB and g.thresholds["ceiling_source"] == "cgroup"


# ---------------------------------------------------------------------------------------------------- controller


def test_escalation_order_rate_limit_and_exact_restore():
    g, clock, load, reg, pushed = make_guard(control={"rate_limit_s": 3.0, "min_dwell_s": 6.0,
                                                      "restore_dwell_s": 6.0, "restore_ratio": 0.7})
    g.tick()
    load.rss = 13 * GB                  # high
    step(g, clock, 1, dt=1.0)
    k = {x.id: x for x in g.controller.knobs}
    assert k["ram.cache_budget"].pos == 1 and reg.pressure_scale == 0.75 and reg.enforced == 1
    step(g, clock, 1, dt=1.0)           # rate limit: no second step 1 s later
    assert sum(x.pos for x in g.controller.knobs) == 1
    step(g, clock, 20, dt=3.0)
    assert all(x.pos == len(x.steps) - 1 for x in g.controller.knobs), [x.public() for x in g.controller.knobs]
    assert g.caps["prefetch_ahead"] == 0 and g.caps["points"] == 50000 and g.admission.slot_scale == 0.5
    assert pushed["prefetch"][-1] == (0, False) and "auto" in g.paused["background"]
    adj = [e for e in g.events if e.get("kind") == "adjustment"]
    assert adj[0]["what"] == "ram.cache_budget" and adj[0]["revert_condition"] and "high-water" in adj[0]["why"]
    # pressure clears: LIFO restores, one per rate-limit step, until everything is back to the configuration
    load.rss = 1 * GB
    step(g, clock, 80, dt=3.0)
    assert all(x.pos == 0 for x in g.controller.knobs)
    assert reg.pressure_scale == 1.0 and g.admission.slot_scale == 1.0
    assert g.caps == {"prefetch_ahead": None, "warm_depth": None, "points": None, "replay_batch": None,
                      "cache_scale": 1.0}
    assert pushed["prefetch"][-1] == (None, False) and pushed["warm"][-1] == (None, False)
    assert pushed["replay"][-1] is None and not g.paused["background"]
    restores = [e for e in g.events if e.get("action") == "restore"]
    assert restores[0]["what"] == "admission.slots"          # last escalated, first restored


def test_restore_returns_exactly_to_configured_prefetcher_and_warm():
    """Real consumers: a Prefetcher configured with ahead 5 / behind 2 and the warm-up depth."""
    pf = PF.Prefetcher(frames_ahead=5, frames_behind=2, workers=1)
    try:
        g, clock, load, _reg, _ = make_guard()
        g.hooks.update({"prefetch": PF.set_pressure, "warm": W.set_pressure})
        g.tick()
        load.rss = 13 * GB
        step(g, clock, 4, dt=3.1)          # 3 cache-budget steps, then the read-ahead depth
        assert PF._PRESSURE["ahead_cap"] == 2
        assert pf.focus("c", 10, 100, lambda f: [])["window"] == [11, 9, 12, 8]
        load.rss = 1 * GB
        step(g, clock, 60, dt=3.1)
        assert PF._PRESSURE == {"ahead_cap": None, "paused": False} and W._PRESSURE == {"depth_cap": None,
                                                                                         "paused": False}
        assert pf.focus("c", 10, 100, lambda f: [])["window"] == [11, 9, 12, 8, 13, 14, 15]
        assert (pf.ahead, pf.behind) == (5, 2)
    finally:
        PF.set_pressure(None, False)
        W.set_pressure(None, False)
        pf.close()


def test_no_oscillation_when_load_hovers_at_threshold():
    g, clock, load, _reg, _ = make_guard(control={"rate_limit_s": 3.0, "min_dwell_s": 10.0,
                                                  "restore_dwell_s": 10.0, "restore_ratio": 0.7})
    g.tick()
    soft = g.thresholds["soft"]
    changes = []
    for i in range(200):                       # +-1 % around the soft threshold for 300 s
        load.rss = int(soft * (1.01 if i % 2 else 0.99))
        step(g, clock, 1, dt=1.5)
    changes = [e for e in g.events if e.get("kind") == "adjustment"]
    assert not [e for e in changes if e["action"] == "restore"], "restored while the load still hovers"
    # escalation is monotonic and bounded by the soft-level knobs (no high-level knob touched at soft)
    soft_knobs = [k for k in g.controller.knobs if k.min_level == "soft"]
    assert len(changes) <= sum(len(k.steps) - 1 for k in soft_knobs)
    assert all(k.pos == 0 for k in g.controller.knobs if k.min_level == "high")


def test_pinning_and_advise_mode():
    g, clock, load, _reg, _ = make_guard()
    g.controller.pin("ram.cache_budget", True)
    g.tick()
    load.rss = 13 * GB
    step(g, clock, 1, dt=3.1)
    assert g.controller.by_id["ram.cache_budget"].pos == 0 and g.controller.by_id["prefetch.depth"].pos == 1
    A.run(g, "pin", {"knob": "prefetch.depth", "pinned": True})
    assert g.controller.by_id["prefetch.depth"].pos == 0 and g.caps["prefetch_ahead"] is None
    a, clock2, load2, _r2, _ = make_guard(mode="advise")
    a.tick()
    load2.rss = 13 * GB
    step(a, clock2, 10, dt=3.1)
    assert all(k.pos == 0 for k in a.controller.knobs)
    assert "ram.level" in a.advisories.active


def test_shed_destructive_path():
    g, clock, load, reg, pushed = make_guard()
    g.tick()
    with DL.scope("aggregate", 300, "heavy") as heavy, DL.scope("interactive", 30, "light") as light:
        load.rss = 15 * GB
        step(g, clock)
        assert g.level == "shed" and reg.cleared == ["ram"] and pushed["prefetch_clear"] == 1
        assert heavy.cancelled and light.cancelled is None
        with pytest.raises(DL.DeadlineExceeded):
            heavy.check()
        with pytest.raises(G.MemoryPressure) as ei, g.admission.admit("aggregate"):
            pass
        assert ei.value.status == 503 and ei.value.headers["Retry-After"] == "5"
        step(g, clock)                             # once per shed episode
        assert reg.cleared == ["ram"]
    ev = [e for e in g.events if e.get("kind") == "destructive"]
    assert ev and "cancel" in ev[0]["what"] and ev[0]["cancelled"] == [heavy.id]
    # advise mode: caches cleared and heavy requests refused, but jobs are not cancelled
    a, c2, l2, r2, _ = make_guard(mode="advise")
    a.tick()
    with DL.scope("aggregate", 300, "heavy") as h2:
        l2.rss = 15 * GB
        step(a, c2)
        assert r2.cleared == ["ram"] and h2.cancelled is None


def test_auto_aggressive_clears_at_high():
    g, clock, load, reg, _ = make_guard(mode="auto_aggressive")
    g.tick()
    load.rss = 13 * GB
    step(g, clock)
    assert g.level == "high" and reg.cleared == ["ram"]
    # aggressive applies high-level knobs already at soft
    b, c2, l2, _r, _ = make_guard(mode="auto_aggressive", control={"rate_limit_s": 0.0})
    b.tick()
    l2.rss = int(3.5 * GB)
    step(b, c2, 30)
    assert b.controller.by_id["admission.slots"].pos == 1


# ---------------------------------------------------------------------------------------------------- admission


def test_admission_slots_queue_timeout_and_memory():
    clock = time.monotonic
    room = {"b": 1 * GB}
    adm = Admission({"aggregate": {"slots": 1, "est_mb": 100}}, headroom=lambda: room["b"], queue_timeout_s=0.3,
                    clock=clock)
    hold = threading.Event()
    entered = threading.Event()

    def worker():
        with adm.admit("aggregate"):
            entered.set()
            hold.wait(5)
    th = threading.Thread(target=worker)
    th.start()
    entered.wait(2)
    t0 = time.monotonic()
    with pytest.raises(G.Busy) as ei, adm.admit("aggregate"):
        pass
    assert 0.25 <= time.monotonic() - t0 < 2 and ei.value.status == 503 and ei.value.details["slots"] == 1
    hold.set()
    th.join()
    # memory: the estimate does not fit -> 503 memory_pressure with the size estimate
    room["b"] = 50 * MB
    with pytest.raises(G.MemoryPressure) as ei, adm.admit("aggregate", est_bytes=400 * MB):
        pass
    assert ei.value.code == "memory_pressure" and ei.value.details["estimate_mb"] == 400.0
    assert "400 MB" in ei.value.message
    # a waiter is admitted as soon as the slot frees
    room["b"] = 1 * GB
    hold2 = threading.Event()
    th2 = threading.Thread(target=lambda: adm.admit("aggregate").__enter__() and None)
    with adm.admit("aggregate"):
        got = []

        def w2():
            with adm.admit("aggregate"):
                got.append(1)
        th2 = threading.Thread(target=w2)
        th2.start()
        time.sleep(0.05)
        assert adm.status()["queue_depth"] == 1
    th2.join(2)
    assert got == [1] and adm.stats["rejected_busy"] == 1 and adm.stats["rejected_memory"] == 1
    hold2.set()


# ---------------------------------------------------------------------------------------------------- deadlines


def test_deadline_cancellation_mid_sequence():
    clock = Clock()
    done = []
    with pytest.raises(DL.DeadlineExceeded) as ei, DL.scope("aggregate", 10.0, "sequence aggregate", clock=clock):
        for f in DL.chunked(range(450), every=1, what="frames"):
            done.append(f)
            clock.advance(0.1)        # 100 ms per frame: the 10 s deadline stops it after ~100 frames
    assert 99 <= len(done) <= 102
    assert ei.value.status == 504 and ei.value.details["done"]["frames"] >= 99
    assert DL.current() is None and DL.active() == []


def test_client_disconnect_cancels():
    state = {"gone": False}
    with pytest.raises(DL.DeadlineExceeded) as ei,             DL.scope("aggregate", 100, "x", disconnected=lambda: state["gone"]) as tok:
        DL.checkpoint()
        state["gone"] = True
        tok._last_disc = -1e9
        DL.checkpoint()
    assert "disconnected" in ei.value.message


# ---------------------------------------------------------------------------------------------------- single flight / pool


def test_single_flight_stuck_owner_times_out_and_releases_on_error():
    sf = SingleFlight(timeout_s=0.3, poll_s=0.02)
    release = threading.Event()
    started = threading.Event()

    def stuck():
        started.set()
        release.wait(5)
        return 1
    th = threading.Thread(target=lambda: sf.do("k", stuck))
    th.start()
    started.wait(2)
    with pytest.raises(G.Busy):
        sf.do("k", lambda: 2)
    release.set()
    th.join()
    assert sf.stats["timeouts"] == 1 and sf.inflight() == 0
    with pytest.raises(ValueError):
        sf.do("e", lambda: (_ for _ in ()).throw(ValueError("boom")))
    assert sf.inflight() == 0 and sf.do("e", lambda: 5) == 5


def test_single_flight_dead_owner():
    sf = SingleFlight(timeout_s=5, poll_s=0.02)
    from gtdebug_backend.guard.singleflight import _Flight
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    f = _Flight()
    f.owner = dead                         # the computing thread died without releasing (worst case)
    sf._flights["k"] = f
    assert sf.do("k", lambda: 7) == 7 and sf.stats["dead_owner"] == 1


def test_single_flight_waiter_respects_its_deadline():
    sf = SingleFlight(timeout_s=60, poll_s=0.02)
    release = threading.Event()
    th = threading.Thread(target=lambda: sf.do("k", lambda: release.wait(5)))
    th.start()
    time.sleep(0.05)
    with pytest.raises(DL.DeadlineExceeded), DL.scope("interactive", 0.1, "waiter"):
        sf.do("k", lambda: 1)
    release.set()
    th.join()


def test_worker_pool_saturation_and_deadline():
    pool = WorkerPool(1, queue_max=1)
    gate = threading.Event()
    try:
        th = threading.Thread(target=lambda: pool.run(lambda: gate.wait(5)))
        th.start()
        time.sleep(0.05)
        assert pool.status()["busy"] == 1
        with pytest.raises(DL.DeadlineExceeded), DL.scope("aggregate", 0.2, "queued job"):
            pool.run(lambda: 1)
        gate.set()
        th.join()
        with DL.scope("aggregate", 5, "ok") as tok:
            assert pool.run(lambda: DL.current() is tok) is True    # the token travels to the pool thread
    finally:
        gate.set()
        pool.shutdown()


# ---------------------------------------------------------------------------------------------------- hangs


def test_hang_watchdog_dumps_stacks_cancels_and_disables_feature():
    g, _clock, _load, _reg, _ = make_guard(hang={"grace_s": 0.0, "async_cancel": True, "disable_after": 1,
                                               "log": "x"})
    stop = threading.Event()
    result: dict = {}

    def spin():
        while not stop.is_set():                   # pure-Python loop without checkpoints
            sum(range(100))

    def hung_request():
        # The loop lives in its own function on purpose: CPython 3.13 leaves the JUMP_BACKWARD at the end of a ``with``
        # body outside every exception-table entry, so an async exception landing exactly there skips __exit__ and the
        # surrounding ``except`` (seen as a rare failure under CPU load). Raised in ``spin`` it unwinds through the call
        # site, which is covered, so the scope is left and the exception is caught every time.
        try:
            with DL.scope("aggregate", 0.05, "stuck route"):
                spin()
        except DL.AsyncDeadline:
            result["raised"] = True

    th = threading.Thread(target=hung_request, name="hung-worker")
    th.start()
    # under CPU load the worker may start late: wait until its token is registered and past its deadline instead of
    # assuming a fixed sleep is enough (the tick would otherwise find nothing to cancel)
    t_end = time.monotonic() + 10
    while time.monotonic() < t_end and not any(t.label == "stuck route" and t.elapsed() > 0.1 for t in DL.active()):
        time.sleep(0.01)
    g.clock = time.monotonic
    g.tick()
    th.join(5)
    stop.set()
    assert result.get("raised") is True
    h = next(x for x in reversed(g.hangs) if x["token"]["label"] == "stuck route")   # ignore foreign tokens
    assert "hung_request" in h["stack"] and h["token"]["cancelled"]
    with open(h["log"], encoding="utf-8") as f:
        assert "hang: aggregate stuck route" in f.read()
    assert any(e.get("kind") == "hang" for e in g.events)
    # a background feature that hangs is stopped until reset
    with DL.scope("prefetch", 0.01, "read-ahead", kind="job", feature="prefetch"):
        time.sleep(0.05)
        g.tick()
    assert "hang" in g.paused["prefetch"] and not g.feature_allowed("prefetch")
    adv = {a["id"] for a in g.advisories.list()}
    assert "features.disabled" in adv
    g.reset()
    assert g.feature_allowed("prefetch")


# ---------------------------------------------------------------------------------------------------- advisor


def test_trend_eta():
    t = Trend(30)
    for i in range(10):
        t.add(i, 100 + 10 * i)
    slope, eta = t.slope(), t.eta(290)
    assert slope is not None and eta is not None and abs(slope - 10) < 1e-9 and abs(eta - 10) < 1e-9
    assert Trend(30).eta(5) is None


def test_advisories_hysteresis():
    clock = Clock()
    a = Advisories(clear_after_s=6, clock=clock)
    a.update({"x": {"severity": "warn", "title": "t"}})
    clock.advance(3)
    a.update({})
    assert "x" in a.active                       # not yet resolved
    a.update({"x": {"severity": "warn", "title": "t"}})
    clock.advance(5)
    a.update({})
    assert "x" in a.active
    clock.advance(2)
    a.update({})
    assert "x" not in a.active and a.resolved[-1]["id"] == "x" and a.raised_count == 1


def test_ram_trend_prediction_drives_early_action():
    g, clock, load, _reg, _ = make_guard(control={"rate_limit_s": 0.0})
    g.tick()
    for _ in range(6):                       # +200 MB/s towards the high-water mark (~11.9 GB)
        load.rss += int(300 * MB)
        step(g, clock, 1, dt=1.5)
    load.rss = int(10.5 * GB)
    step(g, clock)
    load.rss = int(10.8 * GB)
    step(g, clock)
    adv = {a["id"]: a for a in g.advisories.list()}
    assert "ram.trend.high" in adv, list(adv)
    a = adv["ram.trend.high"]
    assert a["predicted_in_s"] and a["predicted_in_s"] > 0 and "MB/s" in a["detail"]
    assert any(x["id"] == "clear_caches" and x["destructive"] for x in a["actions"])
    doc = GH.advisories_doc(g)
    act = next(x for x in doc["advisories"] if x["id"] == "ram.trend.high")["actions"][0]
    assert act["effect"] == "frees ~123 MB" and act["endpoint"] == "POST /api/guard/actions/clear_caches"


def test_other_predictors():
    g, clock, load, _reg, _ = make_guard()
    g.tick()
    load.extra = {"vram_used_mb": 46000, "vram_total_mb": 49140, "disk_free": 2 * GB}
    for _ in range(25):
        g.record_latency("interactive", 0.05)
    for _ in range(20):
        g.record_latency("interactive", 0.8)
    with DL.scope("aggregate", 10.0, "long sequence aggregate", clock=clock):
        clock.advance(8.5)
        g.tick()
        ids = {a["id"] for a in g.advisories.list()}
    assert {"vram.pressure", "disk.free", "latency.interactive"} <= ids
    assert any(i.startswith("job.deadline.") for i in ids)
    job = next(a for a in g.advisories.list() if a["id"].startswith("job.deadline."))
    assert job["severity"] == "warn" and job["actions"][0]["id"] == "cancel_job"
    g.tick_lag_s = 0
    clock.advance(10)                                   # the guard thread itself ran late
    g.tick()
    assert "health.lag" in {a["id"] for a in g.advisories.list()}
    g.admission.busy_since["aggregate"] = clock() - 30
    g.tick()
    assert "saturation.aggregate" in {a["id"] for a in g.advisories.list()}


# ---------------------------------------------------------------------------------------------------- actions


def test_actions():
    g, _clock, _load, reg, pushed = make_guard()
    g.tick()
    assert A.run(g, "clear_caches", {"scope": "ram", "dry_run": True})["result"]["freed_bytes"] == 123 * MB
    assert reg.cleared == []
    A.run(g, "clear_caches", {"scope": "ram"})
    assert reg.cleared == ["ram"]
    A.run(g, "pause", {"feature": "prefetch"})
    assert pushed["prefetch"][-1] == (None, True) and not g.feature_allowed("prefetch")
    A.run(g, "resume", {"feature": "prefetch"})
    assert g.feature_allowed("prefetch")
    A.run(g, "set_points_cap", {"value": 150000})
    assert g.points_cap(400000) == (150000, True) and g.points_cap(1000) == (1000, False)
    assert g.points_cap(None) == (150000, True)
    A.run(g, "set_points_cap", {"value": None})
    assert g.points_cap(400000) == (400000, False)
    A.run(g, "reduce_prefetch_depth", {"value": 1})
    assert pushed["prefetch"][-1] == (1, False)
    sent = []
    out = A.run(g, "reduce_replay_batch", {"value": 4}, live=lambda b: sent.append(b) or {"ok": True})
    assert sent == [{"replay_batch_cap": 4}] and out["model_server"] == {"ok": True}
    A.run(g, "release_live_vram", {}, live=lambda b: sent.append(b) or {"ok": True})
    assert sent[-1] == {"release_vram": True}
    with DL.scope("aggregate", 100, "job") as tok:
        A.run(g, "cancel_job", {"id": tok.id})
        assert tok.cancelled == "cancelled by the user"
    A.run(g, "set_mode", {"mode": "advise"})
    assert g.controller.mode == "advise"
    from gtdebug_backend.store import BadRequest, NotFound
    with pytest.raises(NotFound):
        A.run(g, "nope", {})
    with pytest.raises(BadRequest):
        A.run(g, "pause", {"feature": "everything"})
    with pytest.raises(BadRequest):
        A.run(g, "disk_gc", {"dry_run": True})
    assert A.run(g, "reset", {})["result"]["paused"] == {"prefetch": [], "warm": [], "background": []}
    assert g.manual_caps == {}


def test_live_url_is_loopback_only(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "live.toml").write_text('[live]\nmodel_server_url = "http://10.0.0.5:8790"\n')
    assert A.live_url(tmp_path) is None
    (tmp_path / "config" / "live.toml").write_text('[live]\nmodel_server_url = "http://127.0.0.1:8790/"\n')
    assert A.live_url(tmp_path) == "http://127.0.0.1:8790"


# ---------------------------------------------------------------------------------------------------- HTTP


def test_classify_routes():
    assert GH.classify("GET", ["api", "x", "player", "runs", "r", "frames", "s", "0", "points"], {"max": "1000"})[:2] \
        == ("frame_points", 1000 * 64)
    assert GH.classify("GET", ["api", "runs", "r", "summary"], {})[0] == "aggregate"
    assert GH.classify("POST", ["api", "x", "evidence", "materialize"], {})[0] == "evidence"
    assert GH.classify("GET", ["api", "x", "evidence", "examples"], {})[0] == "interactive"
    assert GH.classify("GET", ["api", "x", "explain", "runs", "r"], {})[0] == "explain"
    assert GH.classify("GET", ["api", "x", "insights", "studies"], {})[0] == "studies"
    assert GH.classify("GET", ["api", "runs", "r", "frames", "s", "0"], {})[0] == "interactive"


@pytest.fixture
def server():
    from gtdebug_backend.server import App, make_server
    from helpers import synth_runs
    runs = synth_runs()
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "frontend"))
    app = App(runs["runs_dir"], os.path.join(d, "sessions"), os.path.join(d, "frontend"))
    g, _clock, load, _reg, _ = make_guard(admission_queue_timeout_s=0.3)
    g.clock = time.monotonic
    g.admission.clock = time.monotonic
    prev = G.set_guard(g)
    srv = make_server(app, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True, name="test-guard-server")
    th.start()
    # Latency assertions below (< 1 s health) must not absorb a stop-the-world gen-2 garbage collection of the heap
    # the earlier tests of the suite left behind (0.2 s at 600k objects on the 4-core WSL box, seconds when that
    # heap is paged out under memory pressure): collect now so no pending full collection lands in the request.
    gc.collect()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", g, load
    finally:
        g.stop()                      # no watchdog may outlive the fixture
        srv.shutdown()
        srv.server_close()
        th.join(5)
        G.set_guard(prev)


def _get(url: str, method: str = "GET", body: dict | None = None):
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers), json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), json.loads(e.read() or b"{}")


def test_health_answers_while_heavy_slots_are_saturated_and_503(server):
    base, g, _load = server
    gate = threading.Event()
    held = []

    def hold():
        with g.admission.admit("aggregate"):
            held.append(1)
            gate.wait(10)
    ths = [threading.Thread(target=hold) for _ in range(2)]   # aggregate has 2 slots
    for t in ths:
        t.start()
    try:
        while len(held) < 2:
            time.sleep(0.01)
        t0 = time.monotonic()
        st, _h, doc = _get(base + "/api/health")
        dt = time.monotonic() - t0
        assert st == 200 and doc["ok"], (st, doc)
        assert dt < 1.0, (f"health took {dt:.3f} s; threads {[t.name for t in threading.enumerate()]}, "
                          f"gc counts {gc.get_count()}, objects {len(gc.get_objects())}")
        assert doc["guard"]["busy_workers"] >= 2 and doc["guard"]["level"] == "ok"
        st, hdr, doc = _get(base + "/api/runs/synth_a/summary")
        assert st == 503 and doc["error"]["code"] == "busy" and hdr.get("Retry-After") == "5"
        st, _h, doc = _get(base + "/api/runs")                       # interactive routes still answer
        assert st == 200
    finally:
        gate.set()
        for t in ths:
            t.join()
    st, _h, doc = _get(base + "/api/runs/synth_a/summary")
    assert st == 200


def test_guard_routes(server):
    base, g, load = server
    st, _h, doc = _get(base + "/api/hardware")
    assert st == 200 and doc["schema"] == "gtwb.hardware.report/1" and doc["tier"] and doc["recommendations"]
    st, _h, doc = _get(base + "/api/guard")
    assert st == 200 and doc["level"] == "ok" and "admission" in doc
    st, _h, doc = _get(base + "/api/guard/actions/pause", "POST", {"feature": "background"})
    assert st == 200 and doc["paused"]["background"] == ["manual"]
    st, _h, doc = _get(base + "/api/guard/pin", "POST", {"knob": "points.max", "pinned": True})
    assert st == 200 and doc["knob"]["pinned"] is True
    # the legacy browser payload {key, keep} never matched; it must be rejected, not silently ignored
    st, _h, doc = _get(base + "/api/guard/pin", "POST", {"key": "points.max", "keep": "current"})
    assert st == 400
    st, _h, doc = _get(base + "/api/guard/pin", "POST", {"knob": "points.max", "pinned": False, "dry_run": True})
    assert st == 200 and doc["dry_run"] is True and doc["knob"]["pinned"] is True   # dry run changes nothing
    st, _h, doc = _get(base + "/api/guard/actions/undo:1", "POST", {})
    assert st == 404   # there is no per-adjustment undo action
    load.rss = 15 * GB
    g.tick()
    st, _h, doc = _get(base + "/api/guard/advisories")
    assert st == 200 and doc["level"] == "shed" and any(a["id"] == "ram.level" for a in doc["advisories"])
    st, hdr, doc = _get(base + "/api/runs/synth_a/summary")
    assert st == 503 and doc["error"]["code"] == "memory_pressure" and hdr.get("Retry-After") == "5"
    st, _h, doc = _get(base + "/api/health")
    assert st == 200 and doc["guard"]["level"] == "shed" and doc["guard"]["top_advisory"]["severity"] == "critical"


def test_points_route_decimated_by_guard_header(server):
    base, g, _load = server
    g.manual_caps["points"] = 1000
    st, hdr, _doc = _get(base + "/api/x/player/runs/synth_a/frames/seq_0001/0/points?max=5000")
    assert hdr.get("X-GTWB-Decimated", "").startswith("max=1000") or st != 200
    g.manual_caps.clear()
    st, hdr, _doc = _get(base + "/api/x/player/runs/synth_a/frames/seq_0001/0/points?max=5000")
    assert "X-GTWB-Decimated" not in hdr


# ---------------------------------------------------------------------------------------------------- streaming


def _long_sequences(root: str) -> None:
    """runs r60 / r450 of one sequence each with ~0.2 MB of per-frame payload the summary does not need."""
    from helpers import BundleBuilder, det, gt

    for n in (60, 450):
        b = BundleBuilder(root, f"r{n}")
        for i in range(n):
            # holding the whole sequence would be ~90 MB
            b.add_frame("seq_a", i, [gt(k, 0, 10 + k * 5 + 0.1 * i, k) for k in range(4)],
                        [det(k, k, 0, 0.9, 10.2 + k * 5 + 0.1 * i, k) for k in range(4)],
                        extra={"debug_payload": [float(j) for j in range(6000)]})
        b.write()


def test_sequence_aggregate_memory_does_not_scale_with_frames():
    """A 450-frame sequence (online 15 Hz length) aggregates frame by frame: with the RAM budget injected small, the
    traced peak of the sequence summary stays within a fixed bound and does not grow with the 7.5x frames."""
    import tracemalloc

    from gtdebug_backend.analysis import params_from_query
    from gtdebug_backend.resources.registry import registry
    from gtdebug_backend.store import Store
    from gtdebug_backend.summary import run_summary
    from helpers import cached_dir

    root = cached_dir({"kind": "long_sequences"}, _long_sequences, key_builder=_long_sequences)   # shared, READ-ONLY
    old = registry.budget_bytes
    registry.set_budget(16)
    peaks = {}
    try:
        for n in (60, 450):
            registry.clear("all")
            run = Store(root).get(f"r{n}")
            tracemalloc.start()
            run_summary(run, params_from_query({}))
            peaks[n] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
    finally:
        registry.set_budget(old / MB)
    assert peaks[450] < 32 * MB, peaks
    assert peaks[450] < 2.5 * peaks[60], peaks


def test_a_server_that_freezes_completely_says_where():
    """One thread that never lets another run: no watchdog and no request can report it, the timer outside the interpreter does."""
    code = ("import sys, time; sys.path.insert(0, sys.argv[1])\n"
            "from gtdebug_backend.guard import core\n"
            "def reads_forever():\n    t = time.monotonic()\n    while time.monotonic() - t < 2: pass\n"
            "core.expect_life(0.5); sys.setswitchinterval(100); reads_forever()\n")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(Path(__file__).resolve().parents[2] / "backend")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "reads_forever" in r.stderr
