"""Model-server side of W29 + the hang / memory guard: shared hardware package (loaded by path), VRAM tier
(GPU -> pinned host -> disk) with fake ops, CUDA OOM retry, stuck-GPU detection, per-request timeout, session lock
timeouts, /v1/guard. No torch needed."""
from __future__ import annotations

import importlib
import json
import sys
import threading
import time
from typing import ClassVar

import pytest
from gtdebug_live import hwprofile as HP
from gtdebug_live import sessions as S
from gtdebug_live.server import LiveServer
from gtdebug_live.vram_tier import ReplayOOM, ReplayStuck, TieredHeadCache, is_oom, oom_retry, sync_with_timeout

MB = 1024 ** 2

A6000_PROFILE = {
    "os": {"name": "linux", "wsl": False}, "cpu": {"effective": 32, "physical": 16, "limits": []},
    "ram": {"total_bytes": 128 * 1024 ** 3, "available_bytes": 120 * 1024 ** 3},
    "disk": {"speed_class": "nvme", "cache_root": "/c", "paths": {}},
    "gpus": [{"index": 0, "name": "NVIDIA RTX A6000", "memory_total_mb": 49140, "memory_used_mb": 3060,
              "memory_free_mb": 46080, "compute_cap": 8.6, "compute_cap_source": "nvidia-smi"}]}


class Tensor:
    def __init__(self, nbytes: int, where: str = "cpu") -> None:
        self.nbytes, self.where = nbytes, where


class FakeOps:
    """Tensors are Tensor objects; a fake device with ``free`` bytes (mem_get_info)."""

    def __init__(self, free: int = 10 * 1024 * MB, total: int = 48 * 1024 * MB) -> None:
        self.free, self.total = free, total
        self.saved: dict[str, dict] = {}
        self.empty_calls = 0

    def _walk(self, x, fn):
        if isinstance(x, Tensor):
            return fn(x)
        if isinstance(x, dict):
            return {k: self._walk(v, fn) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(self._walk(v, fn) for v in x)
        return x

    def nbytes(self, x):
        n = [0]
        self._walk(x, lambda t: n.__setitem__(0, n[0] + t.nbytes) or t)
        return n[0]

    def to_device(self, x):
        def f(t):
            if t.where != "gpu":
                self.free -= t.nbytes
            return Tensor(t.nbytes, "gpu")
        return self._walk(x, f)

    def to_host(self, x, pinned):
        def f(t):
            if t.where == "gpu":
                self.free += t.nbytes
            return Tensor(t.nbytes, "pinned" if pinned else "cpu")
        return self._walk(x, f)

    def mem_get_info(self):
        return self.free, self.total

    def empty_cache(self):
        self.empty_calls += 1

    def save(self, x, path):
        self.saved[path] = x

    def load(self, path):
        return self.saved[path]


def entry(mb: int) -> dict:
    return {"inp": {"feat": Tensor(mb * MB)}, "mem": Tensor(0), "gt": [], "ts": 0}


def where(c: TieredHeadCache, k) -> str:
    return c.entries[k]["inp"]["feat"].where if c.entries[k]["inp"] else "disk"


# ---------------------------------------------------------------------------------------------------- shared package


def test_hardware_loaded_by_path_matches_backend_import(monkeypatch):
    """One implementation: the model server's by-path load and the backend import give identical recommendations."""
    sys.modules.pop("gtwb_hardware", None)
    real_import = __import__

    def no_backend(name, *a, **kw):
        if name.startswith("gtdebug_backend"):
            raise ImportError(name)
        return real_import(name, *a, **kw)
    monkeypatch.setattr("builtins.__import__", no_backend)
    by_path = HP.load_hardware()
    monkeypatch.setattr("builtins.__import__", real_import)
    assert by_path.__name__ == "gtwb_hardware"
    sys.path.insert(0, str(HP.WS / "backend"))
    try:
        backend = importlib.import_module("gtdebug_backend.hardware")
        pol = backend.get_policy()
        a = by_path.recommend_for(A6000_PROFILE, pol)
        b = backend.recommend_for(A6000_PROFILE, pol)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    finally:
        sys.path.remove(str(HP.WS / "backend"))


def test_live_plan_for_a6000():
    p = HP.plan(A6000_PROFILE)
    assert p["tier"] == "workstation_gpu" and p["vram_budget_bytes"] == 36864 * MB and p["replay_batch"] == 32
    assert p["precision"] == "bf16" and p["min_free_vram_bytes"] == 1536 * MB and p["request_timeout_s"] == 120
    assert "36 GB" in p["reasons"]["gpu.vram_budget_mb"]
    assert HP.clamp_precision("bf16-mixed", 7.5)[0] == "fp16" and HP.clamp_precision("bf16-mixed", 8.6)[0] == "bf16"


# ---------------------------------------------------------------------------------------------------- VRAM tier


def test_vram_budget_lru_and_pinned_host():
    ops = FakeOps()
    c = TieredHeadCache(ops, vram_budget_bytes=250 * MB, host_budget_bytes=1000 * MB, min_free_vram_bytes=0)
    for i in range(4):
        c[("s", i)] = entry(100)
    # 250 MB budget: two 100 MB frames on the GPU (the two newest), the others in pinned host memory
    assert [where(c, ("s", i)) for i in range(4)] == ["pinned", "pinned", "gpu", "gpu"]
    assert c.bytes_in("gpu") == 200 * MB
    e = c[("s", 0)]                                        # read: promoted, LRU GPU entry demoted
    assert e["inp"]["feat"].where == "gpu" and where(c, ("s", 2)) == "pinned"
    assert c.stats["promotions"] >= 3 and c.stats["demotions_gpu"] >= 1
    c[("s", 0)]["base_scores"] = [1.0]                     # the same entry object is kept across moves
    c[("s", 1)]
    c[("s", 3)]
    assert c[("s", 0)]["base_scores"] == [1.0]
    assert ("s", 0) in c and len(c) == 4


def test_vram_enforced_by_real_free_memory_before_allocation():
    ops = FakeOps(free=300 * MB)
    c = TieredHeadCache(ops, vram_budget_bytes=10_000 * MB, host_budget_bytes=10_000 * MB,
                        min_free_vram_bytes=150 * MB)
    c[("s", 0)] = entry(100)          # 300 - 100 = 200 >= 150: fits
    c[("s", 1)] = entry(100)          # would leave 100 < 150 reserve: demote frame 0 first, then fits
    assert where(c, ("s", 1)) == "gpu" and where(c, ("s", 0)) == "pinned"
    ops.free = 50 * MB                # something else took the GPU
    c[("s", 2)] = entry(100)
    assert where(c, ("s", 2)) == "pinned" and c.stats["vram_refusals"] >= 1


def test_host_overflow_goes_to_disk_and_back(tmp_path):
    ops = FakeOps()
    c = TieredHeadCache(ops, vram_budget_bytes=0, host_budget_bytes=150 * MB, disk_dir=str(tmp_path))
    c[("s", 0)] = entry(100)
    c[("s", 1)] = entry(100)
    assert c.tier[("s", 0)] == "disk" and c.tier[("s", 1)] == "host" and ops.saved
    e = c[("s", 0)]
    assert e["inp"]["feat"].nbytes == 100 * MB and c.tier[("s", 0)] == "host" and c.stats["disk_hits"] == 1
    # without a disk dir the LRU host entry is dropped (FrameCache.ensure recomputes it)
    d = TieredHeadCache(FakeOps(), vram_budget_bytes=0, host_budget_bytes=150 * MB)
    d[("s", 0)] = entry(100)
    d[("s", 1)] = entry(100)
    assert ("s", 0) not in d and d.stats["dropped"] == 1


def test_release_gpu_and_budget_change():
    ops = FakeOps()
    c = TieredHeadCache(ops, vram_budget_bytes=1000 * MB, host_budget_bytes=1000 * MB)
    for i in range(3):
        c[("s", i)] = entry(100)
    assert c.bytes_in("gpu") == 300 * MB
    c.set_vram_budget(150 * MB)
    assert c.bytes_in("gpu") <= 150 * MB
    assert c.release_gpu() > 0 and c.bytes_in("gpu") == 0 and ops.empty_calls == 1
    st = c.status()
    assert st["gpu_mb"] == 0 and st["entries"] == 3 and st["device_total_mb"] == 48 * 1024


def test_prefetch_protects_the_frame_being_replayed():
    ops = FakeOps()
    c = TieredHeadCache(ops, vram_budget_bytes=100 * MB, host_budget_bytes=1000 * MB)
    c[("s", 0)] = entry(100)
    c[("s", 1)] = entry(100)          # frame 1 on GPU, frame 0 demoted
    cur = c[("s", 0)]                  # frame 0 promoted (frame 1 demoted)
    assert not c.prefetch(("s", 1), protect=("s", 0)) and cur["inp"]["feat"].where == "gpu"


# ---------------------------------------------------------------------------------------------------- GPU guards


class OOM(RuntimeError):
    pass


def test_oom_retry_halves_batch_then_fails_cleanly():
    seen, released = [], []

    def fn(b):
        seen.append(b)
        if b > 4:
            raise OOM("CUDA out of memory. Tried to allocate 2.00 GiB")
        return b
    stats: dict = {}
    assert oom_retry(fn, 32, on_oom=lambda: released.append(1), stats=stats) == 4
    assert seen == [32, 16, 8, 4] and len(released) == 3 and stats["oom_retries"] == 3
    seen.clear()
    with pytest.raises(ReplayOOM):
        oom_retry(lambda b: seen.append(b) or (_ for _ in ()).throw(OOM("out of memory")), 2, on_oom=lambda: None)
    assert seen == [2, 1, 1]
    with pytest.raises(ValueError):
        oom_retry(lambda b: (_ for _ in ()).throw(ValueError("shape")), 8, on_oom=lambda: None)
    assert is_oom(type("OutOfMemoryError", (Exception,), {})("x")) and not is_oom(ValueError("x"))


def test_sync_timeout_detects_stuck_gpu():
    gate = threading.Event()
    with pytest.raises(ReplayStuck):
        sync_with_timeout(lambda: gate.wait(5), 0.1)
    gate.set()
    assert sync_with_timeout(lambda: None, 1.0) < 1.0


class FakeEngine:
    name = "model"

    def __init__(self) -> None:
        self.block = threading.Event()
        self.info = {"num_slots": 4, "memory_size": 0, "memory_start": 4}
        self.controls: list[dict] = []

    def describe(self):
        return {"engine": "model"}

    def open(self, spec):
        class Ctx:
            info: ClassVar[dict] = {"num_slots": 4, "memory_size": 0, "memory_start": 4, "num_layers": 1, "classes": ["car"],
                    "feature_maps": [], "slot_groups": [], "temporal": False, "self_attention": True,
                    "score_threshold": 0.3, "top_k": None, "bev_range": {"x": [0, 1], "y": [0, 1]}}
            unsupported: ClassVar[dict] = {}
            notes: ClassVar[list] = []
            ego = None
        return Ctx()

    def evaluate(self, ctx, frame, norm, params):
        self.block.wait(10)
        raise S.SessionError("stop", 400)

    def guard_status(self):
        return {"replay_batch": 32}

    def guard_control(self, body):
        self.controls.append(body)
        return {"ok": True, **body}


def test_live_request_timeout_marks_session_unhealthy():
    eng = FakeEngine()
    store = S.SessionStore({"model": eng})
    sess = store.create({"run": "r", "seq": "s", "frame": 0})
    srv = LiveServer(store, request_timeout_s=0.2)
    try:
        t0 = time.monotonic()
        st, body = srv.handle("GET", f"/v1/sessions/{sess['id']}/baseline", {"Host": "127.0.0.1"}, None)
        doc = json.loads(body)
        assert st == 504 and doc["error"]["code"] == "deadline_exceeded" and time.monotonic() - t0 < 2
        st, body = srv.handle("GET", f"/v1/sessions/{sess['id']}/baseline", {"Host": "127.0.0.1"}, None)
        assert st == 503 and json.loads(body)["error"]["code"] == "session_unhealthy"
        st, body = srv.handle("GET", "/v1/health", {"Host": "127.0.0.1"}, None)
        assert st == 200                                 # health never waits behind the stuck replay
        st, body = srv.handle("POST", "/v1/guard", {"Host": "127.0.0.1"}, b'{"replay_batch_cap": 4}')
        assert st == 200 and eng.controls == [{"replay_batch_cap": 4}] and json.loads(body)["timeouts"] == 1
        st, body = srv.handle("GET", "/v1/guard", {"Host": "127.0.0.1"}, None)
        assert json.loads(body)["engines"]["model"] == {"replay_batch": 32}
    finally:
        eng.block.set()
        srv.shutdown()


def test_session_lock_timeout(monkeypatch):
    eng = FakeEngine()
    store = S.SessionStore({"model": eng})
    sess = store.create({"run": "r", "seq": "s", "frame": 0})
    s = store.get(sess["id"])
    monkeypatch.setattr(S, "LOCK_TIMEOUT_S", 0.1)
    s.lock.acquire()
    try:
        with pytest.raises(S.SessionError) as ei:
            store.baseline(sess["id"], {})
        assert ei.value.status == 503 and ei.value.code == "session_busy"
    finally:
        s.lock.release()


def test_model_engine_gpu_guard_paths():
    """ModelEngine._guarded with fakes: OOM -> release + retry; stuck sync -> unhealthy; caps lower the batch."""
    from gtdebug_live.model_engine import ModelEngine

    eng = ModelEngine.__new__(ModelEngine)
    eng.hw = {"replay_batch": 32, "cuda_sync_timeout_s": 0.1}
    eng.replay_batch_plan, eng.replay_batch_cap = 32, None
    eng.gpu_stats = {"oom_retries": 0, "oom_failures": 0, "stuck": 0}
    eng.unhealthy = None
    eng.sync = None
    released = []
    eng.tier = type("T", (), {"release_gpu": lambda self: released.append(1) or 100 * MB,
                              "status": lambda self: {"gpu_mb": 0}})()
    eng.cache_device = "auto"
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise OOM("CUDA out of memory")
        return "out"
    assert eng._guarded(flaky) == "out" and eng.gpu_stats["oom_retries"] == 2 and released
    with pytest.raises(S.SessionError) as ei:
        eng._guarded(lambda: (_ for _ in ()).throw(OOM("out of memory")))
    assert ei.value.code == "gpu_out_of_memory" and ei.value.status == 503
    gate = threading.Event()
    eng.sync = lambda: gate.wait(5)
    with pytest.raises(S.SessionError) as ei:
        eng._guarded(lambda: "x")
    gate.set()
    assert ei.value.code == "engine_unhealthy" and eng.unhealthy
    with pytest.raises(S.SessionError):
        eng._guarded(lambda: "x")                     # fails fast once unhealthy
    assert eng.guard_control({"replay_batch_cap": 4})["replay_batch"] == 4
    assert eng.guard_control({"replay_batch_cap": 64})["replay_batch"] == 32      # never above the plan
    assert eng.guard_control({"release_vram": True})["released_mb"] == 100.0
