"""W30 persistent results tier (resources/persist.py): formats, restart persistence, key invalidation, write-behind
bounds, disk-pressure skip, wipe scopes with dry run, mmap vs buffered equivalence, single-flight with bounded waits,
registry stats. Temp cache roots only (outside the workspace); the process tier is reset after every test."""
from __future__ import annotations

import array
import json
import math
import os
import shutil
import tempfile
import threading
import time
import unittest
from unittest import mock

from gtdebug_backend import store as S
from gtdebug_backend.ext import player as XP
from gtdebug_backend.resources import config as C
from gtdebug_backend.resources import persist as PS
from gtdebug_backend.resources.api import ResourceManager
from gtdebug_backend.resources.disk import DiskCache, DiskUsage
from gtdebug_backend.resources.registry import registry
from gtdebug_backend.sensors import derived as D
from gtdebug_backend.sensors import npkernels as K
from gtdebug_backend.sensors import vec
from gtdebug_backend.server import App
from helpers import WS, fixture_runs, private_runs, synth_runs, tmpdir

SEQ = "seq_0001"
_RUNS: dict = {}


def sensor_runs_dir() -> str:
    """A small synthetic run with lidar + radar points (schema 1.2): a private copy (test_changed_input_recomputes
    touches a frame's mtime) of the shared fixture-cache run, made once per process."""
    if not _RUNS:
        _RUNS["dir"] = private_runs(fixture_runs({"psens": dict(seed=11, n_seq=1, n_frames=12, images=False,
                                                                quiet=True, sensors=True)}))
    return _RUNS["dir"]


def canon(v) -> str:
    return json.dumps(v, sort_keys=True, default=repr)


def drop_ram() -> None:
    """What a process restart loses: every RAM cache of the producers and the decoded tensors."""
    D.FRAME_CTX_CACHE.clear()
    XP.STATS_CACHE.clear()
    S.TENSOR_CACHE.clear()


class TierCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="gtwb_persist_")
        assert not C.is_inside(self.root, WS)
        t = PS.configure(self.root)
        assert t is not None
        self.tier: PS.DerivedTier = t
        drop_ram()

    def tearDown(self):
        self.tier.flush(10)
        PS.reset()
        drop_ram()
        PS.set_io_mode(None)
        import gc
        gc.collect()           # release mmaps (Windows cannot delete mapped files)
        shutil.rmtree(self.root, ignore_errors=True)

    def restart(self) -> PS.DerivedTier:
        """Simulated backend restart: flush the writer, forget the tier and all RAM caches, open the same root
        again with a new DiskCache (as a new process would)."""
        self.assertTrue(self.tier.flush(30))
        PS.reset()
        drop_ram()
        t = PS.configure(self.root)
        assert t is not None
        self.tier = t
        return t


# ================================================================================================ formats


class FormatTests(unittest.TestCase):
    def test_json_round_trip_is_exact(self):
        v = {"a": (1, 2, (3, "x")), 5: [1.5, float("nan"), float("inf")], (1, 2): {"k": None},
             "s": {3, 1}, "nested": [{"t": (0,)}], "f": 0.1 + 0.2}
        back = PS.decode_json(PS.encode_json(v))
        self.assertEqual(back[(1, 2)], {"k": None})
        self.assertEqual(back["a"], (1, 2, (3, "x")))
        self.assertIsInstance(back["nested"][0]["t"], tuple)
        self.assertEqual(back["s"], {1, 3})
        self.assertEqual(back["f"], 0.1 + 0.2)
        self.assertTrue(math.isnan(back[5][1]) and back[5][2] == float("inf"))

    def test_unencodable_raises(self):
        with self.assertRaises(TypeError):
            PS.encode_json({"x": object()})

    def test_arrays_numpy_and_stdlib(self):
        np = vec.np
        cols = {"f": array.array("f", [1.0, float("nan"), -2.5]), "q": array.array("q", [1, -2, 3])}
        if np is not None:
            cols["n"] = np.arange(12, dtype=np.float64).reshape(3, 4)
            cols["b"] = np.array([True, False, True])
        blob = PS.encode_arrays(cols, {"m": (1, 2)}, "t")
        hdr = PS._parse_header(blob)
        self.assertTrue(all(c["offset"] % PS.ALIGN == 0 for c in hdr["columns"]))
        st, meta = PS.decode_arrays(blob, numpy=False)
        self.assertEqual(meta, {"m": (1, 2)})
        self.assertEqual(list(st["q"]), [1, -2, 3])
        self.assertIsInstance(st["f"], array.array)
        if np is not None:
            nn, _ = PS.decode_arrays(blob, numpy=True)
            self.assertEqual(nn["n"].shape, (3, 4))
            self.assertTrue(np.array_equal(nn["n"], cols["n"]))
            self.assertFalse(nn["n"].flags.writeable)
            self.assertTrue(np.array_equal(nn["f"][[0, 2]], np.array([1.0, -2.5], dtype=np.float32)))

    def test_content_key_covers_inputs_params_and_code(self):
        p = PS.Producer("t.x", "1", ())
        k = PS.content_key(p, ["a", 1], {"q": 1})
        self.assertEqual(k, PS.content_key(p, ["a", 1], {"q": 1}))
        self.assertNotEqual(k, PS.content_key(p, ["a", 2], {"q": 1}))
        self.assertNotEqual(k, PS.content_key(p, ["a", 1], {"q": 2}))
        self.assertNotEqual(k, PS.content_key(PS.Producer("t.x", "2", ()), ["a", 1], {"q": 1}))
        q = PS.Producer("t.x", "1", ("gtdebug_backend.sensors.derived",))
        self.assertNotEqual(k, PS.content_key(q, ["a", 1], {"q": 1}))    # code version is part of the key
        self.assertRegex(PS._module_digest("gtdebug_backend.explain.*"), "^[0-9a-f]{16}$")

    def test_producers_of_fov_dependent_results_hash_the_fov_module(self):
        from gtdebug_backend.jobs import kinds
        from gtdebug_backend.studies import runner
        for prod in (kinds.P_SUMMARY, kinds.P_TRACKS, kinds.P_STUDIES_DOC, runner.P_STUDIES):
            self.assertIn("gtdebug_backend.fov", prod.modules, prod.name)
            self.assertNotIn("?", [PS._module_digest(m) for m in prod.modules], prod.name)   # every listed module resolves

    def test_producers_of_gt_dependent_results_hash_det3d_common(self):
        from gtdebug_backend.explain import internals, signature
        from gtdebug_backend.jobs import kinds
        from gtdebug_backend.studies import runner
        for prod in (signature.P_SIGNATURES, internals.P_INTERNALS, kinds.P_SUMMARY, runner.P_STUDIES):
            self.assertIn("gtdebug_backend.det3d_common", prod.modules, prod.name)

    def test_test_processes_default_to_ram_only(self):
        PS.reset()
        try:
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GTWB_DERIVED_PERSIST", None)
                self.assertIsNone(PS.tier())
                self.assertIn("test process", PS.status()["reason"])
        finally:
            PS.reset()


# ================================================================================================ persistence


class RestartTests(TierCase):
    def _run(self):
        return S.Store(sensor_runs_dir()).get("psens")

    def test_frame_context_served_from_disk_after_restart(self):
        run = self._run()
        fc = D.frame_context(run, SEQ, 2)
        sids = sorted(fc.clouds)
        cold = {sid: {n: list(map(float, fc.derived_columns(sid)[n])) for n in fc.derived_names(sid)} for sid in sids}
        owners = {sid: list(map(int, fc.point_box(sid))) for sid in sids}
        members = {sid: fc.members(sid, "det") for sid in sids}
        boundary = fc.static_boundary()
        ground = fc.ground
        self.assertGreater(fc.loaded["computed"], 0)
        self.assertEqual(fc.loaded["disk"], 0)

        self.restart()
        run = S.Store(sensor_runs_dir()).get("psens")
        boom = mock.Mock(side_effect=AssertionError("recomputed after restart"))
        with mock.patch.object(K, "geometry_columns", boom), mock.patch.object(K, "box_columns", boom), \
                mock.patch.object(K, "height_column", boom), mock.patch.object(K, "doppler_columns", boom), \
                mock.patch.object(D, "box_points", boom), mock.patch.object(D.GroundModel, "from_lidar", boom):
            fc2 = D.frame_context(run, SEQ, 2)
            warm = {sid: {n: list(map(float, fc2.derived_columns(sid)[n])) for n in fc2.derived_names(sid)}
                    for sid in sids}
            self.assertEqual(canon(warm), canon(cold))
            self.assertEqual({sid: list(map(int, fc2.point_box(sid))) for sid in sids}, owners)
            self.assertEqual({sid: fc2.members(sid, "det") for sid in sids}, members)
            self.assertEqual(canon(fc2.static_boundary()), canon(boundary))
            self.assertEqual(fc2.ground.cells, ground.cells)
        self.assertEqual(fc2.loaded["computed"], 0)
        self.assertGreater(fc2.loaded["disk"], 0)
        boom.assert_not_called()

    def test_changed_input_recomputes(self):
        run = self._run()
        fc = D.frame_context(run, SEQ, 3)
        sid = sorted(fc.clouds)[0]
        fc.derived_columns(sid)
        self.restart()
        path = run.frame_path(SEQ, 3)
        st = os.stat(path)
        try:
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))   # "rewritten" frame JSON
            run2 = S.Store(sensor_runs_dir()).get("psens")
            fc2 = D.frame_context(run2, SEQ, 3)
            fc2.derived_columns(sid)
            self.assertGreater(fc2.loaded["computed"], 0)
            self.assertEqual(fc2.loaded["disk"], 0)
        finally:
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))

    def test_player_stats_persist_and_params_are_part_of_the_key(self):
        app = App(sensor_runs_dir(), os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        q = {"sensor": "radar", "field": "range_m", "bins": "20", "scope": "seq"}
        parts = ["runs", "psens", "frames", SEQ, "1", "stats", "hist"]
        h1 = XP.handle(app, "GET", parts, dict(q), None)
        h_ram = XP.handle(app, "GET", parts, dict(q), None)
        self.assertIs(h_ram, h1)                                    # RAM tier
        self.restart()
        app2 = App(sensor_runs_dir(), os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        with mock.patch.object(XP, "_hist", side_effect=AssertionError("recomputed")):
            h2 = XP.handle(app2, "GET", parts, dict(q), None)
        self.assertEqual(canon(h2), canon(h1))
        before = self.tier.producer_stats("player.stats")
        self.assertGreaterEqual(before["hits"], 1)
        h3 = XP.handle(app2, "GET", parts, {**q, "bins": "21"}, None)   # other parameter: another key, computed
        self.assertNotEqual(canon(h3), canon(h1))
        self.assertEqual(self.tier.producer_stats("player.stats")["misses"], before["misses"] + 1)

    def test_studies_persist_across_restart(self):
        from gtdebug_backend.hypotheses import Params
        from gtdebug_backend.studies import REGISTRY, ResultCache, run_studies
        run = S.Store(synth_runs()["runs_dir"]).get("synth_a")
        ids = sorted(REGISTRY)[:6]
        a = run_studies(run, Params(), ids=ids, cache=ResultCache())
        self.assertEqual(a["persisted"], 0)
        self.restart()
        with mock.patch("gtdebug_backend.studies.runner.run_one", side_effect=AssertionError("recomputed")):
            b = run_studies(run, Params(), ids=ids, cache=ResultCache())
        self.assertEqual(b["persisted"], len(ids))
        self.assertEqual(canon(b["results"]), canon(a["results"]))
        c = run_studies(run, Params(score_thr=0.55), ids=ids, cache=ResultCache())   # other params: computed
        self.assertEqual(c["persisted"], 0)

    def test_explain_internals_persist_across_restart(self):
        from gtdebug_backend.explain import internals as I
        from gtdebug_backend.hypotheses import Params
        run = S.Store(synth_runs()["runs_dir"]).get("synth_b")
        a = I.InternalsCache().get(run, Params(), WS)
        self.assertEqual(a["cache"]["tier"], "compute")
        self.restart()
        with mock.patch.object(I, "compute", side_effect=AssertionError("recomputed")):
            b = I.InternalsCache().get(run, Params(), WS)
        self.assertEqual(b["cache"]["tier"], "disk")
        self.assertFalse(b["cache"]["hit"])                          # "hit" stays the RAM hit
        strip = lambda d: {k: v for k, v in d.items() if k != "cache"}  # noqa: E731
        self.assertEqual(canon(strip(b)), canon(strip(a)))

    def test_trainprobe_and_clusters_persist(self):
        from gtdebug_backend.explain import similarity as SIM
        from gtdebug_backend.hypotheses import Params
        from gtdebug_backend.trainprobe import aggregate as AG
        run = S.Store(synth_runs()["runs_dir"]).get("synth_a")
        a = AG.step_summary(run, Params())
        sigs = [{"run": "r", "seq_id": SEQ, "index": i, "det_id": i, "slot": i, "score": 0.5 + (i % 7) / 20,
                 "top_factor": f"F{i % 3}", "dominant_sensor": "lidar" if i % 2 else "radar",
                 "slot_group": "learned", "factors": [{"code": f"F{i % 3}", "weight_norm": 1.0}],
                 "sensor_share": {"lidar": 0.5, "radar": 0.5}} for i in range(SIM.PERSIST_MIN + 10)]
        cl = SIM.cluster(sigs)
        self.restart()
        with mock.patch.object(AG, "_step_summary", side_effect=AssertionError("recomputed")):
            b = AG.step_summary(run, Params())
        self.assertEqual(canon(b), canon(a))
        with mock.patch.object(SIM, "_cluster", side_effect=AssertionError("recomputed")):
            cl2 = SIM.cluster(sigs)
        self.assertEqual(cl2, cl)                                   # tuples in "key" survive the round trip
        self.assertIsInstance(cl2[0]["key"], tuple)


# ================================================================================================ write-behind


class WriteBehindTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="gtwb_persist_wb_")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def disk(self, free: int = 10 * 2**30) -> DiskCache:
        return DiskCache(self.root, max_bytes=2**30, min_free_bytes=2**20, probe=lambda p: DiskUsage(2**40, 0, free))

    def test_queue_is_bounded_and_put_never_blocks(self):
        t = PS.DerivedTier(self.disk(), writer=False, queue_items=2, queue_bytes=10**9)
        t0 = time.perf_counter()
        ok = [t.put_json("t.p", f"{i:064x}", {"i": i}) for i in range(5)]
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertEqual(ok, [True, True, False, False, False])
        self.assertEqual(t.producer_stats("t.p")["skipped"]["queue_full"], 3)
        self.assertEqual(t.queue_status()["items"], 2)
        t2 = PS.DerivedTier(self.disk(), writer=False, queue_items=100, queue_bytes=1000)
        self.assertFalse(t2.put_arrays("t.p", "a" * 64, {"x": array.array("d", [0.0] * 1000)}))   # 8 kB > 1 kB

    def test_slow_disk_does_not_block_the_caller(self):
        d = self.disk()
        gate = threading.Event()
        real = d.put_bytes

        def slow(*a, **kw):
            gate.wait(5)
            return real(*a, **kw)
        d.put_bytes = slow                       # type: ignore[method-assign]
        t = PS.DerivedTier(d)
        t0 = time.perf_counter()
        for i in range(10):
            t.put_json("t.slow", "%064x" % (i + 1), list(range(100)))
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertGreater(t.queue_status()["items"] + int(t.queue_status()["writing"]), 0)
        gate.set()
        self.assertTrue(t.flush(20))
        self.assertEqual(t.producer_stats("t.slow")["writes"], 10)
        self.assertEqual(PS.MISS is not t.get_json("t.slow", f"{3:064x}"), True)
        self.assertEqual(t.get_json("t.slow", f"{3:064x}"), list(range(100)))
        t.close()
        d.close()

    def test_disk_pressure_skips_the_write(self):
        d = self.disk(free=2**20 + 1000)        # just above min_free: margin not available
        t = PS.DerivedTier(d, writer=False)
        self.assertFalse(t.put_json("t.pr", "b" * 64, {"x": 1}))
        self.assertEqual(t.producer_stats("t.pr")["skipped"]["pressure"], 1)
        t3 = PS.DerivedTier(self.disk(), writer=False, pressure_margin=0)
        self.assertTrue(t3.put_json("t.pr", "c" * 64, {"x": 1}))
        d.close()

    def test_quota_lru_evicts_oldest_derived(self):
        d = DiskCache(self.root, max_bytes=2**30, min_free_bytes=0, quotas={"derived": 3000},
                      probe=lambda p: DiskUsage(2**40, 0, 2**40))
        t = PS.DerivedTier(d, writer=False, pressure_margin=0)
        for i in range(5):
            self.assertTrue(t.write_now("t.q", "%064x" % (i + 1), "json", "x" * 900))
        self.assertLessEqual(d.usage()["derived"]["bytes"], 3000)
        self.assertIs(t.get_json("t.q", f"{1:064x}"), PS.MISS)      # oldest evicted
        self.assertEqual(t.get_json("t.q", f"{5:064x}"), "x" * 900)
        d.close()

    def test_unencodable_value_is_skipped(self):
        t = PS.DerivedTier(self.disk(), writer=False)
        self.assertFalse(t.write_now("t.u", "d" * 64, "json", {"x": object()}))
        self.assertEqual(t.producer_stats("t.u")["skipped"]["unencodable"], 1)


class IoModeTests(TierCase):
    def test_mmap_and_buffered_give_identical_columns(self):
        np = vec.np
        if np is None:
            self.skipTest("numpy not installed")
        assert self.tier is not None
        cols = {"a": np.linspace(-5, 5, 1001, dtype=np.float32), "b": np.arange(1001, dtype=np.int64)}
        self.assertTrue(self.tier.write_now("t.io", "e" * 64, "arrays", cols, {"k": 1}))
        out = {}
        for mode in ("mmap", "buffered"):
            self.tier.io_mode = mode
            got = self.tier.get_arrays("t.io", "e" * 64)
            assert got is not None
            out[mode] = got
            self.assertFalse(got[0]["a"].flags.writeable)
        for n in cols:
            self.assertTrue(np.array_equal(out["mmap"][0][n], out["buffered"][0][n]))
            self.assertTrue(np.array_equal(out["mmap"][0][n], cols[n]))
        self.assertEqual(out["mmap"][1], {"k": 1})
        del out, got

    def test_bundle_blob_mmap_equals_buffered_read(self):
        np = vec.np
        if np is None:
            self.skipTest("numpy not installed")
        run = S.Store(sensor_runs_dir()).get("psens")
        name = next(n for n in run.idx(SEQ, 1)["tensors"] if n.endswith(".points"))
        PS.set_io_mode("buffered")
        got1 = run.tensor_bytes(SEQ, 1, name)
        PS.set_io_mode("mmap")
        got2 = run.tensor_bytes(SEQ, 1, name)
        assert got1 is not None and got2 is not None
        (t1, raw1), (t2, raw2) = got1, got2
        self.assertIsInstance(raw2, memoryview)
        self.assertEqual(bytes(raw2), bytes(raw1))
        self.assertEqual(t1, t2)
        del raw2


# ================================================================================================ wipe scopes


class WipeTests(TierCase):
    def manager(self) -> ResourceManager:
        cfg = C.load_config(os.path.join(self.root, "no_such.toml"), env={"GTWB_CACHE_ROOT": self.root})
        m = ResourceManager(cfg)
        return m

    def test_scopes_dry_run_then_exact_delete(self):
        m = self.manager()
        assert self.tier is not None
        disk = m.require_disk()
        t = PS.view(disk)
        self.assertIs(t, self.tier)
        # two runs x two producers
        objs = {("ra", "p.one"): 1000, ("ra", "p.two"): 2000, ("rb", "p.one"): 4000}
        for i, ((run, prod), n) in enumerate(objs.items()):
            self.assertTrue(t.write_now(prod, "%064x" % (i + 1), "json", "y" * n, runs=(run,)))
        sizes = {e.key: e.size for e in disk.entries("derived")}
        total = sum(sizes.values())

        dry = m.clear("derived:run:ra", dry_run=True)
        self.assertEqual(dry["disk"]["selected"]["items"], 2)
        self.assertEqual(dry["disk"]["selected"]["bytes"], sizes[f"{1:064x}"] + sizes[f"{2:064x}"])
        self.assertEqual(len(disk.entries("derived")), 3)          # dry run deleted nothing
        real = m.clear("derived:run:ra", dry_run=False)
        self.assertEqual(real["disk"]["result"]["freed_bytes"], dry["disk"]["selected"]["bytes"])
        self.assertEqual(len(disk.entries("derived")), 1)

        dry = m.clear("derived:producer:p.one", dry_run=True)
        self.assertEqual(dry["disk"]["selected"]["bytes"], sizes[f"{3:064x}"])
        self.assertEqual(dry["disk"]["selected"]["by_producer"], {"p.one": {"bytes": sizes[f"{3:064x}"], "items": 1}})
        m.clear("derived:producer:p.one", dry_run=False)
        self.assertEqual(disk.entries("derived"), [])

        t.write_now("p.one", "f" * 64, "json", "z", runs=("ra",))
        dry = m.clear("derived", dry_run=True)
        self.assertEqual(dry["total_bytes"] >= dry["disk"]["selected"]["bytes"], True)
        m.clear("derived", dry_run=False)
        self.assertEqual(disk.usage()["derived"]["items"], 0)
        self.assertLess(0, total)
        for bad in ("derived:run:../x", "derived:producer:", "derived:nope:x"):
            with self.assertRaises(ValueError):
                m.clear(bad, dry_run=True)
        m.close()

    def test_wipe_drops_pending_writes_and_frame_contexts(self):
        m = self.manager()
        run = S.Store(sensor_runs_dir()).get("psens")
        fc = D.frame_context(run, SEQ, 1)
        fc.derived_columns(sorted(fc.clouds)[0])
        assert self.tier is not None
        self.assertTrue(self.tier.flush(30))
        self.assertGreater(self.tier.usage().get("sensors.derived_columns", {}).get("items", 0), 0)
        dry = m.clear("derived:run:psens", dry_run=True)
        self.assertGreater(dry["disk"]["selected"]["items"], 0)
        self.assertTrue(any(c["name"] == "player.frame_contexts" and c["freed_bytes"] > 0 for c in dry["ram"]["caches"]))
        res = m.clear("derived:run:psens", dry_run=False)
        self.assertEqual(res["disk"]["result"]["busy"], [])
        self.assertEqual(self.tier.select("derived:run:psens"), [])
        self.assertNotIn((*run.cache_key, SEQ, 1, vec.enabled()), D.FRAME_CTX_CACHE)
        # queued writes of a wiped scope are dropped (the writer is held back while the wipe runs)
        gate = threading.Event()
        with mock.patch.object(PS, "_yield_to_foreground", lambda s: gate.wait(10)):
            self.tier.put_json("p.x", "9" * 64, 1, runs=("psens",))
            r = m.clear("derived:run:psens", dry_run=False)
            gate.set()
        self.assertEqual(r["disk"]["pending_dropped"], 1)
        self.assertTrue(self.tier.flush(10))
        self.assertFalse(self.tier.contains("9" * 64))
        m.close()

    def test_status_and_registry_rows_show_both_tiers(self):
        import gtdebug_backend.explain.internals
        import gtdebug_backend.explain.signature
        import gtdebug_backend.explain.similarity
        import gtdebug_backend.studies.runner
        import gtdebug_backend.trainprobe.aggregate  # noqa: F401
        m = self.manager()
        run = S.Store(sensor_runs_dir()).get("psens")
        fc = D.frame_context(run, SEQ, 4)
        fc.derived_columns(sorted(fc.clouds)[0])
        assert self.tier is not None
        self.tier.flush(30)
        st = registry.status()
        row = next(r for r in st["caches"] if r["name"] == "player.frame_contexts")
        self.assertIn("disk", row)
        self.assertGreater(row["disk"]["bytes"], 0)
        self.assertIn("queued", row["disk"])
        self.assertTrue(st["derived"]["available"])
        names = {p["name"] for p in st["derived"]["producers"]}
        self.assertTrue({"sensors.derived_columns", "player.stats", "studies.results", "explain.internals",
                         "explain.signatures", "explain.clusters", "trainprobe.step_summary"} <= names)
        rs = m.status()
        self.assertTrue(rs["derived"]["available"])
        self.assertTrue(rs["derived"]["process_tier"])
        self.assertIn(rs["io"]["mode"], ("mmap", "buffered"))
        m.close()


# ================================================================================================ single flight


class SingleFlightTests(unittest.TestCase):
    def test_lru_waiters_are_bounded(self):
        from gtdebug_backend.guard.deadline import Busy
        c = S.LRU(10, name="t.sf.bounded", register=False)
        c._flight().timeout_s = 0.3
        started, release = threading.Event(), threading.Event()

        def stuck():
            started.set()
            release.wait(10)
            return 1
        th = threading.Thread(target=lambda: c.get("k", stuck))
        th.start()
        started.wait(5)
        t0 = time.perf_counter()
        with self.assertRaises(Busy):
            c.get("k", lambda: 2)
        self.assertLess(time.perf_counter() - t0, 3.0)
        release.set()
        th.join(5)
        self.assertEqual(c.get("k", lambda: 3), 1)
        self.assertEqual(c.inflight(), 0)

    def test_lru_dead_owner_lets_the_waiter_compute(self):
        c = S.LRU(10, name="t.sf.dead", register=False)
        sf = c._flight()
        sf.poll_s = 0.02
        from gtdebug_backend.guard.singleflight import _Flight
        dead = threading.Thread(target=lambda: None)
        dead.start()
        dead.join()
        f = _Flight()
        f.owner = dead
        sf._flights["k"] = f
        self.assertEqual(c.get("k", lambda: 9), 9)

    def test_no_unbounded_waits_left(self):
        import re
        base = os.path.join(WS, "backend", "gtdebug_backend")
        for rel in ("store.py", os.path.join("explain", "internals.py"), os.path.join("explain", "signature.py")):
            with open(os.path.join(base, rel), encoding="utf-8") as f:
                self.assertIsNone(re.search(r"\.wait\(600\)", f.read()), rel)

    def test_explain_caches_use_bounded_single_flight(self):
        from gtdebug_backend.explain.internals import InternalsCache
        from gtdebug_backend.explain.signature import signature_cache
        from gtdebug_backend.guard.singleflight import SingleFlight
        self.assertIsInstance(InternalsCache().sf, SingleFlight)
        self.assertIsInstance(signature_cache().sf, SingleFlight)


# ================================================================================================ sources


class SourceInPlaceTests(unittest.TestCase):
    def test_local_source_read_in_place_when_not_cached(self):
        from gtdebug_backend.resources import sources as SR
        root = tempfile.mkdtemp(prefix="gtwb_persist_src_")
        try:
            base = os.path.join(root, "src")
            os.makedirs(os.path.join(base, "d"))
            with open(os.path.join(base, "d", "f.bin"), "wb") as f:
                f.write(b"abc" * 100)
            disk = DiskCache(os.path.join(root, "cache"), max_bytes=2**30, min_free_bytes=0)
            cs = SR.CachedSource(SR.LocalSource("s", base), disk, cache_local=False)
            self.assertTrue(cs.in_place)
            self.assertEqual(cs.read_bytes("d/f.bin"), b"abc" * 100)
            self.assertFalse(cs.ensure("d/f.bin"))
            self.assertEqual(disk.usage()["raw"]["items"], 0)          # nothing copied into raw
            self.assertEqual(cs.cached_path("d/f.bin"), os.path.join(base, "d", "f.bin"))
            mounted = SR.CachedSource(SR.MountedSource("m", base), disk, cache_local=False)
            self.assertFalse(mounted.in_place)                          # slow sources are always cached
            self.assertEqual(mounted.read_bytes("d/f.bin"), b"abc" * 100)
            self.assertEqual(disk.usage()["raw"]["items"], 1)
            disk.close()
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
