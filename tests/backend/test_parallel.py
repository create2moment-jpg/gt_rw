"""W31 process pool (parallel.py) and guard hooks: sizing from the settings registry, serial fallback (1 worker,
unpicklable unit, memory admission), results in unit order, stage merge, deadline propagation, and **equivalence**:
studies (sensor stats, FP sensor support), evidence extraction and FP signatures give the same output serially and on
2 worker processes. ``guard.pace``: background jobs wait while paused, requests never, deadlines still stop both."""
from __future__ import annotations

import json
import os
import threading
import time
import unittest

from gtdebug_backend import guard as G
from gtdebug_backend import parallel as PL
from gtdebug_backend import stages as ST
from gtdebug_backend.guard import deadline as DL
from gtdebug_backend.hypotheses import Params
from gtdebug_backend.store import Store
from helpers import fixture_runs

_runs: dict = {}


def runs_dir() -> str:
    if not _runs:
        runs = fixture_runs({"sens": dict(seed=11, n_seq=2, n_frames=12, images=False, quiet=True, sensors=True),
                             "expl": dict(seed=21, variant="b", profile="explain", n_seq=1, n_frames=12,
                                          images=False, quiet=True, sensors=True, explain=True)})
        _runs["dir"] = runs
    return _runs["dir"]


def dumps(x) -> str:
    return json.dumps(x, sort_keys=True, default=str)


class PoolTests(unittest.TestCase):
    def test_workers_from_settings(self):
        vals = {"server.process_workers": 6, "studies.workers": 3}
        orig = PL._setting
        PL._setting = lambda key, default: vals.get(key, default)
        try:
            self.assertEqual(PL.workers_for("studies.workers"), 3)       # min(process workers, feature key)
            self.assertEqual(PL.workers_for(), 6)
            vals["server.process_workers"] = 1
            self.assertEqual(PL.workers_for("studies.workers"), 1)       # light tier: serial
            self.assertEqual(PL.workers_for("studies.workers", explicit=4), 4)
        finally:
            PL._setting = orig
        self.assertGreaterEqual(PL.workers_for("evidence.workers"), 1)  # the real registry (hardware layer)
        self.assertIn(PL.start_method(), ("spawn", "forkserver"))        # never fork

    def test_serial_paths(self):
        self.assertEqual(PL.map_units(divmod, [(7, 2), (9, 4)], workers=1), [(3, 1), (2, 1)])
        self.assertEqual(PL.last_run["mode"], "serial")
        self.assertEqual(PL.map_units(lambda a: a * 2, [(1,), (2,), (3,)], workers=2), [2, 4, 6])
        self.assertEqual(PL.last_run["mode"], "serial")                  # a lambda cannot be pickled
        self.assertIn("pool unavailable", PL.last_run["reason"])
        PL.map_units(divmod, [(7, 2), (9, 4)], workers=2, est_mb=1e12)   # does not fit any headroom
        self.assertEqual(PL.last_run["workers"], 1)

    def test_process_order_and_stages(self):
        with ST.recording() as rec:
            pids = PL.map_units(PL.probe_unit, [(30,)] * 6, workers=2, label="probe")
        self.assertEqual(PL.last_run["mode"], "process")
        self.assertNotIn(os.getpid(), pids)
        self.assertEqual(PL.map_units(divmod, [(i, 3) for i in range(20)], workers=2),
                         [divmod(i, 3) for i in range(20)])
        r = {x["name"]: x for x in rec.merged()}
        self.assertIn("compute", r)
        self.assertIn("6 units / 2 workers", r["compute"]["desc"])

    def test_deadline_cancels_units(self):
        t0 = time.monotonic()
        with self.assertRaises(DL.DeadlineExceeded), DL.scope("aggregate", 0.6, "test"):
            PL.map_units(time.sleep, [(1.0,)] * 12, workers=2)
        self.assertLess(time.monotonic() - t0, 3.0)                      # not 12 x 1 s / 2

    def test_chunks(self):
        self.assertEqual(PL.chunks(list(range(10)), 2, per_worker=2), [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]])
        self.assertEqual([x for c in PL.chunks(list(range(7)), 4) for x in c], list(range(7)))
        self.assertEqual(PL.chunks([], 3), [])


class _RoomyGuard:
    """Fixed memory headroom for the equivalence tests. ``map_units`` lowers the worker count so that
    workers x est_mb fits the guard's headroom / the available RAM (evidence extraction: 1024 MB per worker,
    signatures 768 MB): with less than ~2 GB free on the box (a 16 GB machine with a benchmark or another suite
    running) the "parallel" pass silently ran serially and ``last_run["mode"] == "process"`` failed. That admission
    path is tested on its own (PoolTests.test_serial_paths); here it is pinned so the pool is really used."""

    def headroom(self) -> int:
        return 64 * 1024 ** 3

    def feature_allowed(self, feature: str) -> bool:
        return True

    def points_cap(self, requested):
        return requested, False


class EquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = Store(runs_dir())

    def setUp(self):
        self.prev_guard = G.set_guard(_RoomyGuard())

    def tearDown(self):
        G.set_guard(self.prev_guard)

    def assertProcess(self):
        self.assertEqual(PL.last_run["mode"], "process", PL.last_run)
        self.assertEqual(PL.last_run["workers"], 2, PL.last_run)

    def test_studies_sensor_tables(self):
        from gtdebug_backend.studies import REGISTRY, RunContext
        from gtdebug_backend.studies.runner import run_one
        ids = ("sd.point_counts", "sd.nonfinite", "sd.field_ranges", "sd.points_in_gt", "sd.fp_sensor_support",
               "sd.ego_returns", "sd.z_out_of_range", "sd.constant_fields")
        out = {}
        for w in (1, 2):
            ctx = RunContext(self.store.get("sens"), Params(), workers=w)
            res = [run_one(ctx, REGISTRY[i]) for i in ids]
            for r in res:
                r.pop("ms", None)
                self.assertEqual(r["status"], "ok", r.get("reason"))
            out[w] = dumps(res)
            if w == 2:
                self.assertProcess()
        self.assertEqual(out[1], out[2])

    def test_evidence_extraction(self):
        from gtdebug_backend.evidence.dataset import BundleDatasetAdapter
        from gtdebug_backend.evidence.extraction import BundleStateExtractor
        src = BundleDatasetAdapter(runs_dir()).resolve(["sens"])[0]
        ex = BundleStateExtractor()
        ser = ex.extract_dataset(src, workers=1), ex.extract_predictions(src, src.classes(), 5, workers=1)
        par_ds = ex.extract_dataset(src, workers=2)
        self.assertProcess()                              # both passes on the pool, not only the last one
        par = par_ds, ex.extract_predictions(src, src.classes(), 5, workers=2)
        self.assertProcess()
        self.assertEqual(dumps(ser), dumps(par))
        self.assertEqual(ser[1][0][0]["pred_key"], 5)
        self.assertGreater(len(ser[0]["object_state"]), 0)

    def test_signatures(self):
        from gtdebug_backend.explain.signature import batch_signatures, fp_targets
        run = self.store.get("expl")
        tg = fp_targets(run, Params())[:10]
        self.assertGreater(len(tg), 3)
        a = batch_signatures(run, Params(), targets=tg, workers=1)
        b = batch_signatures(run, Params(), targets=tg, workers=2)
        self.assertProcess()
        for d in (a, b):
            d.pop("compute_s")
        self.assertEqual(dumps(a), dumps(b))


class PaceTests(unittest.TestCase):
    def setUp(self):
        self.prev = G._guard

        class FakeGuard:
            def __init__(self):
                self.paused = {"background": True}

            def feature_allowed(self, f):
                return not self.paused.get(f)
        self.fake = FakeGuard()
        G._guard = self.fake

    def tearDown(self):
        G._guard = self.prev

    def test_request_is_never_paused(self):
        t0 = time.monotonic()
        with DL.scope("studies", 5, "req"):
            G.pace(frames=1)
        self.assertLess(time.monotonic() - t0, 0.2)

    def test_job_waits_while_paused_and_resumes(self):
        threading.Timer(0.4, lambda: self.fake.paused.clear()).start()
        t0 = time.monotonic()
        with G.background_job("background", 10, "study job"):
            G.pace(frames=3)
        self.assertGreaterEqual(time.monotonic() - t0, 0.35)

    def test_deadline_bounds_a_paused_job(self):
        with self.assertRaises(DL.DeadlineExceeded), G.background_job("background", 0.3, "study job"):
            G.pace(frames=0)

    def test_studies_stop_on_deadline(self):
        from gtdebug_backend.studies import run_studies
        run = Store(runs_dir()).get("sens")
        G._guard = self.prev
        with self.assertRaises(DL.DeadlineExceeded), DL.scope("studies", 0.0, "req"):
            run_studies(run, Params(), ids=["sd.point_counts"])


if __name__ == "__main__":
    unittest.main()
