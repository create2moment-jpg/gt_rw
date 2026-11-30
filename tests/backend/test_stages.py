"""W31 stage timing (stages.py): exclusive nesting, add_stage, no-op without a recorder, thread propagation,
process-unit capture + scaled merge, Server-Timing formatting / escaping / parsing, storage stages by disk class, and
the HTTP contract: Server-Timing on every backend response (JSON, static files, 304, errors), exposed to CORS,
queue_wait from admission, per-route stage means in diagnostics."""
from __future__ import annotations

import concurrent.futures as cf
import http.client
import json
import os
import threading
import time
import unittest

from gtdebug_backend import stages as ST
from gtdebug_backend.diagnostics.timing import RequestTimings
from gtdebug_backend.guard.admission import Admission
from gtdebug_backend.server import App, make_server
from helpers import WS, BundleBuilder, det, gt, tmpdir


def rows(rec) -> dict:
    return {r["name"]: r for r in rec.merged()}


class StageUnitTests(unittest.TestCase):
    def tearDown(self):
        ST.set_disk_classifier(None)

    def test_noop_without_recorder(self):
        self.assertFalse(ST.active())
        with ST.stage("derive", "x") as st:
            st.desc = "ignored"          # settable, nothing recorded
        ST.add_stage("compute", 5.0)
        self.assertEqual(ST.current_stages(), [])
        self.assertIs(ST.storage_stage("/nonexistent"), ST.stage("derive"))   # the shared null object

    def test_nested_stages_are_exclusive(self):
        with ST.recording() as rec, ST.stage("derive", "outer"):
            time.sleep(0.03)
            with ST.stage("db_query", "inner"):
                time.sleep(0.05)
        r = rows(rec)
        self.assertGreaterEqual(r["db_query"]["dur"], 45)
        self.assertLess(r["derive"]["dur"], 45)                      # the inner 50 ms are not counted twice
        self.assertGreaterEqual(r["derive"]["dur"], 25)
        self.assertIn("incl=", r["derive"]["desc"])                   # the inclusive time is reported in desc
        total = sum(x["dur"] for x in rec.merged())
        self.assertLess(total, 120)

    def test_add_stage_counts_as_child(self):
        with ST.recording() as rec, ST.stage("compute"):
            time.sleep(0.02)
            ST.add_stage("gpu_compute", 15.0, "replay")
        r = rows(rec)
        self.assertEqual(r["gpu_compute"]["dur"], 15.0)
        self.assertLess(r["compute"]["dur"], 15.0)                    # 20 ms wall - 15 ms child

    def test_merged_per_name_and_desc(self):
        with ST.recording() as rec:
            ST.add_stage("ssd_read", 2.0, "a")
            ST.add_stage("ssd_read", 3.0, "b")
            ST.add_stage("encode", 1.0)
        r = rows(rec)
        self.assertEqual(r["ssd_read"]["dur"], 5.0)
        self.assertEqual(r["ssd_read"]["desc"], "2x a; b")
        self.assertEqual([x["name"] for x in rec.merged()], ["ssd_read", "encode"])   # first-seen order

    def test_header_format_escape_and_parse(self):
        with ST.recording() as rec:
            ST.add_stage("derive", 12.345, 'lidar "380k", pts; ok\\ é')
            ST.add_stage("queue_wait", 0.0)
        h = ST.server_timing(rec)
        self.assertTrue(h.startswith('derive;dur=12.3;desc="lidar \\"380k\\", pts; ok\\\\ ?"'), h)
        h.encode("latin-1")                                          # http.server sends headers as latin-1
        parsed = ST.parse_header(h)
        self.assertEqual(parsed[0], ["derive", 12.3, 'lidar "380k", pts; ok\\ ?'])
        self.assertEqual(parsed[1], ["queue_wait", 0.0, None])

    def test_fill_adds_unattributed_compute(self):
        with ST.recording() as rec:
            ST.add_stage("ssd_read", 10.0)
        p = dict((n, d) for n, d, _ in ST.parse_header(ST.server_timing(rec, elapsed_ms=25.0)))
        self.assertEqual(p, {"ssd_read": 10.0, "compute": 15.0})
        with ST.recording() as rec:
            ST.add_stage("compute", 4.0, "x")
        p = ST.parse_header(ST.server_timing(rec, elapsed_ms=10.0))
        self.assertEqual(p[0][:2], ["compute", 10.0])

    def test_storage_stage_by_disk_class(self):
        seen = []

        def fake(path):
            seen.append(path)
            return {"a": "nvme", "b": "hdd"}.get(os.path.basename(os.path.dirname(path)), "network")
        ST.set_disk_classifier(fake)
        root = tmpdir()
        with ST.recording() as rec:
            with ST.storage_stage(os.path.join(root, "a", "f1"), "frame json"):
                pass
            with ST.storage_stage(os.path.join(root, "a", "f2")):
                pass
        self.assertEqual(list(rows(rec)), ["nvme_read"])
        self.assertEqual(len(seen), 1)                                # cached per volume
        ST.set_disk_classifier(lambda p: "weird")
        self.assertEqual(ST.storage_stage_name(os.path.join(root, "x")), "ssd_read")   # unknown -> ssd_read
        ST.set_disk_classifier(lambda p: "hdd")
        self.assertEqual(ST.storage_stage_name(os.path.join(root, "x")), "hdd_read")
        with ST.recording() as rec, ST.storage_stage(os.path.join(root, "x"), mmap=True):
            pass
        self.assertEqual(list(rows(rec)), ["mmap"])

    def test_thread_pool_propagation(self):
        def work(n):
            with ST.stage("derive", f"unit {n}"):
                time.sleep(0.01)
            return threading.get_ident()
        with ST.recording() as rec, cf.ThreadPoolExecutor(2) as ex:
            idents = [f.result() for f in [ST.submit(ex, work, i) for i in range(4)]]
            plain = ex.submit(lambda: ST.add_stage("compute", 1.0)).result()   # not wrapped: not recorded
        self.assertIsNone(plain)
        self.assertNotIn(threading.get_ident(), idents)
        self.assertTrue(rows(rec)["derive"]["desc"].startswith("4x unit "))
        self.assertNotIn("compute", rows(rec))

    def test_capture_and_scaled_merge(self):
        def unit(ms):
            with ST.stage("derive", "u"):
                time.sleep(ms / 1000)
            return ms
        res, st = ST.capture(unit, 20)
        self.assertEqual(res, 20)
        self.assertEqual(st[0][0], "derive")
        self.assertFalse(ST.active())
        units = [[["derive", 30.0, "a"], ["db_query", 10.0]], [["derive", 30.0]]]
        with ST.recording() as rec:
            merged = ST.merge(units, wall_ms=35.0, workers=2, label="pool")
        r = rows(rec)
        self.assertAlmostEqual(r["derive"]["dur"] + r["db_query"]["dur"], 35.0, places=6)   # scaled to the wall
        self.assertAlmostEqual(r["derive"]["dur"], 30.0, places=6)
        self.assertIn("2 units / 2 workers, busy 60 ms", r["derive"]["desc"])
        self.assertEqual(len(merged), 2)
        with ST.recording() as rec:
            ST.merge(units)                                           # sequential: unscaled
        self.assertEqual(rows(rec)["derive"]["dur"], 60.0)

    def test_overhead_is_negligible(self):
        t0 = time.perf_counter()
        for _ in range(20000):
            with ST.stage("derive"):
                pass
        off = time.perf_counter() - t0
        with ST.recording():
            t0 = time.perf_counter()
            for _ in range(20000):
                with ST.stage("derive"):
                    pass
            on = time.perf_counter() - t0
        self.assertLess(off / 20000, 20e-6)
        self.assertLess(on / 20000, 60e-6)

    def test_admission_records_queue_wait(self):
        adm = Admission({"aggregate": {"slots": 1, "est_mb": 1}}, queue_timeout_s=5)
        gate = threading.Event()

        def holder():
            with adm.admit("aggregate"):
                gate.wait(5)
        t = threading.Thread(target=holder)
        t.start()
        time.sleep(0.05)
        threading.Timer(0.15, gate.set).start()
        with ST.recording() as rec, adm.admit("aggregate"):
            pass
        t.join()
        self.assertGreaterEqual(rows(rec)["queue_wait"]["dur"], 80)

    def test_timings_ring_buffer_stage_means(self):
        rt = RequestTimings(10)
        rt.record("GET", "/api/runs/a/summary", 200, 30.0, {"derive": 20.0, "encode": 2.0})
        rt.record("GET", "/api/runs/b/summary", 200, 50.0, {"derive": 40.0})
        route = rt.snapshot()["slowest_routes"][0]
        self.assertEqual(route["stages_mean_ms"], {"derive": 30.0, "encode": 1.0})


_runs: dict = {}


def runs_dir() -> str:
    if not _runs:
        runs = os.path.join(tmpdir(), "runs")
        b = BundleBuilder(runs, "tiny")
        for i in range(3):
            b.add_frame("s1", i, [gt(0, 0, 10.0 + i, 0.0)], [det(0, 0, 0, 0.9, 10.2 + i, 0.0)])
        b.write()
        _runs["dir"] = runs
    return _runs["dir"]


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = App(runs_dir(), os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path, headers=headers or {})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, raw, {k.lower(): v for k, v in r.getheaders()}

    def stages(self, h) -> dict:
        return {n: d for n, d, _ in ST.parse_header(h.get("server-timing"))}

    def test_json_routes_have_server_timing(self):
        st, raw, h = self.get("/api/runs/tiny/summary", {"Origin": "http://localhost:8765"})
        self.assertEqual(st, 200)
        s = self.stages(h)
        self.assertIn("encode", s)
        self.assertIn("queue_wait", s)                                # /summary is an admitted aggregate route
        self.assertIn("Server-Timing", h["access-control-expose-headers"])
        st, raw, h = self.get("/api/runs/tiny/frames/s1/1")
        self.assertEqual(st, 200)
        s = self.stages(h)
        self.assertGreater(sum(s.values()), 0)
        self.assertLess(sum(s.values()), 60000)
        json.loads(raw)

    def test_health_errors_and_files(self):
        for path in ("/api/health", "/api/runs/nope/manifest", "/static/index.html"):
            _st, _raw, h = self.get(path)
            self.assertIn("server-timing", h, path)
        _st, _raw, h = self.get("/static/index.html")
        st2, _raw2, h2 = self.get("/static/index.html", {"If-None-Match": h["etag"]})
        self.assertEqual(st2, 304)
        self.assertIn("server-timing", h2)

    def test_diagnostics_route_stage_means(self):
        self.get("/api/runs/tiny/summary")
        r: dict = {}
        for _ in range(100):   # the ring buffer is written after the response was sent
            snap = self.app.timings.snapshot(top=50)
            r = next((x for x in snap["slowest_routes"] if x["route"].endswith("/summary")), {})
            if "encode" in r.get("stages_mean_ms", {}):
                break
            time.sleep(0.02)
        self.assertIn("encode", r["stages_mean_ms"])


if __name__ == "__main__":
    unittest.main()
