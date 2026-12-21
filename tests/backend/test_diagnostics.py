"""W26 diagnostics: route templates and the request timing ring buffer, calibration / projection sanity, real-data
checks on a synthetic sensor run (and a crafted broken one: NaN fields, bad calibration, missing frame), browser
reports, the guard section (absent / present), self-test, export without data content, source-tier headers and
the /api/diagnostics HTTP contract."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest
from typing import Any

from gtdebug_backend.diagnostics import checks as K
from gtdebug_backend.diagnostics import tier as T
from gtdebug_backend.diagnostics.timing import RequestTimings, percentile, route_template
from gtdebug_backend.sensors.calibration import calibration_problems, principal_ray
from gtdebug_backend.server import App, make_server
from helpers import WS, BundleBuilder, det, fixture_runs, gt, tmpdir

_runs: dict = {}


def _broken(runs: str) -> None:
    b = BundleBuilder(runs, "broken")
    cam = {"id": "cam_a", "image_size": [100, 50], "intrinsics": {"fu": 30.0, "fv": 30.0, "u0": 50.0, "v0": 25.0},
           "R": [[2, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 1.5], "image": "images/missing.png"}
    b.add_frame("s1", 0, [gt(0, 0, 10.0, 0.0)], [det(0, 0, 0, 0.9, 10.2, 0.0)], extra={"cameras": [cam]})
    b.add_frame("s1", 1, [], [])
    b.write()
    os.remove(os.path.join(runs, "broken", "frames", "s1", "000001.json"))   # listed in the manifest, missing


def runs_dir() -> str:
    """runs/sens (images), runs/sens_nogt, runs/broken (bad calibration, a missing frame); shared fixture cache."""
    if not _runs:
        _runs["dir"] = fixture_runs({
            "sens": dict(seed=11, n_seq=1, n_frames=12, images=True, quiet=True, sensors=True),
            "sens_nogt": dict(seed=12, n_seq=1, n_frames=12, images=False, quiet=True, sensors=True, no_gt=True)},
            extra=_broken)
    return _runs["dir"]


def good_cam(yaw_axis_forward: bool = True) -> dict:
    # camera looking along vehicle +x: columns = camera x (right = -y), y (down = -z), z (forward = +x)
    return {"id": "front", "image_size": [400, 200], "intrinsics": {"fu": 120.0, "fv": 120.0, "u0": 200.0, "v0": 100.0},
            "R": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], "t": [1.0, 0.0, 1.5]}


class TimingTests(unittest.TestCase):
    def test_route_template(self):
        self.assertEqual(route_template("/api/runs/r1/frames/seq_0001/12?score_thr=0.3"), "/api/runs/{run}/frames/{seq}/{n}")
        self.assertEqual(route_template("/api/x/player/runs/r1/frames/s/3/points"), "/api/x/player/runs/{run}/frames/{seq}/{n}/points")
        self.assertEqual(route_template("/api/compare/a/b/frames/s/1"), "/api/compare/{run}/{run}/frames/{seq}/{n}")
        self.assertEqual(route_template("/artifacts/r1/images/x.png"), "/artifacts/{run}/*")
        self.assertEqual(route_template("/static/js/main.js"), "/static/*")
        self.assertEqual(route_template("/"), "/")

    def test_ring_buffer(self):
        t = RequestTimings(window=20)
        for i in range(25):
            t.record("GET", f"/api/runs/r/frames/s/{i}", 200, float(i))
        t.record("GET", "/api/health", 500, 1000.0)
        s = t.snapshot()
        self.assertEqual((s["requests"], s["total_since_start"]), (20, 26))
        self.assertEqual(s["errors_5xx"], 1)
        self.assertEqual(s["slowest_routes"][0]["route"], "GET /api/health")
        t.resize(12)
        self.assertEqual((t.window, t.snapshot()["requests"]), (12, 12))
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)
        self.assertIsNone(percentile([], 0.5))


class CalibrationTests(unittest.TestCase):
    def test_good_and_bad(self):
        cam = good_cam()
        self.assertEqual(calibration_problems(cam), [])
        u, v, valid = principal_ray(cam)
        self.assertTrue(valid)
        self.assertAlmostEqual(u, 200.0, places=3)
        self.assertAlmostEqual(v, 100.0, places=3)
        bad = dict(cam, R=[[2, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertIn("R is not orthonormal", calibration_problems(bad))
        refl = dict(cam, R=[[0, 0, 1], [1, 0, 0], [0, -1, 0]])
        self.assertIn("R is a reflection (det < 0)", calibration_problems(refl))
        self.assertTrue(calibration_problems(dict(cam, intrinsics={"fu": -1, "fv": 1, "u0": 0, "v0": 0})))
        self.assertEqual(calibration_problems({"R": None}), ["R is not a finite 3x3 matrix"])

    def test_overall(self):
        mk = lambda s: K.check("a", "g", "t", s, "")  # noqa: E731
        self.assertEqual(K.overall([mk("ok"), mk("warn")]), "warn")
        self.assertEqual(K.overall([mk("ok"), mk("fail"), mk("warn")]), "fail")
        self.assertEqual(K.overall([]), "ok")


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = App(runs_dir(), os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.svc = K.Diagnostics(cls.app)

    def test_runs_and_real_data(self):
        rows, runs = K.run_checks(self.app)
        by = {c["id"]: c for c in rows}
        self.assertEqual(by["runs.list"]["status"], "ok")
        self.assertEqual(by["runs.broken"]["status"], "fail")
        self.assertIn("missing frame files s1/1", by["runs.broken"]["detail"])
        self.assertEqual(by["runs.sens"]["status"], "ok", by["runs.sens"]["detail"])
        real = {c["id"]: c for c in self.svc.real_data(runs)}
        self.assertEqual(real["real.broken.calibration"]["status"], "fail")
        self.assertIn("orthonormal", real["real.broken.calibration"]["detail"])
        self.assertEqual(real["real.sens.calibration"]["status"], "ok", real["real.sens.calibration"]["detail"])
        self.assertIn(real["real.sens.points"]["status"], ("ok", "warn"))
        self.assertEqual(real["real.sens.projection"]["status"], "ok", real["real.sens.projection"]["detail"])
        self.assertEqual(real["real.sens.gt"]["status"], "ok")
        self.assertEqual(real["real.sens_nogt.gt"]["status"], "ok")
        self.assertIn("GT-less", real["real.sens_nogt.gt"]["detail"])
        self.assertIn("sens", self.svc.real_cache, "results cached per run")

    def test_nan_fields(self):
        """F-58: an all-NaN column is a warning, NaN coordinates a failure."""
        nan = float("nan")
        spec = {"kind": "lidar"}
        from gtdebug_backend.sensors.checks import _nan_stats
        from gtdebug_backend.sensors.points import PointCloud
        c = PointCloud(spec, ["x", "y", "z", "delta_t"], {"x": [1.0] * 20, "y": [float(i) for i in range(20)],
                                                         "z": [0.5 + i for i in range(20)], "delta_t": [nan] * 20}, 20, "f32")
        n, lo, hi = _nan_stats(c.cols["delta_t"], c.k)
        self.assertEqual((n, lo, hi), (20, None, None))
        self.assertEqual(_nan_stats(c.cols["y"], c.k), (0, 0.0, 19.0))

    def test_client_report_and_frontend_checks(self):
        self.svc.report_client({"client_id": "t1", "errors": [{"message": "boom", "source": "x.js:1"}],
                                "failed_requests": [{"path": "/api/runs", "status": 0}], "webgl2": False,
                                "frame_switch_ms": [100, 200, 3000], "longtasks": {"count": 40, "max_ms": 300, "last_min": 12},
                                "request_timeouts": 2, "adjustments": [{"what": "lidar points", "from": "400000",
                                                                        "to": "150000", "why": "long tasks", "state": "active"}],
                                "junk": "x" * 10_000})
        by = {c["id"]: c for c in K.frontend_checks(self.svc.client_list())}
        self.assertEqual(by["frontend.errors"]["status"], "warn")
        self.assertIn("boom", by["frontend.errors"]["detail"])
        self.assertEqual(by["frontend.webgl"]["status"], "warn")
        self.assertEqual(by["frontend.longtasks"]["status"], "warn")
        self.assertEqual(by["frontend.timeouts"]["status"], "warn")
        self.assertIn("150000", by["frontend.adjustments"]["detail"])
        perf = {c["id"]: c for c in K.performance_checks(self.app, self.svc.client_list())}
        self.assertEqual(perf["perf.frame_switch"]["status"], "warn")
        for i in range(20):
            self.svc.report_client({"client_id": f"c{i}"})
        self.assertLessEqual(len(self.svc.client_list()), K.CLIENT_MAX)

    def test_guard_section(self):
        self.assertEqual(K.guard_checks(self.app)[0]["id"], "guard.level")
        fake: Any = types.ModuleType("gtdebug_backend.guard")
        fake.status = lambda: {"level": "high", "rejections": 3, "hangs": [{"thread": "t", "stack": "..."}]}
        prev = sys.modules.get("gtdebug_backend.guard")
        sys.modules["gtdebug_backend.guard"] = fake
        try:
            by = {c["id"]: c for c in K.guard_checks(self.app)}
            self.assertEqual(by["guard.level"]["status"], "warn")
            self.assertIn("rejections 3", by["guard.level"]["detail"])
            self.assertEqual(by["guard.hangs"]["status"], "warn")
            self.assertEqual(by["guard.hangs"]["data"]["hangs"][0]["thread"], "t")
        finally:
            if prev is None:
                sys.modules.pop("gtdebug_backend.guard", None)
            else:
                sys.modules["gtdebug_backend.guard"] = prev

    def test_integrity_and_git(self):
        ws = tempfile.mkdtemp(prefix="gtwb_diag_ws_")
        try:
            self.assertEqual(K.integrity_check(ws)["status"], "warn")
            os.makedirs(os.path.join(ws, "integrity", "reports"))
            with open(os.path.join(ws, "integrity", "reports", "verify_20261130T000000.json"), "w") as f:
                json.dump({"status": "UNCHANGED", "quick": True}, f)
            self.assertEqual(K.integrity_check(ws)["status"], "ok")
            with open(os.path.join(ws, "integrity", "reports", "verify_20261130T010000.json"), "w") as f:
                json.dump({"status": "CHANGED", "modified": ["a"]}, f)
            self.assertEqual(K.integrity_check(ws)["status"], "fail")
            self.assertEqual(K.git_check(ws)["status"], "ok")
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_tier(self):
        self.assertEqual(T.json_tier(0.5), "ram")
        self.assertEqual(T.json_tier(50), "compute")
        self.assertIn(T.disk_class(WS), T.CLASSES)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = App(runs_dir(), os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        m = cls.app.ext_state.get("resources", {}).get("manager")
        if m:
            m.close()
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        data = json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data, headers={"Content-Type": "application/json",
                                                     "Content-Length": str(len(data or b""))})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, json.loads(raw or b"null"), dict(r.getheaders())

    def test_diagnostics_route(self):
        self.req("GET", "/api/runs")
        st, d, h = self.req("GET", "/api/diagnostics")
        self.assertEqual(st, 200, d)
        self.assertIn(d["overall"], ("ok", "warn", "fail"))
        groups = {c["group"] for c in d["checks"]}
        for g in ("backend", "extensions", "settings", "runs", "real_data", "resources", "performance",
                  "integrations", "guard", "frontend"):
            self.assertIn(g, groups)
        for c in d["checks"]:
            self.assertIn(c["status"], ("ok", "warn", "fail"), c)
        self.assertIn(h.get("X-Source-Tier"), ("ram", "compute"))
        st, s, _ = self.req("GET", "/api/diagnostics/status")
        self.assertEqual(st, 200)
        self.assertIn("overall", s)
        perf = next(c for c in d["checks"] if c["id"] == "perf.latency")
        self.assertGreaterEqual(perf["data"]["api_requests"], 1, "the server records request timings")

    def test_client_selftest_export(self):
        st, d, _ = self.req("POST", "/api/diagnostics/client", {"client_id": "b1", "webgl2": True,
                                                                "frame_switch_ms": [50, 60]})
        self.assertEqual((st, d["ok"]), (200, True))
        st, d, _ = self.req("POST", "/api/diagnostics/selftest", {"runs": ["sens", "broken"]})
        self.assertEqual(st, 200, d)
        by = {r["run"]: r for r in d["runs"]}
        steps = {s["step"]: s for s in by["sens"]["steps"]}
        self.assertEqual(steps["load frame"]["status"], "ok")
        self.assertEqual(steps["analysis"]["status"], "ok")
        self.assertEqual(steps["project one point"]["status"], "ok", steps["project one point"])
        self.assertEqual(steps["sensor points"]["status"], "ok")
        self.assertIn("ms", steps["load frame"])
        self.assertEqual({s["step"] for s in d["services"]}, {"evidence store query", "settings resolve"})
        st, d, _ = self.req("POST", "/api/diagnostics/selftest", {"runs": "x"})
        self.assertEqual(st, 400)
        st, ex, _ = self.req("GET", "/api/diagnostics/export")
        self.assertEqual(st, 200)
        self.assertEqual(ex["schema"], "gtwb.diagnostics.export/1")
        txt = json.dumps(ex)
        for forbidden in ('"detections"', '"points"', '"center"'):
            self.assertNotIn(forbidden, txt)

    def test_artifact_tier_headers(self):
        _st, _m, _ = self.req("GET", "/api/runs/sens/manifest")
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        fr = self.req("GET", "/api/runs/sens/frames/seq_0001/0")[1]
        img = next((x["image"] for x in fr.get("cameras") or [] if x.get("image")), None)
        if img is None:
            self.skipTest("no camera image in the synthetic run")
        c.request("GET", f"/artifacts/sens/{img}")
        r = c.getresponse()
        r.read()
        self.assertEqual(r.getheader("X-Source-Tier"), "disk")
        self.assertIn(r.getheader("X-Disk-Class"), T.CLASSES)
        c.close()


if __name__ == "__main__":
    unittest.main()
