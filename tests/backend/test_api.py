"""API smoke tests: real ThreadingHTTPServer on a free port, every route, Range, CORS, traversal."""
import http.client
import json
import os
import threading
import unittest

from helpers import BundleBuilder, private_runs, synth_runs, tmpdir
from gtdebug_backend.server import App, make_server
from gtdebug_backend.writer import write_json

SEQ = "seq_0001"


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = synth_runs()
        root = tmpdir()
        cls.sessions_dir = os.path.join(root, "sessions")
        cls.frontend = os.path.join(root, "frontend")
        os.makedirs(os.path.join(cls.frontend, "js"))
        with open(os.path.join(cls.frontend, "index.html"), "w") as f:
            f.write("<!doctype html><title>wb</title>")
        with open(os.path.join(cls.frontend, "js", "app.js"), "w") as f:
            f.write("export const x = 1;\n")
        # browser unit tests live in <root>/tests/frontend next to <root>/frontend
        os.makedirs(os.path.join(root, "tests", "frontend"))
        with open(os.path.join(root, "tests", "frontend", "index.html"), "w") as f:
            f.write("<!doctype html><title>fe tests</title>")
        # a broken run next to the synthetic ones: in a private copy (the cached fixture runs are read-only)
        runs = private_runs(s["runs_dir"])
        b = BundleBuilder(runs, "broken_run")
        b.add_frame("s1", 0, [], [])
        b.manifest_overrides = {"schema_version": "2.0.0"}
        b.write()
        cls.app = App(runs, cls.sessions_dir, cls.frontend)
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()
        cls.run_dir = os.path.join(runs, "synth_a")

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        data = r.read()
        hdrs = {k.lower(): v for k, v in r.getheaders()}
        c.close()
        return r.status, hdrs, data

    def get_json(self, path, status=200):
        st, h, data = self.req("GET", path)
        self.assertEqual(st, status, f"{path}: {data[:300]!r}")
        self.assertTrue(h["content-type"].startswith("application/json"))
        return json.loads(data)

    # ------------------------------------------------------------ routes
    def test_health_and_runs(self):
        self.assertEqual(self.get_json("/api/health")["ok"], True)
        runs = {r["run_id"]: r for r in self.get_json("/api/runs")}
        self.assertEqual(runs["synth_a"]["num_frames"], 24)
        self.assertEqual(runs["synth_a"]["num_sequences"], 1)
        self.assertEqual(runs["synth_a"]["source_kind"], "synthetic")
        self.assertIn("error", runs["broken_run"])

    def test_manifest_and_schema_error(self):
        m = self.get_json("/api/runs/synth_a/manifest")
        self.assertEqual(m["run_id"], "synth_a")
        e = self.get_json("/api/runs/broken_run/manifest", 422)
        self.assertEqual(e["error"]["code"], "schema_error")
        self.assertIn("schema_version", e["error"]["message"])

    def test_summary(self):
        s = self.get_json("/api/runs/synth_a/summary?dist_thr=2.0&score_thr=0.3")
        for k in ("per_class", "totals", "calibration", "fp_hypotheses", "worst_frames"):
            self.assertIn(k, s)
        self.assertEqual(len(s["per_class"]), 4)
        self.assertEqual(set(s["per_class"][0]), {"cls", "name", "tp", "fp", "fn", "detections", "precision", "recall"})
        self.assertEqual(len(s["calibration"]), 10)
        self.assertEqual(set(s["worst_frames"][0]), {"seq_id", "index", "fp", "fn"})
        s2 = self.get_json("/api/runs/synth_a/summary?score_thr=0.6")
        self.assertLess(s2["totals"]["fp"], s["totals"]["fp"])
        self.get_json("/api/runs/synth_a/summary?score_thr=abc", 400)
        self.get_json("/api/runs/synth_a/summary?score_thr=5", 400)

    def test_frame(self):
        f = self.get_json(f"/api/runs/synth_a/frames/{SEQ}/5")
        self.assertEqual(f["index"], 5)
        a = f["analysis"]
        self.assertEqual(len(a["det"]), len(f["detections"]))
        self.assertEqual(len(a["gt"]), len(f["gt"]))
        d = a["det"][0]
        self.assertTrue({"id", "status", "gt_id", "dist", "iou_bev", "hypotheses"} <= set(d))
        self.assertTrue({"id", "status", "det_id", "nearest_det_dist"} <= set(a["gt"][0]))
        self.assertIsInstance(a["duplicates"], list)
        for d in a["det"]:
            self.assertIn(d["status"], ("TP", "FP", "BELOW"))
            for h in d["hypotheses"]:
                self.assertEqual(set(h), {"code", "label", "evidence"})
        self.get_json(f"/api/runs/synth_a/frames/{SEQ}/000005")  # zero padded index accepted
        self.get_json(f"/api/runs/synth_a/frames/{SEQ}/99", 404)
        self.get_json(f"/api/runs/synth_a/frames/{SEQ}/x1", 400)
        self.get_json("/api/runs/synth_a/frames/seq_9/0", 404)
        self.get_json(f"/api/runs/nope/frames/{SEQ}/0", 404)

    def test_tensors_and_blob_range(self):
        idx = self.get_json(f"/api/runs/synth_a/frames/{SEQ}/3/tensors")
        meta = idx["tensors"]["q.layer.score"]
        st, h, full = self.req("GET", f"/api/runs/synth_a/frames/{SEQ}/3/blob")
        self.assertEqual(st, 200)
        self.assertEqual(h["content-type"], "application/octet-stream")
        self.assertEqual(h["accept-ranges"], "bytes")
        size = len(full)
        a, b = meta["offset"], meta["offset"] + meta["nbytes"] - 1
        st, h, part = self.req("GET", f"/api/runs/synth_a/frames/{SEQ}/3/blob", headers={"Range": f"bytes={a}-{b}"})
        self.assertEqual(st, 206)
        self.assertEqual(h["content-range"], f"bytes {a}-{b}/{size}")
        self.assertEqual(part, full[a:b + 1])
        st, h, part = self.req("GET", f"/api/runs/synth_a/frames/{SEQ}/3/blob", headers={"Range": "bytes=-100"})
        self.assertEqual((st, part), (206, full[-100:]))
        st, h, part = self.req("GET", f"/api/runs/synth_a/frames/{SEQ}/3/blob", headers={"Range": f"bytes={size - 10}-"})
        self.assertEqual((st, part), (206, full[-10:]))
        st, h, part = self.req("GET", f"/api/runs/synth_a/frames/{SEQ}/3/blob",
                               headers={"Range": f"bytes={size - 5}-{size + 1000}"})
        self.assertEqual((st, len(part)), (206, 5))
        st, h, part = self.req("GET", f"/api/runs/synth_a/frames/{SEQ}/3/blob", headers={"Range": f"bytes={size}-"})
        self.assertEqual(st, 416)
        self.assertEqual(h["content-range"], f"bytes */{size}")
        st, h, _ = self.req("HEAD", f"/api/runs/synth_a/frames/{SEQ}/3/blob")
        self.assertEqual((st, int(h["content-length"])), (200, size))

    def test_queries(self):
        f = self.get_json(f"/api/runs/synth_a/frames/{SEQ}/6")
        slot = f["detections"][0]["query"]
        q = self.get_json(f"/api/runs/synth_a/queries/{SEQ}/6/{slot}")
        self.assertEqual(q["slot"], slot)
        self.assertEqual(q["detection_id"], 0)
        self.assertEqual(len(q["layers"]), 4)
        for k in ("score", "cls", "center", "size", "yaw", "sample_point", "cam_uv", "cam_valid", "sensor_norm",
                  "attn_topk"):
            self.assertIn(k, q["layers"][0])
        self.assertEqual(set(q["lineage"]), {"back", "forward"})
        sel = set(f["memory_selected_slots"])
        other = next(n for n in range(896) if n not in sel)
        self.assertIsNone(self.get_json(f"/api/runs/synth_a/queries/{SEQ}/6/{other}")["detection_id"])
        self.get_json(f"/api/runs/synth_a/queries/{SEQ}/6/1152", 404)

    def test_tracks(self):
        t = self.get_json(f"/api/runs/synth_a/tracks/{SEQ}")
        self.assertTrue(t)
        need = {"track_id", "frames", "slots", "scores", "birth", "end", "end_reason", "gt_track_id",
                "id_switch_frames"}
        self.assertTrue(need <= set(t[0]))
        self.assertTrue({"evicted", "explicit", "sequence_end"} <= {x["end_reason"] for x in t})
        self.get_json("/api/runs/synth_a/tracks/nope", 404)

    def test_compare(self):
        c = self.get_json(f"/api/compare/synth_a/synth_b/frames/{SEQ}/7")
        for k in ("pairs", "only_a", "only_b", "gt_changes"):
            self.assertIn(k, c)
        for p in c["pairs"]:
            self.assertIn(p["change"], ("improved", "regressed", "same_tp", "same_fp", "moved"))
            self.assertTrue({"a", "b", "change"} <= set(p))
        self.assertEqual(c["gt_paired_by"], "id")
        total = {}
        for i in range(24):
            c = self.get_json(f"/api/compare/synth_a/synth_b/frames/{SEQ}/{i}")
            for p in c["pairs"]:
                total[p["change"]] = total.get(p["change"], 0) + 1
            total["only_a"] = total.get("only_a", 0) + len(c["only_a"])
        self.assertGreater(total.get("same_tp", 0), 0)
        self.assertGreater(total["only_a"], 0)
        self.get_json(f"/api/compare/synth_a/nope/frames/{SEQ}/7", 404)

    def test_comparable_lists_the_runs_with_shared_frames(self):
        rows = self.get_json("/api/compare/synth_a")
        b = next(r for r in rows if r["run_id"] == "synth_b")
        self.assertEqual((b["frames"], b["same_task"]), (24, True))
        self.assertIn(SEQ, b["sequences"])
        self.assertNotIn("synth_a", [r["run_id"] for r in rows])
        self.assertTrue(all(r["frames"] > 0 for r in rows))
        self.get_json("/api/compare/nope", 404)

    def test_sessions_crud(self):
        self.assertEqual(self.get_json("/api/sessions"), [])
        body = json.dumps({"title": "inv 1", "run_id": "synth_a", "notes": "x"}).encode()
        st, h, data = self.req("PUT", "/api/sessions/inv-1", body, {"Content-Type": "application/json"})
        self.assertEqual(st, 200, data)
        self.assertEqual(json.loads(data), {"ok": True, "id": "inv-1"})
        self.assertTrue(os.path.isfile(os.path.join(self.sessions_dir, "inv-1.json")))
        lst = self.get_json("/api/sessions")
        self.assertEqual([(x["id"], x["title"]) for x in lst], [("inv-1", "inv 1")])
        self.assertEqual(self.get_json("/api/sessions/inv-1")["notes"], "x")
        st, _, _ = self.req("PUT", "/api/sessions/inv-1", b"[1,2]")
        self.assertEqual(st, 400)
        st, _, _ = self.req("PUT", "/api/sessions/inv-1", b"{bad")
        self.assertEqual(st, 400)
        for bad in ("..%2Fx", "a.b", "%2e%2e", "-x", "x" * 65):
            st, _, _ = self.req("PUT", f"/api/sessions/{bad}", b"{}")
            self.assertIn(st, (400, 403), bad)
        st, _, data = self.req("DELETE", "/api/sessions/inv-1")
        self.assertEqual(st, 200)
        self.get_json("/api/sessions/inv-1", 404)
        st, _, _ = self.req("DELETE", "/api/sessions/inv-1")
        self.assertEqual(st, 404)

    def test_static_frontend_and_artifacts(self):
        st, h, data = self.req("GET", "/")
        self.assertEqual((st, data), (200, b"<!doctype html><title>wb</title>"))
        self.assertTrue(h["content-type"].startswith("text/html"))
        st, h, data = self.req("GET", "/static/js/app.js")
        self.assertEqual(st, 200)
        self.assertTrue(h["content-type"].startswith("text/javascript"))
        st, h, data = self.req("GET", f"/artifacts/synth_a/images/{SEQ}/000002/tv_front.png")
        self.assertEqual((st, h["content-type"], data[:4]), (200, "image/png", b"\x89PNG"))
        st, h, data = self.req("GET", f"/artifacts/synth_a/images/{SEQ}/000002/tv_front.png",
                               headers={"Range": "bytes=0-7"})
        self.assertEqual((st, data), (206, b"\x89PNG\r\n\x1a\n"))
        st, _, _ = self.req("GET", "/artifacts/synth_a/manifest.json")
        self.assertEqual(st, 200)
        st, _, _ = self.req("GET", "/artifacts/synth_a/images/nope.png")
        self.assertEqual(st, 404)
        st, _, _ = self.req("GET", "/static/missing.js")
        self.assertEqual(st, 404)

    def test_frontend_tests_route(self):
        for p in ("/tests/frontend/", "/tests/frontend/index.html"):
            st, h, data = self.req("GET", p)
            self.assertEqual((st, data), (200, b"<!doctype html><title>fe tests</title>"), p)
            self.assertTrue(h["content-type"].startswith("text/html"))
        st, _, _ = self.req("GET", "/tests/frontend/missing.js")
        self.assertEqual(st, 404)
        st, _, _ = self.req("GET", "/tests/backend/test_api.py")  # only tests/frontend is exposed
        self.assertEqual(st, 404)
        st, _, _ = self.req("PUT", "/tests/frontend/index.html")
        self.assertIn(st, (400, 404, 405))

    def test_path_traversal_rejected(self):
        bad = ["/artifacts/synth_a/../synth_b/manifest.json",
               "/artifacts/synth_a/..%2F..%2F..%2FREADME.md",
               "/artifacts/synth_a/%2e%2e/%2e%2e/manifest.json",
               "/artifacts/synth_a/images%5c..%5c..%5cmanifest.json",
               "/artifacts/synth_a/C:%5cWindows%5cwin.ini",
               "/static/../../PROJECT_RULES.md",
               "/static/%2e%2e/%2e%2e/%2e%2e/PROJECT_RULES.md",
               "/static/..%5c..%5cREADME.md",
               "/tests/frontend/../../PROJECT_RULES.md",
               "/tests/frontend/%2e%2e/%2e%2e/PROJECT_RULES.md",
               "/artifacts/..%2f..%2fPROJECT_RULES.md/x",
               "/api/runs/..%2fsynth_a/manifest",
               "/artifacts/_tmp/manifest.json"]
        for p in bad:
            st, h, data = self.req("GET", p)
            self.assertIn(st, (403, 404), p)
            self.assertTrue(h["content-type"].startswith("application/json"), p)
            self.assertNotIn(b"Project Rules", data)

    def test_cors(self):
        st, h, _ = self.req("GET", "/api/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(h.get("access-control-allow-origin"), "http://localhost:5173")
        st, h, _ = self.req("GET", "/api/health", headers={"Origin": "http://127.0.0.1:8000"})
        self.assertEqual(h.get("access-control-allow-origin"), "http://127.0.0.1:8000")
        st, h, _ = self.req("GET", "/api/health", headers={"Origin": "http://attacker.example.com"})
        self.assertNotIn("access-control-allow-origin", h)
        st, h, _ = self.req("OPTIONS", "/api/sessions/x", headers={"Origin": "http://localhost:3000",
                                                                    "Access-Control-Request-Method": "PUT"})
        self.assertEqual(st, 204)
        self.assertIn("PUT", h["access-control-allow-methods"])

    def test_json_errors(self):
        e = self.get_json("/api/nope", 404)
        self.assertEqual(set(e["error"]), {"status", "code", "message", "details"})
        st, _, _ = self.req("POST", "/api/runs")
        self.assertEqual(st, 400)
        st, _, _ = self.req("PUT", "/api/runs/synth_a/manifest", b"{}")
        self.assertEqual(st, 400)

    def test_concurrent_requests(self):
        errors = []

        def worker(i):
            try:
                st, _, _ = self.req("GET", f"/api/runs/synth_a/frames/{SEQ}/{i % 24}")
                if st != 200:
                    errors.append(st)
            except Exception as e:  # pragma: no cover
                errors.append(e)
        ths = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
