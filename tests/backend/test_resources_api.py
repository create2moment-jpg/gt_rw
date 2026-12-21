"""W24 /api/x/resources/ contract over HTTP: status layers, limits GET/PUT (persisted under the cache root), clear
scopes with dry run == real result, pins, gc, prefetch focus, L3 client reports, cache bundles listed in /api/runs
next to artifacts/runs (which a clear never touches), refusal of unsafe cache roots. Temp cache roots only."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import tempfile
import threading
import time
import unittest

from gtdebug_backend.resources import api as A
from gtdebug_backend.resources import config as C
from gtdebug_backend.server import App, make_server
from helpers import WS, BundleBuilder, det, gt, standin_source_kinds, tmpdir


def cfg_for(root: str, **over) -> dict:
    return C.load_config(os.path.join(root, "no_such.toml"), env={"GTWB_CACHE_ROOT": root}, overrides=over)


class Server:
    def __init__(self, cfg: dict, runs_dir: str):
        self.app = App(runs_dir, os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        self.app.ext_state["resources"] = {"config": cfg}
        self.srv = make_server(self.app, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def req(self, method: str, path: str, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data, headers={"Content-Type": "application/json",
                                                     "Content-Length": str(len(data or b""))})
        r = c.getresponse()
        out = json.loads(r.read() or b"null")
        c.close()
        return r.status, out

    def close(self):
        m = self.app.ext_state.get("resources", {}).get("manager")
        if m:
            m.close()
        self.srv.shutdown()
        self.srv.server_close()


def build_run(runs_dir: str, run_id: str, n: int = 4, kind: str = "synthetic", extra_manifest=None):
    b = BundleBuilder(runs_dir, run_id)
    for i in range(n):
        b.add_frame("s1", i, [gt(0, 0, 10.0, 0.0)], [det(0, 0, 0, 0.9, 10.2, 0.0)])
    b.manifest_overrides = {"source": {"kind": kind, "capture_level": "detailed"}, **(extra_manifest or {})}
    return b.write()


class ResourcesApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._kinds = standin_source_kinds()      # which source kinds a cache may rebuild comes from an integration
        cls._kinds.start()
        cls.root = tempfile.mkdtemp(prefix="gtwb_api_cache_")
        assert not C.is_inside(cls.root, WS)
        cls.runs = os.path.join(tmpdir(), "runs")
        build_run(cls.runs, "work_run")          # the user's working run (artifacts/runs equivalent)
        build_run(cls.runs, "both")              # same id in both places: artifacts/runs wins in the listing
        bundles = os.path.join(cls.root, "bundles")
        build_run(bundles, "cache_run", n=6, kind="dataset_export")
        build_run(bundles, "both", kind="dataset_export")
        build_run(bundles, "live_cap", kind="gt_capture")
        with open(os.path.join(bundles, "live_cap", "progress.json"), "w") as f:
            json.dump({"state": "running", "updated": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())}, f)
        reg = A.RamLayer().reg
        cls.budget = (reg.budget_bytes, reg.min_free_bytes) if reg is not None else None
        cls.s = Server(cfg_for(cls.root), cls.runs)

    @classmethod
    def tearDownClass(cls):
        cls._kinds.stop()
        cls.s.close()
        shutil.rmtree(cls.root, ignore_errors=True)
        reg = A.RamLayer().reg
        if reg is not None and cls.budget:  # the registry is process-wide: restore the budget for other tests
            reg.set_budget(cls.budget[0] / 2**20, cls.budget[1] / 2**20)

    def test_01_status_layers(self):
        st, d = self.s.req("GET", "/api/x/resources/status")
        self.assertEqual(st, 200, d)
        self.assertEqual(d["cache"]["state"], "ok")
        self.assertEqual(set(d["l1"]["namespaces"]), {"raw", "bundles", "derived", "thumbs"})
        runs = {r["run_id"]: r for r in d["l1"]["runs"]}
        self.assertEqual(set(runs), {"cache_run", "both", "live_cap"})
        self.assertTrue(runs["live_cap"]["live"]["protected"])
        self.assertTrue(runs["cache_run"]["regenerable"])
        self.assertIn("available", d["l2"])
        if d["l2"]["available"]:
            self.assertIn("budget_bytes", d["l2"])
        else:
            self.assertIn("RAM registry not available", d["l2"]["reason"])
        self.assertIn("disk", d["system"])
        self.assertIn("queue_len", d["prefetch"])
        self.assertIsInstance(d["warnings"], list)

    def test_02_runs_listed_from_cache(self):
        self.s.req("GET", "/api/x/resources/status")
        st, rows = self.s.req("GET", "/api/runs")
        self.assertEqual(st, 200)
        by = {r["run_id"]: r for r in rows}
        self.assertEqual(by["work_run"]["storage"], "runs")
        self.assertEqual(by["cache_run"]["storage"], "cache")
        self.assertEqual(by["both"]["storage"], "runs", "artifacts/runs wins on name clashes")
        st, m = self.s.req("GET", "/api/runs/cache_run/manifest")
        self.assertEqual((st, m["run_id"]), (200, "cache_run"))
        st, fr = self.s.req("GET", "/api/runs/cache_run/frames/s1/2")
        self.assertEqual(st, 200, fr)

    def test_03_limits(self):
        st, d = self.s.req("GET", "/api/x/resources/limits")
        self.assertEqual(st, 200)
        self.assertIn("disk.max_gb", d["limits"])
        st, d = self.s.req("PUT", "/api/x/resources/limits", {"disk.max_gb": 12.5, "prefetch.frames_ahead": 4,
                                                              "ram.max_mb": 2048})
        self.assertEqual(st, 200, d)
        self.assertEqual(d["limits"]["disk.max_gb"], 12.5)
        self.assertTrue(d["saved_to"].startswith(self.root))
        with open(os.path.join(self.root, "settings.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["limits"]["disk.max_gb"], 12.5)
        self.assertIn("gc_preview", d)
        self.assertEqual(self.s.req("GET", "/api/x/resources/prefetch")[1]["frames_ahead"], 4)
        st, d = self.s.req("PUT", "/api/x/resources/limits", {"disk.max_gb": -3})
        self.assertEqual(st, 400)
        st, d = self.s.req("PUT", "/api/x/resources/limits", {"cache.root": "/tmp/x"})
        self.assertEqual(st, 400)

    def test_04_clear_scopes_dry_run_matches(self):
        st, d = self.s.req("POST", "/api/x/resources/clear", {"scope": "bogus"})
        self.assertEqual(st, 400)
        st, d = self.s.req("POST", "/api/x/resources/clear", {"scope": "namespace:nope"})
        self.assertEqual(st, 400)
        st, d = self.s.req("POST", "/api/x/resources/clear", {"scope": "ram"})
        self.assertEqual(st, 200)
        self.assertTrue(d["dry_run"], "dry run is the default")
        self.assertNotIn("disk", d)
        st, dry = self.s.req("POST", "/api/x/resources/clear", {"scope": "run:both"})
        self.assertEqual(st, 200, dry)
        self.assertEqual(dry["disk"]["selected"]["runs"], ["both"])
        st, real = self.s.req("POST", "/api/x/resources/clear", {"scope": "run:both", "dry_run": False})
        self.assertEqual(real["disk"]["result"]["freed_bytes"], dry["disk"]["selected"]["bytes"])
        self.assertFalse(os.path.exists(os.path.join(self.root, "bundles", "both")))
        self.assertTrue(os.path.isfile(os.path.join(self.runs, "both", "manifest.json")), "artifacts/runs untouched")
        st, rows = self.s.req("GET", "/api/runs")
        self.assertEqual({r["run_id"]: r["storage"] for r in rows}["both"], "runs")
        # the working run lives outside the cache: clearing it frees nothing on disk
        st, d = self.s.req("POST", "/api/x/resources/clear", {"scope": "run:work_run", "dry_run": False})
        self.assertEqual(d["disk"]["result"]["freed_bytes"], 0)
        self.assertTrue(os.path.isdir(os.path.join(self.runs, "work_run")))

    def test_05_pins_and_running_protection(self):
        st, d = self.s.req("POST", "/api/x/resources/pin", {"group": "run:cache_run"})
        self.assertEqual(st, 200, d)
        st, dry = self.s.req("POST", "/api/x/resources/clear", {"scope": "namespace:bundles"})
        reasons = {s["key"]: s["reason"] for s in dry["disk"]["skipped"]}
        self.assertEqual(reasons.get("bundle:cache_run"), "pinned")
        self.assertEqual(reasons.get("bundle:live_cap"), "running")
        st, d = self.s.req("POST", "/api/x/resources/unpin", {"group": "run:cache_run"})
        self.assertTrue(d["existed"])
        st, d = self.s.req("POST", "/api/x/resources/pin", {"group": "../../etc"})
        self.assertEqual(st, 400)

    def test_06_prefetch_and_client_reports(self):
        self.s.req("GET", "/api/x/resources/status")
        st, d = self.s.req("POST", "/api/x/resources/prefetch/focus", {"run": "cache_run", "seq": "s1", "frame": 2})
        self.assertEqual(st, 200, d)
        self.assertEqual(d["window"], [3, 1, 4, 5])  # frames_ahead 4 (set in test_03), behind 1, 6 frames
        m = self.s.app.ext_state["resources"]["manager"]
        self.assertTrue(m.prefetcher.wait_idle(10))
        self.assertGreaterEqual(m.prefetcher.stats()["items"], 1)
        st, d = self.s.req("POST", "/api/x/resources/prefetch/focus", {"run": "cache_run", "seq": "nope", "frame": 0})
        self.assertEqual(st, 404)
        st, d = self.s.req("POST", "/api/x/resources/client", {"client_id": "tab1", "frame_buffer": {"bytes": 10,
                                                                                                    "items": 2}})
        self.assertEqual(st, 200)
        st, d = self.s.req("GET", "/api/x/resources/status")
        self.assertEqual(d["l3"]["clients"][0]["frame_buffer"]["items"], 2)

    def test_06b_viewing_a_frame_moves_the_read_ahead(self):
        """W24: GET of a frame (any tab) queues the read-ahead around it, as the explicit prefetch/focus call."""
        m = self.s.app.ext_state["resources"]["manager"]
        before = m.prefetcher.stats()["focus"]
        st, _fr = self.s.req("GET", "/api/runs/cache_run/frames/s1/3")
        self.assertEqual(st, 200)
        self.assertEqual(m.prefetcher.stats()["focus"], before + 1)
        self.assertTrue(m.prefetcher.wait_idle(10))

    def test_07_gc_and_verify(self):
        st, d = self.s.req("POST", "/api/x/resources/gc", {})
        self.assertEqual(st, 200)
        self.assertTrue(d["dry_run"])
        st, d = self.s.req("POST", "/api/x/resources/verify", {"limit": 10})
        self.assertEqual(st, 200)
        self.assertEqual(d["corrupt"], [])

    def test_08_clear_all_keeps_running_and_runs_dir(self):
        st, d = self.s.req("POST", "/api/x/resources/clear", {"scope": "all", "dry_run": False})
        self.assertEqual(st, 200, d)
        self.assertTrue(os.path.isdir(os.path.join(self.root, "bundles", "live_cap")), "running capture kept")
        self.assertFalse(os.path.exists(os.path.join(self.root, "bundles", "cache_run")))
        self.assertTrue(os.path.isfile(os.path.join(self.root, "settings.json")), "user settings are not cache data")
        self.assertTrue(os.path.isdir(os.path.join(self.runs, "work_run")))
        self.assertEqual(d["touches_only"], self.root)


class RefusedRootTests(unittest.TestCase):
    def test_unsafe_root_refused(self):
        inside = os.path.join(str(WS), "artifacts", "_cache_should_be_refused")
        cfg = cfg_for(inside)
        self.assertTrue(cfg["cache"]["problems"])
        s = Server(cfg, os.path.join(tmpdir(), "runs"))
        try:
            st, d = s.req("GET", "/api/x/resources/status")
            self.assertEqual(st, 200)
            self.assertEqual(d["cache"]["state"], "refused")
            self.assertTrue(any(w["level"] == "error" for w in d["warnings"]))
            st, d = s.req("POST", "/api/x/resources/clear", {"scope": "disk", "dry_run": False})
            self.assertEqual(st, 403)
            st, d = s.req("POST", "/api/x/resources/clear", {"scope": "ram"})
            self.assertEqual(st, 200, "RAM clearing still works")
            st, d = s.req("PUT", "/api/x/resources/limits", {"disk.max_gb": 5})
            self.assertEqual(st, 403)
            self.assertFalse(os.path.exists(inside), "nothing created inside the workspace")
        finally:
            s.close()

    def test_warnings_pure(self):
        st = {"cache": {"state": "ok", "problems": []},
              "l1": {"max_bytes": 100, "total_bytes": 95, "min_free_bytes": 50, "partial_bytes": 0,
                     "namespaces": {"raw": {"bytes": 95, "quota_bytes": 100}},
                     "disk": {"free": 40, "total": 1000}, "runs": []},
              "l2": {"available": False, "reason": "RAM registry not available (x)"},
              "l3": {"budget_bytes": 10, "clients": [{"client_id": "c", "frame_buffer": {"bytes": 10}}]},
              "system": {"ram": {"total_bytes": 100, "available_bytes": 5}}}
        layers = sorted(w["layer"] for w in A.warnings(st))
        self.assertEqual(layers, ["L1", "L1", "L2", "L3", "disk", "system"])


if __name__ == "__main__":
    unittest.main()
