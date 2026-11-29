"""API smoke tests for the 'training' extension: real server on a free port, temp workspace root."""
import http.client
import json
import os
import shutil
import threading
import unittest

from helpers import WS, tmpdir
from gtdebug_backend.server import App, make_server


class TrainingApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import make_synthetic_training_log as G
        root = tmpdir()
        os.makedirs(os.path.join(root, "frontend"))
        os.makedirs(os.path.join(root, "runs"))
        with open(os.path.join(root, "frontend", "index.html"), "w") as f:
            f.write("<!doctype html><title>wb</title>")
        G.generate(os.path.join(root, "artifacts", "training"), "gt_short_warmup", epoch_length=500, epochs=2,
                   log_every=10, quiet=True)
        os.makedirs(os.path.join(root, "artifacts", "training", "not_a_log"))
        os.makedirs(os.path.join(root, "docs", "research"))
        shutil.copy(os.path.join(WS, "docs", "research", "loss_balancing_study.md"),
                    os.path.join(root, "docs", "research", "loss_balancing_study.md"))
        cls.app = App(os.path.join(root, "runs"), os.path.join(root, "sessions"), os.path.join(root, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request(method, path, body=body)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def get(self, path, status=200):
        st, data = self.req("GET", path)
        self.assertEqual(st, status, f"{path}: {data[:300]!r}")
        return json.loads(data)

    def test_registered_and_index(self):
        ext = {e["name"]: e for e in self.get("/api/x")["extensions"]}
        self.assertTrue(ext["training"]["loaded"], ext["training"])
        self.assertIn("logs", self.get("/api/x/training")["routes"])

    def test_logs_series_analysis(self):
        logs = self.get("/api/x/training/logs")["logs"]
        self.assertEqual([l["name"] for l in logs], ["gt_short_warmup"])
        self.assertTrue(logs[0]["has_log_sigma"])
        info = self.get("/api/x/training/logs/gt_short_warmup")
        self.assertEqual(len(info["classification"]["sublosses"]), 16)
        self.assertIn("train_total_loss_epoch", info["epoch_columns"])
        s = self.get("/api/x/training/logs/gt_short_warmup/series?cols=lr-AdamW,nope&max_points=20")
        self.assertLessEqual(len(s["steps"]), 21)
        self.assertEqual(list(s["series"]), ["lr-AdamW"])
        self.assertEqual(s["unknown"], ["nope"])
        default = self.get("/api/x/training/logs/gt_short_warmup/series")
        self.assertIn("train_total_loss", default["series"])
        a = self.get("/api/x/training/logs/gt_short_warmup/analysis?profile=gt&max_points=50")
        self.assertEqual(a["profile"]["name"], "gt")
        self.assertEqual(len(a["sublosses"]), 16)
        self.assertLessEqual(len(a["series"]["steps"]), 51)
        self.assertIn("TL-WARMUP-SHORT", {x["id"] for x in a["alerts"]})
        a2 = self.get("/api/x/training/logs/gt_short_warmup/analysis?profile=gt&max_points=50")  # cached
        self.assertEqual(a2["log"], a["log"])

    def test_errors(self):
        self.get("/api/x/training/logs/missing/analysis", 404)
        self.get("/api/x/training/logs/not_a_log", 404)
        self.get("/api/x/training/logs/gt_short_warmup/analysis?profile=xyz", 400)
        self.get("/api/x/training/logs/gt_short_warmup/analysis?max_points=abc", 400)
        st, _ = self.req("GET", "/api/x/training/logs/..%2F..%2Fbackend")
        self.assertIn(st, (400, 403))
        self.get("/api/x/training/nothing", 404)
        st, _ = self.req("POST", "/api/x/training/logs", body=b"{}")
        self.assertEqual(st, 400)

    def test_doc(self):
        toc = self.get("/api/x/training/doc")
        self.assertTrue(toc["sections"])
        sec = self.get("/api/x/training/doc?section=TL-WARMUP-SHORT")
        self.assertIn("F-04", sec["markdown"])
        self.get("/api/x/training/doc?section=no-such-section", 404)


if __name__ == "__main__":
    unittest.main()
