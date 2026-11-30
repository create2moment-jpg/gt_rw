"""Training timeline (W27) backend: discovery, per-step aggregations, object evolution, events, step diff, trace diff,
losses and batch snapshots on the synthetic training-probe run (tools/synth/training_probe_synth.py)."""
import http.client
import itertools
import json
import os
import shutil
import threading
import unittest

from gtdebug_backend.ext import trainprobe as X
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import BadRequest, NotFound
from gtdebug_backend.trainprobe import objects as OB
from helpers import cached_dir, cached_result, tmpdir

RID = "synthetic_train_probe"
_FIX: dict = {}


def _build_workspace(root: str) -> dict:
    import training_probe_synth as G

    os.makedirs(os.path.join(root, "frontend"))
    with open(os.path.join(root, "frontend", "index.html"), "w") as f:
        f.write("<!doctype html><title>wb</title>")
    res = G.generate(os.path.join(root, "runs"), os.path.join(root, "artifacts", "training"), quiet=True)
    return {"planted": res["planted"]}


def fixture() -> dict:
    """The synthetic run in a temp workspace (runs + artifacts/training + frontend), generated once into the shared
    fixture cache (READ-ONLY: sessions go to a private temp dir)."""
    if not _FIX:
        root = cached_dir({"kind": "trainprobe_workspace"}, _build_workspace, key_builder=_build_workspace)
        res = cached_result(root)
        _FIX.update(root=root, res=res, planted=res["planted"], sessions=os.path.join(tmpdir(), "sessions"))
    return _FIX


def get(app, *parts, **q):
    return X.handle(app, "GET", list(parts), {k: str(v) for k, v in q.items()}, None)


class TrainProbeAggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx = fixture()
        cls.root, cls.planted = fx["root"], fx["planted"]
        cls.app = App(os.path.join(cls.root, "runs"), fx["sessions"],
                      os.path.join(cls.root, "frontend"))
        cls.tl = get(cls.app, "runs", RID, "timeline")["steps"]

    def test_discovery_and_bundles_are_normal_runs(self):
        runs = get(self.app, "runs")["runs"]
        self.assertEqual([r["training_run_id"] for r in runs], [RID])
        r = runs[0]
        self.assertEqual((r["n_steps"], r["first_step"], r["last_step"], r["checkpoints"]), (15, 1000, 15000, 3))
        self.assertTrue(r["has_index"] and r["synthetic"])
        info = get(self.app, "runs", RID)
        self.assertEqual([s["step"] for s in info["steps"]], list(range(1000, 15001, 1000)))
        self.assertEqual(info["steps"][4]["checkpoint_path"], "synthetic/checkpoints/step=5000.ckpt")
        rows = self.app.store.list_runs()
        self.assertEqual(len(rows), 15)
        self.assertFalse(any("error" in x for x in rows), rows[:2])
        run = self.app.store.get(info["steps"][0]["bundles"]["sparse_detection"])
        self.assertEqual(run.manifest["training"]["step"], 1000)
        self.assertEqual(len(run.frame("seq_0001", 4)["gt"]) > 0, True)

    def test_manifest_fallback_without_index(self):
        root = tmpdir()
        runs = os.path.join(root, "runs")
        os.makedirs(runs)
        src = os.path.join(self.root, "runs")
        for name in sorted(n for n in os.listdir(src) if n.startswith(RID))[:3]:
            shutil.copytree(os.path.join(src, name), os.path.join(runs, name))
        app = App(runs, os.path.join(root, "s"), os.path.join(self.root, "frontend"))
        info = get(app, "runs", RID)
        self.assertEqual([s["source"] for s in info["steps"]], ["manifest"] * 3)
        self.assertFalse(info["has_index"])
        self.assertEqual(len(get(app, "runs", RID, "timeline")["steps"]), 3)

    def test_model_visibly_learns(self):
        s0, s1 = self.tl[0]["summary"], self.tl[-1]["summary"]
        self.assertLess(s0["recall"], 0.3)
        self.assertGreater(s1["recall"], 0.9)
        self.assertGreater(s0["fp"], 5 * max(1, s1["fp"]))
        self.assertGreater(s0["box"]["err_mean"], 3 * s1["box"]["err_mean"])
        self.assertGreater(s1["slots"]["memory_tp_share"], s0["slots"]["memory_tp_share"] + 0.2)
        c0, c1 = s0["contrib"], s1["contrib"]
        self.assertEqual((c0["source"], c0["kind"], c0["frames"]), ("q.layer.contrib", "measured", 5))
        self.assertGreater(c0["shares"]["camera"], c0["shares"]["lidar"])
        self.assertGreater(c1["shares"]["lidar"], c1["shares"]["camera"])  # camera -> lidar shift
        self.assertAlmostEqual(sum(c1["shares"].values()), 1.0, places=3)
        self.assertIn("pedestrian", s1["per_class"])
        recalls = [r["summary"]["recall"] for r in self.tl]
        self.assertGreater(sum(1 for a, b in itertools.pairwise(recalls) if b >= a), 8)

    def test_step_summary_consistent_with_overview_matching(self):
        from gtdebug_backend.analysis import match_cached
        st = get(self.app, "runs", RID, "steps", "3000")
        run = self.app.store.get(st["run"])
        tp = fp = 0
        for seq, idxs in run.seq_frames.items():
            for i in idxs:
                c = match_cached(run, seq, i, 2.0, 0.3).counts
                tp, fp = tp + c["tp"], fp + c["fp"]
        self.assertEqual((st["summary"]["tp"], st["summary"]["fp"]), (tp, fp))
        self.assertEqual(len(st["frames"]), 24)
        hi = get(self.app, "runs", RID, "steps", "3000", score_thr=0.6)
        self.assertLess(hi["summary"]["tp"], tp)

    def test_planted_objects_classified(self):
        ob = get(self.app, "runs", RID, "objects", kind="tracks", limit=1000)
        rows = {r["key"]: r for r in ob["rows"]}
        late = rows[f"seq_0001/t{self.planted['late_learned']['gt_id']}"]
        self.assertEqual((late["category"], late["learned_step"]), ("late", 9000))
        never = rows[f"seq_0002/t{self.planted['never_learned']['gt_id']}"]
        self.assertEqual(never["category"], "never")
        flick = rows[f"seq_0001/t{self.planted['flicker']['gt_id']}"]
        self.assertEqual(flick["category"], "flicker")
        self.assertGreaterEqual(flick["crossings"], 8)
        self.assertEqual(ob["counts"]["late"] >= 1 and ob["counts"]["never"] >= 1, True)
        first = get(self.app, "runs", RID, "objects", kind="tracks", sort="learned_late", limit=1)["rows"][0]
        self.assertGreaterEqual(first["learned_step"], 9000)
        fl = get(self.app, "runs", RID, "objects", kind="tracks", sort="flicker", limit=1)["rows"][0]
        self.assertEqual(fl["key"], flick["key"])
        only_never = get(self.app, "runs", RID, "objects", kind="tracks", category="never")
        self.assertTrue(all(r["category"] == "never" for r in only_never["rows"]))
        self.assertEqual(late["link"]["gt"], self.planted["late_learned"]["gt_id"])
        self.assertGreaterEqual(late["link"]["step"], 9000)

    def test_fp_site_appears_mid_training_and_disappears(self):
        fp = get(self.app, "runs", RID, "objects", kind="fp", limit=1000)
        pl = self.planted["fp_mid"]
        site = min((s for s in fp["rows"] if s["seq"] == pl["seq_id"] and s["cls"] == pl["cls"]),
                   key=lambda s: abs(s["x"] - pl["world_xy"][0]) + abs(s["y"] - pl["world_xy"][1]))
        self.assertEqual(site["present"], [6000, 7000, 8000, 9000, 10000])
        self.assertEqual(site["category"], "appeared_mid")
        self.assertEqual(site["frames"], list(range(6, 14)))
        self.assertLess(abs(site["x"] - pl["world_xy"][0]) + abs(site["y"] - pl["world_xy"][1]), 1.0)
        self.assertEqual(site["link"]["slot_kind"], "memory")
        ev = get(self.app, "runs", RID, "events")["events"]
        kinds = {(e["step"], e["kind"], e.get("site")) for e in ev}
        self.assertIn((6000, "fp_appeared", site["id"]), kinds)
        self.assertIn((11000, "fp_disappeared", site["id"]), kinds)
        late = [e for e in ev if e["kind"] == "learned" and e.get("late")]
        self.assertIn(9000, [e["step"] for e in late])
        self.assertTrue(any(e["kind"] == "never_learned" for e in ev))
        self.assertEqual([e["step"] for e in ev], sorted(e["step"] for e in ev))

    def test_step_diff(self):
        d = get(self.app, "runs", RID, "diff", a=8000, b=12000)
        late_key = f"seq_0001/t{self.planted['late_learned']['gt_id']}"
        self.assertIn(late_key, [x["key"] for x in d["learned"]])
        row = next(x for x in d["learned"] if x["key"] == late_key)
        self.assertEqual(row["trace"]["run_a"], d["run_b"])  # A = the step where it is detected
        self.assertTrue(any(x["frames"] == 8 for x in d["fp_removed"]))
        m = {x["key"]: x for x in d["metrics"]}
        self.assertLess(m["fp"]["delta"], 0)
        self.assertEqual(d["counts"]["learned"], len(d["learned"]))
        cg = {x["group"]: x for x in d["contrib"]}
        self.assertGreater(cg["lidar"]["delta"], 0)

    def test_trace_diff_reuses_w21(self):
        late = self.planted["late_learned"]
        d = get(self.app, "runs", RID, "diff", a=5000, b=12000)
        row = next(x for x in d["learned"] if x["key"] == f"seq_0001/t{late['gt_id']}")
        t = row["trace"]
        a = 12000 if t["run_a"] == d["run_b"] else 5000
        b = 5000 if a == 12000 else 12000
        out = get(self.app, "runs", RID, "trace_diff", a=a, b=b, seq=t["seq"], frame=t["frame"], gt=t["gt"])
        self.assertEqual(out["version"], "trace-diff-1.0.0")
        self.assertEqual((out["step_a"], out["step_b"]), (12000, 5000))
        self.assertEqual(out["a"]["status"], "TP")
        self.assertIn("headline", out)
        fpd = next(x for x in get(self.app, "runs", RID, "diff", a=8000, b=12000)["fp_removed"] if x["frames"] == 8)
        tt = fpd["trace"]
        out2 = get(self.app, "runs", RID, "trace_diff", a=8000, b=12000, seq=tt["seq"], frame=tt["frame"],
                   det=tt["det"])
        self.assertEqual(out2["a"]["status"], "FP")

    def test_losses_and_batch(self):
        lo = get(self.app, "runs", RID, "losses", max_points=200)
        self.assertEqual(lo["log"], RID)
        self.assertGreaterEqual(max(lo["steps"]), 14000)
        self.assertTrue(lo["series"])
        self.assertEqual(lo["probe_steps"][0], 1000)
        b = get(self.app, "runs", RID, "batch")
        self.assertEqual([s["step"] for s in b["snapshots"]], [2000, 8000, 14000])
        snap = get(self.app, "runs", RID, "batch", "8000")
        self.assertEqual(snap["schema"], "gtdebug.trainprobe_batch")
        self.assertEqual(len(snap["losses"][0]["elements"][0]["assign"]), 4)

    def test_errors(self):
        for parts, q, exc in ((("runs", "nope"), {}, NotFound), (("runs", "bad id"), {}, BadRequest),
                              (("runs", RID, "timeline"), {"task": "x"}, BadRequest),
                              (("runs", RID, "objects"), {"sort": "x"}, BadRequest),
                              (("runs", RID, "objects"), {"kind": "x"}, BadRequest),
                              (("runs", RID, "diff"), {"a": "1000"}, BadRequest),
                              (("runs", RID, "steps", "1234"), {}, NotFound),
                              (("runs", RID, "trace_diff"), {"a": "1000", "b": "2000", "seq": "seq_0001",
                                                             "frame": "4"}, BadRequest),
                              (("runs", RID, "batch", "1"), {}, NotFound),
                              (("other",), {}, NotFound)):
            with self.assertRaises(exc, msg=str(parts)):
                get(self.app, *parts, **q)
        with self.assertRaises(BadRequest):
            X.handle(self.app, "POST", ["runs"], {}, b"")


class ObjectLogicTests(unittest.TestCase):
    def test_classify(self):
        st = [1, 2, 3, 4, 5, 6]
        self.assertEqual(OB.classify(st, [1, 1, 1, 1, 1, 1])["category"], "early")
        self.assertEqual(OB.classify(st, [0, 0, 0, 0, 1, 1])["learned_step"], 5)
        self.assertEqual(OB.classify(st, [0, 0, 0, 0, 1, 1])["category"], "late")
        self.assertEqual(OB.classify(st, [0, 1, 1, 1, 1, 1])["category"], "mid")
        self.assertEqual(OB.classify(st, [0, 0, 0, 0, 0, 0.2])["category"], "never")
        self.assertEqual(OB.classify(st, [1, 1, 1, 0, 0, 0])["category"], "forgotten")
        self.assertEqual(OB.classify(st, [1, 0, 1, 0, 1, 1])["category"], "flicker")
        self.assertEqual(OB.classify(st, [None] * 6)["category"], "unseen")
        c = OB.classify(st, [None, 0, 0.6, None, 0.7, 0.8])
        self.assertEqual((c["learned_step"], c["first_detected_step"]), (3, 3))


class TrainProbeApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fx = fixture()
        cls.app = App(os.path.join(fx["root"], "runs"), fx["sessions"],
                      os.path.join(fx["root"], "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        self.assertEqual(r.status, status, f"{path}: {data[:300]!r}")
        return json.loads(data)

    def test_registered_and_routes(self):
        ext = {e["name"]: e for e in self.get("/api/x")["extensions"]}
        self.assertTrue(ext["trainprobe"]["loaded"], ext["trainprobe"])
        self.assertIn("runs/<id>/timeline", self.get("/api/x/trainprobe")["routes"])
        self.assertEqual(len(self.get(f"/api/x/trainprobe/runs/{RID}/timeline")["steps"]), 15)
        self.get(f"/api/x/trainprobe/runs/{RID}/objects?kind=fp&category=appeared_mid")
        self.get("/api/x/trainprobe/runs/none", status=404)
        self.get(f"/api/x/trainprobe/runs/{RID}/objects?sort=zzz", status=400)

    def test_caches_registered(self):
        from gtdebug_backend.resources.registry import get_registry
        self.get(f"/api/x/trainprobe/runs/{RID}/events")
        names = {c["name"] for c in get_registry().status()["caches"]}
        self.assertTrue({"trainprobe.steps", "trainprobe.objects", "trainprobe.discovery"} <= names, names)


if __name__ == "__main__":
    unittest.main()
