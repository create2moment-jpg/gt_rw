"""Studies engine: registry integrity, every study on every kind of run without exceptions, detection of injected
synthetic errors, skip semantics, runner cache and ranking."""
import json
import math
import os
import unittest

from helpers import BundleBuilder, det, gt, synth_profile_runs, synth_runs, tmpdir, WS
from gtdebug_backend.hypotheses import Params
from gtdebug_backend.server import dumps
from gtdebug_backend.store import Store
from gtdebug_backend.studies import (CATEGORIES, CATEGORY_IDS, LEVELS, REGISTRY, REQUIREMENTS, SEVERITIES, ResultCache,
                                     RunContext, catalogue, content_key, rank_findings, run_one, run_studies)

SEQ = "seq_0001"


def _check_doc(tc, doc, label):
    errs = [(r["study_id"], r["reason"], r.get("traceback", "")[-400:]) for r in doc["results"] if r["status"] == "error"]
    tc.assertEqual(errs, [], f"{label}: studies raised")
    tc.assertEqual(len(doc["results"]), len(REGISTRY))
    for r in doc["results"]:
        tc.assertIn(r["status"], ("ok", "skipped"))
        if r["status"] == "skipped":
            tc.assertTrue(r["reason"], f"{label}: {r['study_id']} skipped without reason")
        for f in r["findings"]:
            tc.assertIn(f["severity"], SEVERITIES)
            tc.assertIn(f["level"], LEVELS)
            tc.assertTrue(f["title"])
            for e in f["examples"]:
                tc.assertTrue(e["link"].startswith("#/"), e)
    dumps(doc)  # JSON-serialisable without NaN
    return {r["study_id"]: r for r in doc["results"]}


def _no_gt_run(root):
    import make_synthetic_run as msr
    d = os.path.join(root, "synth_nogt")
    msr.generate(d, seed=3, variant="a", n_seq=1, n_frames=8, images=False, quiet=True)
    fdir = os.path.join(d, "frames", SEQ)
    for f in os.listdir(fdir):
        p = os.path.join(fdir, f)
        with open(p, encoding="utf-8") as fh:
            fr = json.load(fh)
        fr["gt"] = []
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(fr, fh)
    return "synth_nogt"


def _sensor_run(runs_dir):
    """Crafted 1.0 bundle with raw sensor tensors (s0.lidar.points with a NaN field, s0.radar_front.points)."""
    b = BundleBuilder(runs_dir, "crafted_sensors", nl=8, nm=4, layers=2)
    b.manifest_overrides = {"sensors": [
        {"id": "lidar", "kind": "lidar", "fields": ["x", "y", "z", "intensity", "delta_t"], "frame": "ego"},
        {"id": "radar_front", "kind": "radar", "fields": [{"name": "x"}, {"name": "y"}, {"name": "z"},
                                                          {"name": "radial_velocity_over_ground", "unit": "m/s"},
                                                          {"name": "rcs", "unit": "dBsm"}]}]}
    for i in range(4):
        gts = [gt(0, 0, 10.0, 0.0), gt(1, 2, 30.0, 5.0)]
        dets = [det(0, 0, 0, 0.9, 10.2, 0.1, track_id=0), det(1, 1, 0, 0.6, 10.5, 0.2), det(2, 2, 1, 0.5, 50, 20)]
        lid = []
        for k in range(60):
            lid += [10.0 + (k % 6) * 0.3 - 0.8, (k % 5) * 0.3 - 0.6, 0.5, 20.0, float("nan") if k % 3 == 0 else 0.0]
        rad = [30.0, 5.0, 0.5, 0.0, 12.0, 60.0, -10.0, 0.0, -3.0, 25.0]
        b.add_frame("s1", i, gts, dets, tensors=[("s0.lidar.points", "f32", [60, 5], lid),
                                                 ("s0.radar_front.points", "f32", [2, 5], rad)])
    b.write()
    return "crafted_sensors"


def _crafted_errors_run(runs_dir):
    """Crafted bundle: a duplicate pair, a frame over the 250-box cap, a non-increasing timestamp."""
    b = BundleBuilder(runs_dir, "crafted_errors", nl=8, nm=4, layers=2)
    b.add_frame("s1", 0, [gt(0, 0, 10, 0)], [det(0, 0, 0, 0.9, 10, 0), det(1, 1, 0, 0.8, 10.4, 0)])
    many = [gt(k, 0, 5 + (k % 25) * 4.0, -40 + (k // 25) * 7.0) for k in range(260)]
    b.add_frame("s1", 1, many, [det(0, 0, 0, 0.9, 5, -40)])
    b.add_frame("s1", 2, [gt(0, 0, 10, 0)], [det(0, 0, 0, 0.9, 10, 0)])
    b.write()
    # make frame 2's timestamp go backwards
    p = os.path.join(b.dir, "frames", "s1", "000002.json")
    with open(p, encoding="utf-8") as fh:
        fr = json.load(fh)
    fr["timestamp_ns"] = 50
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(fr, fh)
    return "crafted_errors"


class RegistryTests(unittest.TestCase):
    def test_ids_categories_requirements(self):
        cat = catalogue()
        self.assertEqual(cat["count"], len(REGISTRY))
        self.assertGreaterEqual(cat["count"], 300, "several hundred concrete studies expected")
        ids = [s["id"] for s in cat["studies"]]
        self.assertEqual(len(ids), len(set(ids)))
        used = {s["category"] for s in cat["studies"]}
        self.assertEqual(used, set(CATEGORY_IDS), "every category has studies")
        for c in cat["categories"]:
            self.assertGreater(c["count"], 0, c["id"])
        for s in REGISTRY.values():
            self.assertRegex(s.id, r"^[a-z]{2}(\.[a-z0-9_]+)+$")
            self.assertTrue(s.title and s.description, s.id)
            self.assertTrue(s.how_to_read, f"{s.id}: how_to_read missing")
            for r in s.requires:
                self.assertIn(r, REQUIREMENTS)
            for ref in s.refs:
                self.assertRegex(ref, r"^(F|FM|DC|OPP|SC|DD)-", s.id)
        self.assertGreater(cat["hand_written"], 100)
        self.assertEqual(cat["hand_written"] + cat["templated"], cat["count"])

    def test_required_categories_present(self):
        names = {c["id"] for c in CATEGORIES}
        for c in ("query_slots", "scores", "layers", "sampling", "attention", "temporal", "errors", "duplicates",
                  "breakdowns", "sensors", "comparison", "data_sanity"):
            self.assertIn(c, names)

    def test_ranking(self):
        res = [{"study_id": "a", "status": "ok", "findings": [{"severity": "low", "level": "observation", "score": 1}]},
               {"study_id": "b", "status": "ok", "findings": [{"severity": "high", "level": "correlation", "score": 0.1},
                                                              {"severity": "high", "level": "hypothesis", "score": 0.1}]},
               {"study_id": "c", "status": "skipped", "findings": []}]
        r = rank_findings(res)
        self.assertEqual([(x["study_id"], x["level"]) for x in r],
                         [("b", "hypothesis"), ("b", "correlation"), ("a", "observation")])


class AllRunsTests(unittest.TestCase):
    """Every study on GT, improved, release, nontemporal, no-GT, sensor and tensor-less runs: no exceptions."""

    @classmethod
    def setUpClass(cls):
        s = synth_runs()
        cls.st = Store(s["runs_dir"])
        pr = synth_profile_runs()
        cls.st_prof = Store(pr["runs_dir"])
        cls.pr = pr
        extra = os.path.join(tmpdir(), "runs")
        os.makedirs(extra)
        cls.nogt = _no_gt_run(extra)
        cls.sensors = _sensor_run(extra)
        cls.errors = _crafted_errors_run(extra)
        b = BundleBuilder(extra, "crafted_no_tensors", nl=8, nm=0, layers=2)
        b.add_frame("s1", 0, [gt(0, 0, 10, 0)], [det(0, 0, 0, 0.9, 10, 0)])
        b.write()
        cls.extra = Store(extra)
        cls.docs = {}

    def run_all(self, store, key, run_b=None):
        doc = run_studies(store.get(key), Params(), store.get(run_b) if run_b else None)
        return _check_doc(self, doc, key)

    def test_gt_run_and_injected_errors(self):
        res = self.run_all(self.st, "synth_a")
        run = self.st.get("synth_a")
        inj = [x for i in run.seq_frames[SEQ] for x in run.frame(SEQ, i)["synthetic_injections"]]
        kinds = {x["kind"] for x in inj}
        self.assertIn("duplicate", kinds)
        self.assertIn("eviction", kinds)
        # duplicates are found
        self.assertGreater(res["du.rate"]["findings"][0]["metrics"]["pairs"], 0)
        # evictions are found (end reason 'evicted' among GT-matched tracks)
        er = res["tt.end_reasons"]["findings"][0]["metrics"]
        self.assertGreater(er["evicted"], 0)
        self.assertGreater(res["tt.evicted_alive"]["findings"][0]["metrics"]["evicted_alive"], 0)
        # background FPs and out-of-view leak (synthetic F-10 floor) are seen
        self.assertGreater(res["de.fp_hypothesis_mix"]["findings"][0]["evidence"]["counts"]["background"], 0)
        leak = res["sm.oov_leak"]["findings"][0]["metrics"]
        self.assertGreater(leak["invalid_mean"], 0.5)
        self.assertTrue(leak["constant_floor"])
        # comparison studies are skipped without run B, with a reason
        self.assertEqual(res["rc.totals_delta"]["status"], "skipped")
        self.assertIn("run B", res["rc.totals_delta"]["reason"])

    def test_baseline_vs_improved(self):
        res = self.run_all(self.st, "synth_a", "synth_b")
        self.assertEqual(res["rc.totals_delta"]["status"], "ok")
        m = res["rc.totals_delta"]["findings"][0]["metrics"]
        self.assertGreater(m["d_precision"], 0, "variant b has fewer FPs")
        same = res["rc.same_scene"]["findings"][0]["metrics"]
        self.assertGreater(same["common"], 0)
        dd = res["rc.duplicates_delta"]["findings"][0]["metrics"]
        self.assertLess(dd["b"], dd["a"], "variant b has fewer duplicates")
        self.assertTrue(any(r["status"] == "ok" for k, r in res.items() if k.startswith("rc.bd.")))

    def test_release_profile(self):
        res = self.run_all(self.st_prof, self.pr["release"])
        self.assertEqual(res["sm.multi_point_spread"]["status"], "ok")
        self.assertEqual(res["sm.xattn_entropy"]["status"], "ok")
        self.assertEqual(res["qs.radar_slot_yield"]["status"], "ok")

    def test_nontemporal(self):
        res = self.run_all(self.st_prof, self.pr["nontemporal"])
        for sid in ("tt.end_reasons", "tt.fragmentation", "qs.memory_occupancy", "bd.no_track.by_range"):
            self.assertEqual(res[sid]["status"], "skipped", sid)
            self.assertIn("temporal", res[sid]["reason"])
        self.assertEqual(res["bd.recall.by_range"]["status"], "ok")

    def test_no_gt(self):
        res = self.run_all(self.extra, self.nogt)
        for sid in ("bd.recall.by_range", "sc.ece", "de.fp_hypothesis_mix", "tt.fragmentation"):
            self.assertEqual(res[sid]["status"], "skipped", sid)
            self.assertIn("ground truth", res[sid]["reason"])
        for sid in ("du.rate", "sc.score_histogram", "bd.dup_share.by_range", "tt.end_reasons", "sm.oov_leak"):
            self.assertEqual(res[sid]["status"], "ok", sid)

    def test_sensor_run(self):
        res = self.run_all(self.extra, self.sensors)
        for sid in ("sd.point_counts", "sd.nonfinite", "sd.field_ranges", "sd.points_in_gt"):
            self.assertEqual(res[sid]["status"], "ok", sid)
        nf = res["sd.nonfinite"]["findings"]
        self.assertTrue(any("lidar.delta_t" in f["title"] for f in nf), nf)
        pig = res["sd.points_in_gt"]["findings"]
        self.assertTrue(any(f["title"].startswith("lidar") for f in pig))

    def test_crafted_errors(self):
        res = self.run_all(self.extra, self.errors)
        self.assertEqual(res["du.rate"]["findings"][0]["metrics"]["pairs"], 1)
        bc = res["ds.box_cap"]["findings"][0]
        self.assertEqual(bc["severity"], "high")
        self.assertEqual(bc["metrics"]["over"], 1)
        self.assertEqual(res["ds.timestamps"]["findings"][0]["severity"], "high")

    def test_no_tensors_run(self):
        res = self.run_all(self.extra, "crafted_no_tensors")
        self.assertEqual(res["sm.oov_leak"]["status"], "skipped")
        self.assertEqual(res["ld.late_layer_rise"]["status"], "skipped")

    def test_generated_runs_if_present(self):
        rd = os.path.join(WS, "artifacts", "runs")
        st = Store(rd)
        names = [k for k in st.run_keys() if k.startswith("synthetic_")]
        if not names:
            self.skipTest("artifacts/runs/synthetic_* not generated")
        # the runs are independent: every study on each run in a spawned process pool (the backend's start method),
        # each document checked here in run order exactly as run_all does
        import concurrent.futures as cf
        import multiprocessing as mp

        from helpers import studies_doc
        workers = max(1, min(len(names), os.cpu_count() or 1))
        size = {k: sum(len(v) for v in st.get(k).seq_frames.values()) for k in names}
        with cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {k: ex.submit(studies_doc, rd, k) for k in sorted(names, key=lambda k: -size[k])}   # longest first
            docs = [futs[k].result() for k in names]
        for k, doc in zip(names, docs, strict=True):
            _check_doc(self, doc, k)


class RunnerTests(unittest.TestCase):
    def test_cache_and_content_key(self):
        root = os.path.join(tmpdir(), "runs")
        b = BundleBuilder(root, "cache_run", nl=8, nm=4, layers=2)
        b.add_frame("s1", 0, [gt(0, 0, 10, 0)], [det(0, 0, 0, 0.9, 10, 0)])
        b.add_frame("s1", 1, [gt(0, 0, 10, 0)], [det(0, 0, 0, 0.9, 10.5, 0)])
        b.write()
        st = Store(root)
        run = st.get("cache_run")
        cache = ResultCache()
        k1 = content_key(run, Params())
        d1 = run_studies(run, Params(), cache=cache, categories=["errors"])
        self.assertEqual(d1["cached"], 0)
        d2 = run_studies(run, Params(), cache=cache, categories=["errors"])
        self.assertEqual(d2["cached"], d2["summary"]["studies"])
        self.assertEqual(d1["content_key"], d2["content_key"])
        self.assertNotEqual(k1, content_key(run, Params(score_thr=0.5)))
        # a changed frame file changes the key
        p = os.path.join(b.dir, "frames", "s1", "000001.json")
        with open(p, encoding="utf-8") as fh:
            fr = json.load(fh)
        fr["detections"][0]["score"] = 0.95
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(fr, fh, indent=2)
        self.assertNotEqual(k1, content_key(st.get("cache_run"), Params()))

    def test_error_isolation(self):
        from gtdebug_backend.studies import Study
        root = os.path.join(tmpdir(), "runs")
        b = BundleBuilder(root, "iso_run", nl=8, nm=4, layers=2)
        b.add_frame("s1", 0, [], [])
        b.write()
        ctx = RunContext(Store(root).get("iso_run"))

        def boom(c, p):
            raise ValueError("boom")
        r = run_one(ctx, Study(id="xx.boom", title="t", category="errors", description="d", fn=boom))
        self.assertEqual(r["status"], "error")
        self.assertIn("boom", r["reason"])


if __name__ == "__main__":
    unittest.main()
