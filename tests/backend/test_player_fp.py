"""Sensor player FP analysis: weak-support hint rules (and their TP false-hit rate), track history, FP frames."""
import collections
import http.client
import json
import os
import threading
import unittest

from gtdebug_backend import det3d_track_history as TH
from gtdebug_backend.analysis import analyze_frame, params_from_query
from gtdebug_backend.guard.http import classify
from gtdebug_backend.sensors import hints as H
from gtdebug_backend.sensors.derived import FRAME_CTX_CACHE, frame_context
from gtdebug_backend.sensors.stats import box_context, box_stats
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import BadRequest, Store
from helpers import WS, needs_knowledge, tmpdir
from test_player import SEQ, sensor_runs

NEW_RULES = ("B-DET-WEAK-SUPPORT", "R-B-DOPPLER-INCONSISTENT-FEW")


def _ctx(**kw):
    base = {"source": "det", "has_radar_sensor": True, "has_lidar_sensor": True, "radar_points": 1, "lidar_points": 6,
            "lidar_points_expected": 57.0, "lidar_observed_ratio": 0.10, "doppler_consistent_frac": 0.0,
            "doppler_residual_median_abs": 9.65}
    base.update(kw)
    return base


class WeakSupportRuleTests(unittest.TestCase):
    """Gating of the two rules added for specific false positives (the box of the owner's example)."""

    @classmethod
    def setUpClass(cls):
        cls.kb = H.load(WS)["kb"]

    def ids(self, **kw):
        return {h["id"] for h in H.evaluate(self.kb, _ctx(**kw), "box", None)}

    @needs_knowledge
    def test_example_box_fires_both(self):
        self.assertTrue(set(NEW_RULES) <= self.ids())

    def test_old_rules_stay_strict(self):
        # 6 lidar points and 1 radar point: the old gates (0 points / >= 3 radar points) correctly stay silent
        got = self.ids()
        self.assertFalse({"B-DET-NO-SUPPORT", "R-B-DET-GHOST-FP", "R-B-DOPPLER-INCONSISTENT"} & got)

    def test_well_supported_box_is_quiet(self):
        self.assertFalse(set(NEW_RULES) & self.ids(radar_points=12, lidar_points=90, lidar_observed_ratio=1.0,
                                                   doppler_consistent_frac=0.9, doppler_residual_median_abs=0.4))

    def test_boundaries(self):
        self.assertNotIn("B-DET-WEAK-SUPPORT", self.ids(lidar_observed_ratio=0.3))          # < 0.3, exclusive
        self.assertNotIn("B-DET-WEAK-SUPPORT", self.ids(radar_points=3))                    # <= 2
        self.assertNotIn("B-DET-WEAK-SUPPORT", self.ids(lidar_points_expected=20))          # tiny boxes: noise
        self.assertNotIn("B-DET-WEAK-SUPPORT", self.ids(source="gt"))
        self.assertNotIn("B-DET-WEAK-SUPPORT", self.ids(radar_points=0, lidar_points=0))    # B-DET-NO-SUPPORT's case
        # no lidar points but one radar point: R-B-DET-GHOST-FP / L-B-DET-NO-LIDAR own that case, not a third hint
        self.assertNotIn("B-DET-WEAK-SUPPORT", self.ids(radar_points=1, lidar_points=0, lidar_observed_ratio=0.0))
        self.assertNotIn("R-B-DOPPLER-INCONSISTENT-FEW", self.ids(radar_points=3))
        self.assertNotIn("R-B-DOPPLER-INCONSISTENT-FEW", self.ids(doppler_residual_median_abs=2.0))
        self.assertNotIn("R-B-DOPPLER-INCONSISTENT-FEW", self.ids(doppler_consistent_frac=None))

    @needs_knowledge
    def test_entries_are_labelled_hypotheses_with_sources(self):
        for h in H.evaluate(self.kb, _ctx(), "box", None):
            self.assertEqual(h["label"], H.LABEL)
        res = H.load(WS)
        self.assertEqual(res["problems"], [])
        for e in res["kb"]["entries"]:
            if e["id"] in NEW_RULES:
                self.assertTrue(e["source"].startswith("docs/"))


class SyntheticFalseHitRateTests(unittest.TestCase):
    """The new rules on the synthetic sensor run: they fire on FPs, rarely on TPs."""

    @classmethod
    def setUpClass(cls):
        cls.R = Store(sensor_runs()["runs_dir"]).get("sens")
        cls.kb = H.load(WS)["kb"]
        p = params_from_query({}, cls.R.key)
        cnt = collections.Counter()
        for i in cls.R.seq_frames[SEQ]:
            fc = frame_context(cls.R, SEQ, i)
            status = {d["id"]: d["status"] for d in analyze_frame(cls.R, SEQ, i, p)["det"]}
            for d in fc.dets:
                if d["score"] < p.score_thr:
                    continue
                st = status[d["id"]]
                cnt[(st, "n")] += 1
                got = {h["id"] for h in H.evaluate(cls.kb, box_context(box_stats(fc, d, "det")), "box", None)}
                for r in NEW_RULES:
                    cnt[(st, r)] += int(r in got)
        cls.cnt = cnt

    def test_enough_boxes(self):
        self.assertGreater(self.cnt[("TP", "n")], 100)
        self.assertGreater(self.cnt[("FP", "n")], 30)

    def test_tp_false_hit_rate_is_low(self):
        for r in NEW_RULES:
            self.assertLessEqual(self.cnt[("TP", r)] / self.cnt[("TP", "n")], 0.02, (r, dict(self.cnt)))

    @needs_knowledge
    def test_fp_hit_rate_is_useful(self):
        weak = self.cnt[("FP", "B-DET-WEAK-SUPPORT")] / self.cnt[("FP", "n")]
        self.assertGreater(weak, 0.10, dict(self.cnt))
        self.assertGreater(self.cnt[("FP", "R-B-DOPPLER-INCONSISTENT-FEW")], 0)


class TrackHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = Store(sensor_runs()["runs_dir"]).get("sens")
        cls.p = params_from_query({}, cls.R.key)
        # a track that exists in several frames
        counts = collections.Counter()
        for i in cls.R.seq_frames[SEQ]:
            for d in cls.R.frame(SEQ, i)["detections"]:
                if d.get("track_id", -1) >= 0 and d["score"] >= cls.p.score_thr:
                    counts[d["track_id"]] += 1
        cls.track = counts.most_common(1)[0][0]

    def test_window(self):
        fr = list(range(100))
        self.assertEqual(TH.window(fr, 50, 10), list(range(45, 55)))
        self.assertEqual(TH.window(fr, 0, 10), list(range(10)))
        self.assertEqual(TH.window(fr, 99, 10), list(range(90, 100)))
        self.assertEqual(TH.window(fr[:5], 2, 10), fr[:5])
        self.assertEqual(TH.window(fr, 1000, 4), [0, 1, 2, 3])

    def test_rows_match_box_card(self):
        h = TH.track_history(self.R, SEQ, self.track, self.R.seq_frames[SEQ][3], self.p)
        self.assertEqual([r["index"] for r in h["frames"]], self.R.seq_frames[SEQ])
        self.assertFalse(h["truncated"])
        row = next(r for r in h["frames"] if r["present"])
        fc = frame_context(self.R, SEQ, row["index"])
        d = next(x for x in fc.dets if x["id"] == row["det_id"])
        ctx = box_context(box_stats(fc, d, "det"))
        self.assertEqual(row["radar_points"], ctx["radar_points"])
        self.assertEqual(row["lidar_points"], ctx["lidar_points"])
        status = {x["id"]: x["status"] for x in analyze_frame(self.R, SEQ, row["index"], self.p)["det"]}
        self.assertEqual(row["status"], status[row["det_id"]])
        self.assertIn(row["status"], ("TP", "FP", "BELOW"))

    def test_cap_and_absent_frames(self):
        h = TH.track_history(self.R, SEQ, self.track, self.R.seq_frames[SEQ][-1], self.p, max_frames=4)
        self.assertEqual(len(h["frames"]), 4)
        self.assertTrue(h["truncated"])
        self.assertEqual(h["window"][1], self.R.seq_frames[SEQ][-1])
        gone = TH.track_history(self.R, SEQ, 987654, 0, self.p, max_frames=3)
        self.assertTrue(all(not r["present"] for r in gone["frames"]))
        self.assertIsNone(gone["first_present"])

    def test_rows_are_cached(self):
        TH.track_history(self.R, SEQ, self.track, 0, self.p, max_frames=3)
        hits = TH.ROW_CACHE.hits
        TH.track_history(self.R, SEQ, self.track, 0, self.p, max_frames=3)
        self.assertGreater(TH.ROW_CACHE.hits, hits)

    def test_no_track_is_a_bad_request(self):
        with self.assertRaises(BadRequest):
            TH.track_history(self.R, SEQ, -1, 0, self.p)

    def test_fp_frames(self):
        out = TH.fp_frames(self.R, SEQ, self.p)
        self.assertEqual([f["index"] for f in out["frames"]], self.R.seq_frames[SEQ])
        self.assertTrue(out["labelled"])
        for f in out["frames"]:
            self.assertEqual(f["fp"], len(f["fps"]))
            status = {x["id"]: x["status"] for x in analyze_frame(self.R, SEQ, f["index"], self.p)["det"]}
            self.assertEqual({x["id"] for x in f["fps"]}, {i for i, s in status.items() if s == "FP"})
        self.assertEqual(out["total_fp"], sum(f["fp"] for f in out["frames"]))
        self.assertGreater(out["total_fp"], 0)
        hi = TH.fp_frames(self.R, SEQ, params_from_query({"score_thr": "0.9"}, self.R.key))
        self.assertLess(hi["total_fp"], out["total_fp"])


class LoadTests(unittest.TestCase):
    """The FP routes walk a sequence: guarded as aggregate work, no hypotheses, no churn of the shared caches."""

    @classmethod
    def setUpClass(cls):
        runs = Store(sensor_runs()["runs_dir"])
        cls.R, cls.N = runs.get("sens"), runs.get("sens_nogt")

    def test_classified_aggregate(self):
        base = ["api", "x", "player", "runs", "sens"]
        self.assertEqual(classify("GET", [*base, "fp", SEQ], {})[0], "aggregate")
        self.assertEqual(classify("GET", [*base, "track", SEQ], {"track": "1"})[0], "aggregate")
        self.assertEqual(classify("GET", [*base, "boxes"], {})[0], "interactive")

    def test_fp_frames_runs_no_hypotheses(self):
        run = Store(sensor_runs()["runs_dir"]).get("sens")        # fresh run: cold analysis cache
        TH.fp_frames(run, SEQ, params_from_query({"score_thr": "0.41"}, run.key))
        kinds = {k[0] for k in run.analysis_cache._d}
        self.assertEqual(kinds, set())                          # plain matching, uncached: no entries that could evict the Detections tab's

    def test_track_walk_leaves_shared_frame_contexts_alone(self):
        p = params_from_query({"dist_thr": "2.2"}, self.R.key)
        frame_context(self.R, SEQ, self.R.seq_frames[SEQ][0])
        keys = set(FRAME_CTX_CACHE._d)
        n = len(FRAME_CTX_CACHE)
        tid = next(d["track_id"] for d in self.R.frame(SEQ, 0)["detections"] if d.get("track_id", -1) >= 0)
        TH.track_history(self.R, SEQ, tid, 0, p, max_frames=60)
        self.assertEqual(len(FRAME_CTX_CACHE), n)
        self.assertEqual(set(FRAME_CTX_CACHE._d), keys)

    def test_track_window_capped_at_60(self):
        self.assertEqual(TH.MAX_FRAMES, 60)
        self.assertEqual(len(TH.window(list(range(500)), 250, TH.MAX_FRAMES)), 60)

    def test_unlabelled_run_has_no_fp_and_no_status(self):
        p = params_from_query({}, self.N.key)
        out = TH.fp_frames(self.N, SEQ, p)
        self.assertFalse(out["labelled"])
        self.assertEqual(out["total_fp"], 0)
        self.assertTrue(all(f["fp"] == 0 and not f["fps"] for f in out["frames"]))
        tid = next(d["track_id"] for d in self.N.frame(SEQ, 0)["detections"] if d.get("track_id", -1) >= 0)
        h = TH.track_history(self.N, SEQ, tid, 0, p, max_frames=4)
        self.assertFalse(h["labelled"])
        self.assertTrue(all(r["status"] is None for r in h["frames"] if r["present"]))

    def test_frame_outside_the_sequence_is_rejected(self):
        with self.assertRaises(BadRequest):
            TH.track_history(self.R, SEQ, 1, 99999, params_from_query({}, self.R.key))


class TrackRoutesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = tmpdir()
        cls.app = App(sensor_runs()["runs_dir"], os.path.join(root, "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        c.request("GET", "/api/x/player" + path)
        r = c.getresponse()
        data = r.read()
        c.close()
        self.assertEqual(r.status, status, data[:300])
        return json.loads(data)

    def test_routes_listed(self):
        routes = self.get("")["routes"]
        self.assertTrue(any(r.startswith("runs/{run}/track/{seq}") for r in routes))
        self.assertTrue(any(r.startswith("runs/{run}/fp/{seq}") for r in routes))

    def test_fp_and_track(self):
        fp = self.get(f"/runs/sens/fp/{SEQ}")
        self.assertTrue(fp["frames"])
        with_fp = next(f for f in fp["frames"] if f["fps"] and f["fps"][0]["track_id"] >= 0)
        tid = with_fp["fps"][0]["track_id"]
        h = self.get(f"/runs/sens/track/{SEQ}?track={tid}&frame={with_fp['index']}&max_frames=5")
        self.assertLessEqual(len(h["frames"]), 5)
        row = next(r for r in h["frames"] if r["index"] == with_fp["index"])
        self.assertTrue(row["present"])
        self.assertEqual(row["status"], "FP")

    def test_errors(self):
        self.get(f"/runs/sens/track/{SEQ}", 400)                  # no track
        self.get(f"/runs/sens/track/{SEQ}?track=abc", 400)
        self.get("/runs/sens/track/seq_9999?track=1", 404)
        self.get("/runs/sens/fp/seq_9999", 404)
        self.get(f"/runs/sens/fp/{SEQ}?score_thr=7", 400)
        self.get(f"/runs/sens_nogt/fp/{SEQ}")                     # no GT: no FPs, still answers
        self.get(f"/runs/sens/track/{SEQ}?track=1&frame=99999", 400)   # not silently frame 0


if __name__ == "__main__":
    unittest.main()
