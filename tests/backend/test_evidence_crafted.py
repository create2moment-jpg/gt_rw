"""Evidence platform on a hand-crafted bundle: cohort metrics vs hand-computed values, FP categories, sensor
evidence columns (schema 1.2 point tensors), ego kinematics, track state, conflicts.

Scene (6 frames, 0.1 s apart, ego driving +x at 10 m/s, no rotation):
  g0 car (10, 5)   track 0, manual          g1 car (40, -3)  track 1       g2 pedestrian (20, 10) track 2
  ignore box (60, 20) 10 x 10 m
Model A ("model_a"):
  d0 car  0.9  g0 + (0.3, 0)  track 10 (frames 0-3), track 13 (frames 4-5)  -> 6 TP, 1 ID switch (frame 4)
  d1 car  0.8  g1 + (0, 0.4)  track 11 frames 0-2; frames 3-5 at (40, 5)    -> 3 TP, then a 3-frame FP run (persistent)
  d2 car  0.7  (30, 15)       track 12, all frames                          -> ghost track (never TP), 6 FP
  d3 car  0.6  (10.5, 5)      track -1                                      -> duplicate of d0, 6 FP
  d4 ped  0.5  (80, -30)      frame 0 only                                  -> instantaneous FP
  d6 ped  0.5  (60, 20)       frame 1 only, inside the ignore box           -> FP in an ignore region
  d5 car  0.1  (0, -20)                                                     -> BELOW
  g2 is never detected (6 FN).
Model B ("model_b"): perfect for g0, g1, g2, no FP.

The tests run once per evidence store implementation (SQLite, DuckDB + Parquet).
"""
import math
import os
import shutil
import unittest
from typing import Any

from helpers import BundleBuilder, det, gt, tmpdir
from gtdebug_backend.evidence.analysis import EvidenceAnalysis, mcnemar_exact_p, wilson
from gtdebug_backend.evidence.domain import ConflictError, MatchConfig
from gtdebug_backend.evidence.materialize import MaterializeRequest, dataset_dir, materialize
from gtdebug_backend.evidence.stores import duckdb_available, open_query_engine

SENSORS = [{"id": "lidar_top", "kind": "lidar", "fields": ["x", "y", "z", "intensity"]},
           {"id": "radar_front", "kind": "radar", "fields": ["x", "y", "z", "rcs", "radial_velocity_over_ground"]}]


def pose(x):
    return [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def scene_gts():
    g0 = gt(0, 0, 10.0, 5.0, track_id=0)
    g0["manual"] = True
    return [g0, gt(1, 0, 40.0, -3.0, track_id=1), gt(2, 2, 20.0, 10.0, track_id=2, size=(0.7, 0.7, 1.75)),
            gt(3, 0, 60.0, 20.0, track_id=-1, ignore=True, size=(10.0, 10.0, 3.0))]


def sensor_tensors():
    lidar = []
    for k in range(7):  # 7 points inside g0's 3D box
        lidar += [9.0 + 0.3 * k, 4.8, 0.5, 1.0]
    lidar += [10.0, 5.0, 5.0, 1.0]       # inside g0's footprint but above the box: not counted
    lidar += [30.0, 15.0, 0.7, 1.0, 30.2, 15.1, 0.8, 1.0]  # 2 points inside the ghost prediction d2
    lidar += [100.0, 40.0, 0.0, 1.0]     # far away
    radar = [40.0, -3.2, 0.0, 10.0, 1.0, 40.5, -2.8, 3.0, 20.0, -3.0]  # 2 points in g1 (z ignored for radar)
    return [("s0.lidar_top.points", "f32", [len(lidar) // 4, 4], lidar),
            ("s0.radar_front.points", "f32", [len(radar) // 5, 5], radar)]


def write_model(runs_dir, run_id, which, gts_fn=scene_gts):
    b = BundleBuilder(runs_dir, run_id, nl=8, nm=4)
    b.model_extra = {"sensors": SENSORS}
    for t in range(6):
        if which == "a":
            g1_det = (40.0, -2.6) if t < 3 else (40.0, 5.0)
            dets = [det(0, 0, 0, 0.9, 10.3, 5.0, track_id=10 if t < 4 else 13),
                    det(1, 1, 0, 0.8, *g1_det, track_id=11),
                    det(2, 2, 0, 0.7, 30.0, 15.0, track_id=12),
                    det(3, 3, 0, 0.6, 10.5, 5.0, track_id=-1),
                    det(5, 5, 0, 0.1, 0.0, -20.0)]
            if t == 0:
                dets.append(det(4, 4, 2, 0.5, 80.0, -30.0))
            if t == 1:
                dets.append(det(6, 6, 2, 0.5, 60.0, 20.0))
        else:
            dets = [det(0, 0, 0, 0.95, 10.0, 5.1, track_id=20), det(1, 1, 0, 0.9, 40.0, -3.0, track_id=21),
                    det(2, 2, 2, 0.8, 20.0, 10.0, track_id=22, size=(0.7, 0.7, 1.75))]
        b.add_frame("s1", t, gts_fn(), dets, tensors=sensor_tensors(),
                    extra={"timestamp_ns": t * 100_000_000, "ego_pose": pose(t * 1.0)})
    b.write()
    return b.dir


class _CraftedEvidence:
    STORE = "sqlite"
    assertEqual: Any
    assertAlmostEqual: Any
    assertIsNone: Any
    assertIn: Any
    assertTrue: Any
    assertGreater: Any
    assertRaises: Any

    @classmethod
    def setUpClass(cls):
        if cls.STORE == "duckdb" and not duckdb_available():
            raise unittest.SkipTest("duckdb / pyarrow not installed")
        root = tmpdir()
        cls.runs = os.path.join(root, "runs")
        cls.ev = os.path.join(root, "evidence")
        write_model(cls.runs, "model_a", "a")
        write_model(cls.runs, "model_b", "b")
        cls.rep = materialize(MaterializeRequest(runs=["model_a", "model_b"], dataset_version="crafted",
                                                 evidence_dir=cls.ev, runs_dir=cls.runs,
                                                 match_configs=[MatchConfig()], store=cls.STORE))
        cls.q = open_query_engine(dataset_dir(cls.ev, "crafted"), max_limit=1_000_000)
        cls.a = EvidenceAnalysis(cls.q)

    def one(self, sql):
        return self.q.execute(sql).dicts()

    def test_counts(self):
        t = self.rep["tables"]
        self.assertEqual(t["object_state"], 24)
        self.assertEqual(t["frame_state"], 6)
        self.assertEqual(t["track_state"], 3)
        self.assertEqual(t["prediction"], 5 * 6 + 2 + 3 * 6)
        self.assertEqual(t["model"], 2)

    def test_ego_and_timing(self):
        rows = self.one("SELECT * FROM frame_state ORDER BY frame_index")
        for r in rows:
            self.assertAlmostEqual(r["ego_speed_m_s"], 10.0, places=3)
            self.assertAlmostEqual(r["ego_yaw_rate_deg_s"], 0.0, places=6)
            self.assertAlmostEqual(r["ego_accel_m_s2"], 0.0, places=6)
        self.assertIsNone(rows[0]["frame_interval_s"])
        self.assertAlmostEqual(rows[1]["frame_interval_s"], 0.1)
        self.assertAlmostEqual(rows[1]["sampling_frequency_hz"], 10.0)
        self.assertEqual(rows[5]["temporal_window_frames"], 6)
        self.assertAlmostEqual(rows[5]["temporal_window_seconds"], 0.5)
        self.assertEqual(rows[0]["lidar_points_total"], 11)
        self.assertEqual(rows[0]["radar_points_total"], 2)

    def test_object_state_geometry_and_sensors(self):
        g0 = self.one("SELECT * FROM object_state WHERE gt_id = 0 AND frame_index = 2")[0]
        self.assertAlmostEqual(g0["distance_m"], math.hypot(10, 5), places=3)
        self.assertAlmostEqual(g0["azimuth_deg"], math.degrees(math.atan2(5, 10)), places=3)
        self.assertEqual(g0["side"], "left")
        self.assertEqual(g0["lateral_m"], 5.0)
        self.assertEqual(g0["class"], "car")
        self.assertEqual(g0["manual"], 1)
        self.assertEqual(g0["lidar_points_in_gt_box"], 7)
        self.assertEqual(g0["radar_points_in_gt_box"], 0)
        self.assertAlmostEqual(g0["track_age_s"], 0.2)
        self.assertEqual(g0["track_age_frames"], 3)
        self.assertAlmostEqual(g0["observation_gap_s"], 0.1)
        self.assertIsNone(g0["cams_visible"])          # BundleBuilder frames carry no camera calibration
        g1 = self.one("SELECT * FROM object_state WHERE gt_id = 1 AND frame_index = 0")[0]
        self.assertEqual(g1["side"], "right")
        self.assertEqual(g1["radar_points_in_gt_box"], 2)
        self.assertAlmostEqual(g1["radar_rcs_mean_dbsm"], 15.0)
        self.assertAlmostEqual(g1["radar_doppler_residual_m_s"], 2.0)  # |1 - 0| and |-3 - 0|
        self.assertEqual(g1["visible"], 0)              # no lidar points, no cameras -> not visible
        self.assertEqual(g1["nearby_gt_count"], 0)
        ign = self.one("SELECT * FROM object_state WHERE ignore = 1")
        self.assertEqual(len(ign), 6)
        d2 = self.one("SELECT lidar_points_in_pred_box, radar_points_in_pred_box FROM prediction "
                      "WHERE model_id = 'model_a' AND det_id = 2 AND frame_index = 0")[0]
        self.assertEqual(d2["lidar_points_in_pred_box"], 2)
        below = self.one("SELECT lidar_points_in_pred_box FROM prediction WHERE model_id = 'model_a' AND det_id = 5")[0]
        self.assertEqual(below["lidar_points_in_pred_box"], 0)  # score 0.1 >= pred_evidence_min_score (0.1)
        ign_fp = self.one("SELECT in_ignore_region FROM prediction WHERE model_id = 'model_a' AND det_id = 6")[0]
        self.assertEqual(ign_fp["in_ignore_region"], 1)

    def test_track_state(self):
        rows = {r["track_id"]: r for r in self.one("SELECT * FROM track_state")}
        self.assertEqual(rows[0]["num_frames"], 6)
        self.assertAlmostEqual(rows[0]["age_s"], 0.5)
        self.assertEqual(rows[0]["num_gaps"], 0)
        self.assertEqual(rows[0]["invisible_frames"], 0)  # lidar points in every frame
        self.assertEqual(rows[1]["occlusion_episodes"], 1)  # never visible: one episode over the whole track
        self.assertEqual(rows[0]["manual_fraction"], 1.0)

    def test_cohort_all_vs_hand_computed(self):
        r = self.a.cohort_eval(None, ["model_a", "model_b"], fp_mode="all")
        a, b = r["models"]
        self.assertEqual(r["population"]["size"], 18)
        self.assertEqual((a["tp"], a["fn"], a["fp"]), (9, 9, 16))   # the ignore-region FP is excluded
        self.assertAlmostEqual(a["recall"], 0.5)
        self.assertEqual(a["recall_ci95"], wilson(9, 18))
        self.assertAlmostEqual(a["precision"], 9 / 25, places=6)
        self.assertAlmostEqual(a["loc_err_m"]["mean"], (6 * 0.3 + 3 * 0.4) / 9, places=4)
        self.assertAlmostEqual(a["loc_err_m"]["median"], 0.3, places=4)
        self.assertEqual(a["fp_categories"], {"duplicate": 6, "ghost_track": 6, "instantaneous": 1, "persistent": 3})
        tr = a["tracking"]
        self.assertEqual((tr["num_tracks"], tr["mostly_tracked"], tr["partially_tracked"], tr["mostly_lost"]), (3, 1, 1, 1))
        self.assertEqual(tr["id_switches"], 1)
        self.assertEqual(tr["fragmentations"], 0)
        self.assertEqual((b["tp"], b["fn"], b["fp"]), (18, 0, 0))
        self.assertEqual(b["precision"], 1.0)
        c = r["comparisons"][0]
        self.assertEqual((c["both_tp"], c["baseline_only_tp"], c["candidate_only_tp"], c["both_fn"]), (9, 0, 9, 0))
        self.assertAlmostEqual(c["mcnemar_p"], 2 / 2 ** 9, places=6)
        self.assertAlmostEqual(c["recall_delta"], 0.5)
        incl = self.a.cohort_eval(None, ["model_a"], fp_mode="all", exclude_ignore_region_fps=False)
        self.assertEqual(incl["models"][0]["fp"], 17)

    def test_cohort_predicate_fp_restriction(self):
        r = self.a.cohort_eval("class = 'car'", ["model_a"])
        m = r["models"][0]
        self.assertEqual(r["fp_mode_resolved"], "auto")
        self.assertEqual((m["tp"], m["fn"], m["fp"]), (9, 3, 15))
        self.assertAlmostEqual(m["precision"], 9 / 24, places=6)
        near = self.a.cohort_eval("distance_m < 15", ["model_a"])["models"][0]
        self.assertEqual((near["tp"], near["fn"], near["fp"]), (6, 0, 6))  # only the duplicate lies within 15 m
        # GT-only column -> FPs within 2 x dist_thr of the cohort objects (the duplicate next to g0)
        man = self.a.cohort_eval("manual = 1", ["model_a"])
        self.assertEqual(man["fp_mode_resolved"], "near_cohort")
        self.assertEqual(man["models"][0]["fp"], 6)
        sep = self.a.cohort_eval("class = 'car'", ["model_a"], fp_mode="predicate", fp_where="score >= 0.75")
        self.assertEqual(sep["models"][0]["fp"], 3)  # d1's persistent run (0.8)

    def test_fp_categories_and_hypotheses(self):
        rows = self.one("SELECT det_id, frame_index, category, hypotheses, fp_run_frames, fp_run_position, chain_kind, "
                        "track_lifetime_frames, track_tp_frames FROM fp_forensics WHERE model_id = 'model_a' "
                        "ORDER BY frame_index, det_id")
        by = {(r["det_id"], r["frame_index"]): r for r in rows}
        self.assertEqual(by[(2, 0)]["category"], "ghost_track")
        self.assertEqual(by[(2, 0)]["track_lifetime_frames"], 6)
        self.assertEqual(by[(2, 0)]["track_tp_frames"], 0)
        self.assertEqual(by[(3, 0)]["category"], "duplicate")
        self.assertIn("duplicate", by[(3, 0)]["hypotheses"])
        self.assertEqual(by[(1, 3)]["category"], "persistent")
        self.assertEqual((by[(1, 5)]["fp_run_frames"], by[(1, 5)]["fp_run_position"]), (3, 3))
        self.assertEqual(by[(1, 3)]["track_tp_frames"], 3)
        self.assertEqual(by[(4, 0)]["category"], "instantaneous")
        self.assertIn("background", by[(4, 0)]["hypotheses"])
        self.assertEqual(by[(4, 0)]["chain_kind"], "spatial")
        self.assertIn("ignore_region", by[(6, 1)]["hypotheses"])
        self.assertEqual(len(rows), 17)

    def test_forensics_cases(self):
        f = self.a.forensics("model_a", baseline_model_id="model_b", top_n=3)
        self.assertEqual(f["total_fp"], 17)
        kinds = {c["kind"] for c in f["cases"]}
        for k in ("highest_confidence", "longest_lived", "high_sensor_evidence", "ghost_track", "model_regression"):
            self.assertIn(k, kinds)
        hs = [c for c in f["cases"] if c["kind"] == "high_sensor_evidence"][0]
        self.assertEqual((hs["det_id"], hs["lidar_points_in_pred_box"]), (3, 7))  # the duplicate sits on g0's points
        top = [c for c in f["cases"] if c["kind"] == "highest_confidence"][0]
        self.assertEqual(top["det_id"], 1)
        self.assertTrue(top["link"].startswith("#/investigation?run=model_a&seq=s1&frame="))
        self.assertIn("&det=1", top["link"])
        self.assertEqual(f["regression"]["new_fp_count"], 17)
        self.assertEqual(f["regression"]["regressed_gt_count"], 9)  # TP for model_b, FN for model_a
        self.assertGreater(len(f["concentrations"]["features"]), 5)

    def test_wilson_and_mcnemar(self):
        lo, hi = wilson(9, 18)
        self.assertAlmostEqual(lo, 0.29031, places=5)  # p = 0.5, n = 18, z = 1.96: 0.5 -/+ 0.20969
        self.assertAlmostEqual(hi, 0.70969, places=5)
        self.assertIsNone(wilson(0, 0))
        self.assertEqual(wilson(5, 5)[1], 1.0)
        self.assertEqual(mcnemar_exact_p(0, 0), None)
        self.assertAlmostEqual(mcnemar_exact_p(1, 1), 1.0)

    def test_scene_conflict_and_subset(self):
        def moved():
            g = scene_gts()
            g[0]["center"] = [11.0, 5.0, 0.75]
            return g
        write_model(self.runs, "model_c", "b", moved)
        with self.assertRaises(ConflictError):
            materialize(MaterializeRequest(runs=["model_c"], dataset_version="crafted", evidence_dir=self.ev,
                                           runs_dir=self.runs, store=self.STORE))
        shutil.rmtree(os.path.join(self.runs, "model_c"))


class CraftedEvidenceSQLiteTests(_CraftedEvidence, unittest.TestCase):
    STORE = "sqlite"


class CraftedEvidenceDuckDBTests(_CraftedEvidence, unittest.TestCase):
    STORE = "duckdb"
