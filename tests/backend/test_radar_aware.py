"""1v5r (camera + radar) handling: metric FOV sectors, the camera-count aware FOV-border rule, per-sector summary rows,
radar/lidar share split, radar evidence fallback -- on the tiny_1v5r_gt fixture, with explicit GT (lidar) regressions."""
import math
import unittest
from types import SimpleNamespace as NS

from gtdebug_backend import fov
from gtdebug_backend.fov import camera_edges
from gtdebug_backend.hypotheses import FrameContext, Params, h_fov_border
from gtdebug_backend.store import Store
from gtdebug_backend.studies import run_studies
from gtdebug_backend.summary import run_summary
from helpers import tiny_1v5r_gt_runs

SECTORS = {"fc1": [-55.8, 55.8], "radar-only": [55.8, -55.8]}


class FovMath(unittest.TestCase):
    def test_sector_is_ccw_from_to_and_edges_inclusive(self):
        r = fov.normalize_ranges(SECTORS)
        self.assertEqual(fov.sector_of(0.0, r), "fc1")
        self.assertEqual(fov.sector_of(55.8, r), "fc1")          # edge: first declared sector wins
        self.assertEqual(fov.sector_of(55.9, r), "radar-only")
        self.assertEqual(fov.sector_of(180.0, r), "radar-only")
        self.assertEqual(fov.sector_of(-179.0, r), "radar-only")
        self.assertEqual(fov.sector_of(-56.0, r), "radar-only")
        self.assertEqual(fov.sector_of(10.0, {"narrow": (20.0, 30.0)}), fov.OUTSIDE)

    def test_invalid_ranges_are_dropped_not_raised(self):
        r = fov.normalize_ranges({"ok": [-10, 10], "full": [-180, 180], "big": [0, 400], "short": [1], "nan": [float("nan"), 1],
                                  "txt": ["a", "b"]})
        self.assertEqual(list(r), ["ok"])
        self.assertEqual(fov.normalize_ranges(None), {})
        self.assertEqual(fov.normalize_ranges([1, 2]), {})

    def test_camera_edges_and_radar_sector_names(self):
        r = fov.normalize_ranges(SECTORS)
        self.assertEqual(fov.camera_edges(r, ["FC1"]), [-55.8, 55.8])
        self.assertEqual(fov.camera_edges(r, ["other"]), [])
        self.assertTrue(fov.is_radar_sector("radar-only") and not fov.is_radar_sector("fc1"))

    def test_real_camera_ids_map_to_the_reference_sector_names(self):
        r = fov.normalize_ranges(SECTORS)
        # the capture ids are <sensor>_<index> (hooks.py), the reference sector is the camera name (V5 model.py:400-403)
        self.assertEqual(fov.camera_edges(r, ["camera_fc1_0"]), [-55.8, 55.8])
        self.assertEqual(fov.camera_edges(r, ["CAMERA_FC1_0"]), [-55.8, 55.8])
        self.assertEqual(fov.camera_edges(r, ["fc1", "fc1_trifocal_cnn_wide"]), [-55.8, 55.8])   # one sector, one pair of edges
        self.assertEqual(fov.camera_edges(r, ["camera_fc10_0"]), [])        # whole tokens only
        self.assertEqual(fov.camera_edges(r, ["camera_tv_front_0"]), [])
        self.assertEqual(fov.camera_edges({"radar-only": (55.8, -55.8)}, ["camera_radar_only_0"]), [])   # never a camera
        self.assertEqual(fov.sector_cameras(r, ["camera_fc1_0", "camera_tv_front_0"]), {"fc1": ["camera_fc1_0"]})

    def test_explicit_sector_cameras_win_over_name_matching(self):
        r = fov.normalize_ranges(SECTORS)
        self.assertEqual(fov.camera_edges(r, ["cam_a"], {"fc1": ["cam_a"]}), [-55.8, 55.8])
        self.assertEqual(fov.camera_edges(r, ["camera_fc1_0"], {"fc1": ["other"]}), [])   # the capture's mapping is the truth

    def test_radar_disagreement_only_judges_camera_visible_detections(self):
        self.assertEqual(fov.radar_disagreement(1, 0), 1)       # a camera sees it, the radar has no points in the box
        self.assertEqual(fov.radar_disagreement(1, 5), 0)
        self.assertIsNone(fov.radar_disagreement(0, 5))         # radar-only sector: radar is the only sensor
        self.assertIsNone(fov.radar_disagreement(0, 0))
        self.assertIsNone(fov.radar_disagreement(None, 3))
        self.assertIsNone(fov.radar_disagreement(2, None))

    def test_border_zone_single_camera_is_not_every_detection(self):
        edges = [-55.8, 55.8]
        # the old rule ("valid in <= 1 camera") flagged every detection of a 1-camera run
        self.assertIsNone(fov.border_zone(1, 1, 0.0, edges, 1))                 # centre of the view: not a border
        self.assertEqual(fov.border_zone(1, 1, 53.0, edges, 1), "fov_border")   # within 5 deg of the edge
        self.assertEqual(fov.border_zone(1, 1, -58.0, edges, 1), "fov_border")
        self.assertIsNone(fov.border_zone(1, 1, 40.0, edges, 1))
        self.assertEqual(fov.border_zone(0, 1, 120.0, edges, 1), "out_of_view")
        self.assertIsNone(fov.border_zone(1, 1, 53.0, [], 1))                   # no sector in the manifest: cannot tell
        self.assertIsNone(fov.border_zone(None, 1, 0.0, edges, 1))

    def test_border_zone_wraps_around_180(self):
        self.assertEqual(fov.border_zone(1, 1, -178.0, [179.0], 1), "fov_border")

    def test_border_zone_several_cameras_keeps_the_old_rule(self):
        self.assertEqual(fov.border_zone(1, 5, 0.0, [], 1), "fov_border")
        self.assertEqual(fov.border_zone(0, 5, 0.0, [], 1), "out_of_view")
        self.assertIsNone(fov.border_zone(2, 5, 0.0, [], 1))
        self.assertIsNone(fov.border_zone(3, 5, 0.0, [], 2))
        self.assertEqual(fov.border_zone(2, 5, 0.0, [], 2), "fov_border")


def _ctx(valid, cams, x, y, edges, p=None):
    det = {"id": 0, "query": 3, "center": [x, y, 0.0]}
    m = NS(det_status=["FP"])
    return FrameContext({"detections": [det], "gt": []}, m, p or Params(), 8, cams,
                        cam_valid_last=lambda slot: valid, fov_edges_deg=edges)


class HypothesisRule(unittest.TestCase):
    def test_single_camera_centre_detection_is_not_fov_border(self):
        self.assertIsNone(h_fov_border(_ctx([1], ["fc1"], 30.0, 1.0, [-55.8, 55.8]), 0))

    def test_single_camera_out_of_view_and_edge(self):
        ev = h_fov_border(_ctx([0], ["fc1"], -20.0, 5.0, [-55.8, 55.8]), 0)
        assert ev is not None
        self.assertEqual(ev["zone"], "out_of_view")
        edge = h_fov_border(_ctx([1], ["fc1"], 10.0, 14.5, [-55.8, 55.8]), 0)   # azimuth 55.4 deg
        assert edge is not None
        self.assertEqual(edge["zone"], "fov_border")
        self.assertAlmostEqual(edge["azimuth_deg"], math.degrees(math.atan2(14.5, 10.0)), places=3)

    def test_gt_five_cameras_unchanged(self):
        cams = ["a", "b", "c", "d", "e"]
        self.assertIsNotNone(h_fov_border(_ctx([1, 0, 0, 0, 0], cams, 30.0, 0.0, []), 0))
        self.assertIsNone(h_fov_border(_ctx([1, 1, 0, 0, 0], cams, 30.0, 0.0, []), 0))


class Tiny1v5rGt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = tiny_1v5r_gt_runs()
        st = Store(t["runs_dir"])
        cls.rn = st.get(t["run_id"])
        cls.gt_rn = st.get("tiny_gt_lidar")
        cls.p = Params()
        cls.doc = run_studies(cls.rn, cls.p)

    def study(self, sid):
        return next(r for r in self.doc["results"] if r["study_id"] == sid)

    def test_manifest_fields_reach_the_profile(self):
        self.assertEqual(self.rn.manifest["schema_version"], "1.5.0")
        self.assertEqual(self.rn.profile["fov_metric_ranges_deg"], SECTORS)
        self.assertEqual(self.rn.profile["label_stream"], "LABEL_DYO")
        self.assertEqual(self.rn.profile["radar_detection_range"], [[-96.0, 192.0], [-48.0, 48.0]])
        self.assertEqual([g["kind"] for g in self.rn.profile["slot_groups"]], ["radar", "learned", "memory"])
        self.assertEqual([g["count"] for g in self.rn.profile["slot_groups"]], [32, 256, 192])
        self.assertEqual(len(self.rn.camera_ids), 1)

    def test_real_format_camera_id_gives_sector_edges_and_a_border_share(self):
        self.assertEqual(self.rn.camera_ids, ["camera_fc1_0"])             # hooks.py: f"{sensor}_{idx}"
        self.assertEqual(camera_edges(self.rn.fov_sectors, self.rn.camera_ids, self.rn.fov_sector_cameras),
                         [-55.8, 55.8])
        r = self.study("sm.fov_border_share")
        title = r["findings"][0]["title"]
        self.assertIn("metric FOV sector edge", title)
        self.assertNotIn("no manifest FOV sector", title)
        # edge-zone detections exist in the fixture (a sector edge within the margin), so they are counted, not only out-of-view
        zone_count = r["findings"][0]["metrics"]["n"]
        n_oov = int(title.split("(")[1].split(")")[0])
        self.assertGreaterEqual(zone_count, n_oov)

    def test_fov_border_share_is_below_100_percent_with_one_camera(self):
        r = self.study("sm.fov_border_share")
        self.assertEqual(r["status"], "ok", r.get("reason"))
        share = r["findings"][0]["metrics"]["share"]
        self.assertLess(share, 1.0)
        self.assertGreater(share, 0.0)   # detections behind the vehicle are out of the camera view

    def test_every_row_has_a_sector_and_per_sector_rows_add_up(self):
        s = run_summary(self.rn, self.p)
        ps = s["per_sector"]
        self.assertEqual([r["sector"] for r in ps], ["fc1", "radar-only"])
        t = s["totals"]
        self.assertEqual(sum(r["tp"] for r in ps), t["tp"])
        self.assertEqual(sum(r["fp"] for r in ps), t["fp"])
        self.assertEqual(sum(r["fn"] for r in ps), t["fn"])
        for r in ps:
            self.assertEqual(r["precision"], round(r["tp"] / (r["tp"] + r["fp"]), 4))
            self.assertEqual(r["recall"], round(r["tp"] / (r["tp"] + r["fn"]), 4))
        self.assertEqual(s["fov_sectors"], SECTORS)

    def test_fov_sector_rows_and_breakdown_dimension(self):
        from gtdebug_backend.studies.context import RunContext
        ctx = RunContext(self.rn, self.p)
        fps = [r for r in ctx.det_rows() if r["status"] == "FP"]
        self.assertTrue(fps)
        self.assertTrue(all(r["fov_sector"] in ("fc1", "radar-only") for r in fps))
        self.assertTrue(all(r["fov_sector"] in ("fc1", "radar-only") for r in ctx.gt_rows()))
        self.assertEqual(self.study("bd.precision.by_fov_sector")["status"], "ok")
        self.assertEqual(self.study("bd.recall.by_fov_sector")["status"], "ok")

    def test_label_stream_is_radar_independent_gt_stream(self):
        self.assertEqual(self.rn.profile["label_stream"], "LABEL_DYO")


class PerSectorDelta(unittest.TestCase):
    """rc.per_sector_delta: a sector without detections has precision None = missing, not 0."""

    @staticmethod
    def _run(rows):
        from gtdebug_backend.studies import s_compare_data as SC
        a = {"per_sector": [{"sector": k, "precision": v[0], "recall": v[1]} for k, v in rows[0].items()]}
        b = {"per_sector": [{"sector": k, "precision": v[0], "recall": v[1]} for k, v in rows[1].items()]}
        from unittest import mock
        with mock.patch.object(SC, "_totals", side_effect=lambda run, p: a if run == "A" else b):
            return SC.per_sector_delta(NS(run="A", run_b="B", p=None), None)

    def test_none_precision_is_missing_not_zero(self):
        out = self._run(({"fc1": (0.9, 0.8), "radar-only": (None, 0.5)},
                         {"fc1": (0.9, 0.8), "radar-only": (0.6, 0.5)}))
        row = {r["sector"]: r for r in out[0]["evidence"]["sectors"]}["radar-only"]
        self.assertIsNone(row["d_precision"])          # was +60 points when None was read as 0
        self.assertEqual(row["d_recall"], 0.0)
        self.assertEqual(out[0]["severity"], "info")
        self.assertIn("n/a", self._run(({"s": (None, 0.5)}, {"s": (0.6, 0.4)}))[0]["title"])

    def test_nothing_comparable_is_skipped(self):
        from gtdebug_backend.studies.core import Skip
        with self.assertRaises(Skip):
            self._run(({"s": (None, None)}, {"s": (None, None)}))


class GtLidarStaysSupported(unittest.TestCase):
    """The lidar GT fixture has no FOV sectors and keeps the multi-camera behaviour."""

    @classmethod
    def setUpClass(cls):
        t = tiny_1v5r_gt_runs()
        cls.rn = Store(t["runs_dir"]).get("tiny_gt_lidar")

    def test_no_sectors_no_per_sector_rows_and_dimension_skipped(self):
        self.assertEqual(self.rn.fov_sectors, {})
        self.assertIsNone(self.rn.profile["label_stream"])
        s = run_summary(self.rn, Params())
        self.assertEqual(s["per_sector"], [])
        doc = run_studies(self.rn, Params())
        r = next(x for x in doc["results"] if x["study_id"] == "bd.precision.by_fov_sector")
        self.assertEqual(r["status"], "skipped")

    def test_five_cameras_use_the_few_cameras_rule(self):
        self.assertEqual(len(self.rn.camera_ids), 5)
        doc = run_studies(self.rn, Params())
        r = next(x for x in doc["results"] if x["study_id"] == "sm.fov_border_share")
        self.assertEqual(r["status"], "ok", r.get("reason"))
        self.assertIn("cameras", r["findings"][0]["title"])


class RadarShareAndEvidence(unittest.TestCase):
    """Radar/lidar share split (sm.lidar_share vs sm.radar_share), qs.emitted_once and the radar evidence fallback."""

    @classmethod
    def setUpClass(cls):
        t = tiny_1v5r_gt_runs()
        cls.t = t
        st = Store(t["runs_dir"])
        cls.doc = run_studies(st.get(t["run_id"]), Params())
        cls.gt_doc = run_studies(st.get("tiny_gt_lidar"), Params())

    @staticmethod
    def study(doc, sid):
        return next(r for r in doc["results"] if r["study_id"] == sid)

    def test_1v5r_bev_map_is_radar_not_lidar(self):
        self.assertEqual(self.study(self.doc, "sm.lidar_share")["status"], "skipped")
        r = self.study(self.doc, "sm.radar_share")
        self.assertEqual(r["status"], "ok", r.get("reason"))
        self.assertGreater(r["findings"][0]["metrics"]["mean"], 0.0)

    def test_gt_run_reports_lidar_and_radar_separately(self):
        lid = self.study(self.gt_doc, "sm.lidar_share")
        rad = self.study(self.gt_doc, "sm.radar_share")
        self.assertEqual((lid["status"], rad["status"]), ("ok", "ok"))
        self.assertLess(lid["findings"][0]["metrics"]["mean"] + rad["findings"][0]["metrics"]["mean"], 1.0)

    def test_emitted_once_reports_slots_outside_the_selection(self):
        r = self.study(self.doc, "qs.emitted_once")
        self.assertEqual(r["status"], "ok", r.get("reason"))
        m = r["findings"][0]["metrics"]
        self.assertGreater(m["outside"], 0)
        self.assertGreater(m["one_frame_ids"], 0)
        self.assertEqual(m["memory_size"], 192)
        self.assertLess(m["share"], 0.5)

    def test_emitted_once_text_does_not_promise_zero_for_equal_sizes(self):
        from gtdebug_backend.studies.core import REGISTRY
        how = REGISTRY["qs.emitted_once"].how_to_read
        self.assertIn("above-threshold detections of the frame", how)          # the rank is among the kept detections
        self.assertIn("can differ even when the sizes match", how)
        self.assertNotIn("is 0 by construction", how)

    def test_radar_proposals_study_reports_parked_slots_and_the_capture_check(self):
        r = self.study(self.doc, "qs.radar_proposals")
        self.assertEqual(r["status"], "ok", r.get("reason"))
        m = r["findings"][0]["metrics"]
        self.assertGreater(m["parked"], 0)
        self.assertLess(m["parked"], m["slot_frames"])             # some slots are live proposals
        self.assertGreater(m["unparked_with_detection"], 0)
        self.assertGreater(m["corr_proposal_final"], 0.3)          # objects: a strong proposal gives a strong slot
        ev = r["findings"][0]["evidence"]
        self.assertIsNotNone(ev["proposal_score_tp"]["median"])    # GT run: TP proposals are described
        chk = r["findings"][1]                                     # r.prop.ref_err: the capture repeats the model
        self.assertEqual(chk["severity"], "info")
        self.assertEqual(chk["metrics"]["max_ref_err_m"], 0.0)
        # the lidar GT run has no proposals: skipped, not failed
        self.assertEqual(self.study(self.gt_doc, "qs.radar_proposals")["status"], "skipped")

    def test_evidence_uses_radar_points_without_lidar(self):
        import os

        from gtdebug_backend.evidence.analysis import EvidenceAnalysis
        from gtdebug_backend.evidence.domain import MatchConfig
        from gtdebug_backend.evidence.materialize import MaterializeRequest, dataset_dir, materialize
        from gtdebug_backend.evidence.stores import open_query_engine
        from helpers import tmpdir
        ev = os.path.join(tmpdir(), "evidence")
        materialize(MaterializeRequest(runs=[self.t["run_id"]], dataset_version="v5r", evidence_dir=ev,
                                       runs_dir=self.t["runs_dir"], store="sqlite"))
        q = open_query_engine(dataset_dir(ev, "v5r"), max_limit=5_000_000)
        n, lid, rad, dis = q.execute("SELECT COUNT(*), COUNT(lidar_points_in_pred_box), COUNT(radar_points_in_pred_box), "
                                     "COUNT(sensor_disagreement) FROM fp_forensics").rows[0]
        self.assertGreater(n, 0)
        self.assertEqual(lid, 0)            # no lidar in this run
        self.assertGreater(rad, 0)
        self.assertGreater(dis, 0)          # sensor_disagreement now comes from the radar points
        # ... but never for a detection no camera sees (radar-only sector): radar points there are not a disagreement
        bad = q.execute("SELECT COUNT(*) FROM fp_forensics f JOIN prediction p ON p.pred_key = f.pred_key "
                        "WHERE p.cams_visible = 0 AND f.sensor_disagreement IS NOT NULL").rows[0][0]
        self.assertEqual(bad, 0)
        seen = q.execute("SELECT COUNT(*) FROM fp_forensics f JOIN prediction p ON p.pred_key = f.pred_key "
                         "WHERE p.cams_visible = 0").rows[0][0]
        self.assertGreater(seen, 0)         # the fixture has such detections, so the check above is not vacuous
        fx = EvidenceAnalysis(open_query_engine(dataset_dir(ev, "v5r"), max_limit=5_000_000)).forensics(
            self.t["run_id"], MatchConfig().id)
        cases = [c for c in fx["cases"] if c["kind"] == "high_sensor_evidence"]
        self.assertTrue(cases)
        self.assertTrue(all("radar points" in c["why"] for c in cases), [c["why"] for c in cases])


if __name__ == "__main__":
    unittest.main()
