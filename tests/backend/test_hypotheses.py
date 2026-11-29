"""Each FP hypothesis code is triggered by a crafted frame (and not by the others)."""
import os
import unittest

from helpers import BundleBuilder, det, gt, tmpdir
from gtdebug_backend.analysis import analyze_frame, params_from_query
from gtdebug_backend.hypotheses import CODES, LABELS
from gtdebug_backend.store import Store

NL, NM, L, C = 8, 4, 2, 3
N = NL + NM


def tensors(layer_scores: dict, cam_valid_last: dict):
    """q.layer.score [L,N] and q.layer.cam_valid [L,N,C]; defaults: flat scores, 2 cams valid."""
    score = []
    for li in range(L):
        for n in range(N):
            score.append(layer_scores.get(n, [0.9] * L)[li])
    valid = []
    for li in range(L):
        for n in range(N):
            valid.extend(cam_valid_last.get(n, [1, 1, 0]) if li == L - 1 else [1, 1, 1])
    return [("q.layer.score", "f32", [L, N], score), ("q.layer.cam_valid", "u8", [L, N, C], valid),
            ("x.unknown_extra", "f32", [2], [1.0, 2.0])]


def build(root):
    b = BundleBuilder(os.path.join(root, "runs"), "hyp", nl=NL, nm=NM, layers=L)
    gts = [gt(0, 0, 10, 0), gt(1, 0, 30, 0), gt(2, 2, 50, 5, size=(0.7, 0.7, 1.7)),
           gt(3, 0, 70, 0, ignore=True, track_id=-1, size=(10, 6, 2)), gt(4, 0, 110, 0)]
    # frame 0: slot 0 TP on g0, slot 1 FP far away; memory for frame 1 = [1, 0, 2, 3]
    b.add_frame("s1", 0, gts, [det(0, 0, 0, 0.9, 10, 0), det(1, 1, 0, 0.5, 150, 20)], mss=[1, 0, 2, 3],
                tensors=tensors({}, {}))
    dets1 = [
        det(0, 0, 0, 0.90, 10.1, 0),     # TP g0
        det(1, 1, 0, 0.60, 10.6, 0.3),   # duplicate of d0
        det(2, 2, 0, 0.80, 33.0, 0),     # localization (g1 at 3.0 m)
        det(3, 3, 3, 0.70, 50.3, 5),     # class confusion (pedestrian GT, cyclist det)
        det(4, 8, 0, 0.50, 150, 20),     # memory slot 8 <- frame0 slot 1 (FP): carry-over + background + fov
        det(5, 5, 0, 0.45, 70, 1),       # ignore region (+ background)
        det(6, 10, 0, 0.85, 110.2, 0),   # TP g4 (memory)
        det(7, 9, 0, 0.55, 120, -20),    # memory slot 9 <- frame0 slot 0 (TP): background only
        det(8, 4, 0, 0.10, 30, 0),       # BELOW
    ]
    t1 = tensors({2: [0.1, 0.8]}, {8: [1, 0, 0]})
    b.add_frame("s1", 1, gts, dets1, mss=[0, 10, 8, 9], tensors=t1)
    b.write()
    return Store(os.path.join(root, "runs")).get("hyp")


class HypothesisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = build(tmpdir())
        cls.a = analyze_frame(cls.R, "s1", 1, params_from_query({}))
        cls.codes = {d["id"]: [h["code"] for h in d["hypotheses"]] for d in cls.a["det"]}
        cls.ev = {d["id"]: {h["code"]: h["evidence"] for h in d["hypotheses"]} for d in cls.a["det"]}

    def test_statuses(self):
        st = {d["id"]: d["status"] for d in self.a["det"]}
        self.assertEqual(st, {0: "TP", 1: "FP", 2: "FP", 3: "FP", 4: "FP", 5: "FP", 6: "TP", 7: "FP", 8: "BELOW"})
        gst = {g["id"]: g["status"] for g in self.a["gt"]}
        self.assertEqual(gst, {0: "TP", 1: "FN", 2: "FN", 3: "IGNORED", 4: "TP"})

    def test_tp_and_below_have_no_hypotheses(self):
        self.assertEqual(self.codes[0], [])
        self.assertEqual(self.codes[6], [])
        self.assertEqual(self.codes[8], [])

    def test_duplicate(self):
        self.assertEqual(self.codes[1], ["duplicate"])
        self.assertEqual(self.ev[1]["duplicate"]["det_id"], 0)

    def test_localization(self):
        self.assertIn("localization", self.codes[2])
        self.assertEqual(self.ev[2]["localization"]["gt_id"], 1)
        self.assertAlmostEqual(self.ev[2]["localization"]["dist"], 3.0)
        self.assertNotIn("background", self.codes[2])

    def test_class_confusion(self):
        self.assertEqual(self.codes[3], ["class_confusion"])
        self.assertEqual(self.ev[3]["class_confusion"]["gt_cls"], 2)

    def test_background_carryover_fov(self):
        self.assertEqual(set(self.codes[4]), {"background", "temporal_carryover", "fov_border"})
        ev = self.ev[4]["temporal_carryover"]
        self.assertEqual((ev["prev_index"], ev["prev_slot"], ev["prev_status"]), (0, 1, "FP"))
        self.assertEqual(self.ev[4]["fov_border"]["valid_cameras"], ["cam_a"])

    def test_carryover_not_from_tp_parent(self):
        self.assertEqual(self.codes[7], ["background"])

    def test_late_layer_rise(self):
        self.assertIn("late_layer_rise", self.codes[2])
        self.assertEqual(self.ev[2]["late_layer_rise"]["layer_scores"], [0.1, 0.8])

    def test_ignore_region(self):
        self.assertIn("ignore_region", self.codes[5])
        self.assertEqual(self.ev[5]["ignore_region"]["gt_id"], 3)

    def test_every_code_covered_and_labelled(self):
        seen = {c for cs in self.codes.values() for c in cs}
        self.assertEqual(seen, set(CODES))
        self.assertEqual(set(LABELS), set(CODES))

    def test_threshold_params_change_results(self):
        a = analyze_frame(self.R, "s1", 1, params_from_query({"dist_thr": "4.0"}))
        st = {d["id"]: d["status"] for d in a["det"]}
        self.assertEqual(st[2], "TP")  # localization error becomes a match at 4 m
        a = analyze_frame(self.R, "s1", 1, params_from_query({"dup_dist": "0.1"}))
        d1 = [d for d in a["det"] if d["id"] == 1][0]
        self.assertNotIn("duplicate", [h["code"] for h in d1["hypotheses"]])

    def test_first_frame_has_no_carryover(self):
        a = analyze_frame(self.R, "s1", 0, params_from_query({}))
        codes = [h["code"] for d in a["det"] for h in d["hypotheses"]]
        self.assertNotIn("temporal_carryover", codes)

    def test_analysis_extras(self):
        self.assertEqual(self.a["duplicates"], [[0, 1, 0.5831]])
        g1 = [g for g in self.a["gt"] if g["id"] == 1][0]
        self.assertEqual(g1["nearest_det_id"], 2)
        self.assertAlmostEqual(g1["nearest_det_dist"], 3.0)
        d0 = [d for d in self.a["det"] if d["id"] == 0][0]
        self.assertTrue(d0["matched"])
        self.assertGreater(d0["iou_bev"], 0.9)


if __name__ == "__main__":
    unittest.main()
