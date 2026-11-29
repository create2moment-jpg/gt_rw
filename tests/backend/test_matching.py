import unittest

from helpers import det, gt
from gtdebug_backend.matching import find_duplicates, match_frame


class MatchingTests(unittest.TestCase):
    def test_simple_tp_fn_fp(self):
        g = [gt(0, 0, 10, 0), gt(1, 0, 50, 0)]
        d = [det(0, 0, 0, 0.9, 10.5, 0), det(1, 1, 0, 0.8, 80, 0)]
        m = match_frame(g, d, 2.0, 0.3)
        self.assertEqual(m.det_status, ["TP", "FP"])
        self.assertEqual(m.gt_status, ["TP", "FN"])
        self.assertEqual(m.det_gt, [0, -1])
        self.assertAlmostEqual(m.det_dist[0], 0.5)
        self.assertEqual(m.counts, {"tp": 1, "fp": 1, "below": 0, "fn": 1, "ignored": 0})

    def test_threshold_is_strict(self):
        m = match_frame([gt(0, 0, 0, 0)], [det(0, 0, 0, 0.9, 2.0, 0)], 2.0, 0.3)
        self.assertEqual(m.det_status, ["FP"])
        m = match_frame([gt(0, 0, 0, 0)], [det(0, 0, 0, 0.9, 1.999, 0)], 2.0, 0.3)
        self.assertEqual(m.det_status, ["TP"])

    def test_confidence_order_wins_over_distance(self):
        g = [gt(0, 0, 0, 0)]
        d = [det(0, 0, 0, 0.5, 0.1, 0), det(1, 1, 0, 0.9, 1.5, 0)]
        m = match_frame(g, d)
        self.assertEqual(m.det_status, ["FP", "TP"])

    def test_greedy_not_optimal_like_reference(self):
        # high-score det takes the nearest GT (g0); the low-score det near only g0 becomes FP,
        # although an optimal assignment would match both.
        g = [gt(0, 0, 0, 0), gt(1, 0, 1.5, 0)]
        d = [det(0, 0, 0, 0.9, 0.5, 0), det(1, 1, 0, 0.8, -1.0, 0)]
        m = match_frame(g, d)
        self.assertEqual(m.det_status, ["TP", "FP"])
        self.assertEqual(m.det_gt[0], 0)
        self.assertEqual(m.gt_status, ["TP", "FN"])

    def test_per_class(self):
        m = match_frame([gt(0, 2, 0, 0)], [det(0, 0, 3, 0.9, 0, 0)])
        self.assertEqual(m.det_status, ["FP"])
        self.assertEqual(m.gt_status, ["FN"])

    def test_below_and_ignore(self):
        g = [gt(0, 0, 0, 0), gt(1, 0, 20, 0, ignore=True)]
        d = [det(0, 0, 0, 0.2, 0, 0), det(1, 1, 0, 0.9, 20, 0)]
        m = match_frame(g, d, 2.0, 0.3)
        self.assertEqual(m.det_status, ["BELOW", "FP"])
        self.assertEqual(m.gt_status, ["FN", "IGNORED"])
        m = match_frame(g, d, 2.0, 0.1)
        self.assertEqual(m.det_status[0], "TP")

    def test_equal_scores_lower_id_first(self):
        g = [gt(0, 0, 0, 0)]
        d = [det(5, 0, 0, 0.7, 1.0, 0), det(2, 1, 0, 0.7, 1.5, 0)]
        m = match_frame(g, d)
        self.assertEqual(m.det_status, ["FP", "TP"])

    def test_duplicates(self):
        d = [det(0, 0, 0, 0.9, 0, 0), det(1, 1, 0, 0.6, 0.5, 0), det(2, 2, 1, 0.6, 0.4, 0),
             det(3, 3, 0, 0.1, 0.2, 0)]
        self.assertEqual(find_duplicates(d, 0.3, 1.0), [[0, 1, 0.5]])


if __name__ == "__main__":
    unittest.main()
