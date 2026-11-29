"""Tests for the torch-free part of gtdebug_capture.check_lidar_nan (F-58 runtime check)."""
import unittest

from gtdebug_capture.check_lidar_nan import EXIT, aggregate, verdict


def fr(real, nan_int=0, nan_dt=0, inv=None, vox=None):
    f = {"real_points": real, "nan_per_channel": [nan_int, nan_dt],
         "invalid_any_nan": inv if inv is not None else max(nan_int, nan_dt)}
    if vox:
        f.update(valid_points_as_is=vox[0], occupied_pillars_as_is=vox[1],
                 valid_points_filled=vox[2], occupied_pillars_filled=vox[3])
    return f


class AggregateTests(unittest.TestCase):
    def test_sums_and_fractions(self):
        t = aggregate([fr(100, 0, 100, vox=(0, 0, 90, 40)), fr(50, 0, 50, vox=(0, 0, 45, 20))])
        self.assertEqual(t["frames"], 2)
        self.assertEqual(t["real_points"], 150)
        self.assertEqual(t["nan_per_channel"], [0, 150])
        self.assertEqual(t["nan_fraction_per_channel"], [0.0, 1.0])
        self.assertEqual(t["invalid_fraction"], 1.0)
        self.assertTrue(t["voxelizer_stage"])
        self.assertEqual((t["valid_points_as_is"], t["valid_points_filled"], t["occupied_pillars_filled"]), (0, 135, 60))

    def test_voxelizer_stage_requires_all_frames(self):
        t = aggregate([fr(10, 0, 10, vox=(0, 0, 9, 3)), fr(10, 0, 10)])
        self.assertFalse(t["voxelizer_stage"])
        self.assertNotIn("valid_points_as_is", t)

    def test_empty(self):
        t = aggregate([])
        self.assertEqual(t["real_points"], 0)
        self.assertIsNone(t["invalid_fraction"])


class VerdictTests(unittest.TestCase):
    def test_confirmed(self):
        code, why = verdict(aggregate([fr(100, 0, 100, vox=(0, 0, 95, 30))]))
        self.assertEqual(code, "CONFIRMED")
        self.assertIn("empty", why)
        self.assertEqual(EXIT[code], 2)

    def test_not_reproduced_when_delta_t_finite(self):
        code, _ = verdict(aggregate([fr(100, 0, 0, vox=(95, 30, 95, 30))]))
        self.assertEqual(code, "NOT_REPRODUCED")
        self.assertEqual(EXIT[code], 0)

    def test_not_reproduced_when_voxelizer_tolerates_nan(self):
        code, why = verdict(aggregate([fr(100, 0, 100, vox=(95, 30, 95, 30))]))
        self.assertEqual(code, "NOT_REPRODUCED")
        self.assertIn("does not invalidate", why)

    def test_partial(self):
        self.assertEqual(verdict(aggregate([fr(100, 0, 40, vox=(55, 20, 95, 30))]))[0], "PARTIAL")

    def test_likely_without_voxelizer(self):
        self.assertEqual(verdict(aggregate([fr(100, 0, 100)]))[0], "LIKELY")

    def test_finite_zero_delta_t_not_reproduced(self):
        f = fr(100, 0, 0, vox=(95, 30, 95, 30))
        f.update(dt_finite=100, dt_zero=100, dt_min=0.0, dt_max=0.0)
        code, why = verdict(aggregate([f]))
        self.assertEqual(code, "NOT_REPRODUCED")
        self.assertIn("100/100", why)

    def test_finite_garbage_delta_t_anomalous(self):
        f = fr(100, 0, 0, vox=(95, 30, 95, 30))
        f.update(dt_finite=100, dt_zero=0, dt_min=2147483648.0, dt_max=2147483648.0)
        code, why = verdict(aggregate([f]))
        self.assertEqual(code, "ANOMALOUS")
        self.assertEqual(EXIT[code], 5)

    def test_inconclusive(self):
        self.assertEqual(verdict(aggregate([fr(0)]))[0], "INCONCLUSIVE")
        one_channel = aggregate([{"real_points": 5, "nan_per_channel": [0], "invalid_any_nan": 0}])
        self.assertEqual(verdict(one_channel)[0], "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
