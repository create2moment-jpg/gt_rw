"""Per-profile trigger defaults (#19): unsupported_birth counts radar points only on online_1v5r (provisional values),
the lidar GT profile keeps the built-ins; explicit parameters always win."""
import unittest

from gtdebug_capture.points import PointIndex
from gtdebug_capture.recorder.triggers import (
    PROFILE_TRIGGER_DEFAULTS,
    TRIGGERS,
    TriggerContext,
    build_triggers,
    profile_defaults,
)


def det(q, score, center, tid=-1):
    return {"id": q, "query": q, "score": score, "cls": 0, "center": list(center), "size": [4.0, 2.0, 1.5], "yaw": 0.0,
            "track_id": tid, "velocity": [0.0, 0.0]}


def _ctx(i, dets, points, kinds):
    return TriggerContext(seq_id="s", index=i, timestamp_ns=i * 66_666_667, detections=list(dets), gt=None,
                          score_threshold=0.3, points=points, sensor_kinds=kinds)


def run(trigger, ctxs):
    return [trigger.run(c) for c in ctxs]


class ProfileDefaults(unittest.TestCase):
    def test_defaults_are_per_profile_and_gt_is_unchanged(self):
        self.assertEqual(profile_defaults("online_1v5r"), {"unsupported_birth": {"sensors": "radar", "min_points": 3}})
        self.assertEqual(profile_defaults("ground_truth"), {})
        self.assertEqual(profile_defaults(None), {})
        self.assertIn("online_1v5r", PROFILE_TRIGGER_DEFAULTS)
        gt = {t.id: t for t in build_triggers([], "ground_truth")}
        self.assertIsNone(gt["unsupported_birth"].params.get("sensors"))
        v5 = {t.id: t for t in build_triggers([], "online_1v5r")}
        self.assertEqual(v5["unsupported_birth"].params["sensors"], "radar")
        self.assertEqual(v5["score_spike"].params, gt["score_spike"].params)   # other triggers untouched

    def test_explicit_parameters_win(self):
        t = build_triggers([("unsupported_birth", {"sensors": "lidar+radar", "min_points": 5})], "online_1v5r")[0]
        self.assertEqual((t.params["sensors"], t.params["min_points"]), ("lidar+radar", 5))

    def test_radar_only_support_on_1v5r_profile_ignores_lidar_points(self):
        kinds = {"lidar": "lidar", "radar": "radar"}
        lidar_only_support = {"lidar": PointIndex([[40.0 + 0.1 * k, 0.0, 0.0] for k in range(6)]),
                              "radar": PointIndex([])}
        radar_support = {"lidar": PointIndex([]), "radar": PointIndex([[40.0 + 0.1 * k, 0.0, 0.0, 1.0] for k in range(4)])}
        born = [det(1, 0.9, (40.0, 0.0, 0.0), tid=7)]
        v5 = build_triggers([("unsupported_birth", {})], "online_1v5r")[0]
        gt = build_triggers([("unsupported_birth", {})], "ground_truth")[0]
        # lidar points do not support a radar-profile birth, but do in the GT profile
        self.assertEqual([len(x) for x in run(v5, [_ctx(0, born, lidar_only_support, kinds)])], [1])
        self.assertEqual([len(x) for x in run(gt, [_ctx(0, born, lidar_only_support, kinds)])], [0])
        # radar points support the 1v5r birth
        v5 = build_triggers([("unsupported_birth", {})], "online_1v5r")[0]
        self.assertEqual([len(x) for x in run(v5, [_ctx(0, born, radar_support, kinds)])], [0])

    def test_no_radar_sensor_marks_the_trigger_unavailable_instead_of_firing(self):
        only_lidar = {"lidar": PointIndex([[1.0, 0.0, 0.0]])}
        v5 = build_triggers([("unsupported_birth", {})], "online_1v5r")[0]
        r = run(v5, [_ctx(0, [det(1, 0.9, (40.0, 0.0, 0.0), tid=7)], only_lidar, {"lidar": "lidar"})])
        self.assertEqual(r, [[]])
        self.assertIn("no point sensor", v5.unavailable or "")
        self.assertIs(TRIGGERS["unsupported_birth"], type(v5))

    def test_a_frame_without_points_does_not_mark_the_trigger_unavailable(self):
        # the radar sensor exists in the capture (sensor_kinds) but this frame carries no points: skip it quietly
        kinds = {"radar": "radar"}
        v5 = build_triggers([("unsupported_birth", {})], "online_1v5r")[0]
        born = [det(1, 0.9, (40.0, 0.0, 0.0), tid=7)]
        self.assertEqual(run(v5, [_ctx(0, born, {}, kinds)]), [[]])
        self.assertIsNone(v5.unavailable)                      # was "no sensor points in this capture" before
        # the next frame has points again and the trigger works
        born2 = [det(1, 0.9, (40.0, 0.0, 0.0), tid=7), det(2, 0.9, (60.0, 5.0, 0.0), tid=8)]
        r = run(v5, [_ctx(1, born2, {"radar": PointIndex([])}, kinds)])
        self.assertEqual([len(x) for x in r], [1])
        self.assertIsNone(v5.unavailable)

    def test_a_capture_without_any_point_sensor_is_unavailable(self):
        v5 = build_triggers([("unsupported_birth", {})], "online_1v5r")[0]
        self.assertEqual(run(v5, [_ctx(0, [det(1, 0.9, (40.0, 0.0, 0.0), tid=7)], None, {})]), [[]])
        self.assertIn("no sensor points", v5.unavailable or "")


if __name__ == "__main__":
    unittest.main()
