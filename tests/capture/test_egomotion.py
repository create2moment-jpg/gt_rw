"""Schema 1.4 ego motion from the data interface (EgoMotionData fakes, no torch): key discovery, measurement
selection, world_from_ego / curr_T_prev, consistency with the model's rel_odometry, fallback chain, sensor-export
frame fields and the 1.4 checker."""
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from bundle_reader import read_frame
from gtdebug_capture.bundle_writer import BundleWriter
from gtdebug_capture.convert import EgoPoseTracker, invert_rigid4, matmul4
from gtdebug_capture.egomotion import (
    AbsoluteEgoTracker,
    FrameEgo,
    ego_motion_record,
    ego_values,
    find_ego_motion,
    rel_consistency,
    select_measurement,
    yaw_of,
    yaw_rate_from_rel,
)
from gtdebug_capture.schema14 import check_ego
from gtdebug_capture.sensor_export import write_sensor_frame


def pose(x, y, yaw_deg, z=0.0):
    a = math.radians(yaw_deg)
    return [[math.cos(a), -math.sin(a), 0.0, x], [math.sin(a), math.cos(a), 0.0, y], [0.0, 0.0, 1.0, z],
            [0.0, 0.0, 0.0, 1.0]]


class Tensorish(list):
    """List with tolist()/detach()/cpu() like a torch tensor."""

    def tolist(self):
        return [x.tolist() if hasattr(x, "tolist") else x for x in self]

    def detach(self):
        return self

    def cpu(self):
        return self


def ego_data(poses, ts, vel=None, ang=None, batched=True):
    vel = vel or [[10.0, 0.5, 0.0]] * len(poses)
    ang = ang or [[0.0, 0.0, 0.2]] * len(poses)
    wrap = (lambda x: [x]) if batched else (lambda x: x)
    return NS(ego_poses=Tensorish(wrap(poses)), ego_pose_timestamps_ns=Tensorish(wrap(ts)),
              ego_velocities=Tensorish(wrap(vel)), ego_angular_rates=Tensorish(wrap(ang)))


class SelectionTests(unittest.TestCase):
    def test_select_measurement(self):
        self.assertEqual(select_measurement([5], 0), 0)
        self.assertEqual(select_measurement([10, 20, 30], 25), 1)
        self.assertEqual(select_measurement([10, 20, 30], 30), 2)
        self.assertEqual(select_measurement([10, 20, 30], 5), 2)   # all later: the last one
        self.assertEqual(select_measurement([10, 20, 30], None), 2)

    def test_find_ego_motion_keys(self):
        d = ego_data([pose(0, 0, 0)], [1])
        rel = NS(relative_ego_poses=[[1]])
        self.assertEqual(find_ego_motion({"odometry": {"data": d}})[0], "odometry")
        self.assertIs(find_ego_motion({"odometry": {"data": d}})[1], d)
        self.assertEqual(find_ego_motion({"rel_odom": {"data": rel}, "my_odom": {"data": d}}, ["rel_odom"])[0],
                         "my_odom")  # head key carries RelativeEgoMotionData -> skipped, found by scanning
        self.assertEqual(find_ego_motion({"X": d}, ["X"])[0], "X")
        self.assertEqual(find_ego_motion({"rel": {"data": rel}}), (None, None))
        self.assertEqual(find_ego_motion(None), (None, None))

    def test_ego_values_shapes(self):
        for batched in (True, False):
            d = ego_data([pose(1, 2, 0), pose(3, 4, 0)], [100, 200], batched=batched)
            v = ego_values(d, 0, 150)
            self.assertEqual((v["index"], v["timestamp_ns"], v["pose"][0][3], v["num_measurements"]), (0, 100, 1, 2))
        rec = ego_motion_record(ego_values(ego_data([pose(0, 0, 0)], [7]), 0, None))
        self.assertEqual(rec["velocity"], [10.0, 0.5, 0.0])
        self.assertAlmostEqual(rec["speed"], math.hypot(10.0, 0.5))
        self.assertEqual((rec["yaw_rate"], rec["source"], rec["timestamp_ns"]), (0.2, "loomy_odometry", 7))


class TrackerTests(unittest.TestCase):
    def test_world_from_ego_and_rel(self):
        tr = AbsoluteEgoTracker()
        T0, T1 = pose(100.0, 50.0, 30.0), None
        a = math.radians(30.0)
        T1 = pose(100.0 + math.cos(a), 50.0 + math.sin(a), 33.0)  # 1 m along the heading, +3 deg
        w0, r0 = tr.update(T0, 0)
        self.assertAlmostEqual(w0[0][3], 0.0)
        self.assertEqual((r0["dt_s"], r0["source"]), (0.0, "derived"))
        w1, r1 = tr.update(T1, 66_666_667)
        self.assertAlmostEqual(w1[0][3], 1.0, places=9)
        self.assertAlmostEqual(w1[1][3], 0.0, places=9)
        self.assertAlmostEqual(math.degrees(yaw_of(w1)), 3.0, places=9)
        self.assertAlmostEqual(math.degrees(yaw_of(r1["curr_T_prev"])), -3.0, places=9)
        self.assertAlmostEqual(r1["dt_s"], 0.066666667)
        # same convention as the model-rel chain: world_from_curr = world_from_last @ inv(curr_T_last)
        chain = EgoPoseTracker()
        chain.update(None)
        w1c = chain.update(r1["curr_T_prev"])
        self.assertTrue(all(abs(w1c[i][j] - w1[i][j]) < 1e-9 for i in range(4) for j in range(4)))
        self.assertAlmostEqual(math.degrees(yaw_rate_from_rel(r1)), 45.0, places=4)  # 3 deg in 1/15 s
        self.assertIsNone(yaw_rate_from_rel(r0))

    def test_consistency(self):
        T = pose(1.0, 0.1, 2.0)
        c = rel_consistency(T, T)
        self.assertEqual((c["translation_err_m"], c["yaw_err_deg"], c["max_abs_diff"]), (0.0, 0.0, 0.0))
        c = rel_consistency(T, pose(1.05, 0.1, 2.5))
        self.assertAlmostEqual(c["translation_err_m"], 0.05)
        self.assertAlmostEqual(c["yaw_err_deg"], 0.5)


class FrameEgoTests(unittest.TestCase):
    def test_with_ego_motion_data_and_model_rel(self):
        fe = FrameEgo(fallback=EgoPoseTracker())
        T0, T1 = pose(5.0, 5.0, 10.0), pose(6.0, 5.2, 11.0)
        f0, _c0 = fe.frame_fields({"odometry": {"data": ego_data([T0], [1000])}}, 1000, model_rel=pose(0, 0, 0),
                                 model_dt_s=0.0)
        self.assertEqual(f0["ego_motion"]["source"], "loomy_odometry")
        self.assertEqual(f0["rel_ego"]["source"], "model_input")
        model_rel = matmul4(invert_rigid4(T1), T0)
        f1, c1 = fe.frame_fields({"odometry": {"data": ego_data([T1], [67_667_667 + 1000])}}, 0,
                                 model_rel=Tensorish(model_rel), model_dt_s=0.0666)
        self.assertLess(c1["translation_err_m"], 1e-9)
        self.assertLess(c1["yaw_err_deg"], 1e-9)
        self.assertAlmostEqual(c1["dt_err_s"], abs(0.067667667 - 0.0666))
        self.assertEqual(fe.key, "odometry")
        self.assertEqual(check_ego(f1), [])

    def test_a_scene_capture_records_absolute_ego_motion_named_by_its_odometry_source(self):
        from types import SimpleNamespace

        from gtdebug_capture import scene_source as SS
        args = SimpleNamespace(source="scene", odometry_source="getk")
        self.assertEqual(SS.ego_source_of(args), "scene_getk")
        self.assertEqual(SS.ego_source_of(SimpleNamespace(source="scene", odometry_source=None)), "scene_auto")
        self.assertEqual(SS.ego_source_of(SimpleNamespace(source="loomy")), "loomy_odometry")
        fe = FrameEgo(fallback=EgoPoseTracker(), source=SS.ego_source_of(args))
        ts = 1_000_000_000
        f0, c0 = fe.frame_fields({"odometry": {"data": ego_data([pose(5.0, 5.0, 10.0)], [ts])}}, ts, model_rel=pose(0, 0, 0), model_dt_s=0.0)
        em = f0["ego_motion"]
        self.assertEqual((em["source"], em["velocity"], c0["source"]), ("scene_getk", [10.0, 0.5, 0.0], "scene_getk"))
        self.assertIn("yaw_rate", em)
        self.assertEqual(check_ego(f0), [])

    def test_no_model_derives_rel(self):
        fe = FrameEgo()
        f, c = fe.frame_fields({"odometry": {"data": ego_data([pose(0, 0, 0)], [5])}}, 5)
        self.assertEqual((f["rel_ego"]["source"], c["source"]), ("derived", "loomy_odometry"))

    def test_fallback_without_ego_motion_data(self):
        fe = FrameEgo(fallback=EgoPoseTracker())
        rel = pose(-1.0, 0.0, 0.0)  # prev is 1 m behind: the ego moved +1 m
        _f0, _c0 = fe.frame_fields({}, 0, model_rel=rel, model_dt_s=0.1)
        f1, c1 = fe.frame_fields({}, 0, model_rel=rel, model_dt_s=0.1)
        self.assertEqual(c1, {"source": "model_rel_chain"})
        self.assertAlmostEqual(f1["ego_pose"][0][3], 1.0)
        self.assertNotIn("ego_motion", f1)
        self.assertEqual(f1["rel_ego"]["source"], "model_input")
        self.assertIsNone(fe.key)
        self.assertEqual(FrameEgo().frame_fields({}, 0), ({}, {"source": "none"}))

    def test_sensor_export_frame_and_checker(self):
        with tempfile.TemporaryDirectory() as d:
            w = BundleWriter(Path(d) / "run")
            fe = FrameEgo()
            f, _ = fe.frame_fields({"odometry": {"data": ego_data([pose(3, 4, 5)], [9])}}, 9)
            write_sensor_frame(w, "s", 0, 9, [], f["ego_pose"], {}, {k: v for k, v in f.items() if k != "ego_pose"})
            w.finalize()
            fr = read_frame(Path(d) / "run", "s", 0)
            self.assertEqual(fr["ego_motion"]["timestamp_ns"], 9)
            self.assertEqual(fr["rel_ego"]["source"], "derived")
            self.assertAlmostEqual(fr["ego_pose"][0][3], 0.0)  # world = first frame
            self.assertEqual(check_ego(fr), [])
            self.assertEqual(len(check_ego({"capture_checks": {"ego": {"translation_err_m": 0.2, "yaw_err_deg": 0.0,
                                                                         "dt_err_s": None}}})), 1)
            self.assertTrue(check_ego({"ego_motion": {"velocity": [1.0], "source": "x"},
                                       "rel_ego": {"curr_T_prev": [[1]], "source": "?"}}))


if __name__ == "__main__":
    unittest.main()
