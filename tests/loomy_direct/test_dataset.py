"""Loomy semantics (unit, synthetic inputs) and integration over the reference test data (skips when absent)."""
from __future__ import annotations

import array
import math
import os
import statistics
import unittest

from gtdebug_loomy_direct import dataset
from gtdebug_loomy_direct.checks import in_box, project
from gtdebug_loomy_direct.export import DEFAULT_DATA_ROOT, infer_radar_devices, rows_bytes

DATA_ROOT = os.environ.get("LOOMY_TEST_DATA", DEFAULT_DATA_ROOT)
HAVE_DATA = os.path.isdir(os.path.join(DATA_ROOT, "train", "data_lake"))


def _box(label: str, x: float, y: float, yaw: float, **extra) -> dict:
    c, s = math.cos(yaw), math.sin(yaw)
    return {"dimensions": [4.0, -2.0, 1.5], "label": label, "source_label": label,
            "iso_vehicle_T_iso_box": {"internal_matrix": [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0.75]]},
            "per_sequence_track_id": 853194576189071516, **extra}


class TestSemantics(unittest.TestCase):
    def test_quaternion_scalar_last_active(self):
        R = dataset.quat_to_matrix(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))  # +90 deg about z
        self.assertAlmostEqual(R[0][1], -1.0)
        self.assertAlmostEqual(R[1][0], 1.0)

    def test_camera_calibration_iso_to_cv(self):
        st = {"name": "image_tv_left_l0_label_v01_a", "sensor_name": "TVleft",
              "xcalib_rectified_rotation": None, "rectified_rotation": {"x": 0, "y": 0, "z": 0.7071068, "w": 0.7071068},
              "rectified_translation": {"x": 2.17, "y": 0.96, "z": 1.08}, "syscal_rotation": {"x": 0, "y": 0, "z": 0, "w": 1},
              "syscal_translation": {"x": 0, "y": 0, "z": 0},
              "rectified_intrinsics": '{"model_type":"deformed_cylinder","size":{"height":1536,"width":1536},'
                                      '"focal_length":{"x":458.3662,"y":458.3662},"principal_point":{"x":768.0,"y":499.3851},'
                                      '"cut_angle_lower":20.0,"cut_angle_upper":-20.0}'}
        c = dataset.camera_calibration(st)
        self.assertEqual(c["model"], "deformed_cylinder")
        self.assertAlmostEqual(c["intrinsics"]["cut_angle"], math.radians(20))
        self.assertEqual(c["extrinsics_source"], "rectified")
        # left camera: optical axis (CV z = column 2) points to +y (left), CV x (right) points to +x (forward)
        self.assertAlmostEqual(c["R"][1][2], 1.0, places=6)
        self.assertAlmostEqual(c["R"][0][0], 1.0, places=6)
        u, v, ok = project([2.17, 10.96, 1.08], c)  # straight out of the left camera
        self.assertTrue(ok)
        self.assertAlmostEqual(u, 768.0, places=3)
        self.assertAlmostEqual(v, 499.3851, places=3)

    def test_parse_label(self):
        doc = {"format_version": "1.2.0", "common_world_annotation_object": {
            "timestamp_ms": 5,
            "boxes3d": [_box("PassengerCar", 10, 1, 0.5, velocity=[3, 0], acceleration=[0, 0], yaw_rate=0.0),
                        _box("Pedestrian", 300, 0, 0.0),                    # outside the GT BEV -> dropped
                        _box("Label", 5, 5, 0.0)],                          # not a class -> dropped
            "ignore_regions": [_box("Label", 20, -3, 0.0)]}}
        tids: dict = {}
        r = dataset.parse_label(doc, manual=True, track_ids=tids)
        self.assertEqual((r.dropped_outside_bev, r.dropped_unknown, r.ignore), (1, 1, 1))
        car = next(g for g in r.gt if not g["ignore"])
        self.assertEqual(car["cls"], dataset.CLASSES.index("PassengerCar"))
        self.assertAlmostEqual(car["yaw"], 0.5)
        self.assertEqual(car["size"], [4.0, 2.0, 1.5])  # |dimensions|
        self.assertEqual(car["velocity"], [3.0, 0.0])
        self.assertEqual(car["track_id"], 0)
        self.assertEqual(car["source_track_id"], "853194576189071516")
        ign = next(g for g in r.gt if g["ignore"])
        self.assertEqual((ign["cls"], ign["track_id"], ign["ignore_class"]), (0, -1, -1))
        r_all = dataset.parse_label(doc, manual=True, track_ids={}, bev_filter=False)
        self.assertEqual(r_all.dropped_outside_bev, 0)
        no_motion = dataset.parse_label({"common_world_annotation_object": {"boxes3d": [_box("LargeVehicle", 1, 1, 0)]}},
                                        manual=True, track_ids={})
        self.assertNotIn("velocity", no_motion.gt[0])  # no motion GT without velocity+acceleration+yaw_rate

    def test_nearest_prefers_previous_on_tie(self):
        s = [{"timestamp": 100}, {"timestamp": 200}]
        tie, after = dataset.nearest(s, 150, 100), dataset.nearest(s, 160, 100)
        assert tie is not None and after is not None
        self.assertEqual(tie["timestamp"], 100)
        self.assertEqual(after["timestamp"], 200)
        self.assertIsNone(dataset.nearest(s, 1000, 100))

    def test_rows_bytes_and_devices(self):
        raw, k = rows_bytes([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [0, 2])
        a = array.array("f")
        a.frombytes(raw)
        self.assertEqual((k, list(a)), (2, [1.0, 4.0, 3.0, 6.0]))
        devs = infer_radar_devices([10, 10, 11, 11], [50.0, 60.0, -40.0, -30.0], [0.0, 1.0, 0.0, -1.0], None)
        self.assertEqual([d["id"] for d in devs], ["front_10", "rear_11"])


@unittest.skipUnless(HAVE_DATA, f"reference test data not found at {DATA_ROOT}")
class TestReferenceData(unittest.TestCase):
    """Reads the real test data in place (read-only); nothing is copied."""

    @classmethod
    def setUpClass(cls):
        cls.lay = dataset.SplitLayout.resolve(DATA_ROOT, "tiny_test")
        cls.cat = dataset.Catalog(cls.lay)
        cls.recs = cls.cat.recordings()

    def test_layout_and_recordings(self):
        self.assertTrue(any("link" in n for n in self.lay.notes))  # splits are links to train
        self.assertEqual(len(self.recs), 2)
        self.assertEqual(sorted(str(dataset.recording_label_type(r)) for r in self.recs), ["auto", "manual"])
        test_recs = [r for r in self.recs if dataset.recording_label_type(r) in dataset.label_types_for_split("test")]
        self.assertEqual(len(test_recs), 1)

    def test_frames_sync_and_semantics(self):
        rf = dataset.build_frames(self.cat, self.recs[0])
        self.assertEqual(len(rf.frames), 10)
        self.assertEqual(rf.target_stream, "image_fc1_l1_wide_v03_a")
        fr = rf.frames[0]
        self.assertTrue(all(abs(v) <= dataset.SYNC_WINDOW_NS for v in fr.dt_ns.values()))
        cams = {cid: dataset.camera_calibration(rf.streams[s]) for cid, s in dataset.CAMERAS}
        self.assertEqual(cams["fc1"]["model"], "cylindrical")
        self.assertEqual(cams["tv_front"]["model"], "deformed_cylinder")
        lab = dataset.parse_label(dataset.load_label(self.cat, fr.label), manual=True, track_ids={})
        lid = dataset.load_points(self.cat, fr.lidar)
        self.assertGreater(lid.num_points, 100_000)
        xs, ys, zs = lid.columns["x"], lid.columns["y"], lid.columns["z"]
        near = [g for g in lab.gt if not g["ignore"] and math.hypot(*g["center"][:2]) < 40]
        self.assertTrue(near)
        for g in near:  # every labelled object within 40 m holds lidar points
            n = sum(1 for i in range(0, lid.num_points, 3) if abs(xs[i] - g["center"][0]) < 6
                    and abs(ys[i] - g["center"][1]) < 6 and in_box(xs[i], ys[i], zs[i], g))
            self.assertGreater(n, 0, g)
            self.assertTrue(any(project(g["center"], c)[2] for c in cams.values()))
        # radar: static world after ego compensation
        rad = dataset.load_points(self.cat, fr.radar)
        vog = [abs(v) for v, dt in zip(rad.columns["radial_velocity_over_ground"], rad.columns["delta_t"], strict=True)
               if dt > -0.12]
        self.assertLess(statistics.median(vog), 0.5)
        odo = dataset.odometry_values(fr.odometry)
        self.assertGreater(odo["velocity"][0], 1.0)  # driving forward (vehicle axes)


if __name__ == "__main__":
    unittest.main()
