"""--no-model sensor export: stdlib parts (field mapping, padding removal, subsampling, schema-1.2 writer).

The torch part (export_main: Loomy data module, batch keys) is not testable here and is unverified.
"""
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from bundle_reader import read_frame, read_json, read_tensors
from gtdebug_capture import run_capture
from gtdebug_capture import sensor_export as se

WS = Path(__file__).resolve().parents[2]
NAN = float("nan")


class FieldMappingTests(unittest.TestCase):
    def test_default_names_follow_loader_order(self):
        names, note = se.field_names("radar", None, 5)
        self.assertEqual(names, ["x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role",
                                 "device_model"])
        self.assertIsNone(note)
        names, note = se.field_names("lidar", None, 2)
        self.assertEqual(names, ["x", "y", "z", "intensity", "delta_t"])

    def test_explicit_feature_list_is_passed_through(self):
        feats = ["radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model", "radial_velocity",
                 "signal_to_noise_ratio"]
        names, note = se.field_names("radar", feats, 7)
        self.assertEqual(names[3:], feats)
        self.assertIsNone(note)

    def test_count_mismatch_gives_generic_names_and_note(self):
        names, note = se.field_names("radar", ["rcs"], 3)
        self.assertEqual(names, ["x", "y", "z", "f0", "f1", "f2"])
        self.assertIn("3 feature channels", note)

    def test_spec_units(self):
        spec = se.sensor_spec("radar", "radar", ["x", "y", "z", "rcs", "mystery"], "InputDataId.RADAR")
        self.assertEqual(spec["tensor"], "s0.radar.points")
        units = {f["name"]: f["unit"] for f in spec["fields"]}
        self.assertEqual(units["rcs"], "dBsm")
        self.assertEqual(units["mystery"], "")


class RowTests(unittest.TestCase):
    def test_padding_rows_removed(self):
        xyz = [[1.0, 2.0, 0.5], [NAN, NAN, NAN], [3.0, 4.0, 0.1], [NAN, 1.0, 1.0]]
        feats = [[10.0, NAN], [NAN, NAN], [20.0, NAN], [0.0, 0.0]]
        rows = se.real_rows(xyz, feats)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][:4], [1.0, 2.0, 0.5, 10.0])
        self.assertTrue(math.isnan(rows[0][4]))   # NaN features (e.g. lidar delta_t) are kept as loaded

    def test_subsample(self):
        rows = [[float(i)] for i in range(10)]
        self.assertEqual(se.subsample(rows, None), (rows, 1))
        sub, stride = se.subsample(rows, 4)
        self.assertEqual(stride, 3)
        self.assertEqual([r[0] for r in sub], [0.0, 3.0, 6.0, 9.0])


class WriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "sensor_run"

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self):
        w = se.sensor_writer(self.dir, run_id="sensor_run", source={"kind": "sensor_export", "config_name": "cfg"})
        lidar_spec = se.sensor_spec("lidar", "lidar", ["x", "y", "z", "intensity", "delta_t"], "InputDataId.REF_LIDAR")
        radar_spec = se.sensor_spec("radar", "radar", ["x", "y", "z", "radial_velocity_over_ground", "rcs"],
                                    "InputDataId.RADAR")
        w.begin_sequence("seq_a", name="seq a")
        gt = [{"id": 0, "track_id": 3, "cls": 0, "center": [10.0, 0.0, 0.8], "size": [4.0, 2.0, 1.6], "yaw": 0.0,
               "velocity": [5.0, 0.0], "ignore": False, "manual": None}]
        lidar = [[10.0, 0.5, 0.5, 30.0, NAN], [10.5, -0.5, 1.0, 255.0, NAN], [40.0, 3.0, 0.0, 8.0, NAN]]
        radar = [[9.0, 0.2, 0.6, 5.1, 12.0], [60.0, -20.0, 0.5, 0.0, 15.0]]
        se.write_sensor_frame(w, "seq_a", 0, 1000, gt, None, {"lidar": ("f16", lidar), "radar": ("f32", radar)})
        se.write_sensor_frame(w, "seq_a", 1, 2000, [], None, {"lidar": ("f16", [], 5), "radar": ("f32", radar, 5)})
        w.update_model(**se.placeholder_model(["car", "truck"], None, "cfg", [lidar_spec, radar_spec]))
        w.finalize()

    def test_manifest_and_tensors(self):
        self._write()
        m = read_json(self.dir / "manifest.json")
        self.assertEqual(m["schema_version"], "1.2.0")
        self.assertEqual([s["id"] for s in m["model"]["sensors"]], ["lidar", "radar"])
        fr = read_frame(self.dir, "seq_a", 0)
        self.assertEqual(fr["detections"], [])
        self.assertIsNone(fr["memory_selected_slots"])
        self.assertEqual(fr["sensor_stats"]["points"], {"lidar": 3, "radar": 2})
        idx, t = read_tensors(self.dir, fr["tensors"])
        self.assertEqual(idx["tensors"]["s0.lidar.points"]["dtype"], "f16")
        self.assertEqual(idx["tensors"]["s0.lidar.points"]["shape"], [3, 5])
        self.assertEqual(t["s0.lidar.points"][1][3], 255.0)
        self.assertTrue(math.isnan(t["s0.lidar.points"][0][4]))
        self.assertAlmostEqual(t["s0.radar.points"][0][3], 5.1, places=5)
        fr1 = read_frame(self.dir, "seq_a", 1)
        idx1, _ = read_tensors(self.dir, fr1["tensors"])
        self.assertEqual(idx1["tensors"]["s0.lidar.points"]["shape"], [0, 5])

    def test_bundle_loads_in_backend_player(self):
        self._write()
        sys.path.insert(0, str(WS / "backend"))
        try:
            from gtdebug_backend.store import Store
            from gtdebug_backend.sensors.derived import frame_context
            from gtdebug_backend.sensors.points import sensor_problems
            from gtdebug_backend.sensors.stats import box_stats
        finally:
            sys.path.remove(str(WS / "backend"))
        run = Store(str(self.dir.parent)).get("sensor_run")
        self.assertEqual(sensor_problems(run.model), [])
        fc = frame_context(run, "seq_a", 0)
        self.assertEqual(sorted(fc.clouds), ["lidar", "radar"])
        st = box_stats(fc, fc.gts[0])
        self.assertEqual(st["lidar_points"], 2)
        self.assertEqual(st["radar_points"], 1)
        self.assertIsNone(fc.ego)   # no ego pose, no raw radial_velocity: ego motion unknown (documented)

    def test_ragged_rows_rejected(self):
        w = se.sensor_writer(self.dir, run_id="sensor_run")
        with self.assertRaises(se.SensorExportError):
            se.write_sensor_frame(w, "s", 0, 0, [], None, {"radar": ("f32", [[1.0, 2.0, 3.0], [1.0, 2.0]])})


class CliTests(unittest.TestCase):
    def test_no_model_flag_parses_without_checkpoint(self):
        a = run_capture.parse_args(["--no-model", "--max_lidar_points", "5000"])
        self.assertTrue(a.no_model)
        self.assertEqual(a.max_lidar_points, 5000)
        self.assertEqual(a.lidar_dtype, "f16")
        self.assertIsNone(a.checkpoint)

    def test_default_behaviour_unchanged(self):
        a = run_capture.parse_args(["--checkpoint", "x.ckpt"])
        self.assertFalse(a.no_model)


if __name__ == "__main__":
    unittest.main()
