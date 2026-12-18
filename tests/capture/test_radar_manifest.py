"""Radar-aware manifest.model fields (schema 1.5): FOV sectors, GT stream, radar range; stdlib fakes, no torch."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from gtdebug_capture.bundle_writer import SCHEMA_VERSION_15, BundleWriter
from gtdebug_capture.profiles import (
    fov_ranges_from_task_config,
    fov_sector_cameras,
    label_stream_from_streams,
    radar_range_from_detection_range,
)

TRI_FOV = {"fc1": [-55.8, 55.8], "radar-only": [55.8, -55.8]}


class FovRanges(unittest.TestCase):
    def test_reference_1v5r_ranges_pass_through(self):
        self.assertEqual(fov_ranges_from_task_config(NS(fov_metric_ranges_deg=TRI_FOV)), TRI_FOV)

    def test_none_empty_and_invalid(self):
        self.assertIsNone(fov_ranges_from_task_config(NS(fov_metric_ranges_deg=None)))   # GT configs
        self.assertIsNone(fov_ranges_from_task_config(NS()))
        self.assertIsNone(fov_ranges_from_task_config(NS(fov_metric_ranges_deg={})))
        got = fov_ranges_from_task_config(NS(fov_metric_ranges_deg={"ok": (-10, 10), "bad": [0, 999], "short": [1],
                                                                    "txt": ["a", "b"], "three": [0, 1, 2]}))
        self.assertEqual(got, {"ok": [-10.0, 10.0]})


class SectorCameras(unittest.TestCase):
    def test_the_real_camera_ids_map_to_the_sector_names(self):
        # hooks.py names cameras <sensor>_<index>; the reference names the sector after the camera (V5 model.py:400-403)
        ids = ["camera_fc1_0", "camera_tv_front_0"]
        self.assertEqual(fov_sector_cameras(list(TRI_FOV), ids), {"fc1": ["camera_fc1_0"]})   # radar-only: no camera
        self.assertEqual(fov_sector_cameras(["fc1"], ["fc1", "fc1_trifocal_cnn_wide", "fc10"]),
                         {"fc1": ["fc1", "fc1_trifocal_cnn_wide"]})
        self.assertEqual(fov_sector_cameras(["fc1"], ["camera_tv_front_0"]), {})
        self.assertEqual(fov_sector_cameras([], ids), {})

    def test_the_mapping_is_a_radar_aware_field_that_bumps_the_schema(self):
        from gtdebug_capture.bundle_writer import RADAR_MODEL_FIELDS
        self.assertIn("fov_sector_cameras", RADAR_MODEL_FIELDS)
        self.assertEqual(SchemaBump._manifest(SchemaBump(), {"fov_sector_cameras": {"fc1": ["camera_fc1_0"]}})
                         ["schema_version"], SCHEMA_VERSION_15)


class LabelStream(unittest.TestCase):
    def test_finds_the_bev_box_loader(self):
        class Name:
            value = "label_dyo"

        label = NS(batch_key="LABEL", data_loader_config=NS(input_stream_name=Name(), label_definition=object()))
        other = NS(batch_key="CAM", data_loader_config=NS(input_stream_name="camera_x"))
        self.assertEqual(label_stream_from_streams([other, label]), "label_dyo")
        self.assertEqual(label_stream_from_streams([NS(data_loader_config=NS(input_stream_name="s", label_definition=1))]), "s")

    def test_none_when_absent(self):
        self.assertIsNone(label_stream_from_streams(None))
        self.assertIsNone(label_stream_from_streams([NS(data_loader_config=NS(input_stream_name="camera_x"))]))


class RadarRange(unittest.TestCase):
    def test_range_pairs_follow_the_head_detection_range(self):
        det = (-96.0, -48.0, -5.0, 192.0, 48.0, 5.0)
        self.assertEqual(radar_range_from_detection_range(det, True), [[-96.0, 192.0], [-48.0, 48.0]])

    def test_none_without_radar_input(self):
        self.assertIsNone(radar_range_from_detection_range((0, 0, 0, 1, 1, 1), False))   # GT lidar config


class SchemaBump(unittest.TestCase):
    def _manifest(self, model, schema_version=None):
        with tempfile.TemporaryDirectory() as tmp:
            w = BundleWriter(Path(tmp) / "r", source={"config_name": "c", "capture_level": "standard"}, model=model,
                             schema_version=schema_version)
            return w.manifest()

    def test_radar_fields_raise_1_1_to_1_5(self):
        m = self._manifest({"fov_metric_ranges_deg": TRI_FOV})
        self.assertEqual(m["schema_version"], SCHEMA_VERSION_15)

    def test_higher_schema_is_kept_and_gt_is_unchanged(self):
        self.assertEqual(self._manifest({"fov_metric_ranges_deg": TRI_FOV}, "1.6.0")["schema_version"], "1.6.0")
        self.assertEqual(self._manifest({"num_layers": 2})["schema_version"], "1.1.0")            # GT: no radar fields
        self.assertEqual(self._manifest({"num_layers": 2}, "1.4.0")["schema_version"], "1.4.0")


if __name__ == "__main__":
    unittest.main()
