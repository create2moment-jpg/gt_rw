"""loomy_direct implements the GT stream selection only: other configs (1v5r) are refused, GT stays accepted."""
from __future__ import annotations

import unittest

from gtdebug_loomy_direct import export

TRI = "sparse_detection_temporal_1v5r_loomy_trifocal"


class ConfigGuard(unittest.TestCase):
    def test_gt_and_default_are_accepted(self):
        for name in (None, "", export.GT_CONFIG_NAME):
            export.check_config_name(name)   # no exception

    def test_1v5r_is_refused_with_a_pointer_to_the_config_driven_readers(self):
        for name in (TRI, "sparse_detection_temporal_1v5r_loomy", "release_temporal_loomy_trifocal"):
            with self.assertRaises(SystemExit) as cm:
                export.check_config_name(name)
            msg = str(cm.exception)
            self.assertIn(name, msg)
            self.assertIn("51_sensors_local_config", msg)

    def test_parser_default_is_gt_and_export_refuses_before_reading_anything(self):
        ap = export.build_parser()
        self.assertEqual(ap.parse_args([]).config_name, export.GT_CONFIG_NAME)
        with self.assertRaises(SystemExit):
            export.export(ap.parse_args(["--config-name", TRI, "--data-root", "does-not-exist"]))


if __name__ == "__main__":
    unittest.main()
