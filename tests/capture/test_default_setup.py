"""The default setup is the online 1v5r trifocal config; the lidar GT config stays fully supported (explicit)."""
import unittest
from pathlib import Path

from gtdebug_capture import DEFAULT_CONFIG, GT_CONFIG, MONO_1V5R_CONFIG, check_lidar_nan, run_capture
from gtdebug_capture.profiles import load_profiles, match_profile

TRI = "sparse_detection_temporal_1v5r_loomy_trifocal"
GT = "sparse_detection_temporal_ground_truth_loomy"


class DefaultSetupTests(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((DEFAULT_CONFIG, GT_CONFIG, MONO_1V5R_CONFIG),
                         (TRI, GT, "sparse_detection_temporal_1v5r_loomy"))

    def test_run_capture_defaults_to_1v5r_trifocal(self):
        self.assertEqual(run_capture.parse_args(["--random_weights"]).config_name, TRI)
        self.assertIs(run_capture.DEFAULT_CONFIG, DEFAULT_CONFIG)

    def test_gt_stays_selectable_in_run_capture(self):
        a = run_capture.parse_args(["--config_name", GT, "--checkpoint", "x.ckpt"])
        self.assertEqual(a.config_name, GT)

    def test_lidar_only_check_stays_on_gt(self):
        self.assertEqual(check_lidar_nan.DEFAULT_CONFIG, GT)
        self.assertEqual(check_lidar_nan.parse_args([]).config_name, GT)

    def test_gt_profile_notes_stay(self):
        name, notes = match_profile(GT, load_profiles())
        self.assertEqual(name, "ground_truth")
        self.assertTrue({"F-10", "F-12", "F-13", "F-32"} <= {n["id"] for n in notes})


class OnlineProfileTests(unittest.TestCase):
    WS = Path(__file__).resolve().parents[2]

    def test_1v5r_configs_match_online_profile_with_notes(self):
        profs = load_profiles()
        for cfg in (TRI, "sparse_detection_temporal_1v5r_loomy", "release_temporal_1v5r_loomy_trifocal"):
            name, notes = match_profile(cfg, profs)
            self.assertEqual(name, "online_1v5r", cfg)
            self.assertEqual([n["id"] for n in notes],
                             ["F-10", "F-61", "F-56", "F-57", "F-114", "F-112", "CF-R-9", "F-74"])
        # GT and unrelated configs are not captured by the 1v5r pattern
        self.assertEqual(match_profile(GT, profs)[0], "ground_truth")
        self.assertEqual(match_profile("release_temporal_loomy_trifocal", profs)[0], "default")

    def test_every_cited_finding_exists_in_the_docs(self):
        findings = (self.WS / "docs/ground_truth/11_findings.md").read_text(encoding="utf-8")
        cfg_ref = (self.WS / "docs/online_1v5r/02_configuration_reference.md").read_text(encoding="utf-8")
        for n in match_profile(TRI, load_profiles())[1]:
            ref_file = self.WS / n["ref"].split("#")[0]
            self.assertTrue(ref_file.is_file(), n["id"])
            if n["id"].startswith("F-"):
                self.assertIn(f"| {n['id']} |", findings, n["id"])
            else:
                self.assertIn(f"| {n['id']} |", cfg_ref, n["id"])


if __name__ == "__main__":
    unittest.main()
