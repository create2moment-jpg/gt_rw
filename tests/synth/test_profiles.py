"""Profile file parsing, inheritance and --set overrides (stdlib only)."""
from __future__ import annotations

import os
import tempfile
import unittest

import synth_profiles as sp


class ProfileTests(unittest.TestCase):
    def test_all_profiles_resolve(self):
        for name in sp.names():
            cfg = sp.resolve(name)
            self.assertEqual(cfg["name"], name)
            self.assertIn(cfg["model"], sp.CHOICES["model"])

    def test_real_profiles_match_the_owner_facts(self):
        gt = sp.resolve("real")
        self.assertEqual((gt["sequences"], gt["frames"]), (1, 60))
        self.assertAlmostEqual(gt["dt"], 0.467)
        self.assertEqual(gt["model"], "gt")
        self.assertEqual(gt["cameras"]["set"], "gt5")
        self.assertGreaterEqual(gt["lidar"]["points"], 350000)
        on = sp.resolve("real_1v5r")
        self.assertEqual((on["sequences"], on["frames"]), (1, 450))
        self.assertAlmostEqual(1.0 / on["dt"], 15.0, places=1)
        self.assertTrue(on["no_gt"])
        self.assertEqual((on["cameras"]["set"], on["radar"]["devices"], on["lidar"]["enabled"]), ("fc1", "5r", False))
        self.assertEqual(on["model"], "online_1v5r")

    def test_stress_inherits_real(self):
        st, real = sp.resolve("stress"), sp.resolve("real")
        self.assertEqual(st["chain"], ["real", "stress"])
        self.assertEqual(st["frames"], real["frames"])
        self.assertGreater(st["sequences"], 1)
        self.assertEqual(st["lidar"]["points"], 2 * real["lidar"]["points"])
        self.assertEqual(st["cameras"], real["cameras"])     # untouched tables come from real / base

    def test_tiny_is_legacy(self):
        t = sp.resolve("tiny")
        self.assertTrue(t["legacy"])
        self.assertEqual(t["backend"], "stdlib")

    def test_overrides(self):
        cfg = sp.resolve("real", ["lidar.points=400000", "frames=100", "cameras.images=false",
                                  'radar.generations=["gen7"]', "dt=1", "radar.points.gen7=50000"])
        self.assertEqual(cfg["lidar"]["points"], 400000)
        self.assertEqual(cfg["frames"], 100)
        self.assertFalse(cfg["cameras"]["images"])
        self.assertEqual(cfg["radar"]["generations"], ["gen7"])
        self.assertIsInstance(cfg["dt"], float)                # int literal promoted for a float key
        self.assertEqual(cfg["radar"]["points"]["gen7"], 50000)
        self.assertEqual(cfg["radar"]["points"]["gen5"], sp.resolve("real")["radar"]["points"]["gen5"])
        self.assertEqual(sp.parse_value("abc"), "abc")         # bare strings are accepted

    def test_bad_overrides(self):
        for bad in ("lidar.pointz=1", "frames=abc", "lidar=3", "nokey", "model=\"vit\"", "frames=0",
                    "cameras.set=\"x\"", "radar.generations=[\"gen9\"]", "backend=\"stdlib\""):
            with self.subTest(bad=bad), self.assertRaises(sp.ProfileError):
                sp.resolve("real", [bad])
        with self.assertRaises(sp.ProfileError):
            sp.resolve("nope")

    def test_unknown_key_in_file_and_cycles(self):
        with open(sp.DEFAULT_PATH, encoding="utf-8") as f:
            base = f.read()
        for extra, msg in (("\n[profiles.bad]\nfrobnicate = 1\n", "unknown key"),
                           ("\n[profiles.c1]\ninherits = [\"c2\"]\n[profiles.c2]\ninherits = [\"c1\"]\n", "cycle")):
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "p.toml")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(base + extra)
                name = "bad" if "bad" in extra else "c1"
                with self.assertRaisesRegex(sp.ProfileError, msg):
                    sp.resolve(name, path=p)


if __name__ == "__main__":
    unittest.main()
