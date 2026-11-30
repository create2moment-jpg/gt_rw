"""W31 hang guard of the capture adapter: ``run_capture --max-wall-s`` and the training probe's ``max_wall_s`` (pure
parts, no torch): the cap predicate, the CLI flag, the bundle note and the probe config validation."""
from __future__ import annotations

import argparse
import unittest

from gtdebug_capture import run_capture as RC
from gtdebug_capture.probe.config import ProbeConfigError, config_from_mapping


class WallCapTests(unittest.TestCase):
    def test_predicate(self):
        self.assertFalse(RC.wall_cap_reached(100.0, None, now=1e9))
        self.assertFalse(RC.wall_cap_reached(100.0, 0, now=1e9))
        self.assertFalse(RC.wall_cap_reached(100.0, 5.0, now=104.9))
        self.assertTrue(RC.wall_cap_reached(100.0, 5.0, now=105.0))

    def test_cli_flag_and_note(self):
        args = RC.parse_args(["--random_weights", "--max-wall-s", "90"])
        self.assertEqual(args.max_wall_s, 90.0)
        self.assertIsNone(RC.parse_args(["--random_weights"]).max_wall_s)
        self.assertIsNone(RC.wall_cap_note(args))
        args.wall_capped_s = 91.2
        note = RC.wall_cap_note(args)
        self.assertIn("--max-wall-s 90", note or "")
        self.assertIn("91.2 s", note or "")
        self.assertIsNone(RC.wall_cap_note(argparse.Namespace()))      # the live server's args have no cap

    def test_probe_config(self):
        base = {"frames_per_sequence": 2, "sequences": "1"}
        self.assertEqual(config_from_mapping(base).max_wall_s, 0.0)
        self.assertEqual(config_from_mapping({**base, "max_wall_s": 120}).max_wall_s, 120)
        with self.assertRaises(ProbeConfigError):
            config_from_mapping({**base, "max_wall_s": -1})


if __name__ == "__main__":
    unittest.main()
