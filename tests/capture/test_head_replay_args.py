"""The capture arguments that ``gtdebug_live.head_replay`` rebuilds are accepted by the capture's own parser.

Moved from tests/live/test_head_replay.py (CaptureArgsFromMetaTests): they import ``gtdebug_capture``, which is not part of the
product export, so the argument-building assertions stay there and the parser assertions live here.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

LIVE = Path(__file__).resolve().parents[2] / "adapters" / "live"
if str(LIVE) not in sys.path:
    sys.path.insert(0, str(LIVE))

from gtdebug_capture.run_capture import parse_args  # noqa: E402
from gtdebug_live import head_replay as HR  # noqa: E402


class CaptureArgsParseTests(unittest.TestCase):
    def test_a_dataset_run_parses(self):
        out = HR.capture_args_from_meta({"config_name": "cfg", "checkpoint": "/m.ckpt", "level": "standard",
                                         "overrides": ["a=1"]}, [])
        self.assertEqual(parse_args(out).overrides, ["a=1"])   # the real parser accepts it (a bare token would exit)

    def test_recorded_overrides_are_added_once_and_parse_with_the_callers_own(self):
        out = HR.capture_args_from_meta({"overrides": ["a=1", "loomy_data_config.use_local_dataset=False"]},
                                        ["--overrides", "a=1"])
        self.assertEqual(parse_args(out).overrides, ["a=1", "loomy_data_config.use_local_dataset=False"])

    def test_a_scene_run_parses_without_a_scene_path(self):
        out = HR.capture_args_from_meta({"config_name": "cfg", "data_source": "scene"}, ["--device", "cpu"])
        self.assertEqual(parse_args(out).source, "scene")      # no --scene needed: no scene is read again
