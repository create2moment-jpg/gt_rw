"""Head-only re-run of a whole run (gtdebug_live.head_replay, W28): the parts that run without torch."""
from __future__ import annotations

import unittest

from gtdebug_live import head_replay as HR
from gtdebug_live import protocol as P

INFO = P.model_info(num_slots=12, num_layers=2, classes=["car", "ped"],
                    feature_maps=[{"id": "cam", "group": "camera"}, {"id": "lid", "group": "lidar"},
                                  {"id": "rad", "group": "radar"}],
                    slot_groups=[{"id": "radar", "kind": "radar", "start": 0, "count": 2},
                                 {"id": "learned", "kind": "learned", "start": 2, "count": 6},
                                 {"id": "memory", "kind": "memory", "start": 8, "count": 4}],
                    memory_start=8, memory_size=4, temporal=True, self_attention=True, score_threshold=0.3, top_k=10,
                    bev_range=None)


class PresetTests(unittest.TestCase):
    def test_presets_are_valid_interventions_for_the_model(self):
        for name in HR.PRESETS:
            ch = HR.preset_changes(name, keep=3)
            HR.check_run_wide(ch)
            norm = P.normalize(ch, INFO)
            self.assertEqual(len(norm), 0 if name == "none" else 1, name)
        fewer = P.normalize(HR.preset_changes("fewer_queries", 3), INFO)[0]
        self.assertEqual(fewer["slots"], [5, 6, 7])       # learned 2..7, the first 3 stay on

    def test_preset_errors(self):
        with self.assertRaises(ValueError):
            HR.preset_changes("fewer_queries")
        with self.assertRaises(ValueError):
            HR.preset_changes("bogus")

    def test_single_frame_ops_are_refused(self):
        for op in ("move_ref", "inject_query", "reset_memory_slot", "stride", "memory", "calib_perturb"):
            with self.assertRaises(P.InterventionError):
                HR.check_run_wide([{"op": op}])
        with self.assertRaises(P.InterventionError):
            HR.check_run_wide({"op": "top_k"})
        self.assertEqual(HR.check_run_wide(None), [])
        HR.check_run_wide([{"op": "top_k", "value": 5}, {"op": "drop_input", "target": "radar"}])


class OutputTests(unittest.TestCase):
    def det(self, q, s, x=0.0, cls=0):
        return {"id": 0, "query": q, "score": s, "cls": cls, "center": [x, 0.0, 0.0]}

    def test_post_filter_drops_switched_off_slots_and_keeps_top_k(self):
        dets = [self.det(1, 0.9), self.det(5, 0.8), self.det(6, 0.95), self.det(2, 0.1)]
        out = HR.post_filter([dict(d) for d in dets], disabled={5}, top_k=2)
        self.assertEqual([d["query"] for d in out], [6, 1])
        self.assertEqual([d["id"] for d in out], [0, 1])
        self.assertEqual(len(HR.post_filter([dict(d) for d in dets], disabled=set(), top_k=None)), 4)

    def test_parity_rows_and_verdict(self):
        same = HR.parity([self.det(1, 0.5, 1.0)], [self.det(1, 0.5, 1.0)])
        self.assertEqual(same["max_score_diff"], 0.0)
        moved = HR.parity([self.det(1, 0.5, 1.0), self.det(2, 0.4)], [self.det(1, 0.6, 1.5, cls=1)])
        self.assertEqual((moved["only_full"], moved["class_changes"], moved["max_center_diff_m"]), (1, 1, 0.5))
        self.assertTrue(HR.parity_summary([same])["ok"])
        bad = HR.parity_summary([same, moved])
        self.assertFalse(bad["ok"])
        self.assertIn("NO parity", bad["verdict"])
        self.assertFalse(HR.parity_summary([])["ok"])

    def test_checkpoint_must_match_the_full_run(self):
        m = {"checkpoint_sha256": "a" * 64}
        self.assertIsNone(HR.checkpoint_problem(m, "a" * 64, False))
        self.assertIn("differs", str(HR.checkpoint_problem(m, "b" * 64, False)))
        self.assertIsNone(HR.checkpoint_problem(m, "b" * 64, True))
        self.assertIsNone(HR.checkpoint_problem({}, "b" * 64, False))

    def test_new_run_id_names_parity_runs(self):
        self.assertIn("__parity_", HR.new_run_id("ev", []))
        self.assertIn("__hr_", HR.new_run_id("ev", ["top_k"]))


class CaptureArgsFromMetaTests(unittest.TestCase):
    """The re-run rebuilds the capture arguments from the full run's head_inputs.json."""

    def test_loomy_run_gets_no_source_flag(self):
        from gtdebug_capture.run_capture import parse_args

        out = HR.capture_args_from_meta({"config_name": "cfg", "checkpoint": "/m.ckpt", "level": "standard",
                                         "overrides": ["a=1"]}, [])
        self.assertEqual(out, ["--config_name", "cfg", "--checkpoint", "/m.ckpt", "--level", "standard",
                               "--overrides", "a=1"])
        self.assertNotIn("--source", out)
        self.assertEqual(parse_args(out).overrides, ["a=1"])   # the real parser accepts it (a bare token would exit)

    def test_recorded_overrides_are_added_once_and_parse_with_the_callers_own(self):
        from gtdebug_capture.run_capture import parse_args

        out = HR.capture_args_from_meta({"overrides": ["a=1", "loomy_data_config.use_local_dataset=False"]},
                                        ["--overrides", "a=1"])
        self.assertEqual(parse_args(out).overrides, ["a=1", "loomy_data_config.use_local_dataset=False"])

    def test_scene_run_passes_source_scene_so_the_loomy_data_path_is_skipped(self):
        from gtdebug_capture.run_capture import parse_args

        out = HR.capture_args_from_meta({"config_name": "cfg", "data_source": "scene"}, ["--device", "cpu"])
        self.assertEqual(out[-2:], ["--source", "scene"])
        self.assertEqual(parse_args(out).source, "scene")      # no --scene needed: no scene is read again

    def test_the_callers_explicit_source_wins_and_the_input_is_not_modified(self):
        rest = ["--source", "loomy"]
        out = HR.capture_args_from_meta({"data_source": "scene"}, rest)
        self.assertEqual(out.count("--source"), 1)
        self.assertEqual(rest, ["--source", "loomy"])


if __name__ == "__main__":
    unittest.main()
