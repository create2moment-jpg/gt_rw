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
            self.assertEqual(len(norm), {"none": 0, "radar_off": 2}.get(name, 1), name)
        fewer = P.normalize(HR.preset_changes("fewer_queries", 3), INFO)[0]
        self.assertEqual(fewer["slots"], [5, 6, 7])       # learned 2..7, the first 3 stay on

    def test_radar_off_drops_the_radar_features_and_the_radar_queries_drop_radar_keeps_them(self):
        feat_only = P.normalize(HR.preset_changes("drop_radar"), INFO)
        self.assertEqual([n["op"] for n in feat_only], ["scale_input"])
        both = P.normalize(HR.preset_changes("radar_off"), INFO)
        self.assertEqual([n["op"] for n in both], ["scale_input", "disable_slots"])
        self.assertEqual((both[0]["target"], both[0]["scale"]), ("radar", 0.0))
        self.assertEqual(both[1]["slots"], [0, 1])      # the whole radar group (R slots), none kept

    def test_presets_of_a_missing_sensor_are_refused_before_the_model_is_built(self):
        no_lidar = {"feature_maps": [{"id": "CAM_s8", "sensor": "CAM", "kind": "camera"},
                                     {"id": "radar", "sensor": "radar", "kind": "bev"}],
                    "slot_groups": [{"id": "radar", "kind": "radar", "start": 0, "count": 32}]}
        self.assertIn("lidar", HR.preset_problem("drop_lidar", no_lidar) or "")
        for ok in ("none", "drop_radar", "radar_off", "drop_camera", "no_memory"):
            self.assertIsNone(HR.preset_problem(ok, no_lidar), ok)
        self.assertIn("radar", HR.preset_problem("radar_off", {"feature_maps": [{"id": "lidar_s8", "sensor": "lidar",
                                                                                 "kind": "bev"}]}) or "")
        gt_like = {"feature_maps": [{"id": "lidar_s8", "sensor": "lidar", "kind": "bev"},
                                    {"id": "radar", "sensor": "radar", "kind": "bev"}],
                   "slot_groups": [{"id": "learned", "kind": "learned", "start": 0, "count": 8}]}
        self.assertIn("radar query", HR.preset_problem("radar_off", gt_like) or "")   # radar map, no radar slots
        self.assertIsNone(HR.preset_problem("drop_radar", gt_like))
        with_slots = {"feature_maps": gt_like["feature_maps"],
                      "slot_groups": [{"id": "radar", "kind": "radar", "start": 0, "count": 2}] + gt_like["slot_groups"]}
        self.assertIsNone(HR.preset_problem("radar_off", with_slots))
        self.assertIsNone(HR.preset_problem("drop_lidar", {}))      # an old run without feature maps: not refused
        self.assertIsNone(HR.preset_problem("drop_lidar", None))

    def test_fewer_tracked_keeps_the_first_memory_slots(self):
        fewer = P.normalize(HR.preset_changes("fewer_tracked", 1), INFO)[0]
        self.assertEqual(fewer["slots"], [9, 10, 11])
        with self.assertRaises(ValueError):
            HR.preset_changes("fewer_tracked")

    def test_fewer_tracked_is_refused_where_it_would_mean_something_else(self):
        ch = HR.preset_changes("fewer_tracked", 1)
        self.assertIsNone(HR.memory_problem(ch, INFO, 1, False))
        self.assertIn("2 frames", HR.memory_problem(ch, INFO, 2, False) or "")
        self.assertIn("fixed places", HR.memory_problem(ch, INFO, 1, True) or "")
        self.assertIn("nothing to switch off", HR.memory_problem(ch, dict(INFO, memory_size=0), 1, False) or "")
        self.assertIsNone(HR.memory_problem(HR.preset_changes("ego_off"), INFO, 2, True))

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


class BackendTableTests(unittest.TestCase):
    def test_backend_table_equals_the_model_side_table(self):
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location(   # stdlib-only module of the backend; the suites do not share paths
            "replay_presets_under_test", Path(__file__).resolve().parents[2] / "backend" / "gtdebug_backend" / "replay_presets.py")
        assert spec is not None and spec.loader is not None
        RP = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(RP)
        self.assertEqual(RP.PRESET_NEEDS, HR.PRESET_NEEDS)
        for model in (None, {}, {"feature_maps": [{"id": "radar", "sensor": "radar", "kind": "bev"}]},
                      {"feature_maps": [{"id": "lidar_s8", "sensor": "lidar", "kind": "bev"},
                                        {"id": "c", "sensor": "c", "kind": "camera"}]},
                      {"feature_maps": [{"id": "radar", "sensor": "radar", "kind": "bev"}],
                       "slot_groups": [{"id": "learned", "kind": "learned", "start": 0, "count": 8}]},
                      {"feature_maps": [{"id": "radar", "sensor": "radar", "kind": "bev"}],
                       "slot_groups": [{"id": "radar", "kind": "radar", "start": 0, "count": 4}]}):
            self.assertEqual(RP.model_groups(model), HR.model_groups(model))
            for preset in HR.PRESETS:
                self.assertEqual(RP.problem(preset, model) is None, HR.preset_problem(preset, model) is None)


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

    def test_dataset_run_gets_no_source_flag(self):
        out = HR.capture_args_from_meta({"config_name": "cfg", "checkpoint": "/m.ckpt", "level": "standard",
                                         "overrides": ["a=1"]}, [])
        self.assertEqual(out, ["--config_name", "cfg", "--checkpoint", "/m.ckpt", "--level", "standard",
                               "--overrides", "a=1"])
        self.assertNotIn("--source", out)
        # the capture's own parser accepts it: tests/capture/test_head_replay_args.py

    def test_the_radar_knob_is_never_re_applied_from_the_saved_meta(self):
        meta = {"config_name": "cfg", "radar_accumulation": {"voxelizer_frames_per_sensor": 3, "model_default": 6,
                                                              "requested": 3, "overridden": True}}
        self.assertNotIn("--radar-frames-per-sensor", HR.capture_args_from_meta(meta, []))

    def test_scene_run_passes_source_scene_so_the_dataset_path_is_skipped(self):
        out = HR.capture_args_from_meta({"config_name": "cfg", "data_source": "scene"}, ["--device", "cpu"])
        self.assertEqual(out[-2:], ["--source", "scene"])      # no --scene needed: no scene is read again (parser: tests/capture)

    def test_the_callers_explicit_source_wins_and_the_input_is_not_modified(self):
        rest = ["--source", "dataset"]
        out = HR.capture_args_from_meta({"data_source": "scene"}, rest)
        self.assertEqual(out.count("--source"), 1)
        self.assertEqual(rest, ["--source", "dataset"])


if __name__ == "__main__":
    unittest.main()
