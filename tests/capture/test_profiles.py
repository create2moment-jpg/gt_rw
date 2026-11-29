"""Config-agnostic capture (decision 0002, schema 1.1): profiles, slot groups / capabilities from params, task
selection, generic geometry guard, rank rules in the writer, aux detections. Stdlib only (no torch)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from bundle_reader import read_frame, read_json, read_tensors
from gtdebug_capture import convert, profiles
from gtdebug_capture.bundle_writer import BundleWriter
from gtdebug_capture.run_capture import frame_record

from test_geometry import CAM


def fake_head_params(q=896, tr=256, temporal=True, radar=32, use_radar=True, points=1, weights=False,
                     cam_heads=0, layers=4, drop=0, embed=512, subclasses=False):
    layer = NS(cross_attn_num_points=points, cross_attn_compute_weights=weights)
    dec = NS(num_layers=layers, drop_last_decoder_layers=drop, layer_params=layer)
    fh = NS(num_queries=q, memory_num_tokens=tr, temporal_mode=temporal, num_radar_queries=radar,
            use_radar_queries=use_radar, decoder_params=dec, embed_dim=embed, predict_subclasses=subclasses)
    return NS(fusion_head_params=fh, num_camera_heads=cam_heads, max_detections=256)


class ProfileFileTests(unittest.TestCase):
    def test_repository_profiles(self):
        profs = profiles.load_profiles()
        self.assertTrue(profiles.PROFILES_FILE.is_file())
        name, notes = profiles.match_profile("sparse_detection_temporal_ground_truth_loomy", profs)
        self.assertEqual(name, "ground_truth")
        self.assertEqual([n["id"] for n in notes], ["F-10", "F-12", "F-13", "F-32"])
        self.assertTrue(all(n["ref"].startswith("docs/ground_truth/11_findings.md#") and n["text"] for n in notes))
        self.assertEqual(profiles.match_profile("release_temporal_loomy_trifocal", profs), ("default", []))
        self.assertEqual(profiles.match_profile(None, profs), ("default", []))

    def test_first_match_wins_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p.toml"
            p.write_text('[[profile]]\nname = "rel"\npatterns = "release_*"\n'
                         '[[profile.notes]]\ntext = "release note"\n'
                         '[[profile]]\nname = "any"\npatterns = ["*"]\n', encoding="utf-8")
            profs = profiles.load_profiles(p)
            self.assertEqual(profiles.match_profile("release_temporal_1v5r_trifocal", profs),
                             ("rel", [{"text": "release note"}]))
            self.assertEqual(profiles.match_profile("Release_x", profs)[0], "any")  # case-sensitive
            p.write_text('[[profile]]\nname = "x"\npatterns = ["*"]\n[[profile.notes]]\nid = "F-1"\n',
                         encoding="utf-8")
            with self.assertRaises(ValueError):
                profiles.load_profiles(p)
            self.assertEqual(profiles.load_profiles(Path(td) / "missing.toml"), [])


class SlotDerivationTests(unittest.TestCase):
    def test_slot_groups_order(self):
        g = profiles.slot_groups(32, 256, 64)
        self.assertEqual([(x["kind"], x["start"], x["count"]) for x in g],
                         [("radar", 0, 32), ("learned", 32, 256), ("memory", 288, 64)])
        self.assertEqual([x["kind"] for x in profiles.slot_groups(0, 300, 0)], ["learned"])
        self.assertEqual(profiles.slot_type_codes(profiles.slot_groups(2, 3, 1)), [2, 2, 0, 0, 0, 1])

    def test_gt_params(self):
        info = profiles.model_info_from_params(fake_head_params(), radar_input=False, runtime_num_slots=1152,
                                               self_attention=True)
        self.assertEqual(info["slot_groups"], [{"id": "learned", "kind": "learned", "start": 0, "count": 896},
                                               {"id": "memory", "kind": "memory", "start": 896, "count": 256}])
        self.assertEqual(info["capabilities"], {"temporal_memory": True, "memory_size": 256,
                                                "cross_attn_weights": False, "num_sampling_points": 1,
                                                "radar_queries": False, "camera_heads": False, "subclasses": False,
                                                "self_attention": True})
        self.assertEqual((info["num_layers"], info["embed_dim"], info["head_type"]), (4, 512, "sparse_fusion"))

    def test_release_params(self):
        hp = fake_head_params(q=256, tr=64, points=4, weights=True, cam_heads=2, layers=5, drop=1, embed=256,
                              subclasses=True)
        info = profiles.model_info_from_params(hp, radar_input=True, runtime_num_slots=352)
        self.assertEqual([(g["kind"], g["count"]) for g in info["slot_groups"]],
                         [("radar", 32), ("learned", 256), ("memory", 64)])
        c = info["capabilities"]
        self.assertEqual((c["radar_queries"], c["num_sampling_points"], c["cross_attn_weights"], c["camera_heads"],
                          c["subclasses"]), (True, 4, True, True, True))
        self.assertEqual(info["num_layers"], 4)
        # fewer radar queries at runtime than configured: allowed, the runtime count wins
        info = profiles.model_info_from_params(hp, radar_input=True, runtime_num_slots=340)
        self.assertEqual(info["slot_groups"][0]["count"], 20)
        with self.assertRaises(ValueError):
            profiles.model_info_from_params(hp, radar_input=True, runtime_num_slots=400)
        with self.assertRaises(ValueError):  # no radar input -> no radar slots expected
            profiles.model_info_from_params(hp, radar_input=False, runtime_num_slots=352)

    def test_non_temporal_params(self):
        hp = fake_head_params(q=300, tr=128, temporal=False, layers=3)
        info = profiles.model_info_from_params(hp, radar_input=False, runtime_num_slots=300)
        self.assertEqual(info["slot_groups"], [{"id": "learned", "kind": "learned", "start": 0, "count": 300}])
        self.assertEqual((info["num_memory_tokens"], info["capabilities"]["temporal_memory"],
                          info["capabilities"]["memory_size"]), (0, False, 0))


class TaskTests(unittest.TestCase):
    def test_select_and_name(self):
        ids = ["sparse_detection", "sparse_detection_camera_only"]
        self.assertEqual(profiles.select_tasks(ids, None), ids)
        self.assertEqual(profiles.select_tasks(ids, ["sparse_detection_camera_only"]), ["sparse_detection_camera_only"])
        with self.assertRaises(ValueError):
            profiles.select_tasks(ids, ["occupancy"])
        with self.assertRaises(ValueError):
            profiles.select_tasks([], None)
        out = Path("artifacts/runs/r1")
        self.assertEqual(profiles.bundle_dir(out, "sparse_detection", False), out)
        self.assertEqual(profiles.bundle_dir(out, "sparse_detection", True).name, "r1__sparse_detection")
        un = profiles.unsupported_tasks([("occupancy", "OccupancyHead"), ("sparse_detection", "SparseDetectionHead")],
                                        ["sparse_detection"])
        self.assertEqual([u["task_id"] for u in un], ["occupancy"])
        self.assertIn("OccupancyHead", un[0]["reason"])

    def test_generic_geometry_guard(self):
        lay = NS(x_min=-96.0, y_min=-48.0, x_max=192.0, y_max=48.0)
        ok = profiles.geometry_problem("sparse_detection", profiles.layout_xy(lay),
                                       profiles.range_xy((-96, -48, -5, 192, 48, 5)))
        self.assertIsNone(ok)
        msg = profiles.geometry_problem("sparse_detection_camera_only", profiles.layout_xy(lay),
                                        profiles.range_xy((-32, -64, -5, 96, 64, 5)))
        self.assertIn("sparse_detection_camera_only", msg)
        self.assertIn("F-33", msg)


L, N = 2, 3


class RankRuleWriterTests(unittest.TestCase):
    def write(self, raw, cams=(CAM,)):
        uv, valid, _ = convert.project_sample_points(raw["sample_point"], list(cams))
        tensors = convert.build_tensors(raw, "detailed", cam_uv=uv, cam_valid=valid)
        td = tempfile.mkdtemp()
        w = BundleWriter(Path(td) / "run", run_id="r")
        w.write_frame("s", 0, timestamp_ns=0, frame={}, tensors=tensors)
        w.finalize()
        return read_tensors(Path(td) / "run", "tensors/s/000000.bin")

    def test_multi_point_shapes(self):
        P, M = 2, 4
        raw = {"num_slots": N, "num_memory": 1, "num_radar": 1,
               "sample_point": [[[[10, 0, 0], [12, 1, 0]]] * N] * L,
               "sensor_norm": [[[[1.0] * M] * P] * N] * L,
               "xattn_w": [[[[1.0 / (P * M)] * M] * P] * N] * L}
        index, vals = self.write(raw)
        shapes = {k: v["shape"] for k, v in index["tensors"].items()}
        for name in ("q.layer.sample_point", "q.layer.cam_uv", "q.layer.cam_valid", "q.layer.sensor_norm",
                     "q.layer.xattn_w"):
            self.assertEqual(shapes[name], convert.point_tensor_shape(name, L, N, P, C=1, M=M), name)
        self.assertEqual(shapes["q.layer.cam_uv"], [L, N, P, 1, 2])
        self.assertEqual(vals["q.slot_type"], [2, 0, 1])  # [radar | learned | memory]
        self.assertEqual(vals["q.layer.sample_point"][1][2][1], [12.0, 1.0, 0.0])

    def test_single_point_keeps_1_0_layout(self):
        raw = {"num_slots": N, "num_memory": 1, "sample_point": [[[10, 0, 0]] * N] * L,
               "sensor_norm": [[[1.0, 2.0]] * N] * L}
        index, vals = self.write(raw)
        shapes = {k: v["shape"] for k, v in index["tensors"].items()}
        self.assertEqual(shapes["q.layer.sample_point"], [L, N, 3])
        self.assertEqual(shapes["q.layer.cam_uv"], [L, N, 1, 2])
        self.assertEqual(shapes["q.layer.cam_valid"], [L, N, 1])
        self.assertEqual(shapes["q.layer.sensor_norm"], [L, N, 2])
        self.assertNotIn("q.layer.xattn_w", shapes)
        self.assertEqual(vals["q.slot_type"], [0, 0, 1])
        self.assertEqual(convert.point_tensor_shape("q.layer.xattn_w", L, N, 1, M=7), [L, N, 7])

    def test_equivalence_expected_shapes(self):
        from gtdebug_capture import equivalence

        e = equivalence.expected_shapes(352, 4, 5, 7, 8, 256, points=4, weights=True)
        self.assertEqual(e["q.layer.xattn_w"], [4, 352, 4, 7])
        self.assertNotIn("q.layer.sensor_norm", e)
        self.assertEqual(e["q.layer.cam_uv"], [4, 352, 4, 5, 2])
        e = equivalence.expected_shapes(1152, 4, 5, 7, 8, 512)
        self.assertEqual((e["q.layer.sample_point"], e["q.layer.sensor_norm"]), ([4, 1152, 3], [4, 1152, 7]))
        self.assertNotIn("q.layer.xattn_w", e)


class AuxAndFrameTests(unittest.TestCase):
    def test_aux_records(self):
        cams = [{"id": "camera_tv_0", "image_size": [400, 200]}]
        raw = [{"head": "camera_focal", "camera_id": "camera_tv_0", "cls": 2, "score": 0.8,
                "cxcywh_norm": [0.5, 0.5, 0.1, 0.2]},
               {"head": "camera_focal", "camera_id": "unknown_1", "cls": 0, "score": 0.4,
                "cxcywh_norm": [0.2, 0.2, 0.2, 0.2]}]
        out = convert.aux_records(raw, cams)
        self.assertEqual(out[0]["box2d"], [180.0, 80.0, 220.0, 120.0])
        self.assertEqual((out[0]["cls"], out[0]["score"], out[0]["camera_id"]), (2, 0.8, "camera_tv_0"))
        self.assertIsNone(out[1]["box2d"])
        for a, b in zip(out[1]["box2d_norm"], [0.1, 0.1, 0.3, 0.3]):
            self.assertAlmostEqual(a, b)

    def test_frame_record_non_temporal(self):
        raw = {"num_slots": 3, "num_memory": 0, "memory_selected_slots": None,
               "aux_camera": [{"camera_id": "x", "cls": 0, "score": 0.5, "cxcywh_norm": [0.5, 0.5, 0.2, 0.2]}]}
        frame, tensors = frame_record(raw, [], convert.IDENTITY4, "standard", 0, temporal=False)
        self.assertIsNone(frame["memory_selected_slots"])
        self.assertEqual(len(frame["aux_detections"]), 1)
        self.assertEqual(tensors["q.slot_type"][1], [0, 0, 0])
        frame, _ = frame_record({"num_slots": 3, "num_memory": 1, "memory_selected_slots": [2]}, [],
                                convert.IDENTITY4, "standard", 0)
        self.assertEqual(frame["memory_selected_slots"], [2])
        self.assertNotIn("aux_detections", frame)

    def test_manifest_source_keys(self):
        with tempfile.TemporaryDirectory() as td:
            w = BundleWriter(Path(td) / "run", run_id="r", source={"task_id": "sparse_detection", "profile": "default",
                                                                   "unsupported_tasks": [{"task_id": "occupancy",
                                                                                          "reason": "x"}]})
            w.update_model(slot_groups=profiles.slot_groups(0, 4, 2))
            w.write_frame("s", 0, timestamp_ns=0, frame={"memory_selected_slots": None})
            w.finalize()
            man = read_json(Path(td) / "run" / "manifest.json")
            self.assertEqual(man["schema_version"], "1.1.0")
            self.assertEqual((man["source"]["task_id"], man["source"]["profile"]), ("sparse_detection", "default"))
            self.assertEqual(man["source"]["unsupported_tasks"][0]["task_id"], "occupancy")
            self.assertIsNone(read_frame(Path(td) / "run", "s", 0)["memory_selected_slots"])


if __name__ == "__main__":
    unittest.main()
