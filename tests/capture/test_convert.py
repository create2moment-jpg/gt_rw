import math
import tempfile
import unittest
from pathlib import Path

from bundle_reader import read_tensors
from gtdebug_capture import convert, equivalence
from gtdebug_capture.bundle_writer import BundleWriter

from test_geometry import CAM


def rot(y):
    return [[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]]


class EgoPoseTests(unittest.TestCase):
    def test_accumulates_inverse_relative_pose(self):
        tr = convert.EgoPoseTracker()
        self.assertEqual(tr.update(None), convert.IDENTITY4)
        # ego moved 2 m forward: a static point at x=10 (last) is at x=8 (curr) -> curr_T_last has t = -2
        curr_T_last = [[1, 0, 0, -2.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        p1 = tr.update(curr_T_last)
        self.assertAlmostEqual(p1[0][3], 2.0)
        p2 = tr.update(curr_T_last)
        self.assertAlmostEqual(p2[0][3], 4.0)
        tr.reset()
        self.assertEqual(tr.update(curr_T_last), convert.IDENTITY4)

    def test_invert_rigid(self):
        m = [r + [t] for r, t in zip(rot(0.5), [1.0, 2.0, 3.0])] + [[0, 0, 0, 1]]
        ident = convert.matmul4(m, convert.invert_rigid4(m))
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(ident[i][j], 1.0 if i == j else 0.0)


class RecordTests(unittest.TestCase):
    def test_gt_records_ignore_and_padding(self):
        recs = convert.gt_records(
            class_ids=[3, 4, 0],
            centers=[[1, 2, 0], [5, 5, 0], [0, 0, 0]],
            dims_lwh=[[4, 2, 1.5], [1, 1, 1], [0, 0, 0]],
            rotations=[rot(0.3), rot(-1.0), rot(0.0)],
            mask=[True, False, False],
            track_ids=[17, -1, -1],
            velocities=[[1, 0], [0, 0], [0, 0]],
            source_labels=["manual_label", "auto", ""],
        )
        self.assertEqual(len(recs), 2)  # padding dropped
        self.assertEqual(recs[0]["track_id"], 17)
        self.assertAlmostEqual(recs[0]["yaw"], 0.3)
        self.assertFalse(recs[0]["ignore"])
        self.assertTrue(recs[0]["manual"])
        self.assertTrue(recs[1]["ignore"])
        self.assertFalse(recs[1]["manual"])
        self.assertEqual([r["id"] for r in recs], [0, 1])

    def test_detection_records(self):
        det = {"query": [903, 1], "score": [0.9, 0.1], "cls": [1, 2], "center": [[1, 2, 3], [0, 0, 0]],
               "size": [[4, 2, 1], [1, 1, 1]],
               "quaternion": [[0, 0, math.sin(0.25), math.cos(0.25)], [0, 0, 0, 1]],
               "velocity": [[1, 1], [0, 0]], "track_id": [17, -1]}
        recs = convert.detection_records(det)
        self.assertEqual(recs[0]["query"], 903)
        self.assertAlmostEqual(recs[0]["yaw"], 0.5)
        self.assertEqual(recs[1]["track_id"], -1)

    def test_classes_from_mapping(self):
        self.assertEqual(convert.classes_from_mapping({"car": 1, "truck": 3}), ["id_0", "car", "id_2", "truck"])


class TensorTests(unittest.TestCase):
    def test_standard_and_detailed_tensors_shapes(self):
        L, N, C = 2, 3, 1
        raw = {
            "num_slots": N, "num_memory": 1,
            "track_id": [-1, -1, 4], "num_misses": [0, 0, 1], "ref_point": [[1, 0, 0]] * N,
            "layer_score": [[0.1] * N] * L, "layer_cls": [[1] * N] * L, "layer_center": [[[1, 2, 3]] * N] * L,
            "layer_size": [[[1, 1, 1]] * N] * L, "layer_yaw": [[0.0] * N] * L,
            "sample_point": [[[10, 0, 0], [10, -10, 0], [-5, 0, 0]]] * L,
            "sensor_norm": [[[1.0, 2.0]] * N] * L,
            "attn_topk_idx": [[[0, 1]] * N] * L, "attn_topk_w": [[[0.6, 0.4]] * N] * L,
        }
        uv, valid, grid = convert.project_sample_points(raw["sample_point"], [CAM])
        self.assertEqual(valid[0], [[1], [1], [0]])
        self.assertEqual(grid[0][2][0][0], 1.1)
        t = convert.build_tensors(raw, "detailed", cam_uv=uv, cam_valid=valid)
        exp = equivalence.expected_shapes(N, L, C, 2, 2, 512)
        with tempfile.TemporaryDirectory() as d:
            w = BundleWriter(Path(d) / "r")
            rec = w.write_frame("s", 0, timestamp_ns=0, frame={}, tensors=t)
            index, vals = read_tensors(Path(d) / "r", rec["tensors"])
        res = equivalence.check_shapes(index, exp)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["missing"], ["q.layer.embedding"])
        self.assertEqual(vals["q.slot_type"], [0, 0, 1])
        self.assertEqual(index["tensors"]["q.layer.cam_uv"]["shape"], [L, N, C, 2])
        self.assertNotIn("q.layer.embedding", t)
        self.assertNotIn("q.layer.sample_point", convert.build_tensors(raw, "standard"))
        self.assertEqual(convert.build_tensors(raw, "minimal"), {})

    def test_check_shapes_detects_mismatch(self):
        res = equivalence.check_shapes({"tensors": {"q.slot_type": {"shape": [5]}}}, {"q.slot_type": [4]})
        self.assertFalse(res["ok"])

    def test_v3_diff_zero_for_own_grid(self):
        pts = [[[10, 0, 0], [10, -10, 0], [-5, 0, 0]]]
        _, _, grid = convert.project_sample_points(pts, [CAM])
        res = equivalence.grid_projection_diff(pts, [CAM], grid)
        self.assertEqual(res["max_abs_diff"], 0.0)
        grid[0][1][0][0] += 0.01
        res = equivalence.grid_projection_diff(pts, [CAM], grid)
        self.assertEqual(res["count_above_1e-4"], 1)
        self.assertEqual(res["worst_at"], (0, 1, 0))

    def test_compare_flat(self):
        def diff(x, y):
            if len(x) != len(y):
                return False, math.inf, False
            m = max((abs(a - b) for a, b in zip(x, y)), default=0.0)
            return m == 0.0, m, True

        self.assertTrue(equivalence.compare_flat({"a": [1.0]}, {"a": [1.0]}, 0.0, diff)["ok"])
        self.assertFalse(equivalence.compare_flat({"a": [1.0]}, {"a": [1.1]}, 0.0, diff)["ok"])
        self.assertTrue(equivalence.compare_flat({"a": [1.0]}, {"a": [1.0 + 1e-7]}, 1e-6, diff)["ok"])
        self.assertFalse(equivalence.compare_flat({"a": [1.0]}, {"b": [1.0]}, 0.0, diff)["ok"])


if __name__ == "__main__":
    unittest.main()
