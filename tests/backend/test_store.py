import json
import os
import struct
import unittest

from helpers import BundleBuilder, det, gt, tmpdir
from gtdebug_backend.store import Forbidden, NotFound, SchemaError, Store, safe_join, validate_idx
from gtdebug_backend.writer import write_json


def good_bundle(runs, run_id="good", tensors=None):
    b = BundleBuilder(runs, run_id)
    b.add_frame("s1", 0, [gt(0, 0, 10, 0)], [det(0, 0, 0, 0.9, 10, 0)], tensors=tensors)
    b.add_frame("s1", 1, [gt(0, 0, 11, 0)], [det(0, 8, 0, 0.9, 11, 0)])
    b.write()
    return b


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.runs = os.path.join(tmpdir(), "runs")

    def test_discovery_and_load(self):
        good_bundle(self.runs)
        os.makedirs(os.path.join(self.runs, "_scratch"))
        write_json(os.path.join(self.runs, "_scratch", "manifest.json"), {})
        os.makedirs(os.path.join(self.runs, "not_a_run"))
        s = Store(self.runs)
        self.assertEqual(s.run_keys(), ["good"])
        r = s.get("good")
        self.assertEqual(r.seq_frames, {"s1": [0, 1]})
        self.assertEqual(r.prev_index("s1", 1), 0)
        self.assertIsNone(r.next_index("s1", 1))
        fr = r.frame("s1", 0)
        self.assertEqual(fr["gt"][0]["ignore"], False)
        self.assertIs(r.frame("s1", 0), fr)  # cached
        with self.assertRaises(NotFound):
            r.frame("s1", 5)
        with self.assertRaises(NotFound):
            r.frame("nope", 0)
        with self.assertRaises(NotFound):
            s.get("../good")
        self.assertIsNone(r.tensor("s1", 1, "q.layer.score"))  # frame without tensors

    def test_manifest_errors(self):
        b = BundleBuilder(self.runs, "bad")
        b.add_frame("s1", 0, [], [])
        b.manifest_overrides = {"schema_version": "2.0.0"}
        b.write()
        with self.assertRaises(SchemaError) as cm:
            Store(self.runs).get("bad")
        self.assertIn("schema_version: major 2 not supported", str(cm.exception))
        b.manifest_overrides = {"schema": "other", "model": {"num_layers": 0, "classes": []}}
        b.write()
        with self.assertRaises(SchemaError) as cm:
            Store(self.runs).get("bad")
        msg = str(cm.exception)
        for part in ("schema: expected 'gtdebug.artifact'", "model.num_learned_queries", "model.num_layers",
                     "model.classes"):
            self.assertIn(part, msg)
        rows = Store(self.runs).list_runs()
        self.assertIn("error", rows[0])

    def test_frame_errors(self):
        b = good_bundle(self.runs)
        path = os.path.join(b.dir, "frames", "s1", "000001.json")
        with open(path) as f:
            fr = json.load(f)
        del fr["detections"][0]["score"]
        fr["detections"][0]["query"] = 99
        fr["gt"][0]["cls"] = 7
        fr["memory_selected_slots"] = [1, 2]
        write_json(path, fr)
        r = Store(self.runs).get("good")
        with self.assertRaises(SchemaError) as cm:
            r.frame("s1", 1)
        msg = str(cm.exception)
        self.assertIn("frames/s1/000001.json", msg)
        for part in ("detections[0].score: missing", "detections[0].query: expected integer in [0, 12)",
                     "gt[0].cls: expected integer in [0, 4)", "memory_selected_slots: expected list of 4"):
            self.assertIn(part, msg)
        fr = {"seq_id": "other", "index": 3, "gt": [], "detections": []}
        write_json(path, fr)
        r = Store(self.runs).get("good")
        r._frames.clear()
        with self.assertRaises(SchemaError) as cm:
            r.frame("s1", 1)
        self.assertIn("does not match path sequence", str(cm.exception))
        with open(path, "w") as f:
            f.write("{not json")
        r._frames.clear()
        with self.assertRaises(SchemaError) as cm:
            r.frame("s1", 1)
        self.assertIn("invalid JSON", str(cm.exception))

    def test_tensor_reading_all_dtypes(self):
        f16 = [0.5, -2.0, 1024.0, 0.333251953125]
        t = [("a.u8", "u8", [2, 3], [1, 2, 3, 4, 5, 255]),
             ("a.i32", "i32", [3], [-1, 0, 7]),
             ("a.f32", "f32", [2, 2, 2], [float(i) for i in range(8)]),
             ("a.f16", "f16", [2, 2], f16)]
        good_bundle(self.runs, tensors=t)
        r = Store(self.runs).get("good")
        ix = r.idx("s1", 0)
        for name, meta in ix["tensors"].items():
            self.assertEqual(meta["offset"] % 8, 0, name)
        self.assertEqual(r.tensor("s1", 0, "a.u8").block(1), [4, 5, 255])
        self.assertEqual(r.tensor("s1", 0, "a.i32").at(0), -1)
        tf = r.tensor("s1", 0, "a.f32")
        self.assertEqual(tf.block(1, 0), [4.0, 5.0])
        self.assertEqual(tf.at(1, 1, 1), 7.0)
        self.assertEqual(r.tensor("s1", 0, "a.f16").data, f16)
        self.assertIsNone(r.tensor("s1", 0, "missing"))
        with self.assertRaises(IndexError):
            tf.at(2, 0, 0)

    def test_idx_validation(self):
        idx = {"byte_order": "little", "tensors": {
            "a": {"dtype": "f32", "shape": [4], "offset": 4, "nbytes": 16},
            "b": {"dtype": "f64", "shape": [1], "offset": 0, "nbytes": 8},
            "c": {"dtype": "u8", "shape": [3], "offset": 8, "nbytes": 4},
            "d": {"dtype": "u8", "shape": [100], "offset": 16, "nbytes": 100}}}
        with self.assertRaises(SchemaError) as cm:
            validate_idx(idx, "x.idx.json", blob_size=40)
        msg = str(cm.exception)
        self.assertIn("tensors.a.offset: expected non-negative multiple of 8", msg)
        self.assertIn("unknown dtype 'f64'", msg)
        self.assertIn("tensors.c.nbytes", msg)
        self.assertIn("exceeds blob size 40", msg)

    def test_truncated_blob_rejected(self):
        b = good_bundle(self.runs, tensors=[("a", "f32", [4], [1.0, 2.0, 3.0, 4.0])])
        with open(os.path.join(b.dir, "tensors", "s1", "000000.bin"), "r+b") as f:
            f.truncate(8)
        r = Store(self.runs).get("good")
        with self.assertRaises(SchemaError):
            r.idx("s1", 0)

    def test_safe_join(self):
        root = tmpdir()
        self.assertTrue(safe_join(root, "a/b.png").startswith(os.path.realpath(root)))
        for bad in ("../x", "a/../../x", "/etc/passwd", "C:/Windows", "a\\..\\..\\x", "a/C:x", "\x00"):
            with self.assertRaises(Forbidden, msg=bad):
                safe_join(root, bad)

    def test_f16_struct_e(self):
        raw = struct.pack("<2e", 1.5, -0.25)
        from gtdebug_backend.store import TensorArray
        self.assertEqual(TensorArray("x", "f16", [2], raw).data, [1.5, -0.25])


if __name__ == "__main__":
    unittest.main()
