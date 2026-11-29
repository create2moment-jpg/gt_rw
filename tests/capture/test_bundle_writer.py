import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from bundle_reader import read_frame, read_json, read_tensors
from gtdebug_capture import bundle_writer as bw
from gtdebug_capture.bundle_writer import BundleError, BundleWriter, encode_tensor

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class FakeArray:
    """Numpy-like object: __array_interface__, shape, tobytes(order), astype(typestr)."""

    def __init__(self, values, typestr, shape):
        self.values, self.shape = list(values), tuple(shape)
        self.__array_interface__ = {"typestr": typestr, "shape": self.shape, "version": 3}

    def tobytes(self, order="C"):
        code = {"<f4": "f", "<i4": "i", "|u1": "B", "<f2": "e", "<i8": "q", "<f8": "d"}[self.__array_interface__["typestr"]]
        return struct.pack(f"<{len(self.values)}{code}", *self.values)

    def astype(self, typestr):
        vals = [int(v) for v in self.values] if typestr in ("<i4", "|u1") else [float(v) for v in self.values]
        return FakeArray(vals, typestr, self.shape)


class EncodeTests(unittest.TestCase):
    def test_f16_bit_patterns(self):
        data, shape = encode_tensor([1.0, -2.0, 65504.0, 1e6, -1e6, 0.5], "f16")
        self.assertEqual(shape, [6])
        self.assertEqual(struct.unpack("<6H", data), (0x3C00, 0xC000, 0x7BFF, 0x7C00, 0xFC00, 0x3800))

    def test_f32_i32_u8_little_endian(self):
        self.assertEqual(encode_tensor([1.5], "f32")[0], struct.pack("<f", 1.5))
        self.assertEqual(encode_tensor([-1, 258], "i32")[0], struct.pack("<2i", -1, 258))
        self.assertEqual(encode_tensor([[0, 255]], "u8"), (b"\x00\xff", [1, 2]))

    def test_ranges_and_ragged(self):
        with self.assertRaises(BundleError):
            encode_tensor([256], "u8")
        with self.assertRaises(BundleError):
            encode_tensor([2**31], "i32")
        with self.assertRaises(BundleError):
            encode_tensor([[1, 2], [3]], "f32")
        with self.assertRaises(BundleError):
            encode_tensor([1.0], "f64")

    def test_shape_override_and_mismatch(self):
        _, shape = encode_tensor([1, 2, 3, 4, 5, 6], "i32", (2, 3))
        self.assertEqual(shape, [2, 3])
        with self.assertRaises(BundleError):
            encode_tensor([1, 2, 3], "i32", (2, 2))

    def test_array_interface_same_and_cast(self):
        a = FakeArray([1.0, 2.0, 3.0, 4.0], "<f4", (2, 2))
        data, shape = encode_tensor(a, "f32")
        self.assertEqual(shape, [2, 2])
        self.assertEqual(data, struct.pack("<4f", 1, 2, 3, 4))
        data, _ = encode_tensor(FakeArray([1.0, 2.5], "<f8", (2,)), "f16")
        self.assertEqual(struct.unpack("<2e", data), (1.0, 2.5))
        data, _ = encode_tensor(FakeArray([3, 7], "<i8", (2,)), "u8")
        self.assertEqual(data, b"\x03\x07")

    def test_empty(self):
        self.assertEqual(encode_tensor([], "f32"), (b"", [0]))


class WriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run_x"

    def tearDown(self):
        self.tmp.cleanup()

    def _writer(self, **kw):
        return BundleWriter(self.run, source={"config_name": "cfg", "capture_level": "standard"},
                            model={"num_layers": 2}, **kw)

    def test_round_trip_and_alignment(self):
        w = self._writer()
        tensors = {
            "q.slot_type": ("u8", [0, 0, 1]),            # 3 bytes -> next offset padded to 8
            "q.track_id": ("i32", [-1, 5, 7]),
            "q.layer.score": ("f32", [[0.25, 0.5, 0.75], [1.0, 0.0, -0.5]]),
            "q.layer.embedding": ("f16", [[[1.0, 2.0]] * 3] * 2),
            "odd": ("u8", [9]),
        }
        rec = w.write_frame("seq_1", 0, timestamp_ns=123, frame={"gt": [{"id": 0}], "detections": [],
                                                                    "memory_selected_slots": [2, 1]},
                            tensors=tensors)
        w.finalize()
        self.assertEqual(rec["tensors"], "tensors/seq_1/000000.bin")
        index, vals = read_tensors(self.run, rec["tensors"])
        for name, meta in index["tensors"].items():
            self.assertEqual(meta["offset"] % 8, 0, name)
        self.assertEqual((self.run / rec["tensors"]).stat().st_size % 8, 0)
        self.assertEqual(index["tensors"]["q.slot_type"]["offset"], 0)
        self.assertEqual(index["tensors"]["q.track_id"]["offset"], 8)
        self.assertEqual(vals["q.slot_type"], [0, 0, 1])
        self.assertEqual(vals["q.track_id"], [-1, 5, 7])
        self.assertEqual(vals["q.layer.score"], [[0.25, 0.5, 0.75], [1.0, 0.0, -0.5]])
        self.assertEqual(index["tensors"]["q.layer.embedding"]["shape"], [2, 3, 2])
        self.assertEqual(vals["q.layer.embedding"][1][2], [1.0, 2.0])
        self.assertEqual(index["tensors"]["q.layer.embedding"]["dtype"], "f16")
        frame = read_frame(self.run, "seq_1", 0)
        self.assertEqual(frame["seq_id"], "seq_1")
        self.assertEqual(frame["timestamp_ns"], 123)
        self.assertEqual(frame["memory_selected_slots"], [2, 1])
        self.assertEqual(len(frame["ego_pose"]), 4)
        self.assertIsNone(frame["dn"])
        man = read_json(self.run / "manifest.json")
        self.assertEqual(man["schema"], "gtdebug.artifact")
        self.assertEqual(man["schema_version"], "1.1.0")
        self.assertEqual(man["run_id"], "run_x")
        self.assertEqual(man["sequences"][0]["frames"], [{"index": 0, "timestamp_ns": 123}])
        for key in BundleWriter.REQUIRED_SOURCE_KEYS:
            self.assertIn(key, man["source"])
        self.assertEqual(man["source"]["kind"], "capture")

    def test_nan_becomes_null_and_frames_sorted(self):
        w = self._writer()
        w.write_frame("s", 1, timestamp_ns=2, frame={"detections": [{"score": float("nan")}]})
        w.write_frame("s", 0, timestamp_ns=1, frame={})
        w.finalize()
        text = (self.run / "frames" / "s" / "000001.json").read_text()
        self.assertIn('"score":null', text)
        self.assertIsNone(json.loads(text)["tensors"])
        man = read_json(self.run / "manifest.json")
        self.assertEqual([f["index"] for f in man["sequences"][0]["frames"]], [0, 1])

    def test_errors(self):
        w = self._writer()
        with self.assertRaises(BundleError):
            w.write_frame("../x", 0, timestamp_ns=0, frame={})
        w.write_frame("s", 0, timestamp_ns=0, frame={})
        with self.assertRaises(BundleError):
            w.write_frame("s", 0, timestamp_ns=0, frame={})
        w.finalize()
        with self.assertRaises(BundleError):
            w.write_frame("s", 1, timestamp_ns=0, frame={})
        with self.assertRaises(BundleError):  # existing bundle is not overwritten
            self._writer()

    def test_forbidden_root(self):
        with self.assertRaises(BundleError):
            BundleWriter(self.run, forbidden_roots=[Path(self.tmp.name)])
        self.assertFalse(self.run.exists())

    def test_png_pass_through(self):
        w = self._writer()
        rel = w.write_image("s", 3, "tv_front", PNG)
        self.assertEqual(rel, "images/s/000003/tv_front.png")
        self.assertEqual((self.run / rel).read_bytes(), PNG)
        src = Path(self.tmp.name) / "in.png"
        src.write_bytes(PNG)
        rel2 = w.write_image("s", 3, "fc1", src)
        self.assertEqual((self.run / rel2).read_bytes(), PNG)
        with self.assertRaises(BundleError):
            w.write_image("s", 3, "bad", b"GIF89a....")

    def test_align_up(self):
        self.assertEqual([bw.align_up(n) for n in (0, 1, 8, 9)], [0, 8, 8, 16])

    def test_f16_inf_from_list_roundtrip(self):
        w = self._writer()
        rec = w.write_frame("s", 0, timestamp_ns=0, frame={}, tensors={"e": ("f16", [1e9, -1e9, 0.1])})
        _, vals = read_tensors(self.run, rec["tensors"])
        self.assertEqual(vals["e"][:2], [math.inf, -math.inf])
        self.assertAlmostEqual(vals["e"][2], 0.1, places=3)


if __name__ == "__main__":
    unittest.main()
