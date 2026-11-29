"""Unit tests of the stdlib readers on tiny hand-built fixtures (no real data)."""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import unittest
from typing import ClassVar

from fixtures import build_parquet, rle_hybrid, write_delta_table
from gtdebug_loomy_direct import delta, lzf, parquet, pcd, snappy, thrift


class TestSnappy(unittest.TestCase):
    def test_literal_roundtrip(self):
        for n in (0, 1, 59, 60, 300, 70000):
            data = bytes(random.Random(n).randrange(256) for _ in range(n))
            self.assertEqual(snappy.decompress(snappy.compress_literal(data)), data)

    def test_copies_including_overlap(self):
        # "abcd" literal, then copy-1 (len 8, offset 4: overlapping), then copy-2 (len 3, offset 12)
        blob = bytes([15]) + bytes([3 << 2]) + b"abcd" + bytes([((8 - 4) << 2) | 1, 4]) + bytes([((3 - 1) << 2) | 2, 12, 0])
        self.assertEqual(snappy.decompress(blob), b"abcdabcdabcdabc")

    def test_errors(self):
        with self.assertRaises(snappy.SnappyError):
            snappy.decompress(bytes([5]) + bytes([((4 - 4) << 2) | 1, 9]))  # offset beyond output
        with self.assertRaises(snappy.SnappyError):
            snappy.decompress(bytes([9]) + bytes([3 << 2]) + b"abcd")  # length mismatch


class TestLzf(unittest.TestCase):
    def test_literal_and_backref(self):
        # literal "abc", then back reference len 5 (ctrl len 3 -> 3+2), offset 3 (ref = out-1-2) overlapping
        blob = bytes([2]) + b"abc" + bytes([(3 << 5) | 0, 2])
        self.assertEqual(lzf.decompress(blob, 8), b"abcabcab")

    def test_long_backref(self):
        blob = bytes([0]) + b"x" + bytes([(7 << 5), 3, 0])  # len 7 + 3 + 2 = 12, offset 1
        self.assertEqual(lzf.decompress(blob, 13), b"x" * 13)

    def test_roundtrip_and_errors(self):
        data = bytes(range(256)) * 3
        self.assertEqual(lzf.decompress(lzf.compress_literal(data), len(data)), data)
        with self.assertRaises(lzf.LzfError):
            lzf.decompress(lzf.compress_literal(data), len(data) + 1)
        with self.assertRaises(lzf.LzfError):
            lzf.decompress(bytes([(1 << 5), 5]), 3)  # reference before the start


class TestThrift(unittest.TestCase):
    def test_struct_roundtrip(self):
        b = thrift.write_struct({1: (thrift.T_I32, -7), 2: (thrift.T_BINARY, "hé"), 4: (thrift.T_I64, 2**40),
                                 20: (thrift.T_LIST, (thrift.T_I32, list(range(20)))),
                                 21: (thrift.T_STRUCT, {1: (thrift.T_TRUE, True), 2: (thrift.T_TRUE, False)})})
        s, pos = thrift.read_struct(b)
        self.assertEqual(pos, len(b))
        self.assertEqual(s[1], -7)
        self.assertEqual(s[2].decode(), "hé")
        self.assertEqual(s[4], 2**40)
        self.assertEqual(s[20], list(range(20)))
        self.assertEqual(s[21], {1: True, 2: False})


class TestParquet(unittest.TestCase):
    def test_rle_hybrid(self):
        vals = [3, 0, 1, 2, 3, 3, 3, 1, 0, 2]
        enc = rle_hybrid(vals, 2)
        self.assertEqual(parquet.rle_hybrid(enc, 0, len(enc), 2, len(vals)), vals)
        enc = rle_hybrid(vals, 2, runs=True)
        self.assertEqual(parquet.rle_hybrid(enc, 0, len(enc), 2, len(vals)), vals)

    def test_nested_file(self):
        data, expected = build_parquet()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.parquet")
            with open(p, "wb") as fh:
                fh.write(data)
            rows = parquet.read_table(p)
            self.assertEqual(rows, expected)
            self.assertEqual(parquet.read_table(p, ["id", "l"]), [{"id": r["id"], "l": r["l"]} for r in expected])

    def test_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = _w(d, b"not parquet at all", "x.parquet")
            with self.assertRaises(parquet.ParquetError):
                parquet.read_table(p)
        with self.assertRaises(parquet.ParquetError) as ctx:
            parquet._decompress(6, b"", 0)
        self.assertIn("ZSTD", str(ctx.exception))
        leaf = parquet.Node("c", parquet.REQUIRED, phys=1)
        with self.assertRaises(parquet.ParquetError):
            parquet._plain(b"", 0, 99, 1, 0)
        self.assertTrue(leaf.is_leaf)


def _w(d: str, data: bytes, name: str = "ok.parquet") -> str:
    p = os.path.join(d, name)
    with open(p, "wb") as fh:
        fh.write(data)
    return p


class TestDelta(unittest.TestCase):
    def test_replay_add_remove_partitions(self):
        data, expected = build_parquet()
        with tempfile.TemporaryDirectory() as d:
            schema = {"type": "struct", "fields": [{"name": "id", "type": "long"}, {"name": "pid", "type": "long"}]}
            write_delta_table(d, {"pid=0/a.parquet": data, "pid=1/b.parquet": data}, [
                [{"protocol": {"minReaderVersion": 1, "minWriterVersion": 2}},
                 {"metaData": {"schemaString": json.dumps(schema), "partitionColumns": ["pid"]}},
                 {"add": {"path": "pid=0/a.parquet", "partitionValues": {"pid": "0"}}}],
                [{"add": {"path": "pid=1/b.parquet", "partitionValues": {"pid": "1"}}}],
                [{"remove": {"path": "pid=0/a.parquet"}}],
            ])
            t = delta.load_log(d)
            self.assertEqual([f["path"] for f in t.files], ["pid=1/b.parquet"])
            rows = delta.read_rows(d, ["id", "pid"])
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in expected])
            self.assertTrue(all(r["pid"] == 1 for r in rows))

    def test_refuses_checkpoint_only_and_new_protocols(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "_delta_log"))
            with open(os.path.join(d, "_delta_log", f"{5:020d}.json"), "w") as fh:
                fh.write("{}\n")
            with self.assertRaises(delta.DeltaError):
                delta.load_log(d)
        with tempfile.TemporaryDirectory() as d:
            write_delta_table(d, {}, [[{"protocol": {"minReaderVersion": 3}}]])
            with self.assertRaises(delta.DeltaError):
                delta.load_log(d)


class TestPcd(unittest.TestCase):
    FIELDS: ClassVar[list] = [("x", "F", 4), ("y", "F", 4), ("z", "F", 4), ("intensity", "U", 4), ("timestamp", "U", 8)]
    ROWS: ClassVar[list] = [[1.0, 2.0, 3.0, 7, 1759839163613976568], [-1.5, 0.25, float("nan"), 255, 1759839163613976568]]

    def check(self, kind: str):
        pc = pcd.parse(pcd.write_pcd(self.FIELDS, self.ROWS, kind))
        self.assertEqual(pc.num_points, 2)
        self.assertEqual(pc.fields, ["x", "y", "z", "intensity", "timestamp"])
        self.assertEqual(pc.columns["x"], [1.0, -1.5])
        self.assertTrue(math.isnan(pc.columns["z"][1]))
        self.assertEqual(pc.columns["intensity"], [7, 255])
        self.assertEqual(pc.types["timestamp"], "U8")
        if kind != "ascii":
            self.assertEqual(pc.columns["timestamp"][0], 1759839163613976568)  # uint64 exact

    def test_kinds(self):
        for k in ("ascii", "binary", "binary_compressed"):
            with self.subTest(kind=k):
                self.check(k)

    def test_errors(self):
        with self.assertRaises(pcd.PcdError):
            pcd.parse(b"VERSION 0.7\nFIELDS x\nSIZE 4\nTYPE F\nCOUNT 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA lzma\n")
        with self.assertRaises(pcd.PcdError):
            pcd.parse(b"VERSION 0.7\nFIELDS x\nSIZE 3\nTYPE F\nCOUNT 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary\n")
        with self.assertRaises(pcd.PcdError):
            pcd.parse(pcd.write_pcd(self.FIELDS, self.ROWS, "binary")[:-4])


if __name__ == "__main__":
    unittest.main()
