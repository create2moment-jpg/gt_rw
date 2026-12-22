"""The fast point reader (pcd_np.py) returns what the plain one (pcd.py) returns, and refuses the same damaged streams."""
from __future__ import annotations

import math
import random
import struct
import unittest

from gtdebug_loomy_direct import lzf, pcd, pcd_np


def compress(data: bytes, rnd: random.Random) -> bytes:
    """A LZF stream with literal runs, short, long and overlapping back references (any valid choice of tokens)."""
    out, i, lit = bytearray(), 0, bytearray()

    def flush() -> None:
        for k in range(0, len(lit), 32):
            part = lit[k:k + 32]
            out.append(len(part) - 1)
            out.extend(part)
        lit.clear()
    while i < len(data):
        best = (0, 0)
        for d in {1, 2, 4, 7, rnd.randrange(1, 8192), rnd.randrange(1, 64)}:
            if d > i:
                continue
            n = 0
            while n < 264 and i + n < len(data) and data[i + n] == data[i + n - d]:
                n += 1
            best = max(best, (n, d))
        n, d = best
        if n < 3 or rnd.random() < 0.1:
            lit.append(data[i])
            i += 1
            continue
        flush()
        ln, off = n - 2, d - 1
        if ln < 7:
            out.extend((ln << 5 | off >> 8, off & 255))
        else:
            out.extend((7 << 5 | off >> 8, ln - 7, off & 255))
        i += n
    flush()
    return bytes(out)


@unittest.skipUnless(pcd_np.available(), "numpy and pyarrow with snappy are needed")
class TestFastReader(unittest.TestCase):
    def test_unpacks_the_same_bytes_as_the_plain_decoder(self):
        rnd = random.Random(5)
        for size in (1, 2, 31, 33, 700, 9000, 300_000):
            data = bytearray()
            while len(data) < size:
                kind = rnd.randrange(3)
                data += (bytes([rnd.randrange(256)]) * rnd.randrange(1, 900) if kind == 0 else rnd.randbytes(rnd.randrange(1, 80)) if kind == 1
                         else data[-rnd.randrange(1, 200):] * 2)
            raw = bytes(data[:size])
            packed = compress(raw, rnd)
            self.assertEqual(lzf.decompress(packed, size), raw)
            self.assertEqual(pcd_np.lzf_decompress(packed, size).tobytes(), raw)

    def test_a_token_may_start_anywhere_near_the_end_of_a_block(self):
        rnd = random.Random(7)
        old = pcd_np._BLOCK
        try:
            for block in (1, 2, 3, 40, 257):
                pcd_np._BLOCK = block
                raw = b"".join(rnd.randbytes(5) * rnd.randrange(1, 12) for _ in range(60))
                self.assertEqual(pcd_np.lzf_decompress(compress(raw, rnd), len(raw)).tobytes(), raw)
        finally:
            pcd_np._BLOCK = old

    def test_damaged_streams_are_refused_before_the_native_decoder(self):
        good = compress(b"abcabcabcabc" * 30, random.Random(1))
        for bad, size in ((good[:-1], 360), (good, 359), (good, 361), (b"\x20\x00", 3), (b"\x00a\x20\x05", 4), (b"\x05ab", 6), (b"\xe0", 9), (b"", 4), (b"\x00a", 0)):
            with self.assertRaises(lzf.LzfError):
                pcd_np.lzf_decompress(bad, size)

    def test_columns_equal_the_plain_reader_for_every_kind_of_file(self):
        rnd = random.Random(3)
        fields = [("x", "F", 4), ("y", "F", 4), ("z", "F", 4), ("intensity", "U", 4), ("flag", "I", 2), ("t", "U", 8)]
        rows = [[rnd.uniform(-9, 9), 1.5, math.nan if i % 7 == 0 else 0.0, rnd.randrange(255), -i % 100, 10**18 + i] for i in range(500)]
        for kind in ("binary", "binary_compressed"):
            blob = pcd.write_pcd(fields, rows, kind)
            plain, (fast, n) = pcd.parse(blob), pcd_np.parse(blob)
            self.assertEqual(n, plain.num_points)
            self.assertEqual(list(fast), plain.fields)
            for f in plain.fields:
                want = struct.pack(f"<{n}f", *[float(v) for v in plain.columns[f]])
                self.assertEqual(fast[f].tobytes(), want, f)
            some, _ = pcd_np.parse(blob, ("x", "intensity", "nope"))
            self.assertEqual(list(some), ["x", "intensity"])
        with self.assertRaises(NotImplementedError):
            pcd_np.parse(pcd.write_pcd(fields[:3], [r[:3] for r in rows[:2]], "ascii"))
        with self.assertRaises(pcd.PcdError):
            pcd_np.parse(pcd.write_pcd(fields, rows, "binary")[:-9])


if __name__ == "__main__":
    unittest.main()
