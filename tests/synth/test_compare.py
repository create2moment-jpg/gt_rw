"""compare_to_real.py on two synthetic bundles (the script never needs real data to be tested)."""
from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout

from synth_helpers import HAVE_NUMPY, rmtree, run_cli, tmpdir  # pyrefly: ignore[missing-import]


@unittest.skipUnless(HAVE_NUMPY, "numpy not available")
class CompareTests(unittest.TestCase):
    def test_table(self):
        import compare_to_real

        a, b = tmpdir("cmp_a"), tmpdir("cmp_b")
        try:
            small = ["--scale", "dev", "--set", "model=\"none\"", "--set", "frames=2", "--set", "sequences=2",
                     "--set", "cameras.scale=0.2", "--set", "lidar.points=15000",
                     "--set", "radar.points={gen5 = 2000, gen7 = 5000}", "--workers", "1"]
            with redirect_stdout(io.StringIO()):
                run_cli(["--out", a, *small])
                run_cli(["--out", b, *small, "--seed", "9"])
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = compare_to_real.main([a, b])
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            for key in ("lidar points / frame mean", "lidar pts/box median 0-30 m", "radar gen5 rcs p50",
                        "radar gen7 v_r_og p50", "image fc1 pixels", "boxes / frame (mean)"):
                self.assertIn(key, text)
            m = compare_to_real.metrics(compare_to_real.collect(a, 2))
            self.assertEqual(m["frames sampled"], 4)
            self.assertGreater(m["lidar points / frame mean"], 5000)
        finally:
            rmtree(a)
            rmtree(b)


if __name__ == "__main__":
    unittest.main()
