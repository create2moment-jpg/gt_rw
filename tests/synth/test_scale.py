"""Scale pipeline: byte-identical legacy path, determinism, sizes at tiny / dev, a real-scale one-frame smoke and the
1v5r layout. Small overrides keep every run in a few seconds; no real data is used."""
from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout

from synth_helpers import HAVE_NUMPY, frame, manifest, rmtree, run_cli, tmpdir, tree_hashes  # pyrefly: ignore[missing-import]

SMALL_DEV = ["--set", "frames=12", "--set", "sequences=2", "--set", "cameras.scale=0.25", "--set", "lidar.points=20000",
             "--set", "radar.points={gen5 = 3000, gen7 = 8000}", "--set", "radar.max_points=6000"]


def gen(out: str, *args: str) -> None:
    with redirect_stdout(io.StringIO()):
        rc = run_cli(["--out", out, *args])
    assert rc == 0


class LegacyTests(unittest.TestCase):
    """`--scale tiny` is the original generator: identical bytes to running without --scale."""

    def test_tiny_equals_default(self):
        a, b = tmpdir("leg_a"), tmpdir("leg_b")
        try:
            gen(a, "--run-id", "x", "--sequences", "1", "--frames", "12", "--sensors")
            gen(b, "--run-id", "x", "--scale", "tiny", "--set", "sequences=1", "--set", "frames=12")
            self.assertEqual(tree_hashes(a), tree_hashes(b))
        finally:
            rmtree(a)
            rmtree(b)

    def test_cli_guards(self):
        out = tmpdir("guard")
        try:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_cli(["--out", out, "--scale", "real", "--frames", "100"])     # must use --set
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_cli(["--out", out, "--set", "frames=100"])                     # --set needs --scale
        finally:
            rmtree(out)


@unittest.skipUnless(HAVE_NUMPY, "numpy not available")
class ScaleTests(unittest.TestCase):
    def test_determinism_across_workers_and_modes(self):
        runs = [tmpdir(f"det{i}") for i in range(3)]
        try:
            gen(runs[0], "--run-id", "d", "--scale", "dev", *SMALL_DEV, "--workers", "1")
            gen(runs[1], "--run-id", "d", "--scale", "dev", *SMALL_DEV, "--workers", "2")
            gen(runs[2], "--run-id", "d", "--scale", "dev", *SMALL_DEV, "--workers", "2", "--set", "parallel=\"sequences\"")
            h = [tree_hashes(r) for r in runs]
            self.assertGreater(len(h[0]), 50)
            self.assertEqual(h[0], h[1])
            self.assertEqual(h[0], h[2])
        finally:
            for r in runs:
                rmtree(r)

    def test_seed_changes_output(self):
        a, b = tmpdir("seed_a"), tmpdir("seed_b")
        try:
            args = ["--run-id", "s", "--scale", "dev", *SMALL_DEV, "--set", "sequences=1", "--workers", "1"]
            gen(a, *args)
            gen(b, *args, "--seed", "8")
            ha, hb = tree_hashes(a), tree_hashes(b)
            self.assertEqual(sorted(ha), sorted(hb))
            self.assertNotEqual(ha["tensors/seq_0001/000000.bin"], hb["tensors/seq_0001/000000.bin"])
        finally:
            rmtree(a)
            rmtree(b)

    def test_dev_sizes(self):
        out = tmpdir("dev")
        try:
            gen(out, "--scale", "dev", "--set", "frames=12", "--set", "sequences=2", "--workers", "1")
            m = manifest(out)
            self.assertEqual(m["schema_version"], "1.2.0")
            self.assertEqual([c["image_size"] for c in m["model"]["cameras"]], [[768, 768]] * 4 + [[1152, 640]])
            self.assertEqual([c["model"] for c in m["model"]["cameras"]], ["deformed_cylinder"] * 4 + ["cylindrical"])
            self.assertEqual(m["model"]["num_learned_queries"], 896)
            self.assertEqual(m["model"]["num_memory_tokens"], 256)
            gens = []
            for s in m["sequences"]:
                self.assertEqual(len(s["frames"]), 12)
                fr, T = frame(out, s["id"], 5)
                self.assertEqual(T["q.slot_type"].shape, (1152,))
                L = T["s0.lidar.points"]
                self.assertEqual(L.shape[1], 6)
                self.assertTrue(50000 < len(L) < 140000, len(L))
                R = T["s0.radar.points"]
                self.assertEqual(R.shape[1], 15)                 # union of gen5 and gen7 fields
                gens.append(fr["synthetic_radar_generation"])
                self.assertLessEqual(len(R), 25000)
                for c in fr["cameras"]:
                    self.assertTrue(os.path.isfile(os.path.join(out, c["image"])))
                self.assertEqual(len(fr["memory_selected_slots"]), 256)
            self.assertEqual(gens, ["gen5", "gen7"])
        finally:
            rmtree(out)

    def test_tiny_sizes(self):
        out = tmpdir("tiny")
        try:
            gen(out, "--scale", "tiny", "--set", "sequences=1", "--set", "frames=12")
            m = manifest(out)
            self.assertEqual({tuple(c["image_size"]) for c in m["model"]["cameras"]}, {(480, 270)})
            _, T = frame(out, "seq_0001", 0)
            self.assertTrue(5000 < len(T["s0.lidar.points"]) < 60000)
            self.assertEqual(T["s0.radar.points"].shape[1], 10)
        finally:
            rmtree(out)

    def test_real_scale_one_frame_smoke(self):
        out = tmpdir("real")
        try:
            gen(out, "--scale", "real", "--set", "model=\"none\"", "--set", "frames=1", "--set", "sequences=2",
                "--workers", "1")
            m = manifest(out)
            sens = {s["id"]: s for s in m["model"]["sensors"]}
            self.assertEqual([f["name"] for f in sens["lidar"]["fields"]],
                             ["x", "y", "z", "intensity", "delta_t", "point_time_offset"])
            self.assertEqual(len(sens["radar"]["fields"]), 15)
            self.assertEqual([c["image_size"] for c in m["model"]["cameras"]], [[1536, 1536]] * 4 + [[2304, 1280]])
            self.assertEqual(m["model"]["head_type"], "none")
            for s, (gen_, lo, hi) in zip(m["sequences"], (("gen5", 20000, 40000), ("gen7", 99000, 100000)), strict=True):
                fr, T = frame(out, s["id"], 0)
                L = T["s0.lidar.points"]
                self.assertTrue(250000 <= len(L) <= 460800, len(L))
                self.assertTrue(np_isnan_all(L[:, 4]))                    # delta_t NaN as delivered by the loader
                self.assertTrue(((L[:, 3] >= 0) & (L[:, 3] <= 255) & (L[:, 3] == L[:, 3].round())).all())
                R = T["s0.radar.points"]
                self.assertEqual(fr["synthetic_radar_generation"], gen_)
                self.assertTrue(lo <= len(R) <= hi, len(R))
                model = 5 if gen_ == "gen5" else 7
                self.assertTrue((R[:, 7] == model).all())
                self.assertTrue((R[:, 5] <= 0).all() and (R[:, 5] > -0.75).all())
                if gen_ == "gen5":
                    self.assertTrue(np_isnan_all(R[:, 13]) and np_isnan_all(R[:, 14]))
                else:
                    self.assertTrue((R[:, 13] < 0).all() and (R[:, 14] > 0).all())
                    self.assertTrue(((R[:, 8] >= R[:, 13] - 1e-3) & (R[:, 8] <= R[:, 14] + 1e-3)).all())
                self.assertEqual(fr["detections"], [])
                self.assertGreater(len(fr["gt"]), 0)
        finally:
            rmtree(out)

    def test_1v5r_layout(self):
        out = tmpdir("1v5r")
        try:
            gen(out, "--scale", "real_1v5r", "--set", "frames=12", "--set", "cameras.scale=0.25",
                "--set", "radar.points={gen5 = 3000, gen7 = 9000}", "--workers", "1")
            m = manifest(out)
            self.assertEqual([(g["id"], g["start"], g["count"]) for g in m["model"]["slot_groups"]],
                             [("radar", 0, 32), ("learned", 32, 256), ("memory", 288, 192)])
            self.assertEqual(m["model"]["embed_dim"], 256)
            self.assertEqual([c["id"] for c in m["model"]["cameras"]], ["fc1"])
            self.assertNotIn("lidar", {s["id"] for s in m["model"]["sensors"]})
            ts = [f["timestamp_ns"] for f in m["sequences"][0]["frames"]]
            self.assertAlmostEqual((ts[1] - ts[0]) / 1e9, 1 / 15, places=3)
            fr, T = frame(out, "seq_0001", 3)
            self.assertEqual(fr["gt"], [])
            self.assertEqual(T["q.slot_type"].shape, (480,))
            self.assertEqual(sorted({int(r) for r in T["s0.radar.points"][:, 6]}), [180, 183, 185, 186, 188])
        finally:
            rmtree(out)

    def test_scene_motion(self):
        import scale_scene
        import synth_profiles

        cfg = synth_profiles.resolve("real")
        yaw = []
        for s in range(8):
            sc = scale_scene.make_scene(cfg, 7, s, 60, 0.467)
            self.assertEqual(sc["poses"][0][:3], (0.0, 0.0, 0.0))
            yaw.append(max(abs(w) for w in sc["yaw_rates"]))
            for p in sc["poses"]:
                self.assertTrue(cfg["scene"]["speed"][0] * 0.3 < p[3] <= cfg["scene"]["speed"][1] + 1e-6)
        self.assertGreater(max(yaw), 0.3)          # some sequences contain an intersection turn (fast yaw)


def np_isnan_all(a) -> bool:
    import numpy as np

    return bool(np.isnan(a).all())


if __name__ == "__main__":
    unittest.main()
