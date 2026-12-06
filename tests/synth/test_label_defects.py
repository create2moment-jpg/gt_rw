"""--label-defects (tools/synth/label_defects_synth.py): off = byte-identical output, on = only the written gt changes
and every planted defect points at a real box."""
from __future__ import annotations

import json
import os
import unittest

import make_synthetic_run as msr  # pyrefly: ignore[missing-import]
from synth_helpers import WS, rmtree, run_cli, tmpdir  # pyrefly: ignore[missing-import]

ARGS = dict(seed=11, variant="a", n_seq=1, n_frames=15, images=False, quiet=True, sensors=True, run_id="r")
KINDS = {"class_flip", "size_jump", "duplicate_label", "ghost_label", "track_break"}


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _frame(run: str, seq: str, i: int) -> dict:
    return json.loads(_read(os.path.join(run, "frames", seq, f"{i:06d}.json")))


class LabelDefectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tmpdir("labeldef")
        cls.off = msr.generate(os.path.join(cls.root, "off"), **ARGS)
        cls.on = msr.generate(os.path.join(cls.root, "on"), label_defects=True, **ARGS)

    @classmethod
    def tearDownClass(cls):
        rmtree(cls.root)

    def test_flag_off_is_byte_identical_to_the_committed_generator_output(self):
        """The local artifacts/runs/synthetic_sensors run (same generator arguments, images on) is the reference: the
        same first frame and tensor bundle, byte for byte (skipped when that run was not generated here)."""
        ref = os.path.join(WS, "artifacts", "runs", "synthetic_sensors")
        if not os.path.isfile(os.path.join(ref, "manifest.json")):
            self.skipTest("artifacts/runs/synthetic_sensors not generated")
        d = os.path.join(self.root, "ref_check")
        msr.generate(d, **dict(ARGS, images=True))
        for rel in ("frames/seq_0001/000000.json", "frames/seq_0001/000007.json", "tensors/seq_0001/000007.bin"):
            self.assertEqual(_read(os.path.join(d, *rel.split("/"))), _read(os.path.join(ref, *rel.split("/"))), rel)
        man = json.loads(_read(os.path.join(d, "manifest.json")))
        self.assertNotIn("label_defects", man["synthetic"])
        self.assertEqual(json.loads(_read(os.path.join(ref, "manifest.json")))["sequences"][0], man["sequences"][0])

    def test_flag_off_twice_and_cli_default_are_identical(self):
        again = msr.generate(os.path.join(self.root, "again"), **ARGS)
        for rel in ("frames/seq_0001/000003.json", "tensors/seq_0001/000003.bin"):
            self.assertEqual(_read(os.path.join(self.off, *rel.split("/"))), _read(os.path.join(again, *rel.split("/"))))
        cli = os.path.join(self.root, "cli")
        run_cli(["--out", cli, "--seed", "11", "--sequences", "1", "--frames", "15", "--no-images", "--sensors"])
        self.assertEqual(_read(os.path.join(self.off, "frames", "seq_0001", "000003.json")),
                         _read(os.path.join(cli, "frames", "seq_0001", "000003.json")))
        cli_on = os.path.join(self.root, "cli_on")
        run_cli(["--out", cli_on, "--seed", "11", "--sequences", "1", "--frames", "15", "--no-images", "--sensors",
                 "--label-defects"])
        self.assertEqual(json.loads(_read(os.path.join(cli_on, "manifest.json")))["synthetic"]["label_defects"],
                         json.loads(_read(os.path.join(self.on, "manifest.json")))["synthetic"]["label_defects"])

    def test_flag_on_changes_only_gt_and_the_manifest_record(self):
        for i in range(15):
            a, b = _frame(self.off, "seq_0001", i), _frame(self.on, "seq_0001", i)
            a.pop("gt")
            b.pop("gt")
            self.assertEqual(a, b, i)
            rel = f"tensors/seq_0001/{i:06d}.bin"
            self.assertEqual(_read(os.path.join(self.off, *rel.split("/"))), _read(os.path.join(self.on, *rel.split("/"))))
        ma = json.loads(_read(os.path.join(self.off, "manifest.json")))
        mb = json.loads(_read(os.path.join(self.on, "manifest.json")))
        self.assertEqual(ma["sequences"], mb["sequences"])
        self.assertEqual(ma["model"], mb["model"])
        self.assertIn("label_defects", mb["synthetic"])

    def test_planted_defects_exist_in_their_frames(self):
        man = json.loads(_read(os.path.join(self.on, "manifest.json")))
        planted = man["synthetic"]["label_defects"]
        self.assertEqual({d["kind"] for d in planted}, KINDS)
        for d in planted:
            self.assertEqual(len(d["indices"]), len(d["gt_ids"]))
            for i, gid in zip(d["indices"], d["gt_ids"], strict=True):
                box = {g["id"]: g for g in _frame(self.on, d["seq"], i)["gt"]}.get(gid)
                self.assertIsNotNone(box, d)
                if d["kind"] in ("duplicate_label", "ghost_label", "track_break"):
                    self.assertEqual(box["track_id"], d["track_id"], d)
        ids = [sorted(g["id"] for g in _frame(self.on, "seq_0001", i)["gt"]) for i in range(15)]
        for got in ids:
            self.assertEqual(got, list(range(len(got))), "GT ids stay 0..n-1 per frame")
        ghost = next(d for d in planted if d["kind"] == "ghost_label")
        dup = next(d for d in planted if d["kind"] == "duplicate_label")
        self.assertEqual(len(ghost["indices"]), 3)
        self.assertEqual(len(dup["indices"]), 2)

    def test_deterministic(self):
        again = msr.generate(os.path.join(self.root, "on2"), label_defects=True, **ARGS)
        self.assertEqual(_read(os.path.join(self.on, "manifest.json")), _read(os.path.join(again, "manifest.json")))
        self.assertEqual(_read(os.path.join(self.on, "frames", "seq_0001", "000009.json")),
                         _read(os.path.join(again, "frames", "seq_0001", "000009.json")))

    def test_scale_rejects_the_flag(self):
        with self.assertRaises(SystemExit):
            run_cli(["--out", os.path.join(self.root, "sc"), "--scale", "tiny", "--label-defects"])


if __name__ == "__main__":
    unittest.main()
