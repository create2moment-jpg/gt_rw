"""Integration change set ``training_probe``: builds additively (every target a new file), checks cleanly against an
empty reference copy, ships a TOML that loads with the probe off, and a launcher that only registers + delegates.
Builds go to a temp package; the real reference is only read (to confirm no target exists there)."""
import ast
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
CS = WS / "integration_package" / "changesets" / "training_probe"
sys.path.insert(0, str(WS / "tools" / "integration"))

import make_patch  # noqa: E402
from gtdebug_capture.probe.config import load_probe_config  # noqa: E402


class ChangeSetTests(unittest.TestCase):
    def setUp(self):
        (WS / "artifacts").mkdir(exist_ok=True)  # git-ignored; make_patch only writes inside the workspace
        self.tmp = tempfile.TemporaryDirectory(dir=WS / "artifacts", prefix="_tmp_probe_cs_")
        root = Path(self.tmp.name)
        self.pkg = root / "pkg"
        shutil.copytree(CS, self.pkg / "changesets" / "training_probe")
        self.ref = root / "reference"
        self.ref.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_entries_are_new_files_under_gt_workbench(self):
        cs, entries = make_patch.load_changeset("training_probe", WS, self.pkg)
        self.assertNotIn("decision_record", cs)
        targets = [e.target for e in entries]
        self.assertIn("gt_workbench/gt_workbench_train_probe.py", targets)
        self.assertIn("gt_workbench/gtdebug_capture/probe/lightning.py", targets)
        self.assertTrue(all(t.startswith("gt_workbench/") for t in targets))
        self.assertFalse(any("__pycache__" in t for t in targets))
        real_ref = make_patch.load_reference_root()
        if real_ref.is_dir():  # read-only: none of the targets may exist in the reference
            self.assertEqual([t for t in targets if (real_ref / t).exists()], [])

    def test_build_and_check_against_empty_reference(self):
        patch, manifest = make_patch.build("training_probe", WS, self.ref, self.pkg)
        self.assertTrue(patch.is_file() and manifest.is_file())
        import json
        m = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(m["summary"]["modified"], 0)
        self.assertGreaterEqual(m["summary"]["added"], 15)
        self.assertEqual(make_patch.check("training_probe", self.ref, self.pkg), [])
        # once applied (files present) the check reports the conflict instead of applying twice
        (self.ref / "gt_workbench").mkdir()
        (self.ref / "gt_workbench" / "training_probe.toml").write_text("x", encoding="utf-8")
        self.assertTrue(make_patch.check("training_probe", self.ref, self.pkg))

    def test_delivered_toml_is_off_and_valid(self):
        cfg = load_probe_config(CS / "deliver" / "training_probe.toml")
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.every_n_steps, 2000)
        self.assertEqual(load_probe_config(CS / "deliver" / "training_probe.toml", enabled=True).enabled, True)

    def test_launcher_only_registers_and_delegates(self):
        src = (CS / "deliver" / "gt_workbench_train_probe.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imports = sorted({n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module})
        self.assertEqual(imports, ["__future__", "gtdebug_capture.probe.lightning", "xtorch_usecases.multimodal.train"])
        self.assertIn("register()", src)
        self.assertIn("train_main()", src)


if __name__ == "__main__":
    unittest.main()
