import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import make_patch
from make_patch import ChangeSetError

GIT = shutil.which("git")


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


class MakePatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ref = root / "reference"
        self.ws = root / "workspace"
        self.pkg = self.ws / "integration_package"
        write(self.ref / "pkg" / "existing.py", "a = 1\nb = 2\n")
        write(self.ref / "README.md", "reference\n")
        write(self.ws / "adapters" / "tool" / "__init__.py", "")
        write(self.ws / "adapters" / "tool" / "core.py", "def f():\n    return 1\n")
        write(self.ws / "adapters" / "tool" / "no_newline.py", "x = 1")
        write(self.ws / "adapters" / "tool" / "__pycache__" / "core.cpython-312.pyc", "junk")
        write(self.ws / "overrides" / "existing.py", "a = 1\nb = 3\n")

    def tearDown(self):
        self.tmp.cleanup()

    def changeset(self, body: str, name: str = "demo") -> str:
        write(self.pkg / "changesets" / name / "changeset.toml", body)
        return name

    def build(self, name):
        return make_patch.build(name, workspace=self.ws, reference=self.ref, package=self.pkg)

    def snapshot(self):
        return {p.relative_to(self.ref).as_posix(): p.read_bytes() for p in self.ref.rglob("*") if p.is_file()}

    def git_apply(self, patch: Path, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run([GIT, "apply", *extra, str(patch)], cwd=self.scratch, capture_output=True, text=True)

    def make_scratch(self) -> None:
        self.scratch = Path(self.tmp.name) / "scratch"
        shutil.copytree(self.ref, self.scratch)

    ADD = 'title = "demo"\n[[files]]\nsource = "adapters/tool"\ntarget = "gt_workbench/tool"\n'

    def test_additive_patch_skips_caches_and_leaves_reference_untouched(self):
        before = self.snapshot()
        patch, manifest = self.build(self.changeset(self.ADD))
        self.assertEqual(self.snapshot(), before)
        info = json.loads(manifest.read_text(encoding="utf-8"))
        targets = sorted(f["target"] for f in info["files"])
        self.assertEqual(targets, ["gt_workbench/tool/__init__.py", "gt_workbench/tool/core.py",
                                   "gt_workbench/tool/no_newline.py"])
        self.assertEqual(info["summary"], {"added": 3, "modified": 0})
        self.assertNotIn("__pycache__", patch.read_text(encoding="utf-8"))
        self.assertEqual(make_patch.check("demo", reference=self.ref, package=self.pkg), [])

    @unittest.skipUnless(GIT, "git not on PATH")
    def test_patch_applies_and_reverts_in_a_scratch_copy(self):
        self.changeset('title = "demo"\ndecision_record = "docs/decisions/0001-demo.md"\n'
                       '[[files]]\nsource = "adapters/tool"\ntarget = "gt_workbench/tool"\n'
                       '[[files]]\nsource = "overrides/existing.py"\ntarget = "pkg/existing.py"\n')
        patch, _ = self.build("demo")
        self.make_scratch()
        r = self.git_apply(patch, "--check")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.git_apply(patch).returncode, 0)
        self.assertEqual((self.scratch / "pkg/existing.py").read_text(), "a = 1\nb = 3\n")
        self.assertEqual((self.scratch / "gt_workbench/tool/no_newline.py").read_bytes(), b"x = 1")
        self.assertTrue((self.scratch / "gt_workbench/tool/__init__.py").is_file())
        self.assertEqual(make_patch.check("demo", reference=self.scratch, package=self.pkg),
                         ["already applied: every target matches the patched content"])
        self.assertEqual(self.git_apply(patch, "-R").returncode, 0)
        self.assertEqual((self.scratch / "pkg/existing.py").read_text(), "a = 1\nb = 2\n")
        self.assertFalse((self.scratch / "gt_workbench/tool/core.py").exists())

    def test_editing_a_reference_file_needs_a_decision_record(self):
        self.changeset('[[files]]\nsource = "overrides/existing.py"\ntarget = "pkg/existing.py"\n')
        with self.assertRaisesRegex(ChangeSetError, "decision_record"):
            self.build("demo")

    def test_check_detects_drift_in_the_reference(self):
        self.build(self.changeset(self.ADD))
        write(self.ref / "gt_workbench" / "tool" / "core.py", "something else\n")
        problems = make_patch.check("demo", reference=self.ref, package=self.pkg)
        self.assertTrue(any("already exists" in p for p in problems), problems)

    def test_unsafe_targets_are_rejected(self):
        for bad in ("../outside", "/abs/path", ".", "C:/x", "C:x", "D:\\evil"):
            self.changeset(f"[[files]]\nsource = 'adapters/tool/core.py'\ntarget = '{bad}'\n")
            with self.assertRaises(ChangeSetError):
                self.build("demo")

    def test_refuses_to_write_inside_the_reference(self):
        with self.assertRaises(ChangeSetError):
            make_patch.guard_output(self.ref / "x.patch", self.ws, self.ref)
        with self.assertRaises(ChangeSetError):
            make_patch.guard_output(Path(self.tmp.name) / "elsewhere.patch", self.ws, self.ref)

    def test_list_ignores_template(self):
        self.changeset(self.ADD, "_template")
        self.changeset(self.ADD, "real")
        self.assertEqual(make_patch.list_changesets(self.pkg), ["real"])


if __name__ == "__main__":
    unittest.main()
