"""Self-tests for tools/integrity/integrity.py, using throwaway temp directories only.

Run from the workspace root:  py -I -B tests\\test_integrity.py
"""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
TOOL = WS / "tools" / "integrity" / "integrity.py"


def run(*args, ref, out):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(TOOL), "--reference", str(ref), "--out-root", str(out), *args],
        capture_output=True, text=True,
    )


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ref, self.out = root / "ref", root / "ws"
        (self.ref / "pkg" / "deep").mkdir(parents=True)
        (self.ref / "empty_dir").mkdir()
        (self.ref / "pkg" / "a.py").write_text("print('a')\n")
        (self.ref / "pkg" / "deep" / "b.bin").write_bytes(b"\x00" * 1000)
        r = run("manifest", ref=self.ref, out=self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def tearDown(self):
        self.tmp.cleanup()

    def verify(self, *extra):
        return run("verify", *extra, ref=self.ref, out=self.out)

    def test_unchanged(self):
        self.assertEqual(self.verify().returncode, 0)
        self.assertEqual(self.verify("--quick").returncode, 0)

    def test_added_file(self):
        (self.ref / "pkg" / "new.txt").write_text("x")
        r = self.verify("--quick")
        self.assertEqual(r.returncode, 1)
        self.assertIn("ADDED: pkg/new.txt", r.stdout)

    def test_added_pycache_dir(self):
        (self.ref / "pkg" / "__pycache__").mkdir()
        self.assertEqual(self.verify("--quick").returncode, 1)

    def test_removed_empty_dir(self):
        (self.ref / "empty_dir").rmdir()
        r = self.verify("--quick")
        self.assertEqual(r.returncode, 1)
        self.assertIn("REMOVED: empty_dir", r.stdout)

    def test_same_size_content_change_needs_full_hash(self):
        p = self.ref / "pkg" / "a.py"
        st = p.stat()
        p.write_text("print('b')\n")  # same length
        import os
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))  # hide the mtime change
        self.assertEqual(self.verify("--quick").returncode, 0)  # quick mode cannot see it
        r = self.verify()
        self.assertEqual(r.returncode, 1)
        self.assertIn("MODIFIED: pkg/a.py", r.stdout)

    def test_mtime_only_change_flagged_in_quick(self):
        p = self.ref / "pkg" / "a.py"
        time.sleep(0.01)
        p.touch()
        self.assertEqual(self.verify("--quick").returncode, 1)
        self.assertEqual(self.verify().returncode, 0)  # content identical -> full hash passes

    def test_ignore_glob_reports_but_does_not_block(self):
        import json
        (self.ref / "pkg" / "deep" / "b.bin").write_bytes(b"\x01" * 1000)  # same size, new content
        r = self.verify("--ignore-glob", "pkg/deep/*")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("under ignore_globs", r.stdout)
        rep = sorted((self.out / "integrity" / "reports").glob("verify_*.json"))[-1]
        data = json.loads(rep.read_text())
        self.assertEqual(data["status"], "UNCHANGED")
        self.assertIn("pkg/deep/b.bin", sum(data["ignored"].values(), []))
        # a change outside the glob still blocks
        (self.ref / "pkg" / "a.py").write_text("print('changed')\n")
        self.assertEqual(self.verify("--ignore-glob", "pkg/deep/*").returncode, 1)

    def test_refuses_output_inside_reference(self):
        r = run("manifest", ref=self.ref, out=self.ref)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("REFUSING", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
