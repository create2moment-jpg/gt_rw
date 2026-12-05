"""commands/05_update.sh: pull, clean caches, sync, restart (owner request 2026-12-05). POSIX only."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
POSIX = sys.platform != "win32" and shutil.which("sh") is not None and shutil.which("git") is not None


def git(cwd: Path, *a: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false",
                           *a], cwd=cwd, check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(POSIX, "needs sh and git on a POSIX system")
class UpdateCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        up = self.tmp / "up"
        (up / "commands").mkdir(parents=True)
        shutil.copy(WS / "commands" / "05_update.sh", up / "commands")
        (up / "backend").mkdir()
        (up / "backend" / "a.py").write_text("x = 1\n")
        (up / ".gitignore").write_text("__pycache__/\n*.pyc\nartifacts/\n")
        git(up, "init", "-q", "-b", "main")
        git(up, "add", "-A")
        git(up, "commit", "-qm", "one")
        self.up = up
        self.ws = self.tmp / "ws"
        subprocess.run(["git", "clone", "-q", str(up), str(self.ws)], check=True)
        self.env = {**os.environ, "UPDATE_RESTART": "0", "PATH": os.environ.get("PATH", ""),
                    "GTWB_SESSION": "gtwb_test_none"}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_update(self, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["sh", "commands/05_update.sh"], cwd=self.ws, env={**self.env, **env},
                              capture_output=True, text=True, timeout=120)

    def test_pulls_and_cleans_but_keeps_data(self):
        (self.up / "backend" / "b.py").write_text("y = 2\n")
        git(self.up, "add", "-A")
        git(self.up, "commit", "-qm", "two")
        cache = self.ws / "backend" / "__pycache__"
        cache.mkdir()
        (cache / "a.cpython-312.pyc").write_bytes(b"x")
        (self.ws / "artifacts" / "runs" / "r").mkdir(parents=True)
        (self.ws / "artifacts" / "runs" / "r" / "manifest.json").write_text("{}")
        r = self.run_update()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("two", r.stdout)
        self.assertTrue((self.ws / "backend" / "b.py").is_file())
        self.assertFalse(cache.exists())
        self.assertTrue((self.ws / "artifacts" / "runs" / "r" / "manifest.json").is_file())
        r = self.run_update()
        self.assertIn("already up to date", r.stdout)

    def test_local_changes_stop_it_unless_stashed(self):
        (self.ws / "backend" / "a.py").write_text("x = 99\n")
        r = self.run_update()
        self.assertEqual(r.returncode, 2)
        self.assertIn("local changes", r.stderr)
        self.assertEqual((self.ws / "backend" / "a.py").read_text(), "x = 99\n")   # nothing touched
        r = self.run_update(UPDATE_STASH="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("stashed", r.stdout)
        self.assertIn("05_update.sh", git(self.ws, "stash", "list"))

    def test_diverged_branch_is_left_alone(self):
        (self.up / "backend" / "b.py").write_text("y = 2\n")
        git(self.up, "add", "-A")
        git(self.up, "commit", "-qm", "upstream")
        (self.ws / "backend" / "c.py").write_text("z = 3\n")
        git(self.ws, "add", "-A")
        git(self.ws, "commit", "-qm", "local")
        head = git(self.ws, "rev-parse", "HEAD")
        r = self.run_update()
        self.assertEqual(r.returncode, 2)
        self.assertIn("diverged", r.stderr)
        self.assertEqual(git(self.ws, "rev-parse", "HEAD"), head)


if __name__ == "__main__":
    unittest.main()
