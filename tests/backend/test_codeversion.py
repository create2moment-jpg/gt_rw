"""The running backend notices that its code on disk is newer (codeversion.py, owner report 2026-12-05)."""
from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

from gtdebug_backend import codeversion as CV
from helpers import tmpdir


class CodeVersionTests(unittest.TestCase):
    def test_stale_only_when_a_file_is_newer_than_at_start(self):
        self.assertFalse(CV.status(newest=CV.STARTED_NEWEST, commit="abc1234")["stale"])
        self.assertFalse(CV.status(newest=CV.STARTED_NEWEST + 0.5, commit="abc1234")["stale"])   # clock noise
        st = CV.status(newest=CV.STARTED_NEWEST + 60, commit="def5678")
        self.assertTrue(st["stale"])
        self.assertEqual((st["running_commit"], st["disk_commit"]), (CV.STARTED_COMMIT, "def5678"))

    def test_the_version_counts_the_commits_and_grows_by_one(self):
        ws = Path(tmpdir())

        def git(*args: str) -> str:
            who = ("-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false")
            return subprocess.run(["git", *who, *args], cwd=ws, check=True, capture_output=True, text=True).stdout.strip()

        git("init", "-q")
        (ws / "VERSION").write_text("7\n")
        shas = []
        for i in range(2):
            (ws / "a").write_text(str(i))
            git("add", "-A")
            git("commit", "-qm", str(i))
            shas.append(git("rev-parse", "HEAD")[:7])
        self.assertEqual([CV.version_of(s, ws) for s in shas], ["v7.1", "v7.2"])
        self.assertIsNone(CV.version_of(None, ws))
        self.assertIsNone(CV.version_of("fffffff", ws))

    def test_newest_py_ignores_caches(self):
        d = Path(tmpdir())
        (d / "a.py").write_text("x = 1\n")
        (d / "__pycache__").mkdir()
        (d / "__pycache__" / "b.py").write_text("y = 1\n")
        os.utime(d / "a.py", (1000, 1000))
        os.utime(d / "__pycache__" / "b.py", (5000, 5000))
        self.assertEqual(CV.newest_py(d), 1000)
        self.assertEqual(CV.newest_py(d / "missing"), 0.0)

    def test_git_commit_from_refs_and_packed_refs(self):
        ws = Path(tmpdir())
        g = ws / ".git"
        (g / "refs" / "heads").mkdir(parents=True)
        (g / "HEAD").write_text("ref: refs/heads/main\n")
        (g / "refs" / "heads" / "main").write_text("0123456789abcdef\n")
        self.assertEqual(CV.git_commit(ws), "0123456")
        (g / "refs" / "heads" / "main").unlink()
        (g / "packed-refs").write_text("# pack-refs\nfedcba9876543210 refs/heads/main\n")
        self.assertEqual(CV.git_commit(ws), "fedcba9")
        (g / "HEAD").write_text("aaaaaaaaaaaa\n")   # detached
        self.assertEqual(CV.git_commit(ws), "aaaaaaa")
        self.assertIsNone(CV.git_commit(ws / "nope"))


if __name__ == "__main__":
    unittest.main()
