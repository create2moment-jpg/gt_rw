"""Software Update routes (ext/update.py, owner request 2026-12-05): status from git, badge, guards."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gtdebug_backend.ext import update as UP
from gtdebug_backend.store import Forbidden
from helpers import tmpdir

HAVE_GIT = shutil.which("git") is not None


def git(cwd: Path, *a: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false", *a],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout


def _join_background_fetches(timeout_s: float = 60.0) -> None:
    """``UP.status`` starts a daemon "update-fetch" thread when the last fetch is old. One left over from another test would
    write its result into the shared ``UP._fetch`` (or hold ``running``) in the middle of the next test, so wait for it."""
    for t in threading.enumerate():
        if t.name == "update-fetch":
            t.join(timeout_s)


class PureTests(unittest.TestCase):
    def test_parse_log_and_badge(self):
        rows = UP.parse_log("abc1234\x1fFix it\x1f2026-12-05T10:00:00+00:00\x1fJ\nbad line\n")
        self.assertEqual(rows, [{"sha": "abc1234", "subject": "Fix it", "date": "2026-12-05T10:00:00+00:00", "author": "J"}])
        self.assertEqual(UP.badge({"behind": 2, "running": {"stale": False}}), {"show": True, "count": 2, "restart": False})
        self.assertEqual(UP.badge({"behind": 0, "running": {"stale": True}}), {"show": True, "count": 0, "restart": True})
        self.assertFalse(UP.badge({"behind": 0, "running": {}})["show"])


@unittest.skipUnless(HAVE_GIT, "needs git")
class StatusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tmpdir())
        up = self.tmp / "up"
        up.mkdir()
        (up / "a.txt").write_text("1\n")
        git(up, "init", "-q", "-b", "main")
        git(up, "add", "-A")
        git(up, "commit", "-qm", "one")
        self.up = up
        self.ws = self.tmp / "ws"
        subprocess.run(["git", "clone", "-q", str(up), str(self.ws)], check=True)
        _join_background_fetches()
        self.addCleanup(_join_background_fetches)
        UP._fetch.update(at=0.0, error=None, running=False)
        # The badge's restart flag comes from this test process's own code version (codeversion.status: newest
        # *.py of the real workspace vs process start). Editing any source file during a test run flips it, so pin it.
        real = UP.codeversion.status

        def not_stale(*a, **kw) -> dict:
            return {**real(*a, **kw), "stale": False}
        pin = mock.patch.object(UP.codeversion, "status", not_stale)
        pin.start()
        self.addCleanup(pin.stop)

    def test_new_commits_local_changes_and_handle(self):
        (self.up / "b.txt").write_text("2\n")
        git(self.up, "add", "-A")
        git(self.up, "commit", "-qm", "Add b")
        (self.ws / "a.txt").write_text("my local edit\n")
        st = UP.status(str(self.ws), do_fetch=True)
        self.assertTrue(st["available"])
        self.assertEqual((st["branch"], st["upstream"], st["behind"], st["ahead"]), ("main", "origin/main", 1, 0))
        self.assertEqual(st["commits"][0]["subject"], "Add b")
        self.assertEqual(st["local_changes"], [" M a.txt"])            # status column kept (path not cut)
        self.assertIsNone(st["fetch"]["error"])
        app = SimpleNamespace(workspace_root=str(self.ws), bind_host="0.0.0.0")
        r = UP.handle(app, "GET", ["status"], {}, None)
        self.assertEqual(r["badge"], {"show": True, "count": 1, "restart": False})
        with self.assertRaises(Forbidden):   # not loopback-bound (or not Linux): no update from the browser
            UP.handle(app, "POST", ["run"], {}, b"{}")

    def test_not_a_checkout(self):
        st = UP.status(str(self.tmp / f"nowhere_{os.getpid()}"))   # missing folder: git cannot run there
        self.assertFalse(st["available"])


if __name__ == "__main__":
    unittest.main()
