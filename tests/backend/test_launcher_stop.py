"""Run Control, Stop: what a run started outside its process group is ended too, and nothing else (launcher_stop.py)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "backend"))

from gtdebug_backend import launcher as L
from gtdebug_backend import launcher_stop as ST

SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows has none
LINUX = os.name == "posix" and os.path.isdir("/proc/self")
SLEEP = "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(300)"
PARENT = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', sys.argv[1]], start_new_session=True, stdout=subprocess.PIPE); "
          "p.stdout.readline(); print(p.pid, flush=True); time.sleep(300)")


class Below(unittest.TestCase):
    def test_reads_the_tree_from_a_table(self):
        with tempfile.TemporaryDirectory() as proc:
            for pid, name, parent, state in ((10, "sh", 1, "S"), (11, "py (a) b", 10, "S"), (12, "x", 11, "Z"), (13, "other", 1, "S")):
                os.makedirs(os.path.join(proc, str(pid)))
                with open(os.path.join(proc, str(pid), "stat"), "w", encoding="utf-8") as f:
                    f.write(f"{pid} ({name}) {state} {parent} " + "0 " * 17 + f"{pid}00 0 0")
            seen = ST.below(10, proc)
            self.assertEqual(seen, {11: "1100", 12: "1200"})
            self.assertEqual(ST.alive(seen, proc), [11])                    # 12 is a zombie
            self.assertEqual(ST.alive({11: "5"}, proc), [], "the number belongs to another process now")
        self.assertEqual(ST.below(10, os.path.join(tempfile.gettempdir(), "no_such_proc")), {})


@unittest.skipUnless(LINUX, "needs /proc and process groups")
class StopGroup(unittest.TestCase):
    def test_a_child_in_a_group_of_its_own_is_ended_and_a_stranger_is_not(self):
        stranger = subprocess.Popen([sys.executable, "-c", SLEEP], stdout=subprocess.PIPE, start_new_session=True)
        parent = subprocess.Popen([sys.executable, "-c", PARENT, SLEEP], stdout=subprocess.PIPE, start_new_session=True)
        assert stranger.stdout and parent.stdout
        child = 0
        try:
            stranger.stdout.readline()
            child = int(parent.stdout.readline())
            with tempfile.TemporaryDirectory() as root:
                lc = L.Launcher(root)
                lc.grace_s = 1
                run = "20260101_000000_00_x"
                d = os.path.join(lc.runs_root(), run)
                os.makedirs(d)
                with open(os.path.join(d, "pid"), "w", encoding="utf-8") as f:
                    f.write(f"{parent.pid} {parent.pid}\n")
                self.assertEqual(lc.stop(run)["status"], "stopping")
                seen = set()
                end = time.monotonic() + 20
                while time.monotonic() < end:
                    parent.poll()   # as the server's child watcher: no zombie keeps the group alive
                    s = lc.runs()["runs"][0]["status"]
                    seen.add(s)
                    if s != "stopping":
                        break
                    self.assertTrue(s == "stopping")
                    time.sleep(0.1)
                self.assertNotIn(s, ("running", "stopping"))
                self.assertIn("stopping", seen)
                self.assertEqual(ST.alive(ST.below(child) | {child: ""}), [])
                self.assertFalse(L._alive_pid(child) and Path(f"/proc/{child}/stat").read_text(encoding="utf-8").rpartition(")")[2].split()[0] != "Z")
                with open(os.path.join(d, "log.txt"), encoding="utf-8") as f:
                    self.assertIn("outside its group ended too", f.read())
            self.assertIsNone(stranger.poll())
        finally:
            for pid in (child, parent.pid, stranger.pid):
                try:
                    if pid:
                        os.kill(pid, SIGKILL)
                except OSError:
                    pass
            for p in (parent, stranger):
                p.wait(timeout=10)
                assert p.stdout
                p.stdout.close()


if __name__ == "__main__":
    unittest.main()
