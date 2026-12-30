"""Stop: no process of the job is left, also when the evaluator does not listen (it holds the GPU). No dataset and no torch needed."""

from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

DRIVER = Path(__file__).resolve().parents[2] / "tools" / "sensor_state" / "overnight.py"
SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows has none
KILLPG: Any = getattr(os, "killpg", None)
pytestmark = pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX only; the job runs on Linux")

# an evaluator that ignores SIGTERM, with a worker that does too
STUBBORN = """
import os, signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('worker', flush=True); time.sleep(300)"
w = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
w.stdout.readline()
open(sys.argv[1], "w").write(f"{os.getpid()} {w.pid}")
time.sleep(300)
"""

# the driver's own handler and loop around one child
HOST = """
import importlib.util, os, signal, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("overnight", sys.argv[1])
ov = importlib.util.module_from_spec(spec); sys.modules["overnight"] = ov; spec.loader.exec_module(ov)
tmp = Path(sys.argv[2])
def main_run(n, a):
    n.run_proc([sys.executable, str(tmp / "stubborn.py"), str(tmp / "pids")], tmp / "log.txt", env=dict(os.environ), cwd=tmp)
    return ov.stopped(n) if ov.STOP.is_set() else 9
ov.main_run = main_run
raise SystemExit(ov.main([]))
"""


def running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] not in "ZX"
    except OSError:
        return False


def wait_for(what, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.1)
    return what()


@pytest.mark.parametrize("signals", [1, 2])
def test_a_child_that_ignores_the_stop_is_gone_before_run_control_kills_the_driver(tmp_path, signals):
    (tmp_path / "stubborn.py").write_text(textwrap.dedent(STUBBORN))
    env = {**os.environ, "NIGHT_STORE": str(tmp_path / "store")}
    # nobody reads its output any more: a stop ends the script that did
    r, w = os.pipe()
    p = subprocess.Popen([sys.executable, "-c", HOST, str(DRIVER), str(tmp_path)], env=env, stdout=w, stderr=subprocess.DEVNULL, start_new_session=True)
    os.close(w)
    pids: list[int] = []
    try:
        assert wait_for(lambda: (tmp_path / "pids").is_file() and len((tmp_path / "pids").read_text().split()) == 2, 30)
        pids = [int(x) for x in (tmp_path / "pids").read_text().split()]
        assert all(map(running, pids))
        os.close(r)
        t = time.monotonic()
        for _ in range(signals):
            KILLPG(p.pid, signal.SIGINT)
            time.sleep(0.5)
        assert p.wait(timeout=30) == 130
        assert time.monotonic() - t < 18, "Run Control ends the driver by force after 20 s"
        assert wait_for(lambda: not any(map(running, pids)), 3), "a process of the job is left"
        assert "stopped" in (tmp_path / "store.night" / "status.txt").read_text() and (tmp_path / "store.night" / "summary.txt").is_file()
    finally:
        for pid in [*pids, p.pid]:
            if running(pid):
                os.kill(pid, SIGKILL)


def test_the_time_a_child_gets_fits_into_the_time_of_run_control():
    spec = importlib.util.spec_from_file_location("overnight_stop_test", DRIVER)
    assert spec and spec.loader
    ov = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ov
    spec.loader.exec_module(ov)
    assert ov.TERM_WAIT_S <= 10
