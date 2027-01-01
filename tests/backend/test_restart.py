"""The clean restart (gtdebug_backend/restart.py): the command line, the check before it, no helper left behind, the port kept."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from gtdebug_backend import procrun, restart
from gtdebug_backend.ext import update as UP

ROOT = Path(__file__).resolve().parents[2]
SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


def test_the_bound_port_replaces_the_one_that_was_asked_for():
    old = ["python", "-I", "-B", "run.py", "--port", "8765", "--runs-dir", "x", "--port=3"]
    assert restart.command(8770, old)[1:] == ["-I", "-B", "run.py", "--runs-dir", "x", "--port", "8770"]
    assert restart.command(8770, restart.command(8770, old)) == restart.command(8770, old)
    assert restart.command(None, old)[1:] == old[1:]


def test_a_version_that_does_not_start_says_why_and_the_server_stays(monkeypatch):
    assert restart.problem(["python", "-c", "import sys; sys.exit(0)"]) == ""
    assert "No module named 'nowhere'" in restart.problem(["python", "-c", "import nowhere"])
    assert restart.problem(["python", *SLEEP[1:]], timeout=0.5) == ""             # slow is not broken
    monkeypatch.setattr(UP.XL, "launch_allowed", lambda app: (True, ""))
    monkeypatch.setattr(UP, "os", NS(name="posix"))
    monkeypatch.setattr(restart, "problem", lambda: "SyntaxError: bad")
    monkeypatch.setattr(restart, "request", lambda app: pytest.fail("restarted"))
    with pytest.raises(UP.DoesNotStart, match="SyntaxError: bad"):
        UP.handle(NS(workspace_root=str(ROOT)), "POST", ["restart"], {}, b"{}")


def test_helpers_are_stopped_and_runs_of_run_control_are_not():
    helper, run = procrun.start(SLEEP), procrun.start(SLEEP, new_session=True)
    try:
        restart.stop_helpers()
        assert helper.poll() is not None and run.poll() is None
    finally:
        run.kill()
        run.wait()


def test_the_real_server_passes_its_own_check(tmp_path):
    r = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "backend" / "run_backend.py"), "--check", "--runs-dir", str(tmp_path)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "starts" in r.stdout


@pytest.mark.skipif(os.name != "posix", reason="a server restarts itself only on Linux")
def test_a_server_restarts_on_its_port_with_the_same_process(tmp_path):
    env = {**os.environ, "GTWB_SETTINGS_FILE": str(tmp_path / "s.toml"), "XDG_RUNTIME_DIR": str(tmp_path), "COMMAND_RUNS_ROOT": str(tmp_path / "cmd")}
    log = tmp_path / "log.txt"
    with open(log, "wb") as out:
        p = subprocess.Popen([sys.executable, "-I", "-B", str(ROOT / "backend" / "run_backend.py"), "--port", "0", "--runs-dir", str(tmp_path / "runs"), "--ephemeral"], env=env, stdout=out, stderr=out)
    try:
        def wait(ok, what):
            until = time.monotonic() + 60
            while time.monotonic() < until:
                try:
                    if got := ok():
                        return got
                except OSError:
                    pass
                time.sleep(0.2)
            pytest.fail(f"{what}: {log.read_text()[-1500:]}")

        url = wait(lambda: next((w for w in log.read_text().split() if w.startswith("http://127.0.0.1:")), ""), "no start")
        health = lambda: json.load(urllib.request.urlopen(f"{url}/api/health", timeout=5))  # noqa: E731
        first = wait(health, "no answer")["code"]["started"]
        req = urllib.request.Request(f"{url}/api/x/update/restart", data=b"{}", headers={"Content-Type": "application/json", "Origin": url})
        assert json.load(urllib.request.urlopen(req, timeout=40))["restarting"]
        wait(lambda: health()["code"]["started"] != first, "did not come back on the same port")
        assert p.poll() is None
    finally:
        p.kill()
        p.wait()
