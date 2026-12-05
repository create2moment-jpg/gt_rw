"""Sensor export scripts: a failed capture is reported, never 'opened' (owner report 2026-12-05)."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
POSIX = sys.platform != "win32" and shutil.which("sh") is not None


def _ws(tmp: Path, py_body: str) -> tuple[Path, dict]:
    ws = tmp / "ws"
    (ws / "commands").mkdir(parents=True)
    for n in ("_common.sh", "52_sensors_remote_config.sh"):
        shutil.copy(WS / "commands" / n, ws / "commands" / n)
    (ws / "adapters" / "capture" / "gtdebug_capture").mkdir(parents=True)
    (ws / "adapters" / "capture" / "gtdebug_capture" / "__init__.py").write_text('CAPTURE_CODE_VERSION = "t"\n')
    ref = tmp / "ref"
    (ref / "loomy" / "src").mkdir(parents=True)
    fake = tmp / "fakepy"
    fake.write_text("#!/bin/sh\n" + py_body, encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "GTVAL_PYTHON": str(fake), "GTDEBUG_REFERENCE_PATH": str(ref), "HEARTBEAT_S": "0",
           "COMMAND_RUNS_ROOT": str(tmp / "runs"), "NO_COLOR": "1", "SENSOR_PARALLEL": "1", "SENSOR_SEQUENCES": "2"}
    return ws, env


@pytest.mark.skipif(not POSIX, reason="needs a POSIX sh")
def test_a_failed_export_says_so_and_is_not_opened():
    with tempfile.TemporaryDirectory() as td:
        ws, env = _ws(Path(td), 'case "$*" in *"import torch"*) exit 0 ;; esac\necho "Traceback: Loomy said no"; exit 4\n')
        r = subprocess.run(["sh", str(ws / "commands" / "52_sensors_remote_config.sh")], env=env, capture_output=True,
                           text=True, timeout=120)
        assert r.returncode != 0, r.stdout + r.stderr
        assert "EXPORT FAILED (exit" in r.stdout and "no run artifacts/runs/sensors_remote_" in r.stdout
        assert "open it:" not in r.stdout


@pytest.mark.skipif(not POSIX, reason="needs a POSIX sh")
def test_a_finished_export_is_opened():
    with tempfile.TemporaryDirectory() as td:
        body = ('case "$*" in *"import torch"*) exit 0 ;; esac\n'
                'rid=""; prev=""; for a in "$@"; do [ "$prev" = "--run_id" ] && rid="$a"; prev="$a"; done\n'
                'mkdir -p "$WS_RUNS/$rid" && echo "{}" > "$WS_RUNS/$rid/manifest.json"; exit 0\n')
        ws, env = _ws(Path(td), body)
        env["WS_RUNS"] = str(ws / "artifacts" / "runs")
        r = subprocess.run(["sh", str(ws / "commands" / "52_sensors_remote_config.sh")], env=env, capture_output=True,
                           text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "open it: sh commands/60_workbench.sh   then the Sensor Player tab, run sensors_remote_" in r.stdout
