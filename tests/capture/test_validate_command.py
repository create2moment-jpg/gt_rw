"""commands/24_validate.sh: a config OR a preset, never both (owner request 2026-12-05)."""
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
HAVE_SH = shutil.which("sh") is not None


def _ws(tmp: Path) -> tuple[Path, dict]:
    ws = tmp / "ws"
    (ws / "commands").mkdir(parents=True)
    for n in ("_common.sh", "24_validate.sh"):
        shutil.copy(WS / "commands" / n, ws / "commands" / n)
    (ws / "tools" / "validate").mkdir(parents=True)
    (ws / "tools" / "validate" / "run_validation.sh").write_text('#!/bin/sh\necho "VALIDATOR: $*"\n', encoding="utf-8")
    fake = tmp / "fakepy"
    fake.write_text('#!/bin/sh\ncase "$*" in *"import torch"*) exit 0 ;; esac\necho "PY: $*"\n', encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    ck = tmp / "m.ckpt"
    ck.write_text("x")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VAL_", "GT_", "TRIFOCAL_", "LOCAL_", "REMOTE_"))}
    env.update(GTVAL_PYTHON=str(fake), HEARTBEAT_S="0", COMMAND_RUNS_ROOT=str(tmp / "runs"), NO_COLOR="1",
               GT_CHECKPOINT_PATH=str(ck) + ".gt", TRIFOCAL_CHECKPOINT_PATH=str(ck) + ".tri")
    return ws, env


def _run(ws: Path, env: dict, **kv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["sh", str(ws / "commands" / "24_validate.sh")], env={**env, **kv}, capture_output=True,
                          text=True, timeout=120)


@pytest.mark.skipif(not HAVE_SH or sys.platform == "win32", reason="needs a POSIX sh")
def test_preset_decides_and_says_what_it_ignored():
    with tempfile.TemporaryDirectory() as td:
        ws, env = _ws(Path(td))
        r = _run(ws, env, VAL_PRESET="gt_remote", VAL_CONFIG="lanesegnet_loomy", VAL_DATA="local", VAL_SPLIT="VAL")
        assert r.returncode == 0, r.stdout + r.stderr
        line = next(x for x in r.stdout.splitlines() if "VALIDATOR:" in x)
        assert "--config-name sparse_detection_temporal_ground_truth_loomy --split TEST" in line
        assert "use_local_dataset=False" in line and "--checkpoint " + env["GT_CHECKPOINT_PATH"] in line
        assert "lanesegnet" not in line and "--quick --stages S0,S1,S2" in line
        assert "ignored: config=lanesegnet_loomy data=local split=VAL" in r.stdout


@pytest.mark.skipif(not HAVE_SH or sys.platform == "win32", reason="needs a POSIX sh")
def test_any_config_picks_its_checkpoint_and_check():
    with tempfile.TemporaryDirectory() as td:
        ws, env = _ws(Path(td))
        r = _run(ws, env, VAL_CONFIG="sparse_detection_temporal_ground_truth_loomy_lidar_only", VAL_DATA="local",
                 VAL_SPLIT="TINY_VAL", VAL_CHECK="full", LOCAL_DATA_ROOT="/data/x")
        line = next(x for x in r.stdout.splitlines() if "VALIDATOR:" in x)
        assert "--config-name sparse_detection_temporal_ground_truth_loomy_lidar_only --split TINY_VAL" in line
        assert "--data-root /data/x" in line and "--bundle-report" in line and env["GT_CHECKPOINT_PATH"] in line
        r = _run(ws, env, VAL_CONFIG="release_temporal_loomy_trifocal", VAL_CHECK="stages", VAL_STAGES="S3,S5")
        line = next(x for x in r.stdout.splitlines() if "VALIDATOR:" in x)
        assert line.split("VALIDATOR: ")[1].startswith("--stages S3,S5") and env["TRIFOCAL_CHECKPOINT_PATH"] in line
        r = _run(ws, env, VAL_CHECK="dry_run", TRIFOCAL_CHECKPOINT_PATH="")
        assert r.returncode == 0 and "--dry-run" in r.stdout and "--checkpoint" not in r.stdout
        assert _run(ws, env, VAL_PRESET="nope").returncode == 2
        assert _run(ws, env, VAL_CHECK="stages").returncode == 2
