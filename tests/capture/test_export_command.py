"""Sensor export scripts: a failed capture is reported, never 'opened' (owner report 2026-12-05)."""
from __future__ import annotations

import itertools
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


# ---------------------------------------------------------------------------------------------- EVAL_DATA=scene
def _eval_ws(tmp: Path) -> tuple[Path, dict, Path]:
    """A copy of 25_eval_capture.sh whose python records the capture arguments (one per line) and exits 0."""
    ws = tmp / "ws"
    (ws / "commands").mkdir(parents=True)
    for n in ("_common.sh", "25_eval_capture.sh"):
        shutil.copy(WS / "commands" / n, ws / "commands" / n)
    (ws / "adapters" / "capture" / "gtdebug_capture").mkdir(parents=True)
    (ws / "adapters" / "capture" / "gtdebug_capture" / "__init__.py").write_text('CAPTURE_CODE_VERSION = "t"\n')
    ref = tmp / "ref"
    (ref / "xtorch_common" / "src").mkdir(parents=True)
    record = tmp / "args.txt"
    fake = tmp / "fakepy"
    fake.write_text('#!/bin/sh\ncase "$*" in *"import torch"*) exit 0 ;; esac\n'
                    f'for a in "$@"; do printf "%s\\n" "$a"; done > "{record}"\nexit 0\n', encoding="utf-8")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("EVAL_", "CAPTURE_", "SPLIT_"))}
    env.update({"GTVAL_PYTHON": str(fake), "GTDEBUG_REFERENCE_PATH": str(ref), "HEARTBEAT_S": "0",
                "COMMAND_RUNS_ROOT": str(tmp / "runs"), "NO_COLOR": "1", "EVAL_CHECKPOINT_PATH": "/fake/model.ckpt",
                "EVAL_RUN_ID": "eval_t"})
    return ws, env, record


def _run_eval(extra_env: dict) -> tuple[subprocess.CompletedProcess, list[str]]:
    with tempfile.TemporaryDirectory() as td:
        ws, env, record = _eval_ws(Path(td))
        r = subprocess.run(["sh", str(ws / "commands" / "25_eval_capture.sh")], env={**env, **extra_env},
                           capture_output=True, text=True, timeout=120)
        args = record.read_text(encoding="utf-8").splitlines() if record.exists() else []
        return r, args


@pytest.mark.skipif(not POSIX, reason="needs a POSIX sh")
def test_eval_data_scene_passes_the_scene_options_and_forces_one_capture():
    r, args = _run_eval({"EVAL_DATA": "scene", "EVAL_SCENE": "/data/fake_scene_a.scene", "EVAL_SCENE_ROOT": "/data",
                         "EVAL_SCENE_START": "40", "EVAL_SCENE_EVERY_N": "2", "EVAL_SYSCAL": "/data/syscal.json",
                         "EVAL_ODOM_SOURCE": "getk", "EVAL_RADAR_SOURCE": "getk", "EVAL_MOCK_CALSTORAGE": "1",
                         "EVAL_CAMERA_TIMESYNC": "1", "EVAL_CAMERA_CONTEXT": "B", "EVAL_PARALLEL": "auto",
                         "EVAL_WORKERS": "4"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "gtdebug_capture.run_capture" in args and "gtdebug_capture.run_parallel" not in args   # one capture
    pairs = dict(itertools.pairwise(args))
    assert pairs["--source"] == "scene" and pairs["--scene"] == "/data/fake_scene_a.scene"
    assert (pairs["--scene_root"], pairs["--scene_start"], pairs["--scene_every_n"]) == ("/data", "40", "2")
    assert (pairs["--syscal"], pairs["--odometry_source"], pairs["--radar_source"]) == ("/data/syscal.json", "getk", "getk")
    assert pairs["--camera_context"] == "B"
    assert "--mock_calstorage" in args and "--camera_timesync" in args
    assert pairs["--level"] == "detailed"                 # explain's matching / DN replays need ground truth
    assert "--sequences" not in args                      # default: all scenes of the list
    assert "--num_workers" not in args                    # EVAL_WORKERS ignored (the reader needs its single worker)
    assert "--use_local_dataset" not in " ".join(args) and "loomy_data_config" not in " ".join(args)
    assert "ignored" in r.stdout and "no ground truth" in r.stdout


@pytest.mark.skipif(not POSIX, reason="needs a POSIX sh")
def test_eval_data_scene_radar_debug_turns_the_points_on_and_sequences_pass_through():
    r, args = _run_eval({"EVAL_DATA": "scene", "EVAL_SCENE": "/data/list.yaml", "EVAL_RADAR_DEBUG": "snr,quality",
                         "EVAL_SEQUENCES": "fake_scene_b"})
    assert r.returncode == 0, r.stdout + r.stderr
    pairs = dict(itertools.pairwise(args))
    assert pairs["--radar-debug-fields"] == "snr,quality" and "--sensor-points" in args
    assert pairs["--sequences"] == "fake_scene_b"
    r, args = _run_eval({"EVAL_DATA": "scene", "EVAL_SCENE": "/data/a.scene", "EVAL_RADAR_DEBUG": "1"})
    assert dict(itertools.pairwise(args))["--radar-debug-fields"] == "auto"


@pytest.mark.skipif(not POSIX, reason="needs a POSIX sh")
def test_radar_debug_default_is_auto_but_off_for_the_aeb_overnight_clips():
    """B1: the default auto would put the point clouds as lists into the recorder ring of the AEB overnight capture."""
    scene = {"EVAL_DATA": "scene", "EVAL_SCENE": "/data/a.scene"}
    r, args = _run_eval(scene)
    assert dict(itertools.pairwise(args))["--radar-debug-fields"] == "auto" and "--sensor-points" in args
    assert "disk estimate" in r.stdout
    r, args = _run_eval({**scene, "EVAL_RADAR_DEBUG": ""})                   # the Run Control form's "off"
    assert "--radar-debug-fields" not in args and "radar debug fields: off" in r.stdout
    r, args = _run_eval({**scene, "EVAL_AEB_CLIPS": "1"})
    assert "--radar-debug-fields" not in args and "--sensor-points" not in args and "radar debug fields: off" in r.stdout
    r, args = _run_eval({**scene, "EVAL_AEB_CLIPS": "1", "EVAL_RADAR_DEBUG": "auto"})   # explicit opt-in, with a warning
    assert dict(itertools.pairwise(args))["--radar-debug-fields"] == "auto" and "WARNING: radar debug fields with AEB clips" in r.stdout


@pytest.mark.skipif(not POSIX, reason="needs a POSIX sh")
def test_eval_data_scene_without_a_scene_says_so_and_loomy_modes_are_unchanged():
    r, args = _run_eval({"EVAL_DATA": "scene"})
    assert r.returncode == 2 and "EVAL_SCENE" in r.stderr and not args
    r, args = _run_eval({"EVAL_DATA": "remote"})
    assert r.returncode == 0, r.stdout + r.stderr
    pairs = dict(itertools.pairwise(args))
    assert pairs["--sequences"] == "1" and "--source" not in args and "loomy_data_config.use_local_dataset=False" in args
    r, _ = _run_eval({"EVAL_DATA": "bogus"})
    assert r.returncode == 2 and "remote, local, mirror or scene" in r.stderr


@pytest.mark.skipif(not POSIX, reason="needs a POSIX sh")
def test_eval_data_scene_turns_the_form_default_level_explain_into_detailed():
    r, args = _run_eval({"EVAL_DATA": "scene", "EVAL_SCENE": "/data/fake_scene_a.scene", "EVAL_LEVEL": "explain",
                         "EVAL_SEQUENCES": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    pairs = dict(itertools.pairwise(args))
    assert pairs["--level"] == "detailed" and pairs["--sequences"] == "1"
    assert "needs ground truth" in r.stderr
