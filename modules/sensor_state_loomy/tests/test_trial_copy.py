"""The trial kit is a copy of two folders: they are copied into an empty folder and the trial runs there, from another working
folder, with only those two folders on the path, on a SYNTHETIC Loomy-layout dataset and SYNTHETIC predictions. The report must
hold no recording name, key, folder or file name, and the dataset must not change."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from synthetic_dataset import write_dataset

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT.parent / "sensor_state"
IGNORE = shutil.ignore_patterns("__pycache__", ".ruff_cache", ".pytest_cache", "*.pyc", "docs", "*.egg-info", "tests")
INSIDE_COPY = "SENSOR_STATE_COPY_TEST"
pytestmark = [pytest.mark.skipif(not (CORE / "trial").is_dir(), reason="the sensor_state folder is not next to this package"),
              pytest.mark.skipif(bool(os.environ.get(INSIDE_COPY)), reason="already running inside a copy")]


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode() + p.read_bytes())
    return h.hexdigest()


@pytest.fixture()
def short(tmp_path_factory):
    """A short base folder: the dataset's table folders have 64-character names, and Windows stops at 260 characters."""
    base = Path(tempfile.mkdtemp(prefix="sst"))
    yield base
    shutil.rmtree(base, ignore_errors=True)


@pytest.fixture()
def kit(short: Path):
    kit_dir = short / "kit"
    kit_dir.mkdir()
    shutil.copytree(CORE, kit_dir / "sensor_state", ignore=IGNORE)
    shutil.copytree(ROOT, kit_dir / "sensor_state_loomy", ignore=IGNORE)
    data = short / "some_dataset_folder"
    keys = write_dataset(data, recordings=3, frames=8)
    elsewhere = short / "elsewhere"
    elsewhere.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", INSIDE_COPY)}
    return {"kit": kit_dir, "data": data, "keys": keys, "cwd": elsewhere, "env": env}


def assert_clean(report: str, k: dict, base: Path) -> None:
    assert not re.search(r"(?<![0-9A-Za-z.])(?=[0-9a-f]*[a-f])[0-9a-f]{12,}", report)  # no key
    for needle in (*k["keys"], str(base), base.name, "some_dataset_folder", "kit", "elsewhere", "synthetic-recording"):
        assert needle not in report, needle
    assert "\\\\" not in report and ":/" not in report


def test_the_copied_kit_runs_the_trial_alone_and_the_report_holds_no_names_or_paths(kit, short: Path):
    before = tree_hash(kit["data"])
    work = kit["cwd"] / "work"
    argv = [sys.executable, "-B", "-m", "sensor_state", "trial", "--plugin", "sensor_state_loomy", "--reader", "loomy", "--profile", "loomy",
            "--data", str(kit["data"]), "--work", str(work), "-n", "2", "--prediction-reader", "synthetic", "--predictions", "@store"]
    env = {**kit["env"], "PYTHONPATH": os.pathsep.join(str(kit["kit"] / n / "src") for n in ("sensor_state", "sensor_state_loomy"))}
    done = subprocess.run(argv, cwd=kit["cwd"], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]
    report = (work / "report.txt").read_text(encoding="utf-8")
    assert "VERDICT: everything ran" in report and "SYNTHETIC predictions" in report and "METRICS" in report
    assert re.search(r"sensor_state 0\.\d+\.\d+ content [0-9a-f]{10}", report) and "sensor_state_loomy" in report  # the version it ran with
    assert_clean(report + (work / "report.json").read_text(encoding="utf-8") + done.stdout, kit, short)
    assert tree_hash(kit["data"]) == before  # the dataset is read only
    assert not (kit["kit"] / "sensor_state" / "src" / "sensor_state" / "__pycache__").exists()  # -B: the copy is not changed either
    # a second call continues: nothing is done again
    again = subprocess.run(argv, cwd=kit["cwd"], env=env, capture_output=True, text=True, timeout=600)
    assert again.returncode == 0 and (work / "report.txt").read_text(encoding="utf-8").count("done") >= 5
    state = json.loads((work / "state.json").read_text(encoding="utf-8"))
    assert all(state[s]["status"] == "done" for s in ("doctor", "build", "validate", "run", "metrics"))


@pytest.mark.skipif(shutil.which("sh") is None, reason="no POSIX sh")
def test_the_one_script_does_the_same(kit, short: Path):
    work = kit["cwd"] / "w2"
    env = {**kit["env"], "PYTHON": sys.executable, "TRIAL_N": "2", "TRIAL_PREDICTIONS": "@store"}
    sh = shutil.which("sh")
    assert sh is not None
    done = subprocess.run([sh, str(kit["kit"] / "sensor_state" / "trial" / "run_trial.sh"), str(kit["data"]), str(work), "--prediction-reader", "synthetic"],
                          cwd=kit["cwd"], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]
    report = (work / "report.txt").read_text(encoding="utf-8")
    assert "VERDICT: everything ran" in report
    assert_clean(report, kit, short)


def test_a_dataset_that_cannot_be_read_gives_a_report_that_says_so_without_the_path(kit, short: Path):
    work = kit["cwd"] / "w3"
    secret = kit["cwd"] / "no_such_folder_with_a_name"
    env = {**kit["env"], "PYTHONPATH": os.pathsep.join(str(kit["kit"] / n / "src") for n in ("sensor_state", "sensor_state_loomy"))}
    done = subprocess.run([sys.executable, "-B", "-m", "sensor_state", "trial", "--plugin", "sensor_state_loomy", "--reader", "loomy", "--profile", "loomy",
                           "--data", str(secret), "--work", str(work)], cwd=kit["cwd"], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode != 0
    report = (work / "report.txt").read_text(encoding="utf-8")
    assert "stopped or with problems" in report and "no_such_folder_with_a_name" not in report and str(short) not in report
