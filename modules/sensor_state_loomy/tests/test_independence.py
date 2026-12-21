"""The plug-in with the core next to it, copied alone, passes its own tests; the core never imports the plug-in."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT.parent / "sensor_state"
IGNORE = shutil.ignore_patterns("__pycache__", ".ruff_cache", ".pytest_cache", "*.pyc", "docs", "*.egg-info")
INSIDE_COPY = "SENSOR_STATE_COPY_TEST"


@pytest.mark.skipif(not CORE.is_dir(), reason="the sensor_state folder is not next to this package")
def test_a_copy_of_both_folders_passes_the_plugin_tests(tmp_path):
    if os.environ.get(INSIDE_COPY):
        pytest.skip("already running inside the copy")
    shutil.copytree(CORE, tmp_path / CORE.name, ignore=IGNORE)
    shutil.copytree(ROOT, tmp_path / ROOT.name, ignore=IGNORE)
    env = {**os.environ, INSIDE_COPY: "1"}
    env.pop("PYTHONPATH", None)
    done = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"],
                          cwd=tmp_path / ROOT.name, env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
    assert "passed" in done.stdout


def test_the_core_package_does_not_contain_the_plugin():
    names = {p.name for p in (CORE / "src").iterdir()}
    assert names == {"sensor_state"}
