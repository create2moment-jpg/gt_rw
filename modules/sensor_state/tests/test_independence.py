"""The module stands alone: a copy of this folder alone passes its own tests, and a scan for supplier names finds none."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns("__pycache__", ".ruff_cache", ".pytest_cache", "*.pyc", "docs", "*.egg-info")
INSIDE_COPY = "SENSOR_STATE_COPY_TEST"


def _find_scanner() -> Path | None:
    for parent in ROOT.parents:
        hit = parent / "tools" / "dev" / "supplier_scan.py"
        if hit.is_file():
            return hit
    return None


def test_a_copy_of_the_folder_alone_passes_its_own_tests(tmp_path):
    if os.environ.get(INSIDE_COPY):
        pytest.skip("already running inside the copy")
    copy = tmp_path / "only_this_module"
    shutil.copytree(ROOT, copy, ignore=IGNORE)
    env = {**os.environ, INSIDE_COPY: "1"}
    env.pop("PYTHONPATH", None)
    env = {k: v for k, v in env.items() if not (k.startswith("SENSOR_STATE_") and k.endswith("_SAMPLE"))}
    done = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests"], cwd=copy,
                          env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
    assert "passed" in done.stdout


def test_the_supplier_scan_finds_nothing_in_this_module(tmp_path):
    scanner = _find_scanner()
    if scanner is None:
        pytest.skip("tools/dev/supplier_scan.py not found above this module")
    copy = tmp_path / "scan" / "sensor_state"
    shutil.copytree(ROOT, copy, ignore=IGNORE)  # docs are written by the coordinator and may name the supplier
    (copy / "trial" / "README.md").unlink()  # the kit's README must name the dataset plug-in folder it asks to copy; no code does
    done = subprocess.run([sys.executable, "-B", str(scanner), "--root", str(copy.parent), "--plain", "--json", "-"],
                          capture_output=True, text=True, timeout=120)
    report = json.loads(done.stdout[done.stdout.index("{"):])
    assert report["totals"]["hits"] == 0, [(h["path"], h["term"], h["line"]) for h in report["files"]]
