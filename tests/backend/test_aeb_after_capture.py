"""AEB report after an eval capture (tools/aeb/aeb_after_capture.py, commands/25_eval_capture.sh EVAL_AEB_REPORT): the step
runs on a fake run, never fails, skips runs without detections / ego motion, never writes into the bundle, reports its cost."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

import aeb_helpers as H
import helpers
import pytest
from fixture_cache import fixture_runs

WS = helpers.WS
TOOL = os.path.join(WS, "tools", "aeb", "aeb_after_capture.py")
_spec = importlib.util.spec_from_file_location("aeb_after_capture", TOOL)
assert _spec is not None and _spec.loader is not None
AC = importlib.util.module_from_spec(_spec)
sys.modules["aeb_after_capture"] = AC
_spec.loader.exec_module(AC)


@pytest.fixture(scope="module")
def scen_dir() -> str:
    return fixture_runs({}, extra=H.build_scenarios, tag="aeb_scenarios_v1")


def tree(path):
    return sorted((os.path.relpath(os.path.join(d, f), path), os.path.getsize(os.path.join(d, f)))
                  for d, _s, fs in os.walk(path) for f in fs)


def test_report_runs_costs_seconds_and_leaves_the_bundle_untouched(scen_dir, tmp_path):
    before = tree(os.path.join(scen_dir, "aeb_known_negative_clean"))
    out = AC.run_step("aeb_known_negative_clean", {"AEB_EXPECT": "none"}, runs_dir=scen_dir, out=str(tmp_path))
    assert "AEB report (surrogate, not the production AEB)" in out and "cost " in out and " s" in out
    assert "tab AEB, run aeb_known_negative_clean" in out and "EVAL_AEB_CLIPS=1" in out
    report = next(x for x in out.splitlines() if x.strip().startswith("report: ")).split("report: ", 1)[1]
    assert os.path.isfile(report) and report.startswith(str(tmp_path))      # artifacts/aeb/..., not in the run
    assert tree(os.path.join(scen_dir, "aeb_known_negative_clean")) == before   # not one byte added to the bundle


def test_profile_and_expect_env_are_passed_like_the_57_script():
    argv = AC.report_argv("r1", {"AEB_PROFILE": "gated", "AEB_EXPECT": "none", "AEB_GT": "off", "AEB_SIDECAR": "s.csv"}, "RD", "OUT")
    assert argv == ["r1", "--runs-dir", "RD", "--out", "OUT", "--profile", "gated", "--gt", "off", "--expect", "none",
                    "--sidecar", "s.csv"]
    assert AC.report_argv("r1", {}, "RD", "OUT") == ["r1", "--runs-dir", "RD", "--out", "OUT", "--profile", "default", "--gt", "auto"]


def test_a_sensor_export_is_skipped_with_the_reason(tmp_path):
    run = tmp_path / "se"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"source": {"kind": "sensor_export"}, "sequences": []}), encoding="utf-8")
    out = AC.run_step(str(run), {}, runs_dir=str(tmp_path), out=str(tmp_path / "o"))
    assert out.startswith("AEB report: skipped, no detections") and not (tmp_path / "o").exists()


def test_a_run_without_ego_motion_is_skipped(scen_dir, tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(os.path.join(scen_dir, "aeb_known_negative_clean"), runs / "r")
    for f in (runs / "r" / "frames").rglob("*.json"):
        fr = json.loads(f.read_text(encoding="utf-8"))
        fr.pop("ego_motion", None)
        f.write_text(json.dumps(fr), encoding="utf-8")
    assert AC.run_step("r", {}, runs_dir=str(runs), out=str(tmp_path / "o")).startswith("AEB report: skipped, no ego motion")


def test_a_failing_report_never_raises_and_says_so(scen_dir, tmp_path, monkeypatch):
    boom = tmp_path / "boom.py"
    boom.write_text("import sys\nprint('RuntimeError: disk full', file=sys.stderr)\nsys.exit(2)\n", encoding="utf-8")
    monkeypatch.setattr(AC, "REPORT_SCRIPT", str(boom))
    out = AC.run_step("aeb_known_negative_clean", {}, runs_dir=scen_dir, out=str(tmp_path))
    assert out == "AEB report: failed (RuntimeError: disk full); the eval is unaffected"
    assert AC.run_step("no_such_run", {}, runs_dir=scen_dir, out=str(tmp_path)).startswith("AEB report: ")


def test_a_slow_report_is_stopped_by_the_time_limit(scen_dir, tmp_path, monkeypatch):
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    monkeypatch.setattr(AC, "REPORT_SCRIPT", str(slow))
    t0 = time.monotonic()
    out = AC.run_step("aeb_known_negative_clean", {"EVAL_AEB_TIMEOUT_S": "1"}, runs_dir=scen_dir, out=str(tmp_path))
    assert time.monotonic() - t0 < 20 and out.startswith("AEB report: stopped after the time limit of 1 s (EVAL_AEB_TIMEOUT_S)")
    assert "the eval is unaffected" in out and "57_aeb_report.sh aeb_known_negative_clean" in out


def test_entry_point_always_exits_zero(scen_dir, tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-I", "-B", TOOL, "nonexistent_run", "--runs-dir", scen_dir, "--out", str(tmp_path)],
                       capture_output=True, text=True, env=env, timeout=120, check=False)
    assert r.returncode == 0 and "AEB report:" in r.stdout and "Traceback" not in r.stderr
    r = subprocess.run([sys.executable, "-I", "-B", TOOL], capture_output=True, text=True, env=env, timeout=60, check=False)
    assert r.returncode == 0


def test_the_eval_scripts_run_the_report_after_the_capture_and_keep_the_capture_exit_code():
    with open(os.path.join(WS, "commands", "25_eval_capture.sh"), encoding="utf-8") as f:
        s = f.read()
    assert 'if capture "$@"; then _crc=0; else _crc=$?; fi' in s and s.rstrip().endswith('exit "$_crc"')
    assert s.index("aeb_after_capture.py") > s.index('if capture "$@"')                 # only after the capture
    assert '"${EVAL_AEB_REPORT-1}" = "1"' in s and "[ \"$_crc\" = 0 ]" in s              # default on; only after success
    with open(os.path.join(WS, "commands", "29_target_eval.sh"), encoding="utf-8") as f:
        t = f.read()
    assert 'EVAL_AEB_REPORT="${EVAL_AEB_REPORT-1}"' in t
