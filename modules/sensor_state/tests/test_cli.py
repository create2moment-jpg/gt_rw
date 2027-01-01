"""Command line contract: JSON envelope, exit codes, same results as the Python functions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import sensor_state
from sensor_state import app, cli

SRC = str(Path(__file__).resolve().parents[1] / "src")


def run(capsys, *args: str) -> tuple[int, dict, str]:
    code = cli.main(list(args))
    c = capsys.readouterr()
    return code, (json.loads(c.out) if "--json" in args and c.out.strip() else {}), c.err


def test_envelope_and_exit_codes(capsys, tmp_path):
    out = str(tmp_path / "s")
    code, env, _ = run(capsys, "build", "--reader", "synthetic", "--data", "basic", "--out", out, "--json")
    assert code == 0 and set(env) == {"tool", "version", "contract_version", "command", "ok", "exit_code", "result", "problems"}
    assert env["tool"] == "sensor_state" and env["command"] == "build" and env["ok"] is True and env["contract_version"] == sensor_state.CONTRACT_VERSION
    code, env, _ = run(capsys, "build", "--reader", "synthetic", "--data", "basic", "--out", out, "--json")
    assert env["result"]["status"] == "nothing_to_do"
    code, env, _ = run(capsys, "build", "--reader", "synthetic", "--data", "basic", "--out", out, "--dry-run", "--json")
    assert code == 0 and env["result"]["status"] == "dry_run"
    code, env, err = run(capsys, "build", "--reader", "synthetic", "--data", "nope", "--out", out + "2", "--json")
    assert code == 2 and env["ok"] is False and env["problems"][0]["code"] == "USAGE" and "nope" in err
    assert run(capsys, "build", "--json")[0] == 2  # missing --out: argparse, exit 2
    assert run(capsys, "build", "--reader", "synthetic", "--data", "basic", "--out", out, "--set", "x", "--json")[0] == 2


def test_commands_match_python_functions(capsys, tmp_path):
    out = str(tmp_path / "s")
    sensor_state.build(out=out, reader="synthetic", data="basic")
    _, env, _ = run(capsys, "validate", "--store", out, "--json")
    assert env["result"] == sensor_state.validate(store=out).result
    _, env, _ = run(capsys, "schema", "--table", "object_lidar", "--json")
    assert env["result"] == sensor_state.schema(table="object_lidar").result
    code, env, _ = run(capsys, "list", "--store", out, "--json")
    assert code == 0 and env["result"]["store"]["tables"]["object"]["rows"] == 8
    assert env["result"]["store"]["tables"]["object_motion"]["not_computed_columns"] == []
    assert {"synthetic"} <= set(env["result"]["readers"])
    assert run(capsys, "schema", "--table", "objct", "--json")[0] == 2
    assert run(capsys, "validate", "--store", str(tmp_path / "missing"), "--json")[0] == 2


def test_doctor_and_config_commands(capsys):
    code, env, _ = run(capsys, "doctor", "--json")
    assert code == 0 and {c["check"] for c in env["result"]["checks"]} >= {"python", "numpy", "pyarrow", "duckdb", "readers"}
    code, env, _ = run(capsys, "config", "--profile", "gt", "--set", "link.max_offset_ms=20", "--json")
    assert code == 0 and env["result"]["values"]["link"]["max_offset_ms"] == 20.0
    code, env, _ = run(capsys, "doctor", "--reader", "synthetic", "--data", "nope", "--json")
    assert code == 1 and env["problems"][0]["code"] == "CHECK_FAILED"


def test_progress_is_one_json_line_per_recording_on_stderr(capsys, tmp_path):
    _, _, err = run(capsys, "build", "--reader", "synthetic", "--data", "basic", "--out", str(tmp_path / "s"), "--progress")
    lines = [json.loads(x) for x in err.splitlines() if x.startswith("{")]
    assert [e["index"] for e in lines] == [1, 2] and all(e["event"] == "recording" for e in lines)


def test_python_m_entry_point(tmp_path):
    p = subprocess.run([sys.executable, "-B", "-m", "sensor_state", "schema", "--json"], capture_output=True, text=True,
                       env={"PYTHONPATH": SRC, "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}, check=False)
    assert p.returncode == 0 and json.loads(p.stdout)["command"] == "schema"


def test_list_describes_the_store_beside_its_older_keys_and_writes_a_readme_only_when_asked(capsys, tmp_path):
    out = str(tmp_path / "s")
    sensor_state.build(out=out, reader="synthetic", data="basic")
    code, env, _ = run(capsys, "list", "--store", out, "--json")
    r = env["result"]
    assert code == 0 and {"readers", "fact_groups", "profiles", "dataset_versions", "store"} <= set(r) and "readme" not in r
    assert r["contents"]["scene_facts"][0]["id"] == r["store"]["dataset_version"] and not (tmp_path / "s" / "README.txt").exists()
    code, env, _ = run(capsys, "list", "--store", out, "--readme", "--item", r["store"]["dataset_version"][:8], "--json")
    assert code == 0 and env["result"]["readme"] == "written" and env["result"]["item"]["kind"] == "scene facts"
    assert cli.main(["list", "--store", out]) == 0
    assert (tmp_path / "s" / "README.txt").read_text(encoding="utf-8").rstrip() in capsys.readouterr().out.replace("\r\n", "\n")
    assert run(capsys, "list", "--readme", "--json")[0] == 2 and run(capsys, "list", "--store", out, "--item", "nope", "--json")[0] == 2


def test_what_a_library_prints_never_gets_into_the_answer(tmp_path):
    """DuckDB drew its progress bar in front of the JSON when the computer was busy: the page then said "no readable answer"."""
    code = ("import os, sys; from sensor_state import cli, app\n"
            "real = app.capabilities\n"
            "def noisy(*a, **k):\n    os.write(1, b'50% ####'); print('python too'); return real(*a, **k)\n"
            "app.capabilities = noisy\n"
            "sys.exit(cli.main(['capabilities', '--json']))")
    run = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, cwd=tmp_path, timeout=120,
                         env={**os.environ, "PYTHONPATH": str(Path(app.__file__).parents[1])}, check=False)
    assert run.returncode == 0 and json.loads(run.stdout)["command"] == "capabilities"
    assert "####" in run.stderr and "python too" in run.stderr
