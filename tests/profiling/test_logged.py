"""RUN_PROFILER in commands/_common.sh: which profiler a command gets, and that without the switch nothing changes."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
SHELLS = [s for s in ("sh", "dash") if shutil.which(s)]
pytestmark = pytest.mark.skipif(not SHELLS, reason="needs a POSIX shell")

PYTHON = '#!/bin/sh\nfor a in "$@"; do echo "arg=<$a>"; done\necho "mode=${GTDEBUG_PROFILE:-unset}"\nif [ -n "${FAKE:-}" ]; then sh "$FAKE"; fi\nexit 4\n'


@pytest.fixture(params=SHELLS)
def root(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    ws = tmp_path / "work space"
    (ws / "commands").mkdir(parents=True)
    shutil.copy(WS / "commands" / "_common.sh", ws / "commands")
    (ws / "tools" / "validate").mkdir(parents=True)
    shutil.copy(WS / "tools" / "validate" / "run_validation.sh", ws / "tools" / "validate")
    (ws / "tools" / "validate" / "validate_gpu.py").write_text("", encoding="utf-8")
    (ws / "python3").write_text(PYTHON, encoding="utf-8", newline="\n")
    (ws / "python3").chmod(0o755)
    (ws / "shell").write_text(request.param, encoding="utf-8")
    return ws


def _run(root: Path, line: str, **extra: str) -> tuple[list[str], str, Path]:
    """(the arguments the python got, everything printed, the run folder) of a command script with this line."""
    shutil.rmtree(root / "artifacts" / "command_runs", ignore_errors=True)   # two runs in one second would share a folder
    (root / "commands" / "77_test.sh").write_text(f'. "$(dirname "$0")/_common.sh"\nGTVAL_PYTHON="$WS/python3"; export GTVAL_PYTHON\n{line} || exit $?\n', encoding="utf-8", newline="\n")
    drop = ("GTVAL_", "GTWB_", "GTDEBUG_", "RUN_", "PROFILER_", "CAPTURE_", "COMMAND_RUNS_ROOT")
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    r = subprocess.run([(root / "shell").read_text(encoding="utf-8"), "commands/77_test.sh"], cwd=root, capture_output=True, text=True, timeout=120, check=False,
                       env={**env, "HEARTBEAT_S": "0", "GTDEBUG_REFERENCE_PATH": "/none", **extra})
    assert r.returncode == 4, r.stdout + r.stderr   # the exit code of the program, profiled or not
    run, = (root / "artifacts" / "command_runs").glob("*_77_test")
    return [x.split("<", 1)[1][:-1] for x in r.stdout.splitlines() if "arg=<" in x], r.stdout, run


SCRIPT = 'logged "$GTVAL_PYTHON" -I -B -X utf8 "$WS/tools/my tool.py" "two words" "" "-m" \'$x "q" *\''


@pytest.mark.parametrize("value", [None, "", "0"])
def test_without_the_switch_nothing_changes(root: Path, value: str | None) -> None:
    args, out, run = _run(root, SCRIPT, **({} if value is None else {"RUN_PROFILER": value}))
    assert args[:4] == ["-I", "-B", "-X", "utf8"] and args[4].endswith("/work space/tools/my tool.py")
    assert args[5:] == ["two words", "", "-m", '$x "q" *']
    assert "profiler" not in out and not (run / "report").exists()


def test_a_script_runs_behind_the_sampler_with_its_flags_and_arguments(root: Path) -> None:
    plain, _, before = _run(root, SCRIPT)
    readable = (before / "command.txt").read_text(encoding="utf-8")
    args, out, run = _run(root, SCRIPT, RUN_PROFILER="1")
    assert args[:4] == plain[:4] and args[4].endswith("/work space/tools/profiling/sampler.py")
    assert args[5] == "--out" and args[6].endswith(f"/{run.name}/report") and args[7] == "--"
    assert args[8:] == plain[4:]
    assert out.count("run time profiler: looks at the running program") == 1
    assert (run / "command.txt").read_text(encoding="utf-8") == readable   # what was asked for, not how it is measured


def test_a_module_runs_behind_the_sampler(root: Path) -> None:
    args, _, _ = _run(root, 'logged "$GTVAL_PYTHON" -B -m some.module metrics --by "a b"', RUN_PROFILER="1")
    assert args[0] == "-B" and args[1].endswith("sampler.py") and args[4:] == ["--", "-m", "some.module", "metrics", "--by", "a b"]


@pytest.mark.parametrize(("line", "says"), [
    ('PROFILER_OWN="the program\'s own"\nlogged "$GTVAL_PYTHON" -B x.py', "run time profiler: the program's own"),
    ('logged sh "$WS/python3" x.py', "run time profiler: none, this is not a Python program"),
    ('logged "$GTVAL_PYTHON" -B -c "print(1)" x.py', "run time profiler: none, "),
    ('logged "$GTVAL_PYTHON" -B', "run time profiler: none, ")])
def test_not_wrapped(root: Path, line: str, says: str) -> None:
    args, out, _ = _run(root, line, RUN_PROFILER="1")
    assert says in out and not any("sampler.py" in a for a in args)


def test_a_capture_measures_itself_and_its_report_is_in_the_run_folder(root: Path) -> None:
    fake = root / "fake.sh"
    fake.write_text('sleep 1\nmkdir -p "$BUNDLE_DIR/profile"\necho new > "$BUNDLE_DIR/profile/report.html"\n', encoding="utf-8", newline="\n")
    old = root / "artifacts" / "runs" / "r 1" / "profile"
    old.mkdir(parents=True)
    (old / "report.md").write_text("of an earlier run", encoding="utf-8")
    line = 'capture --run_id "r 1" --level full'
    args, out, run = _run(root, line, RUN_PROFILER="1", FAKE=fake.as_posix())
    assert "mode=L0" in out and args[:3] == ["-B", "-m", "gtdebug_capture.run_capture"]
    assert [p.name for p in (run / "report").iterdir()] == ["report.html"]   # never the report of an earlier run
    args, out, run = _run(root, line, FAKE=fake.as_posix())
    assert "mode=unset" in out and "profiler" not in out and not (run / "report").exists()


@pytest.mark.parametrize(("line", "extra", "mode", "says", "sampler"), [
    ("capture --run_id a --profile off", {}, "unset", "none, the profile of the capture is set to off", False),
    ("capture --run_id a", {"GTDEBUG_PROFILE": "off"}, "off", "none, the profile of the capture is set to off", False),
    ("capture --run_id a", {"GTDEBUG_PROFILE": "L1"}, "L1", "the capture's own", False),
    ("capture --run_id a", {"CAPTURE_PARALLEL": "2"}, "L0", "the capture's own", False),
    ("capture --run_id a --no-model", {}, "unset", "looks at the running program", True)])
def test_a_chosen_profile_wins_and_an_export_gets_the_sampler(root: Path, line: str, extra: dict[str, str], mode: str, says: str, sampler: bool) -> None:
    args, out, _ = _run(root, line, RUN_PROFILER="1", **extra)
    assert f"mode={mode}" in out and f"run time profiler: {says}" in out and any("sampler.py" in a for a in args) == sampler


def test_the_validator_runs_behind_the_sampler_but_not_a_dry_run(root: Path) -> None:
    plain, _, _ = _run(root, 'run_validation --stages S0 --x "a b"')
    args, out, run = _run(root, 'run_validation --stages S0 --x "a b"', RUN_PROFILER="1")
    assert args[1].endswith("tools/profiling/sampler.py") and args[3].endswith(f"/{run.name}/report") and "looks at the running program" in out
    assert [a for a in args[5:] if "/report" not in a] == [a for a in plain[1:] if "/report" not in a]
    args, out, _ = _run(root, "run_validation --dry-run", RUN_PROFILER="1")
    assert args[1].endswith("validate_gpu.py") and "none, nothing is measured in a dry run" in out


@pytest.mark.parametrize("switch", ["", "1"])
def test_a_plain_logged_call_keeps_the_exit_code(root: Path, switch: str) -> None:
    (root / "commands" / "79_plain.sh").write_text('. "$(dirname "$0")/_common.sh"\nlogged sh -c "echo said; exit 7"\necho not reached\n', encoding="utf-8", newline="\n")
    r = subprocess.run([(root / "shell").read_text(encoding="utf-8"), "commands/79_plain.sh"], cwd=root, capture_output=True, text=True, timeout=60,
                       check=False, env={**os.environ, "HEARTBEAT_S": "0", "RUN_PROFILER": switch, "COMMAND_RUNS_ROOT": (root / "runs").as_posix()})
    assert r.returncode == 7 and " said" in r.stdout and "finished: exit 7" in r.stdout and "not reached" not in r.stdout
    assert next((root / "runs").glob("*_79_plain/exit_code")).read_text(encoding="utf-8").strip() == "7"


@pytest.mark.skipif(os.name != "posix", reason="needs process groups")
def test_a_run_stopped_with_ctrl_c_has_its_report(root: Path) -> None:
    shutil.copytree(WS / "tools" / "profiling", root / "tools" / "profiling", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "slow.py").write_text("import time\nprint('started', flush=True)\ntime.sleep(60)\n", encoding="utf-8")
    (root / "commands" / "78_stop.sh").write_text('. "$(dirname "$0")/_common.sh"\nlogged "$GTVAL_PYTHON" -I -B "$WS/slow.py"\n', encoding="utf-8")
    env = {**os.environ, "RUN_PROFILER": "1", "GTVAL_PYTHON": sys.executable, "HEARTBEAT_S": "0", "COMMAND_RUNS_ROOT": str(root / "runs")}
    p = subprocess.Popen([(root / "shell").read_text(encoding="utf-8"), "commands/78_stop.sh"], cwd=root, env=env, stdout=subprocess.PIPE, text=True,
                         start_new_session=True, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    assert p.stdout is not None
    assert any("started" in line for line in p.stdout)
    time.sleep(2.5)   # a shorter run is "too short to say"
    os.killpg(p.pid, signal.SIGINT)  # pyrefly: ignore[missing-attribute]
    p.communicate(timeout=30)
    assert p.returncode == 130
    text = next((root / "runs").glob("*_78_stop/report/profile.txt")).read_text(encoding="utf-8")
    assert text.startswith("Most time: waiting for a pause (sleep) (time.sleep called from slow.py:(top level))") and "ended after" in text
