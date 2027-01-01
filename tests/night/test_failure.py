"""The words for a failed program (tools/sensor_state/failure.py). No dataset, no driver."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sensor_state"))
import failure as F  # pyrefly: ignore[missing-import]


def log(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "log.txt"
    p.write_bytes(text.encode())
    return p


def test_an_option_that_argparse_refuses_is_named(tmp_path):
    code = "import argparse,enum\nR=enum.StrEnum('RunMode',{'LONG':'long'})\np=argparse.ArgumentParser(prog='evaluate.py')\np.add_argument('--run_mode',type=R)\np.parse_args(['--run_mode','LONG'])"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    f = F.explain(log(tmp_path, "+ python evaluate.py --run_mode LONG\n" + r.stderr), r.returncode)
    assert f.text == "it did not accept its options: argument --run_mode: invalid RunMode value: 'LONG' (exit 2)" and f.known
    assert not any(x.startswith("+ ") for x in f.tail)


def test_a_missing_script_is_not_called_a_wrong_option(tmp_path):
    r = subprocess.run([sys.executable, str(tmp_path / "none.py")], capture_output=True, text=True, check=False)
    f = F.explain(log(tmp_path, r.stderr), r.returncode)
    assert "could not be opened" in f.text and "none.py" in f.text and f.known


@pytest.mark.parametrize(("code", "words"), [(-9, "memory (RAM)"), (137, "memory (RAM)"), (-11, "native library"), (-7, "/dev/shm"), (127, "not found"), (99, "exit 99")])
def test_exit_codes_in_words(tmp_path, code, words):
    f = F.explain(log(tmp_path, "loading\n"), code)
    assert words in f.text and f"exit {code}" in f.text and f.tail == ("loading",)


def test_a_python_error_is_quoted_and_an_unknown_end_shows_the_last_lines(tmp_path):
    f = F.explain(log(tmp_path, "KeyError: 'first'\n\x1b[31momegaconf.errors.ConfigKeyError: Key 'foo' is not in struct\x1b[0m\nError count 0\n"), 1)
    assert f.text == "omegaconf.errors.ConfigKeyError: Key 'foo' is not in struct (exit 1)"
    f = F.explain(log(tmp_path, "".join(f"line {i}\n\n" for i in range(40)) + " 1/9\r 5/9\r 9/9\r\n"), 1)
    assert not f.known and "names no reason" in f.text and len(f.tail) == F.TAIL_LINES and f.tail[-1].strip() == "9/9"
    assert F.explain(tmp_path / "none", 1).tail == ()


def test_what_the_driver_did_comes_before_the_exit_code(tmp_path):
    p = log(tmp_path, "KeyError: 1\n")
    assert "120 min" in F.explain(p, -15, "timeout", 7200).text and F.explain(p, -15, "stopped").text == "it was stopped"


def test_the_same_kind_of_reason_in_two_parts():
    a, b = "FileNotFoundError: /a/night_c000/x.pt (exit 1)", "FileNotFoundError: /a/night_c001/x.pt (exit 1)"
    assert F.kind(a) == F.kind(b) != F.kind("KeyError: 'x' (exit 1)")
    assert F.kind("no frame in " + "a1" * 32) == F.kind("no frame in " + "b2" * 32)


def test_logs_alone_are_counted_by_reason(tmp_path, capsys):
    paths = []
    for i, text in enumerate(["evaluate.py: error: argument --run_mode: invalid RunMode value: 'LONG'\n"] * 3 + ["fine\n"]):
        (tmp_path / str(i)).mkdir()
        paths.append(str(log(tmp_path / str(i), text)))
    assert F.main(paths) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["3 of 4 logs: it did not accept its options: argument --run_mode: invalid RunMode value: 'LONG'", "1 of 4 logs: its log names no reason"]


@pytest.mark.skipif(sys.platform == "win32", reason="a shell command of the model machine")
@pytest.mark.parametrize("named", ["part", "check"])
def test_the_debug_command_finds_the_logs_of_a_run_that_evaluated_nothing(tmp_path, named):
    ws = Path(__file__).resolve().parents[2]
    run, part = tmp_path / "runs" / "20260101_000000_63_overnight", tmp_path / "my store.night" / "chunks" / "night_c000"
    refused = "evaluate.py: error: argument --run_mode: invalid RunMode value: 'LONG'\n"
    for d in (run / "report", part):
        d.mkdir(parents=True)
    log(part, refused)
    if named == "check":
        (run / "report" / "evaluator_check.txt").write_text(refused, encoding="utf-8")
    log(run, f"10:00:00 WARNING night_c000: failed: x (exit 2). 1 of 1 recordings missing. Full log: {part}/log.txt\n" if named == "part" else "CHECK FAILED\n")
    env = {"PATH": "/usr/bin:/bin", "DEBUG_RUNS": str(tmp_path / "runs"), "DEBUG_FOLDER": "", "DEBUG_LINES": "5"}
    r = subprocess.run(["sh", "commands/debug/01_why_did_it_fail.sh", "--inner"], cwd=ws, env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 0 and "1 of 1 logs: it did not accept its options" in r.stdout, r.stdout + r.stderr


def test_an_error_the_program_logged_itself_is_the_reason(tmp_path):
    log = tmp_path / "log.txt"
    log.write_text("2027-01-01 11:24:20 loomy.dataset[12][MainThread] ERROR no frame has every stream\n2027-01-01 11:24:24 loomy.dataset[12][MainThread] INFO All workers joined\n")
    f = F.explain(log, 1)
    assert f.text == "no frame has every stream (exit 1)" and f.known
