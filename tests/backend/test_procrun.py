"""The shared process runner (card P6.4): its rules, and who may still import ``subprocess`` (the list only shrinks)."""
from __future__ import annotations

import ast
import os
import sys

import helpers
import pytest
from gtdebug_backend import procrun

BACKEND = os.path.join(helpers.WS, "backend", "gtdebug_backend")
INTEGRATIONS = os.path.join(helpers.WS, "integrations")

# file below backend/gtdebug_backend (or integrations/...) -> why it still starts processes itself (and the card that removes it)
ALLOWED = {
    "procrun.py": "the runner itself",
    "hardware/detect.py": "the model server loads hardware/ by file path without the backend package, so it must stay self-contained",
    "hardware/live.py": "same as hardware/detect.py; only names the exception class",
    "integrations/gtwb_integ_ref/mf_bridge/runner.py": "P6.4 left as is: its isolation test pins one subprocess.Popen call and the exact argv shapes in this file",
}


def _importers() -> set[str]:
    out = set()
    for root, base in ((BACKEND, BACKEND), (INTEGRATIONS, helpers.WS)):      # names are relative to ``base``
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            for f in files:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(d, f)
                with open(p, encoding="utf-8") as fh:
                    tree = ast.parse(fh.read(), filename=p)
                for n in ast.walk(tree):
                    names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) and n.level == 0 else []
                    if any(x.split(".")[0] == "subprocess" for x in names):
                        out.add(os.path.relpath(p, base).replace(os.sep, "/"))
    return out


def test_only_the_runner_and_the_listed_files_import_subprocess():
    found = _importers()
    assert sorted(found - set(ALLOWED)) == [], "start processes through gtdebug_backend.procrun"
    present = {a for a in ALLOWED if os.path.isfile(os.path.join(helpers.WS if a.startswith("integrations/") else BACKEND, a))}
    assert sorted(present - found) == [], "these no longer import subprocess: delete their entries"


def test_run_captures_output_and_never_raises_for_a_failing_exit():
    r = procrun.run([sys.executable, "-c", "import sys; print('out'); sys.stderr.write('err'); sys.exit(3)"], timeout=30)
    assert (r.returncode, r.stdout.strip(), r.stderr.strip()) == (3, "out", "err")


def test_standard_input_is_closed():
    r = procrun.run([sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"], timeout=30)
    assert r.stdout.strip() == "''"


def test_a_timeout_is_raised():
    with pytest.raises(procrun.TimeoutExpired):
        procrun.run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)


@pytest.mark.parametrize("argv", ["echo hi", b"echo", [], [""], ["a", 1], ["a\0b"]])
def test_only_a_list_of_strings_is_a_command(argv):
    with pytest.raises(ValueError, match="non-empty list of strings"):
        procrun.run(argv, timeout=1)       # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty list of strings"):
        procrun.start(argv)                # type: ignore[arg-type]


def test_a_shell_metacharacter_is_an_argument_not_a_command():
    r = procrun.run([sys.executable, "-c", "import sys; print(sys.argv[1])", "x; echo injected"], timeout=30)
    assert r.stdout.strip() == "x; echo injected"


def test_start_returns_the_process_with_its_own_environment_and_output(tmp_path):
    out = tmp_path / "o.txt"
    with open(out, "wb") as fh:
        p = procrun.start([sys.executable, "-c", "import os; print(os.environ['PROCRUN_T'])"], env={**os.environ, "PROCRUN_T": "v"},
                          stdout=fh, stderr=procrun.STDOUT)
        assert p.wait(30) == 0
    assert out.read_text().strip() == "v"


def test_missing_program_is_an_oserror():
    with pytest.raises(OSError):
        procrun.run(["no-such-program-gtwb"], timeout=5)
