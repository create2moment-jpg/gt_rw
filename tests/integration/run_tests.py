"""Run the integration-package tests (pytest when importable, else stdlib unittest; tests/suite_runner.py; stdlib only; uses git on PATH in temp folders).

From the workspace root:  py -I -B tests\\integration\\run_tests.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]

if Path.cwd().resolve() != WS:
    sys.exit(f"run from the workspace root ({WS}); cwd is {Path.cwd()}")

sys.dont_write_bytecode = True
sys.path.insert(0, str(WS / "tools" / "integration"))
sys.path.insert(0, str(HERE))


def _run() -> int:
    sys.path.append(str(HERE.parent))           # tests/suite_runner.py (appended: never shadows suite modules)
    from suite_runner import run_suite  # pyrefly: ignore  (tests/ is appended to sys.path at run time)
    return run_suite(HERE)


if __name__ == "__main__":
    sys.exit(_run())
