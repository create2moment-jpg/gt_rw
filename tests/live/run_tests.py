"""Run the live what-if adapter tests (adapters/live; stdlib only, no torch: fakes stand in for the model).

From the workspace root:  py -3.13 -I -B tests\\live\\run_tests.py
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]

if Path.cwd().resolve() != WS:
    sys.exit(f"run from the workspace root ({WS}); cwd is {Path.cwd()}")

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(WS / "adapters" / "capture"))
sys.path.insert(0, str(WS / "adapters" / "live"))
sys.path.insert(0, str(HERE))


def _run() -> int:
    sys.path.append(str(HERE.parent))           # tests/suite_runner.py (appended: never shadows suite modules)
    from suite_runner import run_suite  # pyrefly: ignore  (tests/ is appended to sys.path at run time)
    return run_suite(HERE)


if __name__ == "__main__":
    sys.exit(_run())
