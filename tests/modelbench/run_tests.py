"""Run the model benchmark test suite (pytest; see tests/suite_runner.py).

    .venv/bin/python -I -B tests/modelbench/run_tests.py [-v] [pattern]
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    sys.path.append(str(HERE.parent))           # tests/suite_runner.py (appended: never shadows suite modules)
    from suite_runner import run_suite  # pyrefly: ignore  (tests/ is appended to sys.path at run time)
    return run_suite(HERE)


if __name__ == "__main__":
    sys.exit(main())
