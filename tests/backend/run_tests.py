"""Run the backend test suite: pytest when importable (pytest-style tests included), else stdlib unittest that
fails loudly on pytest-style tests it cannot run (tests/suite_runner.py).

    .venv\\Scripts\\python.exe -I -B tests\\backend\\run_tests.py [-v] [pattern]
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
import helpers  # noqa: E402,F401  (sets up sys.path for backend/ and tools/synth/)


def main() -> int:
    sys.path.append(str(HERE.parent))           # tests/suite_runner.py (appended: never shadows suite modules)
    from suite_runner import run_suite  # pyrefly: ignore  (tests/ is appended to sys.path at run time)
    return run_suite(HERE)


if __name__ == "__main__":
    sys.exit(main())
