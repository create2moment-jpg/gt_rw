"""Run the capture-adapter unit tests (stdlib only, no torch needed).

From the workspace root:  py -3.13 -I -B tests\\capture\\run_tests.py
"""
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]

if Path.cwd().resolve() != WS:
    sys.exit(f"run from the workspace root ({WS}); cwd is {Path.cwd()}")

sys.dont_write_bytecode = True
sys.path.insert(0, str(WS / "adapters" / "capture"))
sys.path.insert(0, str(HERE))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test_*.py", top_level_dir=str(HERE))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
