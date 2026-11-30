"""Run the synthetic-generator scale tests (profiles, determinism, sizes, numpy/stdlib equivalence, compare script).

From the workspace root:  .venv\\Scripts\\python.exe -I -B tests\\synth\\run_tests.py
(numpy is needed for everything but the profile and legacy tests; those that need it skip without it.)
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
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for p in (WS / "backend", WS / "tools" / "synth", HERE):
    sys.path.insert(0, str(p))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test_*.py", top_level_dir=str(HERE))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
