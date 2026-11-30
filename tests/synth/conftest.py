"""pytest import paths for this suite (the same as run_tests.py). Each suite runs in its own process:
use tests/synth/run_tests.py, or pytest tests/synth."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for p in (WS / "backend", WS / "tools" / "synth", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
