"""pytest import paths for this suite (the same as run_tests.py). Each suite runs in its own process:
use tools/dev/check.py, or pytest tests/integration."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for p in (WS / "tools" / "integration", HERE,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
