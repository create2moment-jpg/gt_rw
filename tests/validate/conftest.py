"""pytest import paths for the GPU-validation suite (tools/validate). Runs anywhere: no torch, no GPU; the stage
machinery is exercised with fake stages / fake child runners, the analyzers on synthetic bundles.

    pytest tests/validate          (or python -m pytest tests/validate from the workspace root)
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for p in (WS / "tools" / "validate", WS / "backend", WS / "adapters" / "capture", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
