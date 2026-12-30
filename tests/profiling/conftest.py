"""pytest import paths and the workspace of this suite. Each suite runs in its own process: use tools/dev/check.py, or pytest tests/profiling."""
import os
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    """A small workspace with the profiler in it: only code of the workspace counts as ours."""
    root = tmp_path / "work space"
    shutil.copytree(HERE.parents[1] / "tools" / "profiling", root / "tools" / "profiling", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "app").mkdir()
    return root
