"""pytest import paths and fixtures of the model benchmark suite (use tools/dev/check.py, or pytest tests/modelbench).

Contract tests use a temporary fake reference and a temporary config directory: the real reference is never written,
and only test_registry.py reads it (skipped when absent)."""
import os
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for p in (WS / "backend", WS / "tools" / "synth", WS / "tests" / "backend", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_helpers import SHIPPED, WATCHED, BenchEnv  # noqa: E402


@pytest.fixture
def env(tmp_path: Path) -> BenchEnv:
    reference, config = tmp_path / "reference", tmp_path / "config"
    for rel in WATCHED:
        (reference / rel).parent.mkdir(parents=True, exist_ok=True)
        (reference / rel).write_text(f"# {rel}\n", encoding="utf-8")
    config.mkdir()
    for name in ("protocol_v1.toml", "protocol_m0.toml", "models.toml"):
        shutil.copy(SHIPPED / name, config / name)
    (config / "watch.toml").write_text("files = [" + ", ".join(f'"{w}"' for w in WATCHED) + "]\n", encoding="utf-8")
    (tmp_path / "runs").mkdir()
    return BenchEnv(reference, config, tmp_path / "results", tmp_path / "runs")


def pytest_sessionfinish(session, exitstatus):
    """The shared synthetic fixture runs must be unchanged (same guard as tests/backend/conftest.py)."""
    import fixture_cache

    bad = fixture_cache.session_check()
    if bad:
        print("\n" + fixture_cache.report(bad), file=sys.stderr)
        session.exitstatus = 1
