"""pytest import paths for this suite (the same as run_tests.py). Each suite runs in its own process:
use tools/dev/check.py, or pytest tests/backend."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for p in (WS / "backend", WS / "tools" / "synth", HERE,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def pytest_sessionfinish(session, exitstatus):
    """Fixture-cache guard (fixture_cache.py): the shared cached runs this session used must be unchanged (file
    list, sizes, mtimes; sha256 too with GTWB_FIXTURE_VERIFY=hash). A changed entry is deleted and fails the run."""
    import fixture_cache

    bad = fixture_cache.session_check()
    if bad:
        print("\n" + fixture_cache.report(bad), file=sys.stderr)
        session.exitstatus = 1
