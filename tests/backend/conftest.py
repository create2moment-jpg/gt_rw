"""pytest import paths for this suite (the same as run_tests.py). Each suite runs in its own process:
use tools/dev/check.py, or pytest tests/backend."""
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.pop("GTWB_WORKSPACE", None)      # the tests are about this checkout
for p in (WS / "backend", WS / "integrations", WS / "tools" / "synth", HERE,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _no_local_plugins() -> None:
    """The tests see the built-in plugins only, whatever a developer has in <workspace>/plugins."""
    from gtdebug_backend.plugins import loader

    loader.LOCAL_DIR = HERE / "no_local_plugins"


_no_local_plugins()


@pytest.fixture
def clean_ext():
    """A fresh plugin registry for one test, so a simulated failure never leaks into another."""
    from gtdebug_backend import plugins

    prev = plugins.set_registry(None)
    yield
    plugins.set_registry(prev)


def pytest_sessionfinish(session, exitstatus):
    """Fixture-cache guard (fixture_cache.py): the shared cached runs this session used must be unchanged (file
    list, sizes, mtimes; sha256 too with GTWB_FIXTURE_VERIFY=hash). A changed entry is deleted and fails the run."""
    import fixture_cache

    bad = fixture_cache.session_check()
    if bad:
        print("\n" + fixture_cache.report(bad), file=sys.stderr)
        session.exitstatus = 1
