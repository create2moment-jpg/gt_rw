"""Shared entry point of the per-suite runners (tests/<suite>/run_tests.py).

With pytest importable (the uv environment): the suite runs under pytest in this process (``-p no:cacheprovider``,
no bytecode, the runner's sys.path, the suite's conftest.py and the pyproject options), so pytest-style tests
(module-level ``def test_...`` with fixtures such as monkeypatch / tmp_path) run as well as unittest classes.

Without pytest (``py -3.13`` stdlib-only checks): ``unittest discover``, and then the run FAILS LOUDLY when a
test_*.py file has module-level ``def test_...`` functions, because unittest cannot see them (they were silently
skipped before: 67 tests of test_hardware*.py never ran in the stdlib runs).
"""
from __future__ import annotations

import ast
import os
import sys
import unittest
from pathlib import Path


def module_level_tests(here: Path, pattern: str = "test_*.py") -> dict[str, list[str]]:
    """{file: [names]} of module-level test functions (pytest style) in the suite."""
    out: dict[str, list[str]] = {}
    for p in sorted(here.rglob(pattern)):
        if "__pycache__" in p.parts:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        names = [n.name for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]
        if names:
            out[str(p.relative_to(here))] = names
    return out


def run_suite(here: Path, argv: list[str] | None = None) -> int:
    """Run the suite in ``here``; argv: ``-v`` and an optional file pattern (default test_*.py)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.dont_write_bytecode = True
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    verbose = "-v" in argv
    pats = [a for a in argv if not a.startswith("-")]
    pattern = pats[0] if pats else "test_*.py"
    force_unittest = os.environ.get("GTWB_TEST_RUNNER", "").lower() == "unittest"
    try:
        if force_unittest:
            raise ImportError("GTWB_TEST_RUNNER=unittest")
        import pytest
    except ImportError:
        pytest = None
    if pytest is not None:
        targets = [str(p) for p in sorted(here.glob(pattern))] if pats else [str(here)]
        if not targets:
            print(f"no test files match {pattern!r} in {here}", file=sys.stderr)
            return 1
        args = ["-p", "no:cacheprovider", "-q" if not verbose else "-v", *targets]
        print(f"[suite_runner] pytest {here.name}: {' '.join(args)}", flush=True)
        return int(pytest.main(args))
    print(f"[suite_runner] pytest not importable: unittest discover in {here.name}", flush=True)
    suite = unittest.defaultTestLoader.discover(str(here), pattern=pattern, top_level_dir=str(here))
    result = unittest.TextTestRunner(verbosity=2 if verbose else 1).run(suite)
    missed = module_level_tests(here, pattern)
    if missed:
        n = sum(len(v) for v in missed.values())
        print("\n" + "!" * 100, file=sys.stderr)
        print(f"FAIL: {n} pytest-style test function(s) in {len(missed)} file(s) cannot run under unittest "
              "(install pytest: run with the uv environment, .venv python):", file=sys.stderr)
        for f, names in missed.items():
            print(f"  {f}: {len(names)} ({', '.join(names[:4])}{', ...' if len(names) > 4 else ''})", file=sys.stderr)
        print("!" * 100, file=sys.stderr)
        return 2
    return 0 if result.wasSuccessful() else 1
