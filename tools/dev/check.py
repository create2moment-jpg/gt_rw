"""One command for the workspace quality gate (decision 0003, step T0).

From the workspace root, inside the uv environment:

    uv run python tools/dev/check.py            # lint report + all test suites (fails if a test fails)
    uv run python tools/dev/check.py --fast     # lint report only
    uv run python tools/dev/check.py --staged   # pre-commit ratchet: no staged file may gain lint findings or type errors

The code base predates the linter and formatter, so full `ruff check` and `ruff format --check` are reported, and the
enforced part is the ratchet. A one-off cleanup and reformat is a separate, coordinated commit (decision 0003, T0).
Each test suite runs in its own pytest process because the suites import sibling helpers by bare module name.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
SUITES = ["tests/test_integrity.py", "tests/backend", "tests/capture", "tests/integration", "tests/live",
          "tests/loomy_direct", "tests/modelbench"]
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}


def run(cmd: list[str], label: str) -> bool:
    print(f"\n=== {label}: {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=WS, env=ENV).returncode == 0


def staged_python() -> list[str]:
    out = subprocess.run(["git", "-C", str(WS), "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
                         capture_output=True, text=True, check=True).stdout.split()
    return [p for p in out if p.endswith(".py")]


def _git_blob(spec: str) -> bytes | None:
    r = subprocess.run(["git", "-C", str(WS), "show", spec], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def lint_count(py: str, path: str, content: bytes) -> int:
    r = subprocess.run([py, "-m", "ruff", "check", "--output-format", "json", "--stdin-filename", path, "-"],
                       cwd=WS, input=content, capture_output=True)
    return len(json.loads(r.stdout or b"[]"))


def ratchet(py: str) -> bool:
    """Block a commit only if it ADDS lint findings to a file (new files must be clean).

    The code base predates the linter (672 findings when T0 started), so existing findings are paid down over
    time instead of blocking unrelated work.
    """
    worse = []
    for path in staged_python():
        staged = _git_blob(f":{path}")
        if staged is None:
            continue
        head = _git_blob(f"HEAD:{path}")
        now, before = lint_count(py, path, staged), (lint_count(py, path, head) if head is not None else 0)
        if now > before:
            worse.append(f"{path}: {before} -> {now}")
    if worse:
        print("ruff: this commit adds lint findings (run `ruff check <file>` to see them):")
        print("\n".join(f"  {w}" for w in worse))
    return not worse


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="lint only")
    ap.add_argument("--staged", action="store_true", help="lint only the staged Python files")
    args = ap.parse_args()
    py = sys.executable

    pyrefly = [py, "-m", "pyrefly", "check", "--summarize-errors"]
    if args.staged:
        lint_ok = ratchet(py)
        files = staged_python()
        # Only the staged files, so another session's unfinished work cannot block this commit.
        types_ok = not files or run([*pyrefly, *files], "pyrefly (staged, new errors only)")
        return 0 if lint_ok and types_ok else 1

    # Full lint is reported (the ratchet in pre-commit is the enforced part until the backlog is paid down).
    run([py, "-m", "ruff", "check", "--statistics", "."], "ruff check (report)")
    run([py, "-m", "ruff", "format", "--check", "--quiet", "."], "ruff format (report only)")
    # Types: errors recorded in tools/dev/pyrefly-baseline.json are tolerated, new ones fail.
    results: dict[str, bool] = {"pyrefly (new errors)": run(pyrefly, "pyrefly")}
    if not args.fast:
        for suite in SUITES:
            results[suite] = run([py, "-B", "-m", "pytest", "-q", suite], f"pytest {suite}")

    print("\n=== summary")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
