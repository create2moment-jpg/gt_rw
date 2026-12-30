"""One command for the workspace quality gate (decision 0003, step T0).

From the workspace root, inside the uv environment:

    uv run python tools/dev/check.py            # lint report + all test suites (fails if a test fails)
    uv run python tools/dev/check.py --fast     # lint report only
    uv run python tools/dev/check.py --staged   # pre-commit ratchet: no staged file may gain lint findings or type errors
    uv run python tools/dev/check.py --only-frontend   # just the browser test runner (tests/frontend/index.html)
    uv run python tools/dev/check.py --supplier-report # also print the supplier-name scan summary (never fails the gate)

The default run also runs the frontend suite in headless Chrome/Chromium/Edge when one is found (override with
--browser PATH or $GT_BROWSER); without a browser it prints "frontend suite skipped: no Chrome" and fails only with --strict.

The code base predates the linter and formatter, so full `ruff check` and `ruff format --check` are reported, and the
enforced part is the ratchet. A one-off cleanup and reformat is a separate, coordinated commit (decision 0003, T0).
Each test suite runs in its own pytest process because the suites import sibling helpers by bare module name.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
SUITES = ["tests/test_integrity.py", "tests/backend", "tests/capture", "tests/perfkit", "tests/profiling", "tests/integration", "tests/live",
          "tests/loomy_direct"]
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
ENV.pop("GTWB_WORKSPACE", None)      # check this checkout, whatever the shell points to
BROWSER_NAMES = ["chrome", "chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "msedge",
                 "microsoft-edge"]
BROWSER_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser", "/snap/bin/chromium",
]
FRONTEND_TIMEOUT_S = 240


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


def find_browser(override: str | None = None, which: Callable[[str], str | None] = shutil.which,
                 exists: Callable[[str], bool] = os.path.isfile,
                 names: Iterable[str] = BROWSER_NAMES, paths: Iterable[str] = BROWSER_PATHS) -> str | None:
    """Path of a Chromium-family browser, or None. An explicit override wins and is not second-guessed if missing.

    Non-snap locations are preferred (a snap browser cannot read a profile outside $HOME)."""
    if override:
        return override if exists(override) else None
    for name in names:
        found = which(name)
        if found and not _is_snap(found):
            return found
    for p in paths:
        if exists(p) and not _is_snap(p):
            return p
    for name in names:
        found = which(name)
        if found:
            return found
    return next((p for p in paths if exists(p)), None)


def _is_snap(path: str) -> bool:
    return path.startswith("/snap/") or "/snap/" in path.replace("\\", "/")


def parse_frontend_title(dom: str) -> tuple[bool, int, int] | None:
    """(ok, passed, total) from the runner's final document title ``PASS n/n`` / ``FAIL p/t``; None while unfinished.

    ``FAIL (load error)`` (a test module did not load) is (False, 0, 0)."""
    m = re.search(r"<title>\s*(PASS|FAIL)\s+(\d+)/(\d+)", dom)
    if not m:
        return (False, 0, 0) if re.search(r"<title>\s*FAIL \(load error\)", dom) else None
    passed, total = int(m.group(2)), int(m.group(3))
    return m.group(1) == "PASS" and passed == total and total > 0, passed, total


def frontend_outcome(browser: str | None, strict: bool, explicit: bool = False) -> bool | None:
    """None = run it; True/False = decided without running (skipped OK / skipped but failing).

    An explicitly requested browser (--browser / $GT_BROWSER) that is missing is an error, never a skip."""
    if browser:
        return None
    if explicit:
        print("FRONTEND SUITE NOT RUN: the browser given by --browser / $GT_BROWSER does not exist")
        return False
    if strict:
        print("FRONTEND SUITE NOT RUN: no Chrome/Chromium/Edge found (--strict: failing)")
        return False
    print("!!! frontend suite skipped: no Chrome (the gate is NOT green for the frontend; use --strict to fail)")
    return True


def browser_flags(profile: str, euid: int | None, platform: str) -> list[str]:
    flags = ["--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
             f"--user-data-dir={profile}"]
    if platform.startswith("linux"):
        flags.append("--disable-dev-shm-usage")   # small /dev/shm in containers
    if euid == 0:
        print("note: running as root, adding --no-sandbox to the test browser")
        flags.append("--no-sandbox")
    return flags


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _stop(proc: subprocess.Popen[bytes]) -> None:
    """Terminate, then kill; never raises (must not mask the original error)."""
    try:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    except Exception as err:
        print(f"frontend: could not stop the backend cleanly: {err}")


def _tail(path: str, n: int = 15) -> str:
    try:
        return "\n".join(Path(path).read_text("utf-8", "replace").splitlines()[-n:])
    except OSError:
        return ""


def run_frontend(browser: str, py: str) -> bool:
    """Start an ephemeral backend on a free loopback port, run the browser suite headless, always stop both."""
    port = free_port()
    scratch = tempfile.mkdtemp(prefix="gt-check-")
    profile_root = str(Path.home()) if _is_snap(browser) else scratch   # snap browsers only see $HOME
    profile = tempfile.mkdtemp(prefix="gt-check-chrome-", dir=profile_root)
    log = os.path.join(scratch, "backend.log")
    proc: subprocess.Popen[bytes] | None = None
    try:
        # --ephemeral: no job resume / cache attach / watchdog / port file; runs and sessions go to temp dirs.
        # --no-port-auto: never silently test a different server if the port got taken.
        cmd = [py, "-I", "-B", "backend/run_backend.py", "--host", "127.0.0.1", "--port", str(port), "--no-port-auto",
               "--ephemeral", "--runs-dir", os.path.join(scratch, "runs"), "--sessions-dir", os.path.join(scratch, "sessions")]
        print(f"\n=== frontend: {' '.join(cmd)}", flush=True)
        with open(log, "wb") as logf:
            proc = subprocess.Popen(cmd, cwd=WS, env=ENV, stdout=logf, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 60
        while True:
            if proc.poll() is not None:
                print(f"frontend: backend exited early (code {proc.returncode}); log tail:\n{_tail(log)}")
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                print(f"frontend: backend did not answer within 60 s; log tail:\n{_tail(log)}")
                return False
            time.sleep(0.25)
        url = f"http://127.0.0.1:{port}/tests/frontend/index.html?base=/static/"
        bcmd = [browser, *browser_flags(profile, os.geteuid() if hasattr(os, "geteuid") else None, sys.platform),
                "--virtual-time-budget=120000", "--dump-dom", url]
        try:
            r = subprocess.run(bcmd, capture_output=True, timeout=FRONTEND_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            print(f"frontend: browser timed out after {FRONTEND_TIMEOUT_S} s")
            return False
        dom = r.stdout.decode("utf-8", "replace")
        parsed = parse_frontend_title(dom)
        if parsed is None:
            at = re.search(r"<title>(.*?)</title>", dom, re.S)  # runner.js names the test it is in
            err = "\n".join(r.stderr.decode("utf-8", "replace").splitlines()[-15:])
            print(f"frontend: no PASS/FAIL title in the page (browser exit {r.returncode}); runner did not finish{f' ({at.group(1).strip()})' if at else ''}\n{err}")
            return False
        ok, passed, total = parsed
        title = re.search(r"<title>(.*?)</title>", dom, re.S)
        print(f"frontend: {'PASS' if ok else 'FAIL'} {passed}/{total}" + ("" if ok or total else f"  [{title.group(1).strip() if title else ''}]"))
        if not ok:
            for m in re.finditer(r'<div class="bad"[^>]*>(.*?)</div>', dom, re.S):
                print("  " + re.sub(r"<[^>]+>", "", m.group(1)).strip()[:300])
        return ok
    finally:
        if proc is not None:
            _stop(proc)
        shutil.rmtree(profile, ignore_errors=True)
        shutil.rmtree(scratch, ignore_errors=True)


def supplier_report() -> None:
    """Print the supplier-name scan summary. Report only: a failure to scan is printed, never fails the gate."""
    print("\n=== supplier scan (report only)", flush=True)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import supplier_scan
        finally:
            sys.path.pop(0)
        supplier_scan.run_scan(WS)
    except Exception as err:   # report must never break the gate
        print(f"supplier scan failed: {err}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="lint only")
    ap.add_argument("--staged", action="store_true", help="lint only the staged Python files")
    ap.add_argument("--frontend", action="store_true", help="also run the frontend suite (default in a full run)")
    ap.add_argument("--only-frontend", action="store_true", help="run only the frontend suite")
    ap.add_argument("--browser", default=os.environ.get("GT_BROWSER"), help="Chrome/Chromium/Edge executable")
    ap.add_argument("--strict", action="store_true", help="fail when the frontend suite cannot run (no browser)")
    ap.add_argument("--supplier-report", action="store_true",
                    help="also print the supplier denylist scan summary (report only, never fails; tools/dev/supplier_scan.py)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # test output may hold characters the Windows console encoding lacks
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    py = sys.executable
    browser = find_browser(args.browser)
    explicit = bool(args.browser)

    if args.supplier_report:
        supplier_report()

    if args.only_frontend:
        decided = frontend_outcome(browser, True, explicit)
        return 0 if decided is None and browser and run_frontend(browser, py) else 1

    pyrefly = [py, "-m", "pyrefly", "check", "--summarize-errors"]
    if args.staged:
        lint_ok = ratchet(py)
        files = staged_python()
        front_ok = True
        if args.frontend:   # only when explicitly asked: the pre-commit hook stays fast
            decided = frontend_outcome(browser, True, explicit)
            front_ok = decided if decided is not None else run_frontend(str(browser), py)
        # Only the staged files, so another session's unfinished work cannot block this commit.
        types_ok = not files or run([*pyrefly, *files], "pyrefly (staged, new errors only)")
        return 0 if lint_ok and types_ok and front_ok else 1

    # Full lint is reported (the ratchet in pre-commit is the enforced part until the backlog is paid down).
    run([py, "-m", "ruff", "check", "--statistics", "."], "ruff check (report)")
    run([py, "-m", "ruff", "format", "--check", "--quiet", "."], "ruff format (report only)")
    # Types: errors recorded in tools/dev/pyrefly-baseline.json are tolerated, new ones fail.
    results: dict[str, bool] = {"pyrefly (new errors)": run(pyrefly, "pyrefly")}
    if not args.fast:
        for suite in SUITES:
            results[suite] = run([py, "-B", "-m", "pytest", "-q", suite], f"pytest {suite}")
    if not args.staged and (args.frontend or not args.fast):
        decided = frontend_outcome(browser, args.strict, explicit)
        results["frontend (browser)"] = decided if decided is not None else run_frontend(str(browser), py)

    print("\n=== summary")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
