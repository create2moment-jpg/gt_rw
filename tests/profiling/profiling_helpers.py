"""Run a small program in a small workspace, with and without the run time profiler."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]


def python(ws: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSAFEPATH")}
    return subprocess.run([sys.executable, *args], cwd=ws, env=env, capture_output=True, text=True, timeout=120, check=False)


def profiled(ws: Path, *args: str, flags: tuple[str, ...] = ("-B",)) -> subprocess.CompletedProcess[str]:
    return python(ws, *flags, str(ws / "tools" / "profiling" / "sampler.py"), "--out", str(ws / "report"), "--", *args)


def write(ws: Path, name: str, text: str) -> str:
    (ws / "app" / name).write_text(text, encoding="utf-8", newline="\n")
    return f"app/{name}"


def change(ws: Path, find: str, put: str) -> None:
    """Another text in the profiler of this workspace: a broken one, or shorter times."""
    files = [f for f in (ws / "tools" / "profiling").glob("*.py") if find in f.read_text(encoding="utf-8")]
    assert len(files) == 1 and files[0].read_text(encoding="utf-8").count(find) == 1, find
    files[0].write_text(files[0].read_text(encoding="utf-8").replace(find, put), encoding="utf-8")


def report(ws: Path) -> tuple[str, dict]:
    return (ws / "report" / "profile.txt").read_text(encoding="utf-8"), json.loads((ws / "report" / "profile.json").read_text(encoding="utf-8"))


def without_profile_line(stderr: str) -> str:
    return "".join(x for x in stderr.splitlines(keepends=True) if not x.startswith("profile: "))
