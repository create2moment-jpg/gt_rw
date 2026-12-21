"""A small line counter (sys.settrace) for the golden capture runs: which lines of run_capture.py and hooks.py ran.

Only used with ``golden_capture.py --coverage``; the tests do not trace. ``summarise`` merges the per-scenario files and
counts, per function range, the executable lines (from the compiled code) against the lines that ran.
"""

from __future__ import annotations

import atexit
import json
import sys
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

WATCHED = ("gtdebug_capture/run_capture.py", "gtdebug_capture/hooks.py")
_LINES: dict[str, set[int]] = {}


def _tracer(frame: FrameType, event: str, arg: Any) -> Any:
    path = frame.f_code.co_filename.replace("\\", "/")
    for w in WATCHED:
        if path.endswith(w):
            _LINES.setdefault(w, set()).add(frame.f_lineno)
            return _local
    return None


def _local(frame: FrameType, event: str, arg: Any) -> Any:
    if event == "line":
        key = next(w for w in WATCHED if frame.f_code.co_filename.replace("\\", "/").endswith(w))
        _LINES[key].add(frame.f_lineno)
    return _local


def start(out_file: str) -> None:
    sys.settrace(_tracer)
    atexit.register(
        lambda: Path(out_file).write_text(json.dumps({k: sorted(v) for k, v in _LINES.items()}), encoding="utf-8")
    )


def executable_lines(source: str, lo: int, hi: int) -> set[int]:
    """Lines in [lo, hi] that hold code (from the compiled module, nested functions included)."""
    out: set[int] = set()

    def walk(code: CodeType) -> None:
        out.update(ln for _, _, ln in code.co_lines() if ln is not None)
        for c in code.co_consts:
            if isinstance(c, CodeType):
                walk(c)

    walk(compile(source, "<src>", "exec"))
    return {n for n in out if lo <= n <= hi}


def summarise(files: list[Path], capture_dir: Path) -> dict[str, dict[str, int]]:
    """{region: {lines, ran}} for run_capture.main (lines 1778-2370 of the current file) and hooks.py as a whole."""
    ran: dict[str, set[int]] = {}
    for f in files:
        for k, v in json.loads(f.read_text(encoding="utf-8")).items():
            ran.setdefault(k, set()).update(v)
    out: dict[str, dict[str, int]] = {}
    for key, (lo, hi), label in (
        ("gtdebug_capture/run_capture.py", _main_range(capture_dir), "run_capture.main"),
        ("gtdebug_capture/hooks.py", (1, 10**9), "hooks.py"),
    ):
        src = (capture_dir / "gtdebug_capture" / Path(key).name).read_text(encoding="utf-8")
        ex = executable_lines(src, lo, hi)
        out[label] = {"lines": len(ex), "ran": len(ex & ran.get(key, set()))}
    return out


def _main_range(capture_dir: Path) -> tuple[int, int]:
    """First and last line of ``def main`` in run_capture.py (found by parsing, so it follows edits)."""
    import ast

    tree = ast.parse((capture_dir / "gtdebug_capture" / "run_capture.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    return node.lineno, node.end_lineno or node.lineno
