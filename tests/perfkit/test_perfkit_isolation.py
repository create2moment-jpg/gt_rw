"""perfkit is a leaf: standard library and itself only (AST check, no import of the capture, backend, torch)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2] / "adapters" / "perfkit" / "perfkit"


def test_perfkit_imports_only_the_stdlib_and_itself():
    std = set(sys.stdlib_module_names)
    for f in sorted(PKG.glob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name.split(".")[0] for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0:
                mods = [(n.module or "").split(".")[0]]
            for m in mods:
                assert m in std or m == "perfkit", f"{f.name}: imports {m}"


def test_the_bench_modules_are_part_of_the_checked_package():
    names = {f.name for f in PKG.glob("*.py")}
    assert {"bench.py", "bench_render.py"} <= names      # scanned by the test above: stdlib + perfkit only
