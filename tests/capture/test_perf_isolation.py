"""Isolation of the capture perf package (AST) and consistency of run_capture's stage names with perfkit."""
from __future__ import annotations

import ast
from pathlib import Path

from perfkit.actions import PHASE_ACTIONS, STAGE_ACTIONS
from perfkit.classify import GROUPS

CAP = Path(__file__).resolve().parents[2] / "adapters" / "capture" / "gtdebug_capture"
FORBIDDEN = ("xtorch", "xtorch_common", "xtorch_usecases", "xtorch_extensions", "xcontract", "xusecases", "gtdebug_backend",
             "loomy", "evil")


def _imports(path: Path):
    """(module, inside_function) for every import; ``from . import perf`` yields ``.perf`` (module + imported name)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parents[ch] = node
    for n in ast.walk(tree):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            base = ("." * n.level) + (n.module or "")
            mods = [base + a.name if base.endswith(".") or not base else base + "." + a.name for a in n.names]
        for m in mods:
            inside_fn = False
            cur = n
            while cur in parents:
                cur = parents[cur]
                inside_fn |= isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef))
            yield m, inside_fn


def _is_perf_package(m: str) -> bool:
    parts = [p for p in m.split(".") if p]
    return parts[:1] == ["perf"] or parts[:2] == ["gtdebug_capture", "perf"]


def test_perf_package_imports_no_model_or_backend_code_and_torch_only_inside_functions():
    files = sorted((CAP / "perf").glob("*.py"))
    assert files
    for f in files:
        for m, in_fn in _imports(f):
            root = m.lstrip(".").split(".")[0]
            assert root not in FORBIDDEN, f"{f.name} imports {m}"
            if root == "torch":
                assert in_fn, f"{f.name}: torch must be imported inside a function"


def test_perf_gate_is_stdlib_and_only_lazily_reaches_into_perf():
    for m, in_fn in _imports(CAP / "perf_gate.py"):
        root = m.lstrip(".").split(".")[0]
        assert root not in FORBIDDEN and root != "torch" and root != "perfkit"
        if m.startswith(".perf"):
            assert in_fn, "perf_gate may import the perf package only inside make_profiler"


def test_only_perf_gate_and_function_level_imports_know_the_perf_package():
    for f in CAP.glob("*.py"):
        if f.name == "perf_gate.py":
            continue
        for m, in_fn in _imports(f):
            if _is_perf_package(m):
                assert f.name == "run_parallel.py" and in_fn, f"{f.name}: imports {m} (only inside a function of run_parallel)"


def test_the_import_scan_sees_from_dot_import_perf(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("from . import perf\nfrom . import perf_gate\nfrom .perf.merged import build_merged\n", encoding="utf-8")
    found = {m: _is_perf_package(m) for m, _ in _imports(f)}
    assert found == {".perf": True, ".perf_gate": False, ".perf.merged.build_merged": True}


def _names(call_attr: str, *files: str) -> set[str]:
    out: set[str] = set()
    for fn in files:
        for n in ast.walk(ast.parse((CAP / fn).read_text(encoding="utf-8"))):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == call_attr
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "prof"
                    and n.args and isinstance(n.args[0], ast.Constant)):
                out.add(str(n.args[0].value))
    return out


def test_every_stage_and_phase_run_capture_marks_is_known_to_perfkit():
    marks = _names("mark", "run_capture.py")
    assert marks >= {"transfer", "forward", "decode", "extract", "frame_record", "explain", "cameras", "sink",
                     "manifest_flush"}
    grouped = {s for g in GROUPS.values() for s in g} | {"other"}
    assert marks <= set(STAGE_ACTIONS) and marks <= grouped
    phases = _names("lap", "run_capture.py") | _names("phase", "run_capture.py", "scene_source.py")
    assert phases <= set(PHASE_ACTIONS), phases - set(PHASE_ACTIONS)
    assert {"dm_setup", "data_module_create", "checkpoint_hash"} <= phases


def test_run_capture_counts_the_discard_reasons():
    keys = _names("count", "run_capture.py")
    assert "frames.read" in keys and any(k.startswith("frames.discarded.") for k in keys)


def test_the_report_is_built_after_the_teardown_in_the_finally_path():
    src = (CAP / "run_capture.py").read_text(encoding="utf-8")
    fin = src.index('c["writer"].finalize("failed" if failed else "finished")')
    assert src.index('prof.lap_start()') < fin < src.index('prof.lap("teardown")') < src.index("prof.finish(failed)")
    assert src.count("prof.finish(") == 1
