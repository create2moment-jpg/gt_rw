"""Import rules (module independence, layers) and no machine paths, checked by reading the source."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "sensor_state"
ALLOWED_THIRD_PARTY = {"numpy", "pyarrow", "duckdb"}
STDLIB = set(sys.stdlib_module_names)
CORE_FORBIDDEN = {"os", "pathlib", "io", "shutil", "pyarrow", "duckdb", "tomllib", "subprocess", "socket", "urllib",
                  "tempfile", "glob"}

# layer -> layers it may import (dependency direction: cli -> app -> {readers, facts, store, config} -> core/ports)
RULES = {
    "core": {"core", "ports"},
    "ports": {"core"},
    "facts": {"core", "facts"},  # no ports, no store: a fact sees only its context
    "readers": {"core", "readers"},
    "store": {"core", "ports", "store"},
    "config": {"core", "config"},
    "sets": {"core", "store", "sets"},  # sensor sets: values, files in the store, the run-to-set catalog entry; no facts, no runs
    "matching": {"core", "matching"},  # matchers see only boxes: no store, no facts, no files
    "runs": {"core", "ports", "store", "matching", "facts", "runtime", "runs", "top"},
    "questions": {"core", "ports", "store", "runs", "questions", "sets", "top"},
    "metrics": {"core", "store", "questions", "sets", "matching", "metrics"},  # reads a store through the views of questions; matching: the rule and the order of the boxes (budget); nothing writes
    "trial": {"core", "app", "runtime", "store", "metrics", "questions", "contract", "trial", "top"},  # a script over the commands; reads, writes only its own folder
    "export_tables": {"core", "store", "questions", "metrics", "sets", "export_tables"},  # reads a store through the metrics views; writes only its own folder
    "report": {"core", "store", "questions", "metrics", "sets", "report", "top"},  # one page from the answers of metrics; top: only the version number; writes only its page
    "app": {"core", "ports", "facts", "readers", "store", "config", "plugins", "runtime", "app", "top", "contract", "matching", "runs", "questions", "metrics", "trial", "export_tables", "sets", "report"},
    "runtime": {"core", "runtime"},
    "plugins": {"core", "config", "facts", "readers", "plugins", "top"},
    "cli": {"core", "app", "cli", "top", "contract", "metrics", "sets"},  # metrics: only its text writer and the list of filters
    "contract": {"contract"},
    "top": {"core", "app", "top"},
    "__main__": {"cli"},
}


def _files() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def _layer(path: Path) -> str:
    rel = path.relative_to(SRC)
    first = rel.parts[0]
    if len(rel.parts) == 1:
        stem = rel.stem
        return "top" if stem == "__init__" else stem
    return first


DISCOVERY = {"plugins.py", "readers/__init__.py", "facts/__init__.py", "matching/registry.py", "runs/readers/__init__.py"}  # the only files that may import by name
# plug-in files that load code by name on purpose: the adapter that calls a function of another code base, named by the user
PLUGIN_LOADS_BY_NAME = {"sensor_state_project_match/adapter.py"}
FILE_ACCESS = {"os", "pathlib", "io", "shutil", "tempfile", "glob", "subprocess", "socket", "urllib", "pyarrow", "duckdb",
               "sqlite3", "zipfile", "tarfile", "ctypes"}


def _tree(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"))


def _package_of(path: Path, root: Path) -> list[str]:
    """Dotted package of a source file as a list: src/sensor_state/facts/x.py -> ['sensor_state', 'facts']."""
    return list(path.relative_to(root.parent).parts[:-1])


def _imports(path: Path, root: Path = SRC) -> list[tuple[str, int]]:
    """Every imported module name, absolute: relative imports are resolved against the file's own package."""
    out = []
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            out += [(a.name, node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                pkg = _package_of(path, root)
                base = pkg[: len(pkg) - (node.level - 1)]
                module = ".".join([*base, *( [node.module] if node.module else [])])
            else:
                module = node.module or ""
            if not module:
                continue
            out.append((module, node.lineno))
            if module in ("sensor_state", "sensor_state.core"):  # "from sensor_state import app" names a module
                out += [(f"{module}.{a.name}", node.lineno) for a in node.names]
    return out


def _dynamic_calls(path: Path) -> list[tuple[str, int]]:
    """Calls that load code by name: importlib.import_module, __import__, exec, eval, importlib.util loaders."""
    found = []
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name in {"__import__", "import_module", "exec", "eval", "spec_from_file_location", "load_module"}:
                found.append((name, node.lineno))
    return found


def test_sources_import_only_stdlib_numpy_pyarrow_duckdb_and_themselves():
    for path in _files():
        for name, line in _imports(path):
            top = name.split(".")[0]
            assert top in STDLIB | ALLOWED_THIRD_PARTY | {"sensor_state"}, f"{path.name}:{line} imports {name}"


def test_tests_import_only_allowed_libraries():
    for path in (ROOT / "tests").glob("*.py"):
        for name, line in _imports(path):
            top = name.split(".")[0]
            assert top in STDLIB | ALLOWED_THIRD_PARTY | {"sensor_state", "pytest", "helpers", "contract_check", "fact_sources", "matcher_contract", "run_sources", "metrics_fixtures", "pool_targets", "crash_plugin", "question_scenes", "scenario_fixtures", "trial_fixtures", "weak_fixtures", "why_fixtures", "sensor_mask", "test_sensor_parts"}, f"{path.name}:{line} {name}"


def test_layers_depend_in_one_direction():
    for path in _files():
        layer = _layer(path)
        for name, line in _imports(path):
            if name.split(".")[0] != "sensor_state":
                continue
            parts = name.split(".")
            target = parts[1] if len(parts) > 1 else "top"
            if target in {"__version__", "SCHEMA_VERSION", "Problem", "Result"}:
                target = "top"
            assert target in RULES.get(layer, set()) or target == layer, f"{path.relative_to(SRC)}:{line}: {layer} imports {target}"


def test_relative_imports_are_resolved_and_follow_the_same_rules(tmp_path):
    p = SRC / "facts" / "object_motion.py"
    assert all(name.split(".")[0] != "" for name, _ in _imports(p))
    fake = tmp_path / "src" / "sensor_state" / "facts"
    fake.mkdir(parents=True)
    f = fake / "bad.py"
    f.write_text("from ..store import FsStore\nfrom . import x\nfrom .. import app\n", encoding="utf-8")
    assert {n for n, _ in _imports(f, tmp_path / "src" / "sensor_state")} >= {"sensor_state.store", "sensor_state.facts",
                                                                              "sensor_state"}


def test_code_is_loaded_by_name_only_in_the_discovery_files():
    for path in _files():
        rel = path.relative_to(SRC).as_posix()
        if rel not in DISCOVERY:
            assert not _dynamic_calls(path), f"{rel} loads code by name: {_dynamic_calls(path)}"
    assert _dynamic_calls(SRC / "plugins.py")  # the rule is real: the plug-in loader does use it


def test_the_detector_finds_dynamic_loading(tmp_path):
    f = tmp_path / "x.py"
    f.write_text("import importlib\nimportlib.import_module('a')\n__import__('b')\neval('1')\n", encoding="utf-8")
    assert [n for n, _ in _dynamic_calls(f)] == ["import_module", "__import__", "eval"]


def test_facts_touch_no_files_and_no_stores():
    for path in sorted((SRC / "facts").glob("*.py")):
        for name, line in _imports(path):
            assert name.split(".")[0] not in FILE_ACCESS, f"{path.name}:{line} imports {name}"
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"open", "input", "print"}:
                raise AssertionError(f"{path.name}:{node.lineno} calls {node.func.id}()")
            if isinstance(node, ast.Attribute) and node.attr in {"read_text", "read_bytes", "write_text", "write_bytes", "open"}:
                raise AssertionError(f"{path.name}:{node.lineno} uses .{node.attr}")


def test_core_does_no_input_output():
    for path in (SRC / "core").rglob("*.py"):
        for name, line in _imports(path):
            assert name.split(".")[0] not in CORE_FORBIDDEN, f"{path.relative_to(SRC)}:{line} imports {name}"


def test_the_core_names_no_dataset_and_no_plugin():
    plug = re.compile(r"sensor_state_\w+")
    for path in _files():
        for name, line in _imports(path):
            assert not plug.match(name), f"{path.relative_to(SRC)}:{line} imports the plug-in package {name}"


def test_plugin_packages_import_only_the_public_parts_of_the_core():
    allowed = {"sensor_state.core.model", "sensor_state.core.spec", "sensor_state.core.errors", "sensor_state.ports",
               "sensor_state.matching.port", "sensor_state.matching.contract"}
    for pkg in sorted(ROOT.parent.glob("sensor_state_*")):
        for path in sorted((pkg / "src").rglob("*.py")):
            for name, line in _imports(path):
                if name.split(".")[0] == "sensor_state":
                    assert name in allowed or name == "sensor_state", f"{pkg.name}/{path.name}:{line} imports {name}"
                else:
                    top = name.split(".")[0]
                    assert top in STDLIB | ALLOWED_THIRD_PARTY | {pkg.name}, f"{pkg.name}/{path.name}:{line} imports {name}"
        for path in sorted((pkg / "src").rglob("*.py")):
            if f"{pkg.name}/{path.name}" in PLUGIN_LOADS_BY_NAME:
                continue
            assert not _dynamic_calls(path), f"{pkg.name}/{path.name} loads code by name"


def test_no_machine_paths_or_personal_names_in_the_module():
    pattern = re.compile(r"[A-Za-z]:[\\/]Users|/home/|/Users/|" + "x" + "torch_usecases|C:/|AppData", re.I)
    for path in [*ROOT.rglob("*")]:
        rel = path.relative_to(ROOT).parts
        if path.is_file() and "docs" not in rel and ".ruff_cache" not in rel and path.suffix in {".py", ".toml", ".md", ".json", ".sql"}:
            if path.name == "test_architecture.py":
                continue
            assert not pattern.search(path.read_text(encoding="utf-8")), path.relative_to(ROOT)
