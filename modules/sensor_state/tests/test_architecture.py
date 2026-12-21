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
    "facts": {"core", "facts"},
    "readers": {"core", "readers"},
    "store": {"core", "ports", "store"},
    "config": {"core", "config"},
    "app": {"core", "ports", "facts", "readers", "store", "config", "plugins", "app", "top"},
    "plugins": {"core", "config", "facts", "readers", "plugins", "top"},
    "cli": {"core", "app", "cli", "top"},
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


def _imports(path: Path) -> list[tuple[str, int]]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [(a.name, node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.append((node.module, node.lineno))
            out += [(f"{node.module}.{a.name}", node.lineno) for a in node.names if node.module == "sensor_state"]
    return out


def test_sources_import_only_stdlib_numpy_pyarrow_duckdb_and_themselves():
    for path in _files():
        for name, line in _imports(path):
            top = name.split(".")[0]
            assert top in STDLIB | ALLOWED_THIRD_PARTY | {"sensor_state"}, f"{path.name}:{line} imports {name}"


def test_tests_import_only_allowed_libraries():
    for path in (ROOT / "tests").glob("*.py"):
        for name, line in _imports(path):
            top = name.split(".")[0]
            assert top in STDLIB | ALLOWED_THIRD_PARTY | {"sensor_state", "pytest", "helpers"}, f"{path.name}:{line} {name}"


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


def test_core_does_no_input_output():
    for path in (SRC / "core").glob("*.py"):
        for name, line in _imports(path):
            assert name.split(".")[0] not in CORE_FORBIDDEN, f"{path.name}:{line} imports {name}"


def test_loomy_knowledge_is_only_in_its_reader():
    for path in _files():
        inside = SRC / "readers" / "loomy" in path.parents
        text = path.read_text(encoding="utf-8").lower()
        assert inside or "loomy" not in text, f"{path.relative_to(SRC)} mentions Loomy"
    # the same for the names of the Loomy tables and streams
    for path in _files():
        if SRC / "readers" / "loomy" not in path.parents:
            assert not re.search(r"split_hash|delta_log|data_lake|AdaRecording", path.read_text(encoding="utf-8")), path.name


def test_no_machine_paths_or_personal_names_in_the_module():
    pattern = re.compile(r"[A-Za-z]:[\\/]Users|/home/|/Users/|xtorch_usecases|C:/|AppData", re.I)
    for path in [*ROOT.rglob("*")]:
        if path.is_file() and "docs" not in path.relative_to(ROOT).parts and path.suffix in {".py", ".toml", ".md"}:
            if path.name == "test_architecture.py":
                continue
            assert not pattern.search(path.read_text(encoding="utf-8")), path.relative_to(ROOT)
