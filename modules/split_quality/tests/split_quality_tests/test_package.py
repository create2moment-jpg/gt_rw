"""The folder is a library of its own: it needs nothing else, works as a copy, and can be built and installed.

The wheel needs Python 3.12 with hatchling, hatch-requirements-txt and pytest. Without them that test is skipped as
"not proven"; ``SPLIT_QUALITY_PYTHON312`` names such a Python when it is not on the path.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import split_quality

from .made_up import drive, write

INSIDE = "SPLIT_QUALITY_PACKAGE_TEST"
ROOT = Path(__file__).resolve().parents[2]
SRC = Path(split_quality.__file__).parent
HOOK = ROOT.parent / "hatch_build.py"
TOOLS = ("hatchling", "hatch_requirements_txt", "pytest")
outside_only = pytest.mark.skipif(bool(os.environ.get(INSIDE)), reason="already running inside the copy or the installed package")


def test_it_imports_only_the_standard_library() -> None:
    found = set()
    for file in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                found.add(node.module.split(".")[0])
    assert found and found <= sys.stdlib_module_names


def run(python: str | Path, *args: str | Path, cwd: Path, **env: str) -> str:
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "PYTEST"))}
    done = subprocess.run([str(python), *map(str, args)], cwd=cwd, env={**clean, INSIDE: "1", "PYTHONDONTWRITEBYTECODE": "1", **env}, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def decide_there(python: str | Path, folder: Path, **env: str) -> str:
    splits, records = drive(120, {"jump": (0.002, 0.1)})
    write(folder / "p.jsonl", splits)
    write(folder / "r.jsonl", records)
    log = run(python, "-m", "split_quality", "decide", "--records", "r.jsonl", "--population", "p.jsonl", "--out", "decision", cwd=folder, **env)
    assert log.startswith("RESULT: REPORT ONLY") and (folder / "decision" / "report.txt").is_file()
    return run(python, "-m", "split_quality", "--version", cwd=folder, **env)


def copy(target: Path) -> Path:
    shutil.copytree(ROOT, target, ignore=shutil.ignore_patterns("__pycache__", ".*_cache"))
    return target


@outside_only
def test_a_copy_works_in_an_empty_place(tmp_path: Path) -> None:
    there = copy(tmp_path / "split_quality")
    assert " passed" in run(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", cwd=there)
    (tmp_path / "work").mkdir()
    assert str(there) in decide_there(sys.executable, tmp_path / "work", PYTHONPATH=str(there / "src"))


@pytest.mark.skipif(not HOOK.is_file(), reason="hatch_build.py is not beside this folder")
def test_the_build_hook_sets_the_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a stand-in for hatchling, so it also runs where the build tools are missing."""
    interface = types.ModuleType("hatchling.metadata.plugin.interface")
    vars(interface)["MetadataHookInterface"] = type("MetadataHookInterface", (), {})
    for name in ("hatchling", "hatchling.metadata", "hatchling.metadata.plugin"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    spec = importlib.util.spec_from_file_location("hatch_build", HOOK)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    hook = module.VersionHook()
    hook.root = str(ROOT)
    metadata: dict[str, str] = {}
    hook.update(metadata)
    assert metadata == {"version": split_quality.__version__}


def python312() -> str:
    """A Python 3.12 that has the build tools, or a skip that says what is not proven."""
    names = [os.environ.get("SPLIT_QUALITY_PYTHON312"), sys.executable, shutil.which("python3.12")]
    if launcher := shutil.which("py"):
        asked = subprocess.run([launcher, "-3.12", "-c", "import sys; print(sys.executable)"], capture_output=True, text=True, timeout=60)
        names.append(asked.stdout.strip())
    probe = f"import sys, importlib.util as u; sys.exit(not (sys.version_info[:2] == (3, 12) and all(map(u.find_spec, {TOOLS}))))"
    for name in filter(None, names):
        if subprocess.run([name, "-c", probe], capture_output=True, timeout=60).returncode == 0:
            return name
    pytest.skip(f"NOT PROVEN that the wheel builds and installs: no Python 3.12 with {', '.join(TOOLS)}")


@outside_only
@pytest.mark.skipif(not HOOK.is_file(), reason="hatch_build.py is not beside this folder")
def test_the_wheel_builds_and_works_when_installed(tmp_path: Path) -> None:
    python = python312()
    there = copy(tmp_path / "libs" / "split_quality")
    shutil.copy(HOOK, there.parent)
    run(python, "-m", "hatchling", "build", "-t", "wheel", "-d", tmp_path / "dist", cwd=there)
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    assert split_quality.__version__ in wheel.name
    run(python, "-m", "venv", "--system-site-packages", tmp_path / "env", cwd=tmp_path)
    fresh = next(p for p in (tmp_path / "env" / "bin" / "python", tmp_path / "env" / "Scripts" / "python.exe") if p.exists())
    run(fresh, "-m", "pip", "install", "--no-index", "--no-deps", wheel, cwd=tmp_path)
    shutil.rmtree(there / "src")
    tests = there / "tests"
    assert " passed" in run(fresh, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--import-mode=importlib", tests, cwd=tests, PYTHONPATH=str(tests))
    (tmp_path / "work").mkdir()
    assert str(tmp_path / "env") in decide_there(fresh, tmp_path / "work")
