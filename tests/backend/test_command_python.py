"""commands/_common.sh: which python a command gets when the workbench starts it (Run Control)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

COMMON = Path(__file__).resolve().parents[2] / "commands" / "_common.sh"
SH = shutil.which("sh")
pytestmark = pytest.mark.skipif(SH is None, reason="needs a POSIX shell")


def _tree(tmp_path: Path) -> Path:
    """A small workspace: a .venv python without torch, a model environment with torch, a parent and a child command."""
    for name, code in ((".venv", 1), ("model", 0)):
        exe = tmp_path / name / "bin" / "python"
        exe.parent.mkdir(parents=True)
        exe.write_text(f"#!/bin/sh\nexit {code}\n", encoding="utf-8", newline="\n")
        exe.chmod(0o755)
    commands = tmp_path / "commands"
    commands.mkdir()
    shutil.copy(COMMON, commands / "_common.sh")
    (commands / "child.sh").write_text(
        '. "$(dirname "$0")/_common.sh"\nuse_model_python\necho "child=$GTVAL_PYTHON"\n', encoding="utf-8", newline="\n")
    (commands / "parent.sh").write_text(
        '. "$(dirname "$0")/_common.sh"\nuse_workspace_python\necho "parent=$GTVAL_PYTHON"\nsh "$WS/commands/child.sh"\n',
        encoding="utf-8", newline="\n")
    return tmp_path


def _run(root: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    drop = {"GTVAL_PYTHON", "GTWB_AUTO_PYTHON", "GTWB_LAUNCH_VARS", "VIRTUAL_ENV"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    assert SH is not None
    return subprocess.run([SH, "commands/parent.sh"], cwd=root, env={**env, **extra}, capture_output=True, text=True,
                          timeout=60, check=False)


def test_a_command_from_the_workbench_uses_the_active_model_environment(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    r = _run(root, VIRTUAL_ENV=(root / "model").as_posix())
    assert r.returncode == 0, r.stderr
    assert "/.venv/bin/python" in r.stdout.splitlines()[0]
    assert r.stdout.splitlines()[1].endswith("/model/bin/python")


def test_a_python_the_user_set_reaches_the_command(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    mine = (root / "model" / "bin" / "python").as_posix()
    r = _run(root, GTVAL_PYTHON=mine)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [f"parent={mine}", f"child={mine}"]


def test_without_a_model_environment_the_message_names_the_setting(tmp_path: Path) -> None:
    r = _run(_tree(tmp_path))
    assert r.returncode == 2
    assert "set GTVAL_PYTHON in commands/env.local.sh" in r.stderr
