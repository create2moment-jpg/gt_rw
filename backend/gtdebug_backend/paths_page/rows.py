"""The rows at the top of Paths & variables: model project, model Python, dataset folder, results store. Every check looks at files only.

A check is {"state": found | missing | wrong, "text": one sentence}.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import tomllib
from collections.abc import Iterable
from pathlib import Path

LOCAL_FILE = ("config", "reference_project.local.toml")
_PATH_LINE = re.compile(r"^[ \t]*path[ \t]*=")
_PYTHON_NAME = re.compile(r"^python(\d+(\.\d+)*)?(\.exe)?$", re.IGNORECASE)


def _check(state: str, text: str) -> dict:
    return {"state": state, "text": text}


# ------------------------------------------------------------------ model project
def check_project(folder: str, marker: str) -> dict:
    if not folder:
        return _check("missing", "Not set yet.")
    if not os.path.isdir(folder):
        return _check("missing", "This folder does not exist.")
    if not os.path.isfile(os.path.join(folder, marker)):
        return _check("wrong", f"This folder has no evaluate.py (looked for {marker}).")
    return _check("found", "evaluate.py is there.")


def suggest_project(workspace: str, marker: str) -> str:
    """The nearest folder above the workspace that holds ``marker`` ('' = none)."""
    for d in Path(os.path.abspath(workspace)).parents:
        if os.path.isfile(d / marker):
            return str(d)
    return ""


def sh_read(text: str) -> str:
    """What reference_path() of commands/_common.sh reads from this file: the first ``path =`` line, quotes stripped."""
    for line in text.split("\n"):
        if _PATH_LINE.match(line):
            v = re.sub(r"^[^=]*=\s*", "", line, count=1)
            return re.sub(r"[\"']\s*$", "", re.sub(r"^[\"']", "", v))
    return ""


def file_value(workspace: str) -> str:
    """The path the config files name (the local file wins)."""
    out = ""
    for name in ("reference_project.toml", LOCAL_FILE[1]):
        try:
            with open(os.path.join(workspace, "config", name), "rb") as fh:
                p = (tomllib.load(fh).get("reference") or {}).get("path")
        except (OSError, ValueError):
            continue
        out = p if isinstance(p, str) and p else out
    return out


def _toml_quoted(value: str) -> str:
    """A TOML string whose text between the quotes is exactly ``value``, so that the sed reader of the shell reads the same."""
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError("the folder name holds a control character")
    if "'" not in value:
        return f"'{value}'"
    if '"' not in value and "\\" not in value:
        return f'"{value}"'
    raise ValueError("the folder name mixes quote characters that the shell scripts cannot read back: rename the folder or use a link to it")


def _with_path(text: str, value: str) -> str:
    """``text`` with [reference] path set to ``value``; everything else is kept."""
    line = f"path = {_toml_quoted(value)}"
    lines = text.split("\n")
    start = next((i for i, x in enumerate(lines) if x.strip().split("#")[0].strip() == "[reference]"), None)
    if start is None:
        return (text.rstrip("\n") + "\n\n" if text.strip() else "") + f"[reference]\n{line}\n"
    for i in range(start + 1, len(lines)):
        if lines[i].lstrip().startswith("["):
            break
        if _PATH_LINE.match(lines[i]):
            lines[i] = line
            return "\n".join(lines)
    lines.insert(start + 1, line)
    return "\n".join(lines)


def write_project(workspace: str, folder: str, marker: str) -> str:
    """Check ``folder`` and write it to the local config file (atomically). ValueError says why not."""
    folder = folder.strip()
    if not folder:
        raise ValueError("choose a folder")
    folder = os.path.expanduser(folder)
    if not os.path.isabs(folder):
        raise ValueError("give the full path of the folder")
    folder = os.path.normpath(folder)
    got = check_project(folder, marker)
    if got["state"] != "found":
        raise ValueError(f"{got['text']} Tried: {folder}")
    target = os.path.join(workspace, *LOCAL_FILE)
    try:
        with open(target, encoding="utf-8") as fh:
            old = fh.read()
    except FileNotFoundError:
        old = ""
    try:
        before = tomllib.loads(old)
    except ValueError:                      # a broken file is kept beside the new one
        shutil.copyfile(target, target + ".broken")
        old, before = "", {}
    text = _with_path(old, folder)
    want = {**before, "reference": {**(before.get("reference") or {}), "path": folder}}
    try:
        safe = tomllib.loads(text) == want and sh_read(text) == folder
    except ValueError:      # e.g. "[ reference ]" or "reference.path": the edit would declare the table twice
        safe = False
    if not safe:
        raise ValueError(f"{'/'.join(LOCAL_FILE)} has a layout this field cannot change safely: write one [reference] heading "
                         "with its 'path =' line first, or edit the file by hand")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    mode = stat.S_IMODE(os.stat(target).st_mode) if os.path.exists(target) else 0o644   # mkstemp makes 0600
    fd, tmp = tempfile.mkstemp(prefix=".reference.", suffix=".tmp", dir=os.path.dirname(target))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return folder


# ------------------------------------------------------------------ model python, dataset, results store
def check_python(path: str) -> dict:
    if not path:
        return _check("missing", "Not set: commands use the active environment of the shell that started the workbench.")
    if not os.path.isfile(path):
        return _check("missing", "This file does not exist.")
    if not _PYTHON_NAME.match(os.path.basename(path)) or not os.access(path, os.X_OK):
        return _check("wrong", "This is not a Python program (choose bin/python of the environment).")
    return _check("found", "Python is there. Whether it has torch is checked when a command starts.")


def python_value(value: str) -> str:
    """A model Python typed or browsed: '' clears, else a checked absolute path. ValueError says why not."""
    value = value.strip()
    if not value:
        return ""
    full = os.path.expanduser(value)
    if not os.path.isabs(full):
        raise ValueError("give the full path of the python program")
    got = check_python(full)
    if got["state"] != "found":
        raise ValueError(f"{got['text']} Tried: {full}")
    return full


def suggest_python(project: str, used: Iterable[str]) -> str:
    """The first python that exists: those used by earlier runs, then a .venv in the model project."""
    venvs = [os.path.join(project, ".venv", *p) for p in (("bin", "python"), ("Scripts", "python.exe"))] if project else []
    return next((p for p in [*used, *venvs] if p and check_python(p)["state"] == "found"), "")


def check_dataset(folder: str) -> dict:
    if not folder:
        return _check("missing", "Not set yet.")
    if os.path.isfile(folder):
        return _check("wrong", "This is a file, not a folder.")
    return _check("found", "The folder is there.") if os.path.isdir(folder) else _check("missing", "This folder does not exist.")


def check_store(folder: str) -> dict:
    got = check_dataset(folder)
    if got["state"] == "found" and not os.path.isdir(os.path.join(folder, "catalog")):
        return _check("wrong", "This folder is not a results store (it has no catalog folder).")
    if got["state"] == "found" and os.path.isfile(os.path.join(folder, "link.json")):
        return _check("wrong", "This is the results folder of one model. Choose the store with the scene facts here; 'Show results' in Run Control opens the model.")
    return got
