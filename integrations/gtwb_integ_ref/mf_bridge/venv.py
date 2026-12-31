"""Python environments (uv / venv) that can hold the ``mf`` program, and a check that a program can really start (decision 0010 addendum
"Python environment"). Reads files and the environment only; starts nothing. Stdlib only.

A venv ``mf`` is a script whose first line names the venv's python (``#!/venv/bin/python``). When the venv was moved or built on another
machine that python is missing and the shell answers exit code 127 - ``shebang_problem`` finds that before anything is run, so the automatic
choice can skip such a candidate and the tab can say "broken (interpreter X missing)".

An environment whose ``mf`` script is missing or broken can still start Model Forensic: its own python with ``-m model_forensic.cli.main``
(``start_of``). That is the case after the project folder was renamed (the script keeps the old path, the python is a link to one outside) and for
the environment of a monorepo that has the packages but not ``mf``. The runner puts the source of the chosen MF folder first on PYTHONPATH, so the
environment gives only the interpreter and the packages, never another copy of Model Forensic.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

SCRIPTS = tuple(f".venv/{r}" for r in (("Scripts/mf.exe", "bin/mf") if os.name == "nt" else ("bin/mf", "Scripts/mf.exe", "Scripts/mf")))
_BIN_SCRIPTS = ("Scripts/mf.exe", "bin/mf") if os.name == "nt" else ("bin/mf", "Scripts/mf.exe", "Scripts/mf")   # Windows: mf.exe first, never an extensionless Scripts/mf
MAX_PARENTS = 12
MODULE = "model_forensic.cli.main"
_PYTHONS = ("Scripts/python.exe", "bin/python") if os.name == "nt" else ("bin/python", "bin/python3", "Scripts/python.exe")
MIN_PYTHON = (3, 10)
# what the commands used here import (download, search, sync, doctor), by the name pip knows; the packages of MF's own web server are not needed
PACKAGES = {"typer": "typer", "pydantic": "pydantic", "numpy": "numpy", "pyyaml": "yaml", "httpx": "httpx", "azure-ai-ml": "azure/ai/ml",
            "azure-identity": "azure/identity", "azure-storage-blob": "azure/storage/blob"}
_RISKY_NAMES = ("downloads", "desktop", "temp", "tmp", "dropbox", "google drive", "googledrive", "icloud drive", "iclouddrive", "box", "box sync", "pcloud")


def is_risky_place(path: str) -> bool:
    """A place where a planted folder is likely to come from (browser downloads, the desktop, temp folders, cloud-sync folders): MF folders and
    environments there are not offered by the detection (they can still be chosen by typing or browsing)."""
    p = os.path.normcase(os.path.abspath(path))
    for t in {os.path.normcase(os.path.abspath(tempfile.gettempdir())), os.path.normcase("/tmp"), os.path.normcase("/var/tmp")}:
        if p == t or p.startswith(t.rstrip(os.sep) + os.sep):
            return True
    parts = [x.lower() for x in re.split(r"[\\/]+", p) if x]
    return any(x in _RISKY_NAMES or x.startswith("onedrive") or x.startswith("dropbox") for x in parts)


def owned_by_me(p: str) -> bool:
    """POSIX: the folder belongs to the current user (a planted program in somebody else's folder is not offered). Always true elsewhere."""
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return True
    try:
        return os.stat(p).st_uid == getuid()
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------ does the program start?
def _interpreter_ok(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def _which_in_path(name: str) -> str | None:
    return shutil.which(name)


def is_special(value: str) -> bool:
    """UNC and device paths (``\\\\host\\share``, ``//host/share``, ``\\\\?\\``): touching one makes Windows authenticate to that host, so they are
    never passed to a filesystem call."""
    v = value.replace("/", "\\")
    return v.startswith("\\\\") or v.startswith("\\??\\")  # \??\UNC\host\share is the NT form of a UNC path


def _shebang(program: str) -> tuple[str | None, str]:
    """(interpreter named in the first line or None, problem). Understands ``#!/path/python``, ``#!/usr/bin/env python`` and the long-path form uv /
    pip write (``#!/bin/sh`` then ``'''exec' "/path/python" "$0" "$@"``). Network paths and ``env`` names with a path separator are reported
    as problems before any filesystem call on them."""
    try:
        with open(program, "rb") as fh:
            head = fh.read(1024).decode("utf-8", errors="replace")
    except OSError:
        return None, ""
    lines = head.splitlines()
    if not lines or not lines[0].startswith("#!"):
        return None, ""
    first = lines[0][2:].strip()
    cand: str | None = None
    if re.fullmatch(r"(/usr)?/bin/(env )?(ba)?sh", first) and len(lines) > 1:
        m = re.match(r"""'''exec'\s+("([^"]+)"|'([^']+)'|(\S+))""", lines[1])
        if m:
            cand = m.group(2) or m.group(3) or m.group(4)
    if cand is None:
        parts = first.split()
        if not parts:
            return None, ""
        if os.path.basename(parts[0].replace("\\", "/")) == "env" and len(parts) > 1 and not is_special(parts[0]):
            name = next((x for x in parts[1:] if not x.startswith("-")), "")
            if not name:
                return None, ""
            if "/" in name or "\\" in name:
                return name, "env names a path instead of a program"
            return (_which_in_path(name) or name), ""
        if any(is_special(x) for x in (first, *parts)):
            return first, "interpreter is a network path"
        cand = first if os.path.isfile(first) else parts[0]      # first: a path with spaces and no arguments
    if is_special(cand):
        return cand, "interpreter is a network path"
    return cand, ""


def shebang_interpreter(program: str) -> str | None:
    """The interpreter a script names in its first line (None: not a script, or one the check cannot read). See ``_shebang``."""
    return _shebang(program)[0]


def shebang_problem(program: str) -> str:
    """'' when the program can be started as far as a file check can tell, else "interpreter X missing" / "interpreter X is not executable" /
    "interpreter is a network path". Programs without a ``#!`` line (a Windows .exe launcher, a binary) are not checked: on Windows the check
    therefore covers only script-style programs (POSIX venvs)."""
    interp, problem = _shebang(program)
    if problem:
        return problem
    if not interp:
        return ""
    if not _interpreter_ok(interp):
        if os.path.exists(interp):
            return f"interpreter {interp} is not executable"
        return f"interpreter {interp} missing"
    return ""


# ------------------------------------------------------------------------------------------------ one environment
def script_in(venv: str) -> str:
    """The ``mf`` program inside a venv folder (bin/mf, Scripts/mf.exe, Scripts/mf), '' when there is none."""
    return next((p for p in (os.path.join(venv, *rel.split("/")) for rel in _BIN_SCRIPTS) if os.path.isfile(p)), "")


def _inside(child: str, parent: str) -> bool:
    c, p = os.path.normcase(os.path.realpath(child)), os.path.normcase(os.path.realpath(parent))
    return c == p or c.startswith(p.rstrip(os.sep) + os.sep)


def python_in(venv: str) -> str:
    """The python of a venv folder that can be started, '' when there is none (a link whose target is gone counts as none)."""
    return next((p for p in (os.path.join(venv, *rel.split("/")) for rel in _PYTHONS) if _interpreter_ok(p)), "")


def program_inside(program: str, venv: str) -> bool:
    """Is ``program`` one of ``venv``? The ``mf`` script by its real path. A venv's python is normally a link to one outside, so for it the folder
    it lies in counts; which file it leads to is part of what the owner confirms (``setup.program_identity``)."""
    is_python = os.path.basename(program).lower().removesuffix(".exe") in ("python", "python3")
    return _inside(os.path.dirname(program) if is_python else program, venv)


def _config(venv: str) -> dict[str, str]:
    try:
        with open(os.path.join(venv, "pyvenv.cfg"), encoding="utf-8", errors="replace") as fh:
            rows = [line.split("=", 1) for line in fh.read(20_000).splitlines() if "=" in line]
    except OSError:
        return {}
    return {k.strip().lower(): v.strip() for k, v in rows}


def missing_packages(venv: str) -> list[str]:
    """The packages of ``PACKAGES`` that are not in the environment, by a look at its folders. [] also when it uses the packages of the system
    (they are somewhere else: the Test tells)."""
    if _config(venv).get("include-system-site-packages", "").lower() == "true":
        return []
    sites = [os.path.join(venv, "Lib", "site-packages")]
    with contextlib.suppress(OSError):
        sites += [os.path.join(venv, "lib", x, "site-packages") for x in os.listdir(os.path.join(venv, "lib")) if x.startswith("python")]
    return [name for name, rel in PACKAGES.items() if not any(os.path.exists(os.path.join(s, *rel.split("/"))) for s in sites)]


@dataclass(frozen=True)
class Start:
    """How an environment starts Model Forensic. ``problem`` is "" or why it cannot; ``how``: "mf" (its script) | "python" (its python, -m)."""
    argv: tuple[str, ...] = ()
    how: str = ""
    problem: str = ""
    note: str = ""
    missing: tuple[str, ...] = ()


def start_of(venv: str) -> Start:
    """The ``mf`` script of ``venv`` when it can start, else its python. Looks at files only. ``venv`` is a real environment (the caller checked)."""
    script = script_in(venv)
    if script and not _inside(script, venv):
        return Start((script,), "mf", f"{script} points outside {venv}")
    why = shebang_problem(script) if script else ""
    if script and not why:
        return Start((script,), "mf")
    python = python_in(venv) if os.path.isfile(os.path.join(venv, "pyvenv.cfg")) else ""
    if not python or not program_inside(python, venv):
        return Start((script,), "mf", why) if script else Start(problem=f"no 'mf' program and no working python in {venv}")
    argv = (python, "-m", MODULE)
    cfg = _config(venv)
    version = re.match(r"(\d+)\.(\d+)", cfg.get("version_info") or cfg.get("version") or "")
    if version and (int(version[1]), int(version[2])) < MIN_PYTHON:
        return Start(argv, "python", f"its Python {version[0]} is too old: Model Forensic needs {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer")
    missing = tuple(missing_packages(venv))
    if missing:
        return Start(argv, "python", f"packages missing: {', '.join(missing)}" + (f"; its mf script: {why}" if why else ""), missing=missing)
    return Start(argv, "python", note="its mf script names a Python that is gone (was the folder moved?), so it is started through its Python" if script
                 else "mf is not installed there; its Python runs the code of the Model Forensic folder")


def venv_problem(venv: str) -> str:
    """Why ``venv`` cannot start Model Forensic, '' when it can: a local folder with pyvenv.cfg, yours (POSIX), and a way to start (``start_of``:
    its ``mf``, whose real path must stay inside the folder, or its python with the packages needed)."""
    if is_special(venv):
        return "network (UNC) and device paths are not accepted: use a local folder"
    if not os.path.isdir(venv):
        return f"{venv} is not a folder"
    if not os.path.isfile(os.path.join(venv, "pyvenv.cfg")):
        hint = os.path.join(venv, ".venv")
        more = f" (did you mean {hint}?)" if os.path.isfile(os.path.join(hint, "pyvenv.cfg")) else ""
        return f"{venv} is not a Python environment: no pyvenv.cfg{more}"
    if not owned_by_me(venv):
        return f"{venv} belongs to another user: the programs in it would run as you"
    s = start_of(venv)
    if not s.problem or not s.argv or "points outside" in s.problem:
        return s.problem
    return s.problem if s.missing else f"broken ({s.problem})"


# ------------------------------------------------------------------------------------------------ candidates
def candidate_id(prefix: str, path: str) -> str:
    return f"{prefix}_{hashlib.sha1(os.path.normcase(os.path.abspath(path)).encode('utf-8', 'replace')).hexdigest()[:8]}"


def _program_candidate(cid: str, label: str, program: str, venv: str = "", trust: bool = False) -> dict[str, Any]:
    exists = bool(program) and (trust or os.path.isfile(program))         # trust: the PATH lookup already said it exists
    broken = shebang_problem(program) if exists else ""
    return {"id": cid, "label": label, "program": program, "exists": exists, "broken": broken, "venv": venv, "argv": [program] if exists else [], "how": "mf", "note": "", "missing": []}


def _venv_candidate(cid: str, label: str, venv: str) -> dict[str, Any]:
    """The candidate of an environment folder: its script or its python, see ``start_of``."""
    s = start_of(venv)
    return {"id": cid, "label": label, "program": s.argv[0] if s.argv else os.path.join(venv, *_BIN_SCRIPTS[0].split("/")), "exists": bool(s.argv),
            "broken": s.problem if s.argv else "", "venv": venv, "argv": list(s.argv), "how": s.how, "note": s.note, "missing": list(s.missing)}


def project_root(folder: str, home: str | None = None) -> str:
    """The folder of the project ``folder`` lies in: the nearest parent below HOME with a ``.venv``, else the outermost one with ``.git`` (tools are
    often repositories of their own inside the project), else ''."""
    parents = [os.path.dirname(v) for v in _parent_venvs(folder, os.path.expanduser("~") if home is None else home)][:-1]      # the last one is HOME
    with_env = [p for p in parents if os.path.isfile(os.path.join(p, ".venv", "pyvenv.cfg"))]
    repos = [p for p in parents if os.path.exists(os.path.join(p, ".git"))]
    return with_env[0] if with_env else repos[-1] if repos else ""


def _parent_venvs(folder: str, home: str) -> list[str]:
    """Folders ``<parent>/.venv`` for the parents of ``folder`` up to ``home`` (the monorepo root is usually one of them). When ``home`` is not
    above the folder nothing is searched (only places under HOME are trusted). At most MAX_PARENTS levels, never a filesystem root."""
    chain: list[str] = []
    cur = os.path.dirname(os.path.abspath(folder))
    stop = os.path.normcase(os.path.abspath(home)) if home else ""
    reached = False
    for _ in range(MAX_PARENTS):
        if not cur or os.path.dirname(cur) == cur:
            break
        chain.append(cur)
        if os.path.normcase(cur) == stop:
            reached = True
            break
        cur = os.path.dirname(cur)
    return [os.path.join(x, ".venv") for x in chain] if reached else []


def venv_of_program(program: str) -> str:
    """The environment folder of a program that sits in ``<venv>/bin`` or ``<venv>/Scripts``, else ''."""
    d = os.path.dirname(os.path.abspath(program))
    return os.path.dirname(d) if os.path.basename(d).lower() in ("bin", "scripts") and os.path.isfile(os.path.join(os.path.dirname(d), "pyvenv.cfg")) else ""


def command_candidates(folder: str, which: Callable[[str], str | None] = shutil.which, environ: Mapping[str, str] | None = None,
                       home: str | None = None, risky: Callable[[str], bool] | None = None) -> list[dict[str, Any]]:
    """The ``mf`` programs that could start MF for ``folder``, in the order the automatic choice prefers them: the .venv of the MF folder, of its
    backend folder, the .venv of every parent folder up to HOME, $VIRTUAL_ENV, ``mf`` on the PATH. Each is
    ``{id, label, program, exists, broken, venv, argv}``; ``broken`` is "" or the reason the program cannot start. Parent, VIRTUAL_ENV and PATH
    environments must be real ones (pyvenv.cfg, owned by you, not in a risky place); a risky place is skipped."""
    env = os.environ if environ is None else environ
    risky = risky or is_risky_place
    home = os.path.expanduser("~") if home is None else home
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(c: dict[str, Any]) -> None:
        key = os.path.normcase(os.path.realpath(c["program"])) if c["exists"] and c["id"] != "path" else ""
        if key and key in seen:
            return
        if key:
            seen.add(key)
        out.append(c)

    for cid, label, base in (("folder_venv", "the .venv of the MF folder", ""), ("backend_venv", "the .venv of MF's backend folder", "backend")):
        v = os.path.join(folder, *([base] if base else []), ".venv")
        usable = os.path.isdir(v) and owned_by_me(v)
        add(_venv_candidate(cid, label, v) if usable else _program_candidate(cid, label, os.path.join(v, *_BIN_SCRIPTS[0].split("/"))))

    def real(v: str) -> bool:
        if is_special(v):
            return False
        if not (os.path.isfile(os.path.join(v, "pyvenv.cfg")) and not risky(v) and not risky(os.path.realpath(v)) and owned_by_me(v)):
            return False
        return _inside(script_in(v), v) if script_in(v) else bool(start_of(v).argv)

    for v in _parent_venvs(folder, home):
        if real(v):
            add(_venv_candidate(candidate_id("parent_venv", v), f"the .venv of {os.path.dirname(v)}", v))
    ve = (env.get("VIRTUAL_ENV") or "").strip()
    if ve and real(os.path.abspath(ve)):
        add(_venv_candidate(candidate_id("virtual_env", ve), "the active environment ($VIRTUAL_ENV)", os.path.abspath(ve)))
    w = which("mf")
    if w and is_special(w):
        w = None                                              # a PATH entry on a network share: never opened
    wv = venv_of_program(w) if w else ""
    if wv and real(wv):
        add(_program_candidate("path", "mf on the PATH of the backend (its environment)", w or script_in(wv), wv))
    elif w:
        add(_program_candidate("path", "mf on the PATH of the backend", w, trust=True))
    else:
        out.append({"id": "path", "label": "mf on the PATH of the backend", "program": "mf", "exists": False, "broken": "", "venv": "", "argv": [], "how": "mf", "note": "", "missing": []})
    return out


def auto_choice(cands: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    """(the candidate the automatic choice takes, a warning). The first one that exists and is not broken; when only broken ones exist the first of
    them with the reason. (None, '') when none exists."""
    for c in cands:
        if c["exists"] and not c["broken"]:
            return c, ""
    broken = next((c for c in cands if c["exists"]), None)
    if broken:
        return broken, f"{broken['program']} cannot start: {broken['broken']} (choose another environment in the Model Forensic tab, Setup)"
    return None, ""
