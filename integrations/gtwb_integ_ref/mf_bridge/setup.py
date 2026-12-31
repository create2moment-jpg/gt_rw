"""Setup of the Model Forensic bridge from the GUI (decision 0010, addendum "Setup from the tab"). Stdlib only.

What the GUI may write, and nothing else: ``path`` (an MF folder, checked with ``is_mf_folder``), ``command`` (one of the *candidates* detected
here, chosen by id; the server never accepts a command string) and ``cache_dir`` (an existing directory) into the git-ignored
``config/mf.local.toml``, written atomically. Everything else here only reads: where discovery looked, the MF-related environment variables
(secret-like ones masked), a bounded search for MF folders and the detected command candidates. ``venv`` (a Python environment folder, checked
with ``check_venv``) is written together with the ``command`` that is its own ``mf`` program.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from . import venv as V
from .discovery import ENV_PATH, SIBLING, Bridge, is_mf_folder
from .mask import mask

LOCAL_NAME = "mf.local.toml"
KEYS = ("path", "command", "cache_dir", "venv", "checkpoint_dir")
CONFIRMED = "confirmed_command"       # written by the tab: the program the owner confirmed (full path); not a setting
CONFIRMED_ID = "confirmed_identity"   # realpath | size | mtime of that program when it was confirmed: a swapped or rewritten file is unconfirmed
UNCONFIRM: dict[str, None] = {CONFIRMED: None, CONFIRMED_ID: None}
_WRITE_LOCK = threading.Lock()
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
SETTING_ENV = {"path": "GTWB_MF_PATH", "command": "GTWB_MF_COMMAND", "cache_dir": "GTWB_MF_CACHE_DIR", "venv": "GTWB_MF_COMMAND",
               "checkpoint_dir": "GTWB_MF_CHECKPOINT_DIR"}
MAX_PATH = 1024
SEARCH_BUDGET_S = 2.5
SEARCH_MAX_RESULTS = 20
BROWSE_BUDGET_S = 2.0
BROWSE_SCAN_MAX = 3000
BROWSE_SHOW_MAX = 300
HOME_CHILDREN_MAX = 80
SCRIPTS = V.SCRIPTS

# MF-related environment variables and what each one does to the result.
ENV_NOTES = {
    "GTWB_MF_PATH": "Wins over everything else for the MF folder (also over what you choose here).",
    "GTWB_MF_COMMAND": "Wins over the command chosen here.",
    "GTWB_MF_CACHE_DIR": "Wins over the download folder chosen here.",
    "GTWB_MF_CHECKPOINT_DIR": "Wins over the checkpoint folder chosen here (where exported checkpoints are placed).",
    "GTWB_MF_ENABLED": "Switches the bridge on / off (the setting mf.enabled).",
    "GTWB_MF_TIMEOUT_S": "Time limit of one download (the setting mf.timeout_s).",
    ENV_PATH: "MF folder, used only when no folder is chosen here and GTWB_MF_PATH is not set.",
    "MF_DATA_DIR": "MF's own data folder: the download folder is <it>/artifacts unless a download folder is set.",
    "MF_HOME": "MF's own home: relative paths of MF's config resolve under it (default: the MF folder).",
    "MF_CONFIG": "MF's own config file (default model-forensic.yaml in MF_HOME); it can name the artifacts folder.",
    "GTWB_ALLOW_LAUNCH": "1 allows setup and downloads while the backend listens on a non-loopback address.",
}
_SECRET_HINT = ("token", "secret", "passw", "pwd", "credential", "key", "sas", "auth")


class SetupError(ValueError):
    """A refused setup request (a 400)."""


# ------------------------------------------------------------------------------------------------ the local file
def local_file(workspace_root: str) -> str:
    return os.path.join(workspace_root, "config", LOCAL_NAME)


def read_local(path: str) -> tuple[dict[str, Any], str]:
    """(the file's top-level values, error text). A missing file is ({}, '')."""
    try:
        with open(path, "rb") as fh:
            return tomllib.load(fh), ""
    except FileNotFoundError:
        return {}, ""
    except (OSError, ValueError) as e:             # TOMLDecodeError and UnicodeDecodeError are ValueErrors
        return {}, f"{path}: {type(e).__name__}: {e!s:.200}"


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)                       # a JSON string is a valid TOML basic string
    raise SetupError(f"config/{LOCAL_NAME} holds a value the setup cannot rewrite ({type(v).__name__}); edit or remove it by hand")


def write_local(path: str, updates: Mapping[str, str | None]) -> dict[str, Any]:
    """Merge ``updates`` (None removes a key) into the file, atomically (a unique temp file in the same folder, then replace), under a lock so two
    requests cannot interleave. Other plain keys are kept; comments are not. An empty result removes the file. Returns the new content."""
    with _WRITE_LOCK:
        doc, err = read_local(path)
        if err:
            raise SetupError(f"{err} (fix it, or use \"Move the unreadable file aside\")")
        for k, v in updates.items():
            if v is None:
                doc.pop(k, None)
            else:
                doc[k] = v
        if not doc:
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)
            return {}
        text = "# Written by the Model Forensic tab (Setup). Git-ignored. Environment variables GTWB_MF_* still win over these values.\n"
        text += "".join(f"{k if _BARE_KEY.match(k) else json.dumps(k)} = {_toml_value(v)}\n" for k, v in doc.items())
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(path))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp)
        return doc


def repair_local(path: str) -> str:
    """Rename an unreadable ``mf.local.toml`` to ``mf.local.toml.broken-<timestamp>`` (nothing is deleted). Returns the new name."""
    with _WRITE_LOCK:
        if not read_local(path)[1]:
            raise SetupError("the file is readable: nothing to move aside")
        new = f"{path}.broken-{time.strftime('%Y%m%d-%H%M%S')}"
        try:
            os.replace(path, new)
        except OSError as e:
            raise SetupError(f"cannot rename {path}: {e.strerror or type(e).__name__}") from None
        return new


# ------------------------------------------------------------------------------------------------ validation
def refuse_special(value: str) -> None:
    """UNC and device paths (``\\\\host\\share``, ``//host/share``, ``\\\\?\\``, ``\\\\.\\``) are refused before any filesystem call: touching one makes
    Windows authenticate to that host (an NTLM hash leaves the machine)."""
    v = value.replace("/", "\\")
    if v.startswith("\\\\") or v.startswith("\\??\\"):  # \??\UNC\host\share is the NT form of a UNC path
        raise SetupError("network (UNC) and device paths are not accepted: use a local folder")


def _clean_path(value: str, what: str) -> str:
    v = (value or "").strip()
    if not v or len(v) > MAX_PATH or "\0" in v:
        raise SetupError(f"{what}: a path of at most 1024 characters")
    refuse_special(v)
    p = os.path.abspath(os.path.expanduser(v))
    refuse_special(p)
    return p


owned_by_me = V.owned_by_me


def check_folder(value: str) -> str:
    """The absolute MF folder for ``value`` or SetupError."""
    p = _clean_path(value, "folder")
    if not os.path.isdir(p):
        raise SetupError(f"{p} is not a folder")
    if not is_mf_folder(p):
        raise SetupError(f"{p} is not a Model Forensic folder (it needs backend/pyproject.toml and backend/src/model_forensic)")
    if not owned_by_me(p):
        raise SetupError(f"{p} belongs to another user: the programs in it would run as you")
    return p


def check_dir(value: str) -> str:
    p = _clean_path(value, "download folder")
    if not os.path.isdir(p):
        raise SetupError(f"{p} is not an existing folder")
    return p


def check_writable_dir(value: str) -> str:
    """The absolute checkpoint folder for ``value``: local (no UNC / device path), existing, a real folder and writable (a probe file is created and
    removed), or SetupError."""
    p = check_dir(value)
    if os.path.islink(p) and not os.path.isdir(os.path.realpath(p)):
        raise SetupError(f"{p} is a broken link")
    try:
        fd, probe = tempfile.mkstemp(prefix=".mfprobe-", dir=p)
        os.close(fd)
        os.remove(probe)
    except OSError as e:
        raise SetupError(f"{p} is not writable ({e.strerror or type(e).__name__})") from None
    return p


# ------------------------------------------------------------------------------------------------ command candidates
def check_venv(value: str) -> tuple[str, list[str]]:
    """(the environment folder, the argv that starts MF with it) for a typed or picked Python environment folder (uv / venv), or SetupError. Needs
    pyvenv.cfg and bin/mf (Scripts/mf.exe), or a python with the packages needed; the script's real path stays inside the folder; UNC paths are refused; on POSIX it is yours; a program whose
    interpreter is missing is refused ("broken"). A risky place is allowed here: the owner named it."""
    p = _clean_path(value, "environment folder")
    problem = V.venv_problem(p) if os.path.isdir(p) else f"{p} is not a folder"
    if problem:
        raise SetupError(problem)
    return p, list(V.start_of(p).argv)


def _fix(row_id: str, venv: str, folder: str, state: str) -> str:
    """The command that makes ``venv`` able to start MF, for a terminal: nothing is installed from here. '' when there is none to give."""
    if row_id == "custom" and state != "packages":
        return ""
    install = f"uv pip install --python {shlex.quote(venv)} -e {shlex.quote(os.path.join(folder, 'backend') + '[azure]')}"
    return install if state == "packages" else f"uv venv --allow-existing {shlex.quote(venv)} && {install}"


def environments(folder: str, cands: list[dict[str, Any]], local: Mapping[str, Any], bridge: Bridge, home: str | None = None) -> list[dict[str, Any]]:
    """The three choices of the tab, always in this order: the .venv of the MF folder, of the project it lies in, and one chosen by hand. ``cands``:
    ``command_candidates(folder)``. ``command_id`` is what to send to use a row, "" when it cannot be used (or is chosen by its path)."""
    root = V.project_root(folder, home)
    own = os.path.join(folder, ".venv")
    in_backend = next((c for c in cands if c["id"] == "backend_venv" and c["exists"]), None)
    if in_backend and not next((c for c in cands if c["id"] == "folder_venv" and c["exists"]), None):
        own = in_backend["venv"]
    wanted = [("folder", "Model Forensic folder", own), ("root", "Project root", os.path.join(root, ".venv") if root else "")]
    typed = local.get("venv") if isinstance(local.get("venv"), str) else ""
    taken = {os.path.normcase(v) for _i, _t, v in wanted if v}
    wanted.append(("custom", "Another environment", typed if typed and os.path.normcase(typed) not in taken else ""))
    program = os.path.normcase(bridge.argv[0]) if bridge.argv else ""
    chosen = bridge.command_source == "config/mf.local.toml" or bridge.command_source == "setting" or bridge.command_source.startswith("env ")
    rows = []
    for rid, title, venv in wanted:
        c = next((x for x in cands if x["exists"] and venv and os.path.normcase(x.get("venv", "")) == os.path.normcase(venv)), None)
        row: dict[str, Any] = {"id": rid, "title": title, "path": venv, "state": "ready", "detail": "", "missing": [], "fix": "", "command_id": "", "selected": False, "automatic": False}
        if not venv:
            row.update(state="unset" if rid == "custom" else "missing", detail="" if rid == "custom" else "The Model Forensic folder is not inside a project with its own environment.")
        elif c:
            row["missing"] = c["missing"]
            row.update(state="packages" if row["missing"] else "broken" if c["broken"] else "ready", detail=c["broken"] or c["note"], command_id="" if c["broken"] else c["id"])
        else:
            problem = V.venv_problem(venv)      # a network path is refused there before it is touched
            start = V.start_of(venv) if not problem else V.Start()
            there = not V.is_special(venv) and os.path.isdir(venv)
            row["missing"] = list(V.start_of(venv).missing) if problem and there else []
            row.update(state="ready" if not problem else "packages" if row["missing"] else "broken" if there else "missing", detail=(problem or start.note) if there or V.is_special(venv) else "There is no Python environment here.")
        if row["state"] not in ("ready", "unset") and venv and not V.is_special(venv):
            row["fix"] = _fix(rid, venv, folder, row["state"])
        # the program of an environment that is gone is still the one in use: compared by its place, not by the candidate
        row["selected"] = bool(venv and program) and program.startswith(os.path.normcase(venv).rstrip(os.sep) + os.sep)
        row["automatic"] = row["selected"] and not chosen
        rows.append(row)
    return rows


def state_of(bridge: Bridge, needs: bool, confirmed: bool) -> tuple[str, str]:
    """(state, one sentence) for the badge of the tab: off | no_folder | no_program | broken | confirm | ready. Only "ready" can start something."""
    if not bridge.enabled:
        return "off", "Switched off in Settings."
    if not bridge.found:
        return "no_folder", "Model Forensic was not found. Choose its folder."
    if bridge.argv is None:
        return "no_program", "No Python environment can start Model Forensic. Choose one."
    if bridge.broken:
        return "broken", "The chosen Python environment cannot start Model Forensic. Choose another one."
    if needs and not confirmed:
        return "confirm", "Confirm the program once before it may run."
    return "ready", ""


def command_candidates(folder: str, which: Callable[[str], str | None] = shutil.which) -> list[dict[str, Any]]:
    """The ``mf`` programs that could start MF for ``folder``: ``{id, label, program, exists, broken, venv, argv}`` (argv is internal, see
    ``public_candidate``): its .venv, its backend's .venv, the .venv of every parent folder up to HOME (the monorepo root), $VIRTUAL_ENV, the PATH."""
    return V.command_candidates(folder, which, risky=is_risky_place)


def public_candidate(c: Mapping[str, Any]) -> dict[str, Any]:
    return {**{k: c[k] for k in ("id", "label", "program", "exists")}, "broken": c.get("broken", ""), "venv": c.get("venv", ""), "how": c.get("how", "mf"), "note": c.get("note", "")}


def pick(folder: str, cid: str) -> dict[str, Any]:
    """The candidate ``cid`` for ``folder``. A string that is not the id of an existing, working candidate is refused."""
    cands = command_candidates(folder)
    for c in cands:
        if c["id"] == cid:
            if not c["exists"]:
                raise SetupError(f"command candidate {cid!r} does not exist here ({c['program']})")
            if c.get("broken"):
                raise SetupError(f"command candidate {cid!r} is broken: {c['broken']} ({c['program']})")
            return c
    raise SetupError("command_id: one of " + ", ".join(c["id"] for c in cands) + ", or 'auto'")


def pick_candidate(folder: str, cid: str) -> list[str]:
    """The argv of the candidate ``cid`` for ``folder`` (see ``pick``)."""
    return list(pick(folder, cid)["argv"])


# ------------------------------------------------------------------------------------------------ bounded search for MF folders
def _is_plain_dir(entry: os.DirEntry) -> bool:
    try:
        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
            return False
        junction = getattr(os.path, "isjunction", None)
        return not (junction and junction(entry.path))
    except OSError:
        return False


def _children(p: str, expired: Callable[[], bool] | None = None, cap: int = BROWSE_SCAN_MAX) -> tuple[list[os.DirEntry], bool]:
    """(plain sub-folders, cut): at most ``cap`` directory entries are looked at and the scan stops when ``expired()`` is true. Special (UNC)
    paths are never listed."""
    try:
        refuse_special(p)
    except SetupError:
        return [], False
    out: list[os.DirEntry] = []
    seen = 0
    try:
        with os.scandir(p) as it:
            for e in it:
                seen += 1
                if seen > cap or (expired is not None and expired()):
                    return out, True
                if _is_plain_dir(e):
                    out.append(e)
    except OSError:
        pass
    return out, False


is_risky_place = V.is_risky_place


def find_folders(workspace_root: str, extra_roots: list[str], home: str, budget_s: float = SEARCH_BUDGET_S, max_results: int = SEARCH_MAX_RESULTS,
                 clock: Callable[[], float] = time.monotonic, risky: Callable[[str], bool] | None = None) -> dict[str, Any]:
    """Folders named ``model_forensic*`` that are MF folders, in: the workspace's parent and grandparent, HOME and its direct subfolders (two
    levels), and the given roots (``model.checkpoint_roots``). Never follows symlinks, never walks deeper, checks the time budget inside every
    listing, skips risky places (``is_risky_place``), UNC paths and (POSIX) folders of other users."""
    risky = risky or is_risky_place
    t_end = clock() + budget_s
    expired = lambda: clock() > t_end        # noqa: E731
    ws = os.path.abspath(workspace_root)
    bases: list[str] = [os.path.dirname(ws), os.path.dirname(os.path.dirname(ws))]
    if home:
        bases.append(home)
        kids, _cut = _children(home, expired)
        bases += [e.path for e in sorted(kids, key=lambda e: e.name)[:HOME_CHILDREN_MAX] if not e.name.startswith(".")]
    bases += [r for r in extra_roots if r]
    seen: set[str] = set()
    found: list[dict[str, str]] = []
    timed_out = False
    searched: list[str] = []
    for base in bases:
        b = os.path.abspath(os.path.expanduser(base))
        if b in seen or os.path.dirname(b) == b or risky(b):       # never a filesystem root
            continue
        seen.add(b)
        if expired():
            timed_out = True
            break
        searched.append(b)
        kids, cut = _children(b, expired)
        timed_out = timed_out or cut
        for e in kids:
            if expired():
                timed_out = True
                break
            if e.name.lower().startswith("model_forensic") and e.path not in seen and not risky(e.path) and is_mf_folder(e.path) and owned_by_me(e.path):
                seen.add(e.path)
                found.append({"path": e.path, "version": _ver(e.path)})
                if len(found) >= max_results:
                    return {"folders": found, "searched": searched, "timed_out": False, "truncated": True}
        if timed_out:
            break
    return {"folders": found, "searched": searched, "timed_out": timed_out, "truncated": False}


def browse(path: str, workspace_root: str, clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """The folder picker's listing: sub-folder names of ``path`` (default: the workspace's parent), MF folders marked. At most 3000 entries are
    looked at, 300 shown, within 2 s; ``truncated`` says the list is cut. Special (UNC) paths are refused before any filesystem call."""
    start = path.strip() or os.path.dirname(os.path.abspath(workspace_root))
    p = _clean_path(start, "path")
    if not os.path.isdir(p):
        raise SetupError(f"{p} is not a folder")
    t_end = clock() + BROWSE_BUDGET_S
    kids, cut = _children(p, lambda: clock() > t_end)
    kids = kids[:BROWSE_SHOW_MAX + 1]
    truncated = cut or len(kids) > BROWSE_SHOW_MAX
    kids = sorted(kids[:BROWSE_SHOW_MAX], key=lambda e: e.name.lower())             # cut first, then sort: never stat a huge folder
    dirs = []
    for e in kids:
        if clock() > t_end:
            truncated = True
            break
        dirs.append({"name": e.name, "path": e.path, "mf": is_mf_folder(e.path)})
    parent = os.path.dirname(p)
    return {"path": p, "parent": parent if parent != p else "", "is_mf": is_mf_folder(p), "dirs": dirs, "truncated": truncated}


def _ver(folder: str) -> str:
    from .discovery import _version
    return _version(Path(folder))


# ------------------------------------------------------------------------------------------------ read-only diagnostics
def env_report(environ: Mapping[str, str]) -> list[dict[str, Any]]:
    """The MF-related environment variables as the backend sees them (secret-like names are shown as set, never their value)."""
    names = list(ENV_NOTES) + sorted(k for k in environ if k.startswith("GTWB_MF_") and k not in ENV_NOTES)
    out = []
    for n in names:
        v = environ.get(n)
        is_set = v is not None and v != ""
        secret = any(h in n.lower() for h in _SECRET_HINT)
        shown = "" if not is_set else "[masked]" if secret else mask(str(v))[:300]
        out.append({"name": n, "set": is_set, "value": shown, "note": ENV_NOTES.get(n, "A Model Forensic bridge setting.")})
    return out


def locations(workspace_root: str, local: Mapping[str, Any], environ: Mapping[str, str], bridge: Bridge) -> list[dict[str, Any]]:
    """Every place the MF folder is looked up, highest first, and what each one said. The first one with a value decides (a wrong value is
    reported, the next one is not tried; discovery.py), so ``used`` is set on it when it is a real MF folder."""
    sib = os.path.abspath(os.path.join(workspace_root, os.pardir, SIBLING))
    rows = [("env GTWB_MF_PATH", (environ.get("GTWB_MF_PATH") or "").strip()),
            (f"config/{LOCAL_NAME} path (written by this tab)", str(local.get("path") or "").strip()),
            (f"env {ENV_PATH}", (environ.get(ENV_PATH) or "").strip()),
            (f"sibling folder {SIBLING}", sib)]
    winner = next(i for i, (_w, v) in enumerate(rows) if v)
    out = []
    for i, (what, value) in enumerate(rows):
        special = value.replace("/", "\\").startswith("\\\\")
        valid = bool(value) and not special and is_mf_folder(os.path.abspath(os.path.expanduser(os.path.expandvars(value))))
        state = "not set" if not value else "refused (network path)" if special else "ok" if valid else ("missing" if i == 3 and not os.path.isdir(value) else "not an MF folder")
        out.append({"what": what, "value": value, "state": state, "used": bool(bridge.found and i == winner and valid),
                    "overridden": bool(value) and i != winner})
    return out


def shadowed(local: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, str]:
    """GUI-written keys that a GTWB_MF_* variable overrides: key -> variable name."""
    return {k: SETTING_ENV[k] for k in KEYS if local.get(k) and (environ.get(SETTING_ENV[k]) or "").strip()}


def checkpoint_roots() -> list[str]:
    """``model.checkpoint_roots`` (folders the owner keeps checkpoints in), [] when the registry is not available."""
    try:
        from gtdebug_backend.settings.registry import get
        v = get("model.checkpoint_roots", [])
    except Exception:
        return []
    return [str(x) for x in v] if isinstance(v, list) else []


def refresh_registry() -> None:
    """The settings registry caches resolved values and does not watch config/mf.local.toml: drop the cache after a write."""
    try:
        from gtdebug_backend.settings.registry import registry
        registry().invalidate()
    except Exception:
        pass


def program_identity(prog: str) -> str:
    """``realpath|size|mtime_ns`` of a program, '' when it cannot be read. What was confirmed is this file, not just its name."""
    try:
        real = os.path.realpath(prog)
        st = os.stat(real)
    except OSError:
        return ""
    return f"{os.path.normcase(real)}|{st.st_size}|{st.st_mtime_ns}"


def confirm_changed(local: Mapping[str, Any], prog: str) -> bool:
    """True when ``prog`` is the confirmed path but no longer the confirmed file (replaced, rewritten, a symlink pointing elsewhere, or - for a
    program of an environment chosen here - no longer inside that environment)."""
    if os.path.normcase(str(local.get(CONFIRMED) or "")) != os.path.normcase(prog):
        return False
    if str(local.get(CONFIRMED_ID) or "") != program_identity(prog):
        return True
    venv = local.get("venv")
    if not isinstance(venv, str) or not venv:
        return False
    return V.is_special(venv) or not V.program_inside(prog, venv)       # a stored network path is never opened: it counts as changed


def confirm_state(local: Mapping[str, Any], bridge: Bridge) -> tuple[bool, bool]:
    """(needs, confirmed): a program that comes from a folder or command chosen in this tab (config/mf.local.toml), or that the automatic choice took
    from outside the MF folder (a parent .venv, $VIRTUAL_ENV), must be confirmed once, by its full path, before it is run (Test, doctor, download).
    The confirmation holds for that file only (``program_identity``). Values from the environment, the sibling folder or the settings need no
    confirmation: the owner set them where the backend runs."""
    needs = bool(bridge.argv) and ("config/mf.local.toml" in (bridge.source, bridge.command_source) or bridge.auto_confirm)
    prog = bridge.argv[0] if bridge.argv else ""
    ok = bool(prog) and os.path.normcase(str(local.get(CONFIRMED) or "")) == os.path.normcase(prog) and not confirm_changed(local, prog)
    return needs, ok
