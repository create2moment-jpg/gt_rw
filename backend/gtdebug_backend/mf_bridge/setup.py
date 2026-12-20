"""Setup of the Model Forensic bridge from the GUI (decision 0010, addendum "Setup from the tab"). Stdlib only.

What the GUI may write, and nothing else: ``path`` (an MF folder, checked with ``is_mf_folder``), ``command`` (one of the *candidates* detected
here, chosen by id; the server never accepts a command string) and ``cache_dir`` (an existing directory) into the git-ignored
``config/mf.local.toml``, written atomically. Everything else here only reads: where discovery looked, the MF-related environment variables
(secret-like ones masked), a bounded search for MF folders and the detected command candidates.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .discovery import ENV_PATH, SIBLING, Bridge, is_mf_folder
from .mask import mask

LOCAL_NAME = "mf.local.toml"
KEYS = ("path", "command", "cache_dir")
CONFIRMED = "confirmed_command"       # written by the tab: the program the owner confirmed (full path); not a setting
_WRITE_LOCK = threading.Lock()
_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
SETTING_ENV = {"path": "GTWB_MF_PATH", "command": "GTWB_MF_COMMAND", "cache_dir": "GTWB_MF_CACHE_DIR"}
MAX_PATH = 1024
SEARCH_BUDGET_S = 2.5
SEARCH_MAX_RESULTS = 20
BROWSE_BUDGET_S = 2.0
BROWSE_SCAN_MAX = 3000
BROWSE_SHOW_MAX = 300
HOME_CHILDREN_MAX = 80
SCRIPTS = (".venv/bin/mf", ".venv/Scripts/mf.exe", ".venv/Scripts/mf")

# MF-related environment variables and what each one does to the result.
ENV_NOTES = {
    "GTWB_MF_PATH": "Wins over everything else for the MF folder (also over what you choose here).",
    "GTWB_MF_COMMAND": "Wins over the command chosen here.",
    "GTWB_MF_CACHE_DIR": "Wins over the download folder chosen here.",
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
    if value.replace("/", "\\").startswith("\\\\"):
        raise SetupError("network (UNC) and device paths are not accepted: use a local folder")


def _clean_path(value: str, what: str) -> str:
    v = (value or "").strip()
    if not v or len(v) > MAX_PATH or "\0" in v:
        raise SetupError(f"{what}: a path of at most 1024 characters")
    refuse_special(v)
    p = os.path.abspath(os.path.expanduser(v))
    refuse_special(p)
    return p


def owned_by_me(p: str) -> bool:
    """POSIX: the folder belongs to the current user (a planted program in somebody else's folder is not offered). Always true elsewhere."""
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return True
    try:
        return os.stat(p).st_uid == getuid()
    except OSError:
        return False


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


# ------------------------------------------------------------------------------------------------ command candidates
def command_candidates(folder: str, which: Callable[[str], str | None] = shutil.which) -> list[dict[str, Any]]:
    """The ``mf`` programs that could start MF for ``folder``: ``{id, label, program, exists, argv}`` (argv is internal, see ``public_candidate``)."""
    out: list[dict[str, Any]] = []
    for cid, label, base in (("folder_venv", "the .venv of the MF folder", ""), ("backend_venv", "the .venv of MF's backend folder", "backend")):
        parts = [folder, *([base] if base else [])]
        shown = os.path.join(*parts, *SCRIPTS[1 if os.name == "nt" else 0].split("/"))      # where it would be, when none exists
        found = next((p for p in (os.path.join(*parts, *rel.split("/")) for rel in SCRIPTS) if os.path.isfile(p)), "")
        out.append({"id": cid, "label": label, "program": found or shown, "exists": bool(found), "argv": [found] if found else []})
    w = which("mf")
    out.append({"id": "path", "label": "mf on the PATH of the backend", "program": w or "mf", "exists": bool(w), "argv": [w] if w else []})
    return out


def public_candidate(c: Mapping[str, Any]) -> dict[str, Any]:
    return {k: c[k] for k in ("id", "label", "program", "exists")}


def pick_candidate(folder: str, cid: str) -> list[str]:
    """The argv of the candidate ``cid`` for ``folder``. A string that is not the id of an existing candidate is refused."""
    for c in command_candidates(folder):
        if c["id"] == cid:
            if not c["exists"]:
                raise SetupError(f"command candidate {cid!r} does not exist here ({c['program']})")
            return list(c["argv"])
    raise SetupError("command_id: one of " + ", ".join(c["id"] for c in command_candidates(folder)) + ", or 'auto'")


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


_RISKY_NAMES = ("downloads", "desktop", "temp", "tmp", "dropbox", "google drive", "googledrive", "icloud drive", "iclouddrive", "box", "box sync", "pcloud")


def is_risky_place(path: str) -> bool:
    """A place where a planted folder is likely to come from (browser downloads, the desktop, temp folders, cloud-sync folders): MF folders
    there are not offered by "Detect folders" (they can still be chosen by typing or browsing)."""
    p = os.path.normcase(os.path.abspath(path))
    for t in {os.path.normcase(os.path.abspath(tempfile.gettempdir())), os.path.normcase("/tmp"), os.path.normcase("/var/tmp")}:
        if p == t or p.startswith(t.rstrip(os.sep) + os.sep):
            return True
    parts = [x.lower() for x in re.split(r"[\\/]+", p) if x]
    return any(x in _RISKY_NAMES or x.startswith("onedrive") or x.startswith("dropbox") for x in parts)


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
        from ..settings.registry import get
        v = get("model.checkpoint_roots", [])
    except Exception:
        return []
    return [str(x) for x in v] if isinstance(v, list) else []


def refresh_registry() -> None:
    """The settings registry caches resolved values and does not watch config/mf.local.toml: drop the cache after a write."""
    try:
        from ..settings.registry import registry
        registry().invalidate()
    except Exception:
        pass


def confirm_state(local: Mapping[str, Any], bridge: Bridge) -> tuple[bool, bool]:
    """(needs, confirmed): a program that comes from a folder or command chosen in this tab (config/mf.local.toml) must be confirmed once, by
    its full path, before it is run (Test, doctor, download). Values from the environment, the sibling folder or the settings need no confirmation:
    the owner set them where the backend runs."""
    needs = bool(bridge.argv) and "config/mf.local.toml" in (bridge.source, bridge.command_source)
    prog = bridge.argv[0] if bridge.argv else ""
    ok = bool(prog) and os.path.normcase(str(local.get(CONFIRMED) or "")) == os.path.normcase(prog)
    return needs, ok
