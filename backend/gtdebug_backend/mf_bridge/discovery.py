"""Where Model Forensic (MF) is and how to start it (decision 0010). Reads files and the environment only; starts nothing.

Folder precedence (a value that is set but wrong is reported, never skipped): setting ``mf.path``, environment ``GTDEBUG_MF_PATH``,
the sibling folder ``<workspace>/../model_forensic_pipeline_v2``, else off. Command: setting ``mf.command``, else the ``mf`` program of
MF's own ``.venv``, else ``mf`` on the PATH. Download folder: setting ``mf.cache_dir``, else what MF itself would use (config/storage.local.yaml
``artifacts_dir``, MF_DATA_DIR, model-forensic.yaml ``data_dir``, else ``.mf``), the artifacts folder of it.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .mask import mask

SIBLING = "model_forensic_pipeline_v2"
ENV_PATH = "GTDEBUG_MF_PATH"
MAX_COMMAND_ITEMS = 32


@dataclass(frozen=True)
class Config:
    """The ``mf.*`` settings."""
    enabled: bool = True
    path: str = ""
    command: str = ""
    cache_dir: str = ""
    timeout_s: int = 7200


@dataclass(frozen=True)
class Bridge:
    """What discovery found. ``available`` = the tab and the routes are on (enabled and an MF folder found)."""
    enabled: bool
    found: bool
    path: str = ""
    source: str = ""            # where the folder came from: setting mf.path | env GTDEBUG_MF_PATH | sibling folder
    reason: str = ""            # why it is not found / not runnable (shown in the tab)
    version: str = ""
    argv: tuple[str, ...] | None = None
    command_source: str = ""
    cache_dir: str = ""
    cache_source: str = ""
    timeout_s: int = 7200

    @property
    def available(self) -> bool:
        return self.enabled and self.found

    @property
    def runnable(self) -> bool:
        return self.available and self.argv is not None

    def public(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "found": self.found, "available": self.available, "runnable": self.runnable,
                "path": self.path, "source": self.source, "reason": self.reason, "version": self.version,
                "command": [mask(x) for x in self.argv] if self.argv else None, "command_source": self.command_source,
                "cache_dir": self.cache_dir, "cache_source": self.cache_source, "timeout_s": self.timeout_s}


def load_config(getter: Callable[[str, Any], Any] | None = None) -> Config:
    """The settings through the registry (the declared defaults when it is not available)."""
    if getter is None:
        try:
            from ..settings.registry import get as getter
        except ImportError:
            getter = None
    d = Config()

    def val(key: str, default: Any) -> Any:
        v = getter(key, default) if getter is not None else default
        return default if v is None else v

    try:
        timeout = int(val("mf.timeout_s", d.timeout_s))
    except (TypeError, ValueError):
        timeout = d.timeout_s
    return Config(enabled=bool(val("mf.enabled", d.enabled)), path=str(val("mf.path", "")).strip(),
                  command=str(val("mf.command", "")).strip(), cache_dir=str(val("mf.cache_dir", "")).strip(),
                  timeout_s=max(30, min(86400, timeout)))


def is_mf_folder(p: str | Path) -> bool:
    q = Path(p)
    return (q / "backend" / "pyproject.toml").is_file() and (q / "backend" / "src" / "model_forensic").is_dir()


def _version(folder: Path) -> str:
    try:
        with open(folder / "backend" / "pyproject.toml", "rb") as fh:
            v = tomllib.load(fh).get("project", {}).get("version", "")
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    return v if isinstance(v, str) and len(v) <= 40 else ""


def _folder(cfg: Config, workspace_root: str, environ: Mapping[str, str]) -> tuple[str, str, str]:
    """(folder, source, problem). A configured value that is not an MF folder gives a problem, not the next candidate."""
    env = (environ.get(ENV_PATH) or "").strip()
    for value, source in ((cfg.path, "setting mf.path"), (env, f"environment {ENV_PATH}")):
        if value:
            p = os.path.abspath(os.path.expanduser(os.path.expandvars(value)))
            if is_mf_folder(p):
                return p, source, ""
            return "", source, f"{source} = {value!r} is not a Model Forensic folder (no backend/pyproject.toml and backend/src/model_forensic)"
    sib = os.path.abspath(os.path.join(workspace_root, os.pardir, SIBLING))
    if is_mf_folder(sib):
        return sib, "sibling folder", ""
    return "", "", f"no Model Forensic folder: set mf.path or {ENV_PATH}, or put {SIBLING} next to this workspace"


def parse_command(text: str) -> list[str]:
    """A command line (split without a shell) or a JSON list of strings. Raises ValueError."""
    t = text.strip()
    if t.startswith("["):
        try:
            items = json.loads(t)
        except (ValueError, RecursionError) as e:
            raise ValueError(f"mf.command is not a JSON list: {e!s:.100}") from None
        if not isinstance(items, list) or not items or not all(isinstance(x, str) and x for x in items):
            raise ValueError("mf.command: a non-empty JSON list of strings")
    else:
        try:
            items = [x.strip("\"'") if os.name == "nt" else x for x in shlex.split(t, posix=os.name != "nt")]
        except ValueError as e:
            raise ValueError(f"mf.command: {e}") from None
    if not items or len(items) > MAX_COMMAND_ITEMS or any("\0" in x for x in items):
        raise ValueError("mf.command: empty, too long or with a NUL character")
    return items


def _program(first: str, folder: str) -> str | None:
    if os.path.isabs(first):
        return first if os.path.isfile(first) else None
    if os.sep in first or (os.altsep and os.altsep in first):
        full = os.path.join(folder, first)
        return full if os.path.isfile(full) else None
    return shutil.which(first)


def _command(cfg: Config, folder: str) -> tuple[tuple[str, ...] | None, str, str]:
    """(argv prefix, where it came from, problem)."""
    if cfg.command:
        try:
            items = parse_command(cfg.command)
        except ValueError as e:
            return None, "setting mf.command", str(e)
        prog = _program(items[0], folder)
        if prog is None:
            return None, "setting mf.command", f"mf.command: program {items[0]!r} not found"
        return (prog, *items[1:]), "setting mf.command", ""
    for rel in (".venv/bin/mf", ".venv/Scripts/mf.exe", ".venv/Scripts/mf"):
        p = os.path.join(folder, *rel.split("/"))
        if os.path.isfile(p):
            return (p,), "the .venv of the Model Forensic folder", ""
    found = shutil.which("mf")
    if found:
        return (found,), "mf on the PATH", ""
    return None, "", "no 'mf' program: create the Model Forensic .venv (see its README) or set mf.command"


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:200_000]
    except OSError:
        return ""


def _clean(v: str) -> str:
    v = re.sub(r"[ \t]+#.*$", "", v.strip()).strip().strip("\"'")
    return "" if v in ("", "~", "null", "None") or v.startswith("#") else v


def _top(text: str, key: str) -> str:
    """A top-level (column 0) ``key: value`` of a small YAML file (no YAML parser: simple scalars only), else ''."""
    m = re.search(rf"^{re.escape(key)}[ \t]*:[ \t]*(.*?)[ \t]*$", text, re.M)
    return _clean(m.group(1)) if m else ""


def _nested(text: str, block: str, key: str) -> str:
    """``key`` inside the top-level mapping ``block`` (indented lines only), else ''."""
    inside = False
    for line in text.splitlines():
        if re.match(rf"^{re.escape(block)}[ \t]*:[ \t]*(#.*)?$", line):
            inside = True
        elif inside and line.strip() and not line.startswith((" ", "\t", "#")):
            inside = False
        elif inside:
            m = re.match(rf"^[ \t]+{re.escape(key)}[ \t]*:[ \t]*(.*?)[ \t]*$", line)
            if m:
                return _clean(m.group(1))
    return ""


def _under(home: str, p: str) -> str:
    q = os.path.expanduser(os.path.expandvars(p))
    return os.path.abspath(q if os.path.isabs(q) else os.path.join(home, q))


def cache_dir(cfg: Config, folder: str, environ: Mapping[str, str]) -> tuple[str, str]:
    """(MF's artifacts folder, where that came from). Follows MF's ``Settings.load``: relative paths resolve under MF_HOME (default: the MF
    folder); ``storage.artifacts_dir`` of config/storage.local.yaml wins over the one in the config file (MF_CONFIG, default
    model-forensic.yaml), which wins over ``<data_dir>/artifacts`` (MF_DATA_DIR over the file's top-level ``data_dir``, default .mf).
    Not covered (set ``mf.cache_dir`` then): YAML flow style / anchors, a --config given on MF's own command line, Settings -> Storage
    edits of a running MF server that are not in the file."""
    home = _under(folder, environ["MF_HOME"]) if (environ.get("MF_HOME") or "").strip() else folder
    if cfg.cache_dir:
        return _under(home, cfg.cache_dir), "setting mf.cache_dir"
    cfg_file = _under(home, (environ.get("MF_CONFIG") or "").strip() or "model-forensic.yaml")
    main = _text(Path(cfg_file))
    for text, src in ((_text(Path(home) / "config" / "storage.local.yaml"), "config/storage.local.yaml"), (main, os.path.basename(cfg_file))):
        art = _nested(text, "storage", "artifacts_dir")
        if art:
            return _under(home, art), f"{src} storage.artifacts_dir"
    data = (environ.get("MF_DATA_DIR") or "").strip()
    src = "MF_DATA_DIR"
    if not data:
        data, src = _top(main, "data_dir"), f"{os.path.basename(cfg_file)} data_dir"
    if not data:
        data, src = ".mf", "default .mf"
    return os.path.join(_under(home, data), "artifacts"), src


def discover(cfg: Config, workspace_root: str, environ: Mapping[str, str] | None = None) -> Bridge:
    env = os.environ if environ is None else environ
    if not cfg.enabled:
        return Bridge(enabled=False, found=False, reason="switched off (setting mf.enabled)", timeout_s=cfg.timeout_s)
    folder, source, problem = _folder(cfg, workspace_root, env)
    if not folder:
        return Bridge(enabled=True, found=False, source=source, reason=problem, timeout_s=cfg.timeout_s)
    argv, csrc, cproblem = _command(cfg, folder)
    cdir, dsrc = cache_dir(cfg, folder, env)
    return Bridge(enabled=True, found=True, path=folder, source=source, reason=cproblem, version=_version(Path(folder)), argv=argv,
                  command_source=csrc, cache_dir=cdir, cache_source=dsrc, timeout_s=cfg.timeout_s)
