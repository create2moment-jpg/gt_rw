"""The per-user settings file (W25): location, reading and atomic writing. Stdlib only, no other backend imports
(resources/config.py and startup.py read it while the settings registry is still being built).

Location (first match):
  env ``GTWB_SETTINGS_FILE``                          explicit file (tests, several profiles on one machine)
  Linux / POSIX  ``$XDG_CONFIG_HOME/gt_workbench/settings.toml`` (else ``~/.config/gt_workbench/settings.toml``)
  Windows        ``%APPDATA%\\gt_workbench\\settings.toml``

Format (plain TOML, editing by hand is fine; written by the Settings tab)::

    schema = "gtwb.settings/1"
    auto = ["resources.ram.max_mb"]          # follow the hardware (auto) recommendation for these keys
    [values]
    "player.lidar.max_points" = 200000
    [run_overrides."real_dyo_gt_tiny_test"]
    "eval.score_thr" = 0.4

Keys are quoted dotted names so the file is a flat key -> value map per table.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import posixpath
import sys
import tempfile
import threading
import tomllib
from collections.abc import Mapping
from typing import Any

SCHEMA = "gtwb.settings/1"
ENV_FILE = "GTWB_SETTINGS_FILE"
_lock = threading.Lock()


def user_file_path(env: Mapping[str, str] | None = None, platform: str | None = None, home: str | None = None) -> str:
    environ: Mapping[str, str] = os.environ if env is None else env
    explicit = environ.get(ENV_FILE)
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    platform = platform or sys.platform
    home = home or os.path.expanduser("~")
    if platform.startswith("win"):
        base = environ.get("APPDATA") or os.path.join(home, "AppData", "Roaming")
        return os.path.join(base, "gt_workbench", "settings.toml")
    xdg = environ.get("XDG_CONFIG_HOME")
    if xdg and posixpath.isabs(xdg):   # the XDG spec: relative values are invalid and ignored
        return posixpath.join(xdg, "gt_workbench", "settings.toml")
    return posixpath.join(home, ".config", "gt_workbench", "settings.toml")


def should_read(env: Mapping[str, str] | None) -> bool:
    """Callers that take an injected ``env`` (tests) read the user file only when that env names one explicitly, so
    a test never picks up the developer's real settings."""
    return env is None or bool(env.get(ENV_FILE))


def read(path: str) -> tuple[dict, str | None]:
    """({"values": {...}, "run_overrides": {run: {...}}}, error or None). A missing file is empty, not an error."""
    try:
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
    except FileNotFoundError:
        return {"values": {}, "run_overrides": {}, "auto": []}, None
    except (OSError, ValueError, RecursionError) as e:      # ValueError: not TOML, not UTF-8, an absurd number
        return {"values": {}, "run_overrides": {}, "auto": []}, f"{path}: {e}"
    vals = raw.get("values") if isinstance(raw.get("values"), dict) else {}
    runs = raw.get("run_overrides") if isinstance(raw.get("run_overrides"), dict) else {}
    auto = [str(k) for k in raw.get("auto") or [] if isinstance(k, str)] if isinstance(raw.get("auto"), list) else []
    return {"values": dict(vals), "run_overrides": {str(k): dict(v) for k, v in runs.items() if isinstance(v, dict)},
            "auto": auto}, None


def value(key: str, env: Mapping[str, str] | None = None, default: Any = None) -> Any:
    """One user-file value (``default`` when unset or when the file must not be read for this ``env``)."""
    if not should_read(env):
        return default
    data, _err = read(user_file_path(env))
    return data["values"].get(key, default)


def toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError(f"non-finite float {v!r} cannot be stored")
        return repr(v)
    if isinstance(v, str):
        # A JSON string is a TOML basic string, except for escaped surrogate pairs (so: no ASCII escapes) and a raw DEL.
        return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    raise ValueError(f"cannot store {type(v).__name__} values")


def dumps(data: dict) -> str:
    lines = ["# GT Workbench user settings (Settings tab, W25). Precedence: defaults < solution < config/*.toml < this file",
             "# < env GTWB_<KEY> < per-run overrides. Editing by hand is fine; unknown keys are kept.",
             f"schema = {json.dumps(SCHEMA)}",
             "# keys that follow the hardware (auto) recommendation even where config/*.toml sets a value",
             f"auto = {toml_value(sorted(set(data.get('auto') or [])))}", "", "[values]"]
    for k in sorted(data.get("values") or {}):
        lines.append(f"{toml_value(k)} = {toml_value(data['values'][k])}")
    for run in sorted(data.get("run_overrides") or {}):
        vals = data["run_overrides"][run]
        if not vals:
            continue
        lines += ["", f"[run_overrides.{toml_value(run)}]"]
        for k in sorted(vals):
            lines.append(f"{toml_value(k)} = {toml_value(vals[k])}")
    return "\n".join(lines) + "\n"


def write(path: str, data: dict) -> str:
    """Atomic write (temp file in the same folder + replace); creates the folder."""
    text = dumps(data)
    tomllib.loads(text)   # never write a file that would not read back
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    with _lock:
        fd, tmp = tempfile.mkstemp(prefix=".settings.", suffix=".tmp", dir=d)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(tmp)
            raise
    return path
