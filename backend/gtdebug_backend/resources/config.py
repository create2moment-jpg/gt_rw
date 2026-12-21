"""Cache configuration (W24 §2): one fixed cache root, disk / RAM limits, namespace quotas, prefetch and sources.

Resolution order (later wins):
  1. built-in safe defaults (``DEFAULTS``)
  2. ``config/cache.toml`` of the workspace (or the file given to :func:`load_config`)
  3. the W25 user settings file (``resources.cache_root``, ``resources.prefetch.enabled``, ...; settings/userfile.py)
  4. env ``GTWB_CACHE_ROOT`` (cache root only) and ``GTWB_CACHE_CONFIG`` (path of the toml)
  5. the per-cache limits file ``<cache_root>/settings.json`` (limits changed in the Resources or Settings tab;
     never in the repo). These limits are settings of the W25 registry (``SETTINGS``, store = cache_root).
  6. env ``GTWB_RESOURCES_<SECTION>_<KEY>`` for a limit (W25 env layer)

Default cache root (Linux first):
  Linux / other POSIX  ``$XDG_CACHE_HOME/gt_workbench`` or ``~/.cache/gt_workbench``
  macOS                ``~/Library/Caches/gt_workbench``
  Windows              ``%LOCALAPPDATA%\\gt_workbench\\cache``

Refused roots (:func:`root_problems`): inside or containing the read-only reference project, inside or containing the
workspace git repository, a filesystem root, the home directory itself. Comparisons are case-sensitive on POSIX and
case-insensitive on Windows (``os.path.normcase``).

Capture output (owner decision 2026-11-30): eval-time captures write their bundles straight into the cache's
``bundles`` namespace; :func:`capture_run_dir` is the resolver the capture adapter calls (stdlib only, no backend
import beyond this module).
"""
from __future__ import annotations

import copy
import json
import os
import posixpath
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

from .. import workspace

WS = workspace.root()
DEFAULT_CONFIG_FILE = workspace.data_path("config", "cache.toml")
SETTINGS_FILE = "settings.json"
NAMESPACES = ("raw", "bundles", "derived", "thumbs")
GB = 1024 ** 3
MB = 1024 ** 2
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")

DEFAULTS: dict[str, Any] = {
    "cache": {"root": "", "forbidden_roots": []},
    "disk": {"max_gb": 50.0, "min_free_gb": 20.0,
             "quota_gb": {"raw": 35.0, "bundles": 25.0, "derived": 8.0, "thumbs": 2.0},
             "running_stale_after_h": 6.0},
    "ram": {"max_mb": 4096, "min_free_mb": 512},
    "browser": {"max_mb": 512},
    "prefetch": {"enabled": True, "frames_ahead": 3, "frames_behind": 1, "workers": 2, "queue_max": 64},
    "runs": {"attach_cache_bundles": True, "search_paths": []},
    "sources": {},
}
# limits a user may change at run time (PUT /api/x/resources/limits); everything else needs the toml
LIMIT_KEYS = {
    ("disk", "max_gb"): (0.1, 100_000.0), ("disk", "min_free_gb"): (0.0, 100_000.0),
    ("ram", "max_mb"): (64, 1_048_576), ("ram", "min_free_mb"): (0, 1_048_576), ("browser", "max_mb"): (16, 65_536),
    ("prefetch", "frames_ahead"): (0, 64), ("prefetch", "frames_behind"): (0, 64),
    ("prefetch", "workers"): (1, 16), ("prefetch", "queue_max"): (1, 4096),
}


_LIMIT_DOC = {
    "disk.max_gb": ("Disk cache max", "GB", "All L1 namespaces together."),
    "disk.min_free_gb": ("Min free disk", "GB", "Never fill the drive below this (evict first, else serve uncached)."),
    "ram.max_mb": ("RAM budget", "MB", "All backend RAM caches together (ResourceRegistry)."),
    "ram.min_free_mb": ("Min free RAM", "MB", "Shed RAM caches when the machine has less free memory."),
    "browser.max_mb": ("Browser frame buffer", "MB", "L3 client frame buffer budget (core/frameBuffer.js)."),
    "prefetch.frames_ahead": ("Server read-ahead frames ahead", "frames", "Backend prefetch of upcoming frames."),
    "prefetch.frames_behind": ("Server read-ahead frames behind", "frames", "Backend prefetch of previous frames."),
    "prefetch.workers": ("Prefetch workers", "threads", "Background read-ahead threads."),
    "prefetch.queue_max": ("Prefetch queue", "items", "Maximum queued read-ahead items."),
}
# Settings registry (W25, backend/gtdebug_backend/settings): the limits keep their file next to the cache they govern
# (<cache_root>/settings.json, store = cache_root), so the Resources tab and the Settings tab edit one store.
SETTINGS: list[dict] = [
    {"key": "resources.cache_root", "type": "str", "default": "", "label": "Cache root", "apply": "restart",
     "description": "One fixed folder for everything fetched or derived. Empty = per-user default "
                    "(Linux ~/.cache/gt_workbench). Refused inside the reference project or this repository.",
     "repo": ("cache.toml", "cache.root"), "env": ("GTWB_CACHE_ROOT",), "owner": "backend/gtdebug_backend/resources/config.py"},
    *[{"key": f"resources.{lk}", "type": "int" if isinstance(lo, int) and isinstance(hi, int) else "float",
       "default": DEFAULTS[lk.split(".")[0]][lk.split(".")[1]], "min": lo, "max": hi,
       "label": _LIMIT_DOC[lk][0], "unit": _LIMIT_DOC[lk][1], "description": _LIMIT_DOC[lk][2],
       "repo": ("cache.toml", lk), "store": "cache_root", "limit": lk,
       "env": ("GTWB_RAM_MAX_MB",) if lk == "ram.max_mb" else (), "owner": "backend/gtdebug_backend/resources/api.py"}
      for (lk, (lo, hi)) in ((f"{a}.{b}", r) for (a, b), r in LIMIT_KEYS.items())],
    *[{"key": f"resources.disk.quota_gb.{ns}", "type": "float", "default": DEFAULTS["disk"]["quota_gb"][ns], "min": 0.0,
       "max": 100_000.0, "unit": "GB", "label": f"Quota {ns}", "description": f"Disk quota of the {ns} namespace.",
       "repo": ("cache.toml", f"disk.quota_gb.{ns}"), "store": "cache_root", "limit": f"disk.quota_gb.{ns}",
       "owner": "backend/gtdebug_backend/resources/disk.py"} for ns in NAMESPACES],
    {"key": "resources.prefetch.enabled", "type": "bool", "default": True, "label": "Server prefetch",
     "description": "Read ahead neighbouring frames on the backend (OS page cache, source datums L0 -> L1).",
     "repo": ("cache.toml", "prefetch.enabled"), "apply": "restart", "owner": "backend/gtdebug_backend/resources/prefetch.py"},
    {"key": "resources.disk.auto_evict_captures", "type": "bool", "default": False, "label": "Auto-evict captures",
     "description": "Capture bundles are not regenerable: gc deletes them only when this is on.",
     "repo": ("cache.toml", "disk.auto_evict_captures"), "apply": "restart",
     "owner": "backend/gtdebug_backend/resources/disk.py"},
]
# user-file keys (not limits) that load_config merges: settings key -> (section, key)
USER_KEYS = {"resources.prefetch.enabled": ("prefetch", "enabled"),
             "resources.disk.auto_evict_captures": ("disk", "auto_evict_captures")}


class ConfigError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------------- paths


def default_cache_root(env: dict[str, str] | None = None, platform: str | None = None,
                       home: str | None = None) -> str:
    """Per-user cache folder; ``platform`` / ``home`` are injectable so the POSIX branch is testable anywhere."""
    env = dict(os.environ) if env is None else env
    platform = platform or sys.platform
    home = home or os.path.expanduser("~")
    if platform.startswith("win"):
        base = env.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
        return os.path.join(base, "gt_workbench", "cache")
    # POSIX rules via posixpath, so this branch is pure logic and testable on any OS
    if platform == "darwin":
        return posixpath.join(home, "Library", "Caches", "gt_workbench")
    xdg = env.get("XDG_CACHE_HOME")
    if xdg and posixpath.isabs(xdg):  # the XDG spec says relative values are invalid and must be ignored
        return posixpath.join(xdg, "gt_workbench")
    return posixpath.join(home, ".cache", "gt_workbench")


def _norm(p: str | os.PathLike) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(p))))


def is_inside(path: str | os.PathLike, root: str | os.PathLike) -> bool:
    """``path`` equals or lies below ``root`` (symlinks resolved; case rules of the platform)."""
    p, r = _norm(path), _norm(root)
    if p == r:
        return True
    return p.startswith(r.rstrip(os.sep) + os.sep)


def reference_root(ws: Path = WS) -> str | None:
    """The read-only reference project from config/reference_project.toml (None when not configured)."""
    p = None
    for name in ("reference_project.toml", "reference_project.local.toml"):  # the local file (per machine) wins
        try:
            with open(ws / "config" / name, "rb") as fh:
                p = (tomllib.load(fh).get("reference") or {}).get("path") or p
        except (OSError, tomllib.TOMLDecodeError):
            continue
    override = os.environ.get("GTDEBUG_REFERENCE_PATH")
    if override and (not p or not os.path.exists(p)) and os.path.exists(override):
        p = override
    return p or None


def git_repo_root(start: Path = WS) -> str:
    """Top of the git repository containing ``start`` (``start`` itself when there is none)."""
    cur = start.resolve()
    for d in (cur, *cur.parents):
        if (d / ".git").exists():
            return str(d)
    return str(cur)


def forbidden_roots(cfg: dict | None = None, ws: Path = WS) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    ref = reference_root(ws)
    if ref:
        out.append(("reference project (read-only)", ref))
    out.append(("workspace git repository", git_repo_root(ws)))
    for p in ((cfg or {}).get("cache") or {}).get("forbidden_roots") or []:
        out.append(("configured forbidden root", str(p)))
    env_ref = os.environ.get("GTWB_REFERENCE_ROOT")
    if env_ref:
        out.append(("reference project (GTWB_REFERENCE_ROOT)", env_ref))
    return out


def root_problems(root: str, forbidden: list[tuple[str, str]], home: str | None = None) -> list[str]:
    """Why ``root`` must not be the cache root (empty list = acceptable)."""
    probs: list[str] = []
    if not root:
        return ["cache root is empty"]
    if not os.path.isabs(root):
        probs.append(f"cache root must be an absolute path: {root!r}")
        return probs
    n = _norm(root)
    if os.path.dirname(n) == n or re.fullmatch(r"[a-z]:\\?", n):
        probs.append(f"cache root is a filesystem root: {root}")
    if home and _norm(home) == n:
        probs.append(f"cache root is the home directory itself: {root}")
    for what, f in forbidden:
        if not f:
            continue
        if is_inside(root, f):
            probs.append(f"cache root {root} is inside the {what} {f}")
        elif is_inside(f, root):
            probs.append(f"cache root {root} contains the {what} {f}")
    return probs


# ---------------------------------------------------------------------------------------------------------------- load


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def read_settings(root: str) -> dict:
    try:
        with open(os.path.join(root, SETTINGS_FILE), encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load_config(path: str | os.PathLike | None = None, env: dict[str, str] | None = None,
                overrides: dict | None = None, ws: Path = WS) -> dict:
    """The effective configuration: dict with the DEFAULTS structure plus ``cache.root`` (absolute),
    ``cache.problems`` (refusal reasons, empty = usable) and ``cache.config_file``."""
    env_given = env
    env = dict(os.environ) if env is None else env
    cfg = copy.deepcopy(DEFAULTS)
    cfile = Path(path) if path else Path(env.get("GTWB_CACHE_CONFIG") or DEFAULT_CONFIG_FILE)
    if cfile.is_file():
        try:
            with open(cfile, "rb") as fh:
                cfg = _merge(cfg, tomllib.load(fh))
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{cfile}: {e}") from e
    if overrides:
        cfg = _merge(cfg, overrides)
    # W25 user settings file (only for the real environment or an env naming the file explicitly)
    from ..settings import userfile as U
    uvals = U.read(U.user_file_path(env))[0]["values"] if U.should_read(None if env_given is None else env) else {}
    for skey, (sec, key) in USER_KEYS.items():
        if isinstance(uvals.get(skey), bool):
            cfg[sec][key] = uvals[skey]
    root = env.get("GTWB_CACHE_ROOT") or uvals.get("resources.cache_root") or cfg["cache"].get("root") \
        or default_cache_root(env)
    root = os.path.abspath(os.path.expanduser(os.path.expandvars(str(root))))
    cfg["cache"]["root"] = root
    cfg["cache"]["config_file"] = str(cfile) if cfile.is_file() else None
    cfg["cache"]["problems"] = root_problems(root, forbidden_roots(cfg, ws), home=os.path.expanduser("~"))
    if not cfg["cache"]["problems"]:
        user = read_settings(root)
        if user.get("limits"):
            cfg = _merge(cfg, _limits_tree(user["limits"]))
    # W25 env layer above the user limits: GTWB_RESOURCES_<SECTION>_<KEY> (e.g. GTWB_RESOURCES_DISK_MAX_GB)
    env_limits, cfg["cache"]["env_problems"] = env_limit_overrides(env)
    if env_limits:
        cfg = _merge(cfg, _limits_tree(env_limits))
    return cfg


def env_limit_overrides(env: dict[str, str]) -> tuple[dict, list[str]]:
    flat: dict[str, Any] = {}
    for sec, key in LIMIT_KEYS:
        name = "GTWB_RESOURCES_" + f"{sec}_{key}".upper()
        if env.get(name):
            flat[f"{sec}.{key}"] = env[name]
    for ns in NAMESPACES:
        name = f"GTWB_RESOURCES_DISK_QUOTA_GB_{ns.upper()}"
        if env.get(name):
            flat[f"disk.quota_gb.{ns}"] = env[name]
    parsed: dict[str, Any] = {}
    for k, v in flat.items():
        try:
            parsed[k] = float(v)
        except ValueError:
            parsed[k] = v
    clean, probs = validate_limits(parsed)
    return clean, probs


def _limits_tree(flat: dict) -> dict:
    """{"disk.max_gb": 10, "disk.quota_gb.raw": 5} -> nested dict (unknown keys dropped)."""
    out: dict = {}
    for k, v in (flat or {}).items():
        parts = str(k).split(".")
        if tuple(parts) in LIMIT_KEYS or (parts[:2] == ["disk", "quota_gb"] and len(parts) == 3 and parts[2] in NAMESPACES):
            d = out
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = v
    return out


def limits_view(cfg: dict) -> dict:
    """Flat view of the user-changeable limits (what GET /limits returns)."""
    out: dict[str, Any] = {}
    for sec, key in LIMIT_KEYS:
        out[f"{sec}.{key}"] = cfg[sec][key]
    for ns in NAMESPACES:
        out[f"disk.quota_gb.{ns}"] = cfg["disk"]["quota_gb"].get(ns, 0.0)
    return out


def validate_limits(patch: dict) -> tuple[dict, list[str]]:
    """(clean flat dict, problems) for a PUT /limits body."""
    clean: dict[str, Any] = {}
    probs: list[str] = []
    if not isinstance(patch, dict):
        return {}, ["body must be an object of 'section.key': value"]
    for k, v in patch.items():
        parts = str(k).split(".")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            probs.append(f"{k}: expected a number, got {v!r}")
            continue
        if tuple(parts) in LIMIT_KEYS:
            lo, hi = LIMIT_KEYS[(parts[0], parts[1])]
            if not lo <= v <= hi:
                probs.append(f"{k}: {v} outside [{lo}, {hi}]")
                continue
            clean[k] = int(v) if isinstance(lo, int) and isinstance(hi, int) else float(v)
        elif parts[:2] == ["disk", "quota_gb"] and len(parts) == 3 and parts[2] in NAMESPACES:
            if not 0 <= v <= 100_000:
                probs.append(f"{k}: {v} outside [0, 100000]")
                continue
            clean[k] = float(v)
        else:
            probs.append(f"{k}: not a changeable limit")
    return clean, probs


def apply_limits(cfg: dict, clean: dict) -> dict:
    return _merge(cfg, _limits_tree(clean))


def save_settings(root: str, limits: dict) -> str:
    """Persist user limits to <root>/settings.json atomically (never in the repository)."""
    from .disk import atomic_write_bytes

    path = os.path.join(root, SETTINGS_FILE)
    cur = read_settings(root)
    cur["limits"] = {**(cur.get("limits") or {}), **limits}
    cur["schema"] = "gtwb.cache.settings/1"
    atomic_write_bytes(path, json.dumps(cur, indent=2, sort_keys=True).encode("utf-8"))
    return path


def remove_settings(root: str, keys: list[str]) -> str:
    """Drop user limits from <root>/settings.json (Settings tab reset); the repo / default values apply again."""
    from .disk import atomic_write_bytes

    path = os.path.join(root, SETTINGS_FILE)
    cur = read_settings(root)
    lim = dict(cur.get("limits") or {})
    for k in keys:
        lim.pop(k, None)
    cur["limits"] = lim
    cur["schema"] = "gtwb.cache.settings/1"
    atomic_write_bytes(path, json.dumps(cur, indent=2, sort_keys=True).encode("utf-8"))
    return path


# ---------------------------------------------------------------------------------------------------------------- capture


def bundles_dir(cfg: dict | None = None) -> str:
    cfg = cfg or load_config()
    return os.path.join(cfg["cache"]["root"], "bundles")


def capture_run_dir(run_id: str, *, config_path: str | os.PathLike | None = None,
                    env: dict[str, str] | None = None, create_parent: bool = True) -> Path:
    """Default output folder of a capture run: ``<cache_root>/bundles/<run_id>``.

    For adapters/capture (run_capture, ``--no-model`` sensor export, recorder, patches). Raises ConfigError when the
    configured cache root is unsafe (inside the reference / the workspace repo, ...) or the run id is invalid. The
    run folder itself is not created (the bundle writer refuses existing folders unless overwriting).
    """
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id) or run_id.startswith(("_", ".")):
        raise ConfigError(f"invalid run id {run_id!r}")
    cfg = load_config(config_path, env=env)
    if cfg["cache"]["problems"]:
        raise ConfigError("cache root refused: " + "; ".join(cfg["cache"]["problems"]))
    parent = Path(cfg["cache"]["root"]) / "bundles"
    if create_parent:
        parent.mkdir(parents=True, exist_ok=True)
    return parent / run_id
