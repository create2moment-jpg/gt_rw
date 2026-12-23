"""Settings registry (W25, docs/architecture/SETTINGS_DIAGNOSTICS_TRAINING_PROBE_DESIGN.md): every tunable parameter is
declared once, next to the module that uses it, and resolved through one precedence chain.

Declaration: a module lists ``SETTINGS = [dict(key=..., type=..., default=..., ...)]`` (plain data, no import of this
module) and is named in ``[provides].settings`` of a plugin manifest (kernel modules: ``DECLARING_MODULES``). Frontend-only settings are declared in
frontend/js/core/settingsSchema.js and registered at run time (``register_client``, POST /api/settings/schema).

Fields of a declaration:
  key          dotted name, e.g. ``player.lidar.max_points`` (group = first segment unless ``group`` is given)
  type         bool | int | float | str | enum | list
  default      built-in default
  label, description, unit
  min, max     numeric range (int / float; list items)
  choices      enum values
  items        list item type (str | int | float); ``lengths`` allowed list lengths, e.g. [0, 4]
  nullable     None is a valid value (shown as "off")
  scope        user (default) | run (may be overridden per run)
  apply        live | reload (reload the page / reopen the run) | restart (restart the backend)
  owner        module that consumes it
  repo         ("cache.toml", "disk.max_gb"): repo-wide default in config/<file> at a dotted path
  env          extra environment variable names (aliases, e.g. GTWB_PORT); ``GTWB_<KEY>`` always works
  store        user (the user settings file) | cache_root (``<cache_root>/settings.json`` limits, W24: limits stay
               with the cache they govern; ``limit`` names the limit key there)
  validate     callable(value, get) -> error string or None (``get(key)`` = prospective effective value)
  depends      keys whose change re-runs this key's validator
  readonly     True: never written over HTTP (PUT / import refuse it) and the user settings file is ignored for it; it can only
               come from the default, config/*.toml (``repo``) or the environment. For values that decide which program or
               folder the backend runs or reads (mf.command, mf.path).
  locked       True: belongs to this machine or user, or to security, so a solution cannot set it and it is not recorded with a run.
               Always true for the groups LOCKED_GROUPS, for ``readonly`` and for ``store`` cache_root.

Precedence (later wins): default < solution (the active solution file, gtdebug_backend.solutions) < hardware < repo
(config/*.toml) < user (settings file) < env GTWB_<KEY> < run (per-run override, scope=run only). ``resolve()`` reports the
winning layer of every key.
"""
from __future__ import annotations

import contextlib
import importlib
import json
import logging
import math
import os
import threading
import time
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import workspace
from . import userfile as U

if TYPE_CHECKING:
    from ..solutions.files import SolutionFiles

log = logging.getLogger("gtdebug.settings")

WS = workspace.root()
TYPES = ("bool", "int", "float", "str", "enum", "list")
SCOPES = ("user", "run")
APPLY = ("live", "reload", "restart")
LAYERS = ("default", "solution", "hardware", "repo", "user", "env", "run")
# Kernel modules only; every other declaration comes from [provides].settings of a plugin manifest (declarations()).
DECLARING_MODULES = (
    "gtdebug_backend.resources.config",
    "gtdebug_backend.startup",
    "gtdebug_backend.settings.catalog",
    "gtdebug_backend.jobs.core",
    "gtdebug_backend.perf.settings",
    "gtdebug_backend.plugins.settings",
    "gtdebug_backend.solutions.settings",
)
KERNEL_PLUGIN = "kernel.workbench"      # the plugin the kernel's and the browser's settings are listed under
LOCKED_GROUPS = ("resources", "gpu", "guard", "server", "compute", "ai")
# hardware (auto) layer: gtdebug_backend.hardware.recommendations() -> {key: {"value", "reason"}} (owned by the
# hardware module; imported lazily, absent = no layer). Some recommendation keys name a setting differently:
HARDWARE_ALIASES = {"resources.prefetch.ahead": "resources.prefetch.frames_ahead",
                    "resources.prefetch.behind": "resources.prefetch.frames_behind"}
HARDWARE_TTL_S = 300.0
GROUPS = [
    ("appearance", "Appearance", "Theme and layout density."),
    ("plot", "Plot and performance", "Points drawn, decimation, point size, colour field, filters, BEV range, "
                                     "read-ahead and play speed."),
    ("camera", "Camera", "Native image or a virtual pinhole view rectified from the calibration."),
    ("eval", "Evaluation", "Defaults of the analysis thresholds; the URL (score, dist, cls, st) still overrides."),
    ("ai", "Local AI", "OpenAI-compatible local assistant (Insights & AI tab); localhost only unless allow_remote."),
    ("resources", "Resources", "RAM and disk budgets, cache root, prefetch (W24 data cache)."),
    ("gpu", "GPU", "VRAM budget, replay batch, precision and torch.compile of GPU work (live replay, probes)."),
    ("guard", "Guard", "Pressure handling: advise only, or adjust automatically and restore; keys never adjusted."),
    ("server", "Server", "Backend port, workers and start-up."),
    ("model", "Model configs", "Where the config pickers read the model configs from (config_collection.py)."),
    ("compute", "Compute", "Batch size and data workers of evaluations, validations and exports (Run Control)."),
    ("advanced", "Advanced", "Debug logging, performance overlay, diagnostics window."),
]
GROUP_IDS = [g[0] for g in GROUPS]
REPO_ENV = {"cache.toml": "GTWB_CACHE_CONFIG"}
CACHE_TTL_S = 0.5
# keys of the user file that are not settings: the variables of Settings > Paths & variables (paths_page). PUT, import, export and
# solutions do not touch them; only their own gated route does.
PRIVATE_PREFIX = "paths.var."


class SettingError(ValueError):
    def __init__(self, problems: dict[str, str]):
        super().__init__("; ".join(f"{k}: {v}" for k, v in problems.items()))
        self.problems = problems


@dataclass
class Setting:
    key: str
    type: str
    default: Any
    label: str = ""
    description: str = ""
    group: str = ""
    unit: str = ""
    min: float | None = None
    max: float | None = None
    choices: list | None = None
    items: str | None = None
    lengths: list | None = None
    nullable: bool = False
    scope: str = "user"
    apply: str = "live"
    owner: str = ""
    repo: tuple | None = None
    env: tuple = ()
    store: str = "user"
    limit: str | None = None
    validate: Callable | None = None
    depends: tuple = ()
    readonly: bool = False
    locked: bool = False
    plugin: str = KERNEL_PLUGIN     # id of the plugin that declares it
    action: dict | None = None      # {"tab", "label", "state"?}: a button in the Settings row that opens the tab that edits this key
    origin: str = "backend"
    extra: dict = field(default_factory=dict)

    @property
    def env_var(self) -> str:
        return env_name(self.key)

    def public(self) -> dict:
        out = {"key": self.key, "type": self.type, "default": self.default, "label": self.label or self.key,
               "description": self.description, "group": self.group, "unit": self.unit, "scope": self.scope,
               "apply": self.apply, "owner": self.owner, "origin": self.origin, "nullable": self.nullable,
               "env_var": self.env_var, "env_aliases": list(self.env), "store": self.store, "readonly": self.readonly,
               "locked": self.locked, "plugin": self.plugin}
        if self.action:
            out["action"] = dict(self.action)
        for k in ("min", "max", "choices", "items", "lengths"):
            v = getattr(self, k)
            if v is not None:
                out[k] = v
        if self.repo:
            out["repo"] = {"file": f"config/{self.repo[0]}", "path": self.repo[1]}
        return out


def env_name(key: str) -> str:
    return "GTWB_" + "".join(ch if ch.isalnum() else "_" for ch in key.upper())


def _action(a: Any, key: str) -> dict | None:
    if a is None:
        return None
    if not (isinstance(a, Mapping) and isinstance(a.get("tab"), str) and a["tab"] and isinstance(a.get("label"), str) and a["label"]):
        raise ValueError(f"{key}: action must be {{tab, label[, state]}}")
    st = a.get("state")
    if st is not None and not isinstance(st, Mapping):
        raise ValueError(f"{key}: action.state must be an object")
    return {"tab": a["tab"], "label": a["label"], **({"state": dict(st)} if st else {})}


def make_setting(d: Mapping[str, Any], owner: str = "", origin: str = "backend") -> Setting:
    """A Setting from a declaration dict; raises ValueError on a malformed declaration."""
    if not isinstance(d, Mapping):
        raise ValueError("declaration must be an object")
    key = d.get("key")
    if not isinstance(key, str) or not key or len(key) > 96 or not all(p and all(c.isalnum() or c in "_-" for c in p)
                                                                         for p in key.split(".")):
        raise ValueError(f"bad key {key!r}")
    if key.startswith(PRIVATE_PREFIX):   # a declared key would be writable by PUT / import, around the guard of its own route
        raise ValueError(f"{key}: keys under {PRIVATE_PREFIX} cannot be declared")
    typ = d.get("type")
    if typ not in TYPES:
        raise ValueError(f"{key}: type must be one of {TYPES}")
    group = d.get("group") or key.split(".")[0]
    if group not in GROUP_IDS:
        raise ValueError(f"{key}: unknown group {group!r} (one of {GROUP_IDS})")
    scope, apply = d.get("scope", "user"), d.get("apply", "live")
    if scope not in SCOPES or apply not in APPLY:
        raise ValueError(f"{key}: scope must be {SCOPES}, apply {APPLY}")
    if typ == "enum" and not (isinstance(d.get("choices"), list) and d["choices"]):
        raise ValueError(f"{key}: enum needs choices")
    repo = d.get("repo")
    if repo is not None and not (isinstance(repo, (list, tuple)) and len(repo) == 2):
        raise ValueError(f"{key}: repo must be (file, dotted.path)")
    s = Setting(key=key, type=typ, default=d.get("default"), label=str(d.get("label") or ""),
                description=str(d.get("description") or ""), group=group, unit=str(d.get("unit") or ""),
                min=d.get("min"), max=d.get("max"), choices=list(d["choices"]) if d.get("choices") else None,
                items=d.get("items"), lengths=list(d["lengths"]) if d.get("lengths") else None,
                nullable=bool(d.get("nullable", False)), scope=scope, apply=apply,
                owner=str(d.get("owner") or owner), repo=tuple(repo) if repo else None,
                env=tuple(d.get("env") or ()), store=d.get("store", "user"), limit=d.get("limit"),
                validate=d.get("validate") if callable(d.get("validate")) else None,
                depends=tuple(d.get("depends") or ()), readonly=bool(d.get("readonly", False)), origin=origin,
                action=_action(d.get("action"), key))
    s.locked = d.get("locked") is True or s.group in LOCKED_GROUPS or s.readonly or s.store == "cache_root"
    if s.store not in ("user", "cache_root") or (s.store == "cache_root" and not s.limit):
        raise ValueError(f"{key}: store must be user | cache_root (with limit)")
    s.default = coerce(s, s.default)   # the default itself must be valid
    return s


# ---------------------------------------------------------------------------------------------------------- values


def _num(s: Setting, v: Any, typ: str) -> int | float:
    if isinstance(v, bool):
        raise ValueError(f"expected a number, got {v!r}")
    if isinstance(v, str):
        v = v.strip()
        try:
            v = int(v) if typ == "int" else float(v)
        except ValueError:
            raise ValueError(f"expected {'an integer' if typ == 'int' else 'a number'}, got {v!r}") from None
    if not isinstance(v, (int, float)):
        raise ValueError(f"expected a number, got {type(v).__name__}")
    if typ == "int":
        if isinstance(v, float):
            if not v.is_integer():
                raise ValueError(f"expected an integer, got {v!r}")
            v = int(v)
    else:
        v = float(v)
        if not math.isfinite(v):
            raise ValueError("must be finite")
    if s.min is not None and v < s.min:
        raise ValueError(f"{v} is below the minimum {s.min}")
    if s.max is not None and v > s.max:
        raise ValueError(f"{v} is above the maximum {s.max}")
    return v


def coerce(s: Setting, v: Any) -> Any:
    """Validate and normalise a value for ``s`` (strings from env / forms are parsed). Raises ValueError, and nothing else: one
    absurd value in a file must never take the other settings down."""
    try:
        return _coerce(s, v)
    except (OverflowError, RecursionError) as e:
        raise ValueError("the value is too large" if isinstance(e, OverflowError) else "the value is nested too deeply") from None


def _coerce(s: Setting, v: Any) -> Any:
    if v is None or (isinstance(v, str) and v.strip() == "" and s.nullable and s.type != "str"):
        if s.nullable:
            return None
        raise ValueError("a value is required")
    t = s.type
    if t == "bool":
        if isinstance(v, bool):
            return v
        if isinstance(v, str) and v.strip().lower() in ("1", "true", "yes", "on"):
            return True
        if isinstance(v, str) and v.strip().lower() in ("0", "false", "no", "off"):
            return False
        if isinstance(v, int) and v in (0, 1):
            return bool(v)
        raise ValueError(f"expected true / false, got {v!r}")
    if t in ("int", "float"):
        return _num(s, v, t)
    if t == "str":
        if not isinstance(v, str):
            raise ValueError(f"expected text, got {type(v).__name__}")
        if len(v) > 4096:
            raise ValueError("text longer than 4096 characters")
        return v
    if t == "enum":
        choices = s.choices or []
        if v in choices:
            return v
        if isinstance(v, str):
            for c in choices:
                if str(c) == v.strip():
                    return c
        raise ValueError(f"{v!r} is not one of {choices}")
    if t == "list":
        if isinstance(v, str):
            txt = v.strip()
            if txt.startswith("["):
                try:
                    v = json.loads(txt)
                except ValueError:
                    raise ValueError("not a JSON list") from None
            else:
                v = [x.strip() for x in txt.split(",") if x.strip()]
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"expected a list, got {type(v).__name__}")
        if len(v) > 256:
            raise ValueError("more than 256 items")
        it = s.items or "str"
        out: list[Any] = []
        for x in v:
            if it == "str":
                if not isinstance(x, (str, int, float)) or isinstance(x, bool):
                    raise ValueError(f"list item {x!r} is not text")
                out.append(str(x))
            else:
                out.append(_num(s, x, it))
        if s.lengths is not None and len(out) not in s.lengths:
            raise ValueError(f"list must have {' or '.join(map(str, s.lengths))} items, got {len(out)}")
        return out
    raise ValueError(f"unknown type {t}")


def _dig(d: Any, dotted: str) -> tuple[bool, Any]:
    cur = d
    for p in dotted.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return False, None
        cur = cur[p]
    return True, cur


# ---------------------------------------------------------------------------------------------------------- registry


class SettingsRegistry:
    def __init__(self, workspace_root: str | os.PathLike = WS, env: Mapping[str, str] | None = None,
                 user_file: str | None = None, modules: tuple[str, ...] | None = None):
        self.ws = Path(workspace_root)
        self._env = env
        self._user_file = user_file
        self.modules = modules
        self._decl: dict[str, Setting] | None = None
        self._client: dict[str, Setting] = {}
        self.client_registered_at: float | None = None
        self.errors: list[dict] = []
        self.env_errors: dict[str, str] = {}
        self._lock = threading.RLock()
        self._repo_docs: dict[str, tuple[tuple, dict, str | None]] = {}
        self._resolved: dict[Any, tuple[float, tuple, dict]] = {}
        self._listeners: list[tuple[str, Callable[[str, Any], None]]] = []
        self.version = 0
        self._hw: tuple[float, dict, str | None] | None = None
        self._solutions: SolutionFiles | None = None
        self.hardware_provider: Callable[[], dict] | None = None   # tests inject; default: gtdebug_backend.hardware

    # ------------------------------------------------------------------ hardware (auto) layer
    def hardware(self) -> tuple[dict, str | None]:
        """{setting key: {"value", "reason"}} from the hardware module (cached), and an error / absence note."""
        now = time.monotonic()
        if self._hw and now - self._hw[0] < HARDWARE_TTL_S:
            return self._hw[1], self._hw[2]
        recs: dict = {}
        note: str | None = None
        try:
            fn = self.hardware_provider
            if fn is None:
                mod = importlib.import_module("gtdebug_backend.hardware")
                fn = getattr(mod, "recommendations", None)
            raw = fn() if callable(fn) else None
            if isinstance(raw, Mapping):
                for k, v in raw.items():
                    key = HARDWARE_ALIASES.get(str(k), str(k))
                    if isinstance(v, Mapping) and "value" in v:
                        recs[key] = {"value": v["value"], "reason": str(v.get("reason") or ""), "source_key": str(k)}
            else:
                note = "hardware module has no recommendations()"
        except ModuleNotFoundError:
            note = "hardware module not installed (no auto layer)"
        except Exception as e:  # detection failing must never break settings
            note = f"hardware recommendations failed: {type(e).__name__}: {e}"
        self._hw = (now, recs, note)
        return recs, note

    def refresh_hardware(self) -> None:
        self._hw = None
        self.invalidate()

    # ------------------------------------------------------------------ declarations
    def declarations(self) -> dict[str, Setting]:
        if self._decl is None:
            with self._lock:
                if self._decl is None:
                    decl: dict[str, Setting] = {}
                    errors: list[dict] = []
                    for name, plugin, found in self._declared(errors):
                        for d in found:
                            try:
                                s = make_setting(d, owner=name.replace("gtdebug_backend.", "backend/").replace(".", "/") + ".py")
                            except (ValueError, TypeError) as e:
                                errors.append({"module": name, "error": str(e)})
                                continue
                            s.plugin = plugin
                            if s.key in decl:
                                errors.append({"module": name, "error": f"{s.key}: declared twice ({decl[s.key].owner})"})
                                continue
                            decl[s.key] = s
                    self.errors = errors
                    self._decl = decl
        return self._decl

    def _declared(self, errors: list[dict]) -> list[tuple[str, str, list]]:
        """(module, plugin id, its SETTINGS): the kernel modules, then the plugins (unless ``modules`` was given). A module that
        fails is reported in ``errors`` and must not take the settings down."""
        out: list[tuple[str, str, list]] = []
        for name in DECLARING_MODULES if self.modules is None else self.modules:
            try:
                out.append((name, KERNEL_PLUGIN, list(getattr(importlib.import_module(name), "SETTINGS", None) or [])))
            except Exception as e:
                errors.append({"module": name, "error": f"{type(e).__name__}: {e}"})
        if self.modules is None:
            from ..plugins import registry as plugin_registry
            reg = plugin_registry()
            for p, m in reg.valid():
                for target in m.settings:
                    found = reg.load(p, target)
                    if isinstance(found, (list, tuple)):
                        out.append((target.partition(":")[0], p.id, list(found)))
                    else:
                        why = p.runtime.get(target) or p.runtime.get(target.partition(":")[0]) or "not a list"
                        errors.append({"module": target, "error": f"plugin {p.id}: {why}"})
        return out

    def schema(self) -> dict[str, Setting]:
        out = dict(self.declarations())
        for k, s in self._client.items():
            out.setdefault(k, s)
        return out

    def register_client(self, decls: list) -> dict:
        """Frontend-only declarations (frontend/js/core/settingsSchema.js). Backend keys win on a clash."""
        if not isinstance(decls, list) or len(decls) > 1000:
            raise SettingError({"settings": "expected a list of declarations"})
        ok, bad = {}, {}
        backend = self.declarations()
        for d in decls:
            key = d.get("key") if isinstance(d, dict) else None
            try:
                clean = {k: v for k, v in d.items() if k not in ("validate", "store", "limit", "repo", "action")}
                s = make_setting(clean, owner=str(d.get("owner") or "frontend"), origin="frontend")
            except (ValueError, TypeError, AttributeError) as e:
                bad[str(key)] = str(e)
                continue
            if s.key in backend:
                bad[s.key] = "declared by the backend"
                continue
            ok[s.key] = s
        with self._lock:
            self._client = ok
            self.client_registered_at = time.time()
            self.version += 1
            self._resolved.clear()
        return {"registered": len(ok), "rejected": bad}

    # ------------------------------------------------------------------ solution layer
    def solution_files(self) -> SolutionFiles:
        """The solution files of this workspace and of this settings file's folder."""
        if self._solutions is None:
            from ..solutions.files import SolutionFiles
            user_dir = lambda: Path(self.user_path()).parent / "solutions"  # noqa: E731
            self._solutions = SolutionFiles(workspace.data_path("solutions", root=self.ws), user_dir, *([] if self.modules is None else [lambda: []]))
        return self._solutions

    def active_solution(self) -> str:
        """Id of the active solution ('' = none), whether or not such a file exists."""
        return str(self.get("solution.active", "") or "")

    def _solution_values(self, uvals: Mapping[str, Any], env: Mapping[str, str]) -> Mapping[str, Any]:
        """The raw values of the active solution; its problems are listed by solutions.checks."""
        sid = env.get(env_name("solution.active")) or uvals.get("solution.active")
        try:
            entry = self.solution_files().get(sid) if isinstance(sid, str) and sid else None
        except Exception as e:       # whatever is wrong with solution files, the settings of this machine keep working
            log.warning("solution %.60r not used: %s: %s", sid, type(e).__name__, e)
            return {}
        return entry.solution.config if entry is not None and entry.solution is not None else {}

    # ------------------------------------------------------------------ layers
    def env(self) -> Mapping[str, str]:
        return os.environ if self._env is None else self._env

    def user_path(self) -> str:
        return self._user_file or U.user_file_path(self.env())

    def read_user(self) -> tuple[dict, str | None]:
        return U.read(self.user_path())

    def _repo_file(self, name: str) -> str:
        over = REPO_ENV.get(name)
        if over and self.env().get(over):
            return str(self.env()[over])
        return str(workspace.data_path("config", name, root=self.ws))

    def _repo_doc(self, name: str) -> tuple[dict, str | None]:
        path = self._repo_file(name)
        try:
            st = os.stat(path)
            stamp = (path, st.st_mtime_ns, st.st_size)
        except OSError:
            return {}, None
        hit = self._repo_docs.get(name)
        if hit and hit[0] == stamp:
            return hit[1], hit[2]
        try:
            with open(path, "rb") as fh:
                doc, err = tomllib.load(fh), None
        except (OSError, ValueError) as e:        # TOMLDecodeError and UnicodeDecodeError (a file that is not UTF-8) are ValueErrors
            doc, err = {}, f"{path}: {e}"
        self._repo_docs[name] = (stamp, doc, err)
        return doc, err

    def cache_root(self, user_vals: dict | None = None) -> str:
        """The configured cache root (same rule as resources/config.load_config, without the safety checks)."""
        env = self.env()
        if env.get("GTWB_CACHE_ROOT"):
            root = env["GTWB_CACHE_ROOT"]
        else:
            uv = user_vals if user_vals is not None else self.read_user()[0]["values"]
            root = uv.get("resources.cache_root") or (self._repo_doc("cache.toml")[0].get("cache") or {}).get("root")
            if not root:
                from ..resources.config import default_cache_root
                root = default_cache_root(dict(env))
        return os.path.abspath(os.path.expanduser(os.path.expandvars(str(root))))

    def _cache_root_limits(self, user_vals: dict) -> tuple[str, dict, str | None]:
        from ..resources import config as C
        root = self.cache_root(user_vals)
        path = os.path.join(root, C.SETTINGS_FILE)
        if not os.path.isfile(path):
            return root, {}, None
        probs = C.root_problems(root, C.forbidden_roots(None), home=os.path.expanduser("~"))
        if probs:
            return root, {}, "cache root refused: " + "; ".join(probs)
        return root, dict(C.read_settings(root).get("limits") or {}), None

    def _stamp(self, run: str | None) -> tuple:
        env = self.env()
        parts: list[Any] = [self.version, run, tuple(sorted((k, v) for k, v in env.items() if k.startswith("GTWB_"))),
                            self._hw[0] if self._hw else None]
        for p in [self.user_path(), *(self._repo_file(f) for f in ("cache.toml", "ai.toml", "server.toml", "workbench.toml"))]:
            try:
                st = os.stat(p)
                parts.append((p, st.st_mtime_ns, st.st_size))
            except OSError:
                parts.append((p, None))
        return (*parts, self.solution_files().stamp())

    # ------------------------------------------------------------------ resolution
    def resolve(self, run: str | None = None) -> dict[str, dict]:
        """key -> {value, source, layers: {layer: value}, error?} for every declared key."""
        now = time.monotonic()
        hit = self._resolved.get(run)
        if hit and now - hit[0] < CACHE_TTL_S:
            return hit[2]
        stamp = self._stamp(run)
        if hit and hit[1] == stamp:
            self._resolved[run] = (now, stamp, hit[2])
            return hit[2]
        user, user_err = self.read_user()
        uvals, runs = user["values"], user["run_overrides"]
        uauto = set(user.get("auto") or [])
        hw, _hw_note = self.hardware()
        rvals = runs.get(run, {}) if run else {}
        env = self.env()
        solution = self._solution_values(uvals, env)
        out: dict[str, dict] = {}
        limits: dict | None = None
        limits_err: str | None = None
        env_errors: dict[str, str] = {}
        for key, s in self.schema().items():
            layers: dict[str, Any] = {"default": s.default}
            problems: dict[str, str] = {}
            auto_reason = None
            if key in solution:
                try:
                    if s.locked:
                        raise ValueError("belongs to this machine or user and cannot be set by a solution")
                    layers["solution"] = coerce(s, solution[key])
                except ValueError as e:
                    problems["solution"] = str(e)
            if key in hw:
                try:
                    layers["hardware"] = coerce(s, hw[key]["value"])
                    auto_reason = hw[key]["reason"]
                except ValueError as e:
                    problems["hardware"] = f"recommendation {hw[key]['value']!r}: {e}"
            if s.repo:
                doc, err = self._repo_doc(s.repo[0])
                found, v = _dig(doc, s.repo[1])
                if err:
                    problems["repo"] = err
                if found:
                    try:
                        layers["repo"] = coerce(s, v)
                    except ValueError as e:
                        problems["repo"] = f"config/{s.repo[0]} {s.repo[1]}: {e}"
            if s.store == "cache_root":
                if limits is None:
                    _root, limits, limits_err = self._cache_root_limits(uvals)
                if s.limit in limits:
                    try:
                        layers["user"] = coerce(s, limits[s.limit])
                    except ValueError as e:
                        problems["user"] = f"settings.json {s.limit}: {e}"
                if limits_err:
                    problems["user"] = limits_err
            elif key in uvals and not s.readonly:      # a read-only key never takes the user file's value (decision 0010)
                try:
                    layers["user"] = coerce(s, uvals[key])
                except ValueError as e:
                    problems["user"] = f"{self.user_path()}: {e}"
            if key in uauto and "hardware" in layers:   # "use auto": the user picked the hardware value
                layers["user"] = layers["hardware"]
                layers["user_auto"] = True
            for name in (s.env_var, *s.env):
                raw = env.get(name)
                if raw is None or raw == "":
                    continue
                try:
                    layers["env"] = coerce(s, raw)
                    layers["env_var"] = name
                    break
                except ValueError as e:
                    env_errors[name] = str(e)
                    problems["env"] = f"{name}={raw!r}: {e}"
            if s.scope == "run" and key in rvals:
                try:
                    layers["run"] = coerce(s, rvals[key])
                except ValueError as e:
                    problems["run"] = str(e)
            source = next(layer for layer in reversed(LAYERS) if layer in layers)
            row = {"value": layers[source], "source": source, "layers": layers}
            if auto_reason is not None:
                row["auto_reason"] = auto_reason
                row["auto"] = source == "hardware" or (source == "user" and layers.get("user_auto") is True)
            if problems:
                row["problems"] = problems
            out[key] = row
        self._check_solution(solution, out)
        if user_err:
            for row in out.values():
                row.setdefault("problems", {})["user"] = user_err
        self.env_errors = env_errors
        self._resolved[run] = (now, stamp, out)
        return out

    def _check_solution(self, solution: Mapping[str, Any], rows: dict[str, dict]) -> None:
        """Run the validators on the values of the solution; one that fails is dropped from its row and reported there.
        Repeated until nothing is dropped: a validator may look at another key, and that one may just have changed."""
        while self._drop_invalid(solution, rows):
            pass

    def _drop_invalid(self, solution: Mapping[str, Any], rows: dict[str, dict]) -> bool:
        dropped = False
        def value(k: str) -> Any:
            return rows[k]["value"] if k in rows else None
        schema = self.schema()
        for key in solution:
            row, s = rows.get(key), schema.get(key)
            if row is None or s is None or s.validate is None or "solution" not in row["layers"]:
                continue
            try:
                why = s.validate(row["layers"]["solution"], value)
            except Exception as e:
                why = f"not valid ({type(e).__name__})"
            if why:
                del row["layers"]["solution"]
                row["source"] = next(layer for layer in reversed(LAYERS) if layer in row["layers"])
                row["value"] = row["layers"][row["source"]]
                row.setdefault("problems", {})["solution"] = why
                dropped = True
        return dropped

    def get(self, key: str, default: Any = None, run: str | None = None) -> Any:
        row = self.resolve(run).get(key)
        return default if row is None else row["value"]

    def group_values(self, prefix: str, run: str | None = None) -> dict[str, Any]:
        return {k: r["value"] for k, r in self.resolve(run).items() if k.startswith(prefix)}

    def invalidate(self) -> None:
        with self._lock:
            self.version += 1
            self._resolved.clear()

    # ------------------------------------------------------------------ changes
    def subscribe(self, prefix: str, fn: Callable[[str, Any], None]) -> Callable[[], None]:
        entry = (prefix, fn)
        self._listeners.append(entry)

        def off() -> None:
            with contextlib.suppress(ValueError):
                self._listeners.remove(entry)
        return off

    def _notify(self, before: dict, after: dict) -> list[str]:
        changed = [k for k in after if k in before and before[k]["value"] != after[k]["value"]]
        for k in changed:
            for prefix, fn in list(self._listeners):
                if k.startswith(prefix):
                    try:
                        fn(k, after[k]["value"])
                    except Exception as e:  # a failing consumer must not undo a saved setting
                        self.errors.append({"module": "listener", "error": f"{k}: {type(e).__name__}: {e}"})
        return changed

    def private_values(self, prefix: str) -> dict[str, Any]:
        """The user-file values under a private key prefix, without the prefix."""
        data, err = self.read_user()
        if err:
            raise SettingError({"file": err})
        return {k[len(prefix):]: v for k, v in data["values"].items() if k.startswith(prefix)}

    def edit_private(self, changes: Mapping[str, str | None]) -> None:
        """Set (None: remove) private keys, under the same lock as every other write of the file."""
        with self._lock:
            data, err = self.read_user()
            if err:
                raise SettingError({"file": f"{err} (fix or remove the file first)"})
            for k, v in changes.items():
                if not k.startswith(PRIVATE_PREFIX):
                    raise SettingError({k: "not a private key"})
                if v is None:
                    data["values"].pop(k, None)
                else:
                    data["values"][k] = v
            U.write(self.user_path(), data)
            self.invalidate()

    def validate_patch(self, values: Mapping[str, Any], run: str | None = None) -> dict[str, Any]:
        """Clean values for a PUT; raises SettingError with one message per bad key (nothing is written then)."""
        schema = self.schema()
        if not isinstance(values, Mapping):
            raise SettingError({"values": "expected an object of key: value"})
        clean: dict[str, Any] = {}
        problems: dict[str, str] = {}
        for k, v in values.items():
            if str(k).startswith(PRIVATE_PREFIX):
                problems[k] = "only Settings > Paths & variables writes this"
                continue
            s = schema.get(k)
            if s is None:
                problems[k] = "unknown setting"
                continue
            if s.readonly:
                problems[k] = f"read-only over HTTP: set the environment variable {s.env_var} or config/{s.repo[0] if s.repo else '<file>.toml'} on the machine"
                continue
            if run and s.scope != "run":
                problems[k] = "not a per-run setting (scope user)"
                continue
            try:
                clean[k] = coerce(s, v)
            except ValueError as e:
                problems[k] = str(e)
        if not problems:
            cur = {k: r["value"] for k, r in self.resolve(run).items()}
            prospective = {**cur, **clean}
            for k, s in schema.items():
                if s.validate is None or not (k in clean or any(d in clean for d in s.depends)):
                    continue
                err = s.validate(prospective.get(k), prospective.get)
                if err:
                    problems[k] = err
        if problems:
            raise SettingError(problems)
        return clean

    def set_values(self, values: Mapping[str, Any], run: str | None = None) -> dict:
        """Validate, persist (user file, per-run table, or the cache-root limits file) and notify listeners."""
        clean = self.validate_patch(values, run)
        schema = self.schema()
        with self._lock:
            before = self.resolve(run)
            data, err = self.read_user()
            if err:
                raise SettingError({"file": f"{err} (fix or remove the file first)"})
            limits = {schema[k].limit: v for k, v in clean.items() if schema[k].store == "cache_root" and not run}
            if not run and any(k in (data.get("auto") or []) for k in clean):
                data["auto"] = [k for k in data["auto"] if k not in clean]
                U.write(self.user_path(), data)
            for k, v in clean.items():
                if run:
                    data["run_overrides"].setdefault(run, {})[k] = v
                elif schema[k].store == "user":
                    data["values"][k] = v
            if limits:
                self._save_limits(limits)
            if any(schema[k].store == "user" for k in clean) or run:
                U.write(self.user_path(), data)
            self.invalidate()
            after = self.resolve(run)
        changed = self._notify(before, after)
        return self._change_report(clean, changed, schema)

    def reset(self, keys: list[str] | None = None, group: str | None = None, everything: bool = False,
              run: str | None = None) -> dict:
        schema = self.schema()
        if everything:
            sel = list(schema)
        elif group:
            if group not in GROUP_IDS:
                raise SettingError({"group": f"unknown group {group!r}"})
            sel = [k for k, s in schema.items() if s.group == group]
        else:
            sel = list(keys or [])
            bad = {k: "unknown setting" for k in sel if k not in schema}
            if bad:
                raise SettingError(bad)
        with self._lock:
            before = self.resolve(run)
            data, err = self.read_user()
            if err:
                raise SettingError({"file": err})
            auto_drop: list[str] = []
            if run:
                ro = data["run_overrides"].get(run, {})
                removed = [k for k in sel if ro.pop(k, None) is not None]
            else:
                removed = [k for k in sel if data["values"].pop(k, None) is not None]
                lim = [schema[k].limit for k in sel if schema[k].store == "cache_root"]
                if lim:
                    removed += self._remove_limits([x for x in lim if x], schema)
                auto_drop = [k for k in data.get("auto") or [] if k in sel]
                if auto_drop:
                    data["auto"] = [k for k in data["auto"] if k not in sel]
                    removed += auto_drop
            if (run and removed) or auto_drop or any(schema[k].store == "user" for k in removed):
                U.write(self.user_path(), data)
            self.invalidate()
            after = self.resolve(run)
        changed = self._notify(before, after)
        rep = self._change_report({k: after[k]["value"] for k in sel if k in after}, changed, schema)
        rep["removed"] = sorted(set(removed))
        return rep

    def use_auto(self, keys: list[str]) -> dict:
        """"use auto": drop the user value of each key and follow the hardware (auto) recommendation, even where
        config/*.toml sets a value. Keys without a recommendation are refused."""
        schema = self.schema()
        hw, note = self.hardware()
        bad = {k: ("unknown setting" if k not in schema else f"no hardware recommendation ({note or 'none for this key'})")
               for k in keys if k not in schema or k not in hw}
        if bad:
            raise SettingError(bad)
        with self._lock:
            before = self.resolve()
            data, err = self.read_user()
            if err:
                raise SettingError({"file": err})
            for k in keys:
                data["values"].pop(k, None)
            data["auto"] = sorted(set(data.get("auto") or []) | set(keys))
            lim = [schema[k].limit for k in keys if schema[k].store == "cache_root" and schema[k].limit]
            if lim:
                self._remove_limits([x for x in lim if x], schema)
            U.write(self.user_path(), data)
            self.invalidate()
            after = self.resolve()
        changed = self._notify(before, after)
        rep = self._change_report({k: after[k]["value"] for k in keys}, changed, schema)
        rep["auto"] = sorted(keys)
        return rep

    def _save_limits(self, limits: dict) -> None:
        from ..resources import config as C
        root, _cur, err = self._cache_root_limits(self.read_user()[0]["values"])
        if err is None:
            probs = C.root_problems(root, C.forbidden_roots(None), home=os.path.expanduser("~"))
            err = ("cache root refused: " + "; ".join(probs)) if probs else None
        if err:
            raise SettingError({k: err for k in limits})
        _clean, probs = C.validate_limits(limits)
        if probs:
            raise SettingError({"limits": "; ".join(probs)})
        os.makedirs(root, exist_ok=True)
        C.save_settings(root, limits)

    def _remove_limits(self, limit_keys: list[str], schema: dict[str, Setting]) -> list[str]:
        from ..resources import config as C
        root, cur, err = self._cache_root_limits(self.read_user()[0]["values"])
        if err or not cur:
            return []
        hit = [lk for lk in limit_keys if lk in cur]
        if hit:
            C.remove_settings(root, hit)
        by_limit = {s.limit: k for k, s in schema.items() if s.store == "cache_root"}
        return [by_limit[lk] for lk in hit]

    @staticmethod
    def _change_report(clean: dict, changed: list[str], schema: dict[str, Setting]) -> dict:
        return {"ok": True, "saved": sorted(clean), "changed": changed,
                "restart_required": sorted(k for k in clean if schema[k].apply == "restart"),
                "reload_required": sorted(k for k in clean if schema[k].apply == "reload")}

    # ------------------------------------------------------------------ export / import
    def export(self) -> dict:
        data, err = self.read_user()
        res = self.resolve()
        values = {k: v for k, v in data["values"].items() if not k.startswith(PRIVATE_PREFIX)}
        for k, s in self.schema().items():
            if s.store == "cache_root" and res[k]["source"] == "user":
                values[k] = res[k]["value"]
        return {"schema": "gtwb.settings.export/1", "exported": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "values": values, "run_overrides": data["run_overrides"], "auto": data.get("auto") or [],
                "read_error": err}

    def import_(self, doc: Mapping[str, Any], mode: str = "merge") -> dict:
        if not isinstance(doc, Mapping) or not isinstance(doc.get("values", {}), Mapping):
            raise SettingError({"import": "expected {values: {...}, run_overrides?: {run: {...}}}"})
        if mode not in ("merge", "replace"):
            raise SettingError({"mode": "merge | replace"})
        schema = self.schema()
        known = {k: v for k, v in (doc.get("values") or {}).items() if k in schema and not schema[k].readonly}
        unknown = sorted(k for k in (doc.get("values") or {}) if k not in schema)
        if mode == "replace":
            self.reset(everything=True)
            data, _ = self.read_user()
            data["run_overrides"] = {}
            U.write(self.user_path(), data)
            self.invalidate()
        rep = self.set_values(known) if known else {"ok": True, "saved": [], "changed": []}
        for run, vals in (doc.get("run_overrides") or {}).items():
            if isinstance(vals, Mapping):
                self.set_values({k: v for k, v in vals.items() if k in schema}, run=str(run))
        hw, _note = self.hardware()
        auto = [k for k in doc.get("auto") or [] if isinstance(k, str) and k in schema and k in hw]
        if auto:
            self.use_auto(auto)
        rep["ignored_unknown"] = unknown
        rep["auto"] = auto
        return rep

    # ------------------------------------------------------------------ public view
    def describe(self, run: str | None = None, runtime: dict | None = None) -> dict:
        res = self.resolve(run)
        rows = []
        for k, s in sorted(self.schema().items(), key=lambda kv: (GROUP_IDS.index(kv[1].group), kv[0])):
            r = res[k]
            row = {**s.public(), "value": r["value"], "source": r["source"],
                   "layers": {lk: lv for lk, lv in r["layers"].items()},
                   "modified": r["source"] not in ("default", "solution", "hardware", "repo") and not r.get("auto")}
            if "auto_reason" in r:
                row["auto_reason"] = r["auto_reason"]
                row["auto"] = bool(r.get("auto"))
            if r.get("problems"):
                row["problems"] = r["problems"]
            if runtime and k in runtime:
                row["runtime"] = runtime[k]
                row["pending_restart"] = s.apply == "restart" and r["source"] in ("user", "env") and not _same(runtime[k], r["value"])
            rows.append(row)
        data, err = self.read_user()
        known = self.schema()
        hw, hw_note = self.hardware()
        return {"schema": "gtwb.settings/1", "user_file": self.user_path(),
                "hardware": {"available": bool(hw), "note": hw_note, "keys": sorted(k for k in hw if k in known),
                             "unmatched": sorted(k for k in hw if k not in known)},
                "auto_keys": sorted(data.get("auto") or []),
                "user_file_exists": os.path.isfile(self.user_path()), "user_file_error": err,
                "layers": list(LAYERS), "groups": [{"id": g, "title": t, "description": d} for g, t, d in GROUPS],
                "settings": rows, "run": run,
                "orphans": {k: v for k, v in data["values"].items() if k not in known and not k.startswith(PRIVATE_PREFIX)},
                "declaration_errors": list(self.errors), "env_errors": dict(self.env_errors),
                "client_schema_registered": self.client_registered_at is not None,
                "client_keys": sorted(self._client)}


def _same(running: Any, configured: Any) -> bool:
    """Running value equals the configured one (paths compared normalised; an empty path means "the default")."""
    if isinstance(running, str) and isinstance(configured, str):
        if not configured:
            return True
        return os.path.normcase(os.path.abspath(os.path.expanduser(running))) ==             os.path.normcase(os.path.abspath(os.path.expanduser(configured)))
    return running == configured


# ---------------------------------------------------------------------------------------------------------- singleton

_default: SettingsRegistry | None = None
_dlock = threading.Lock()


def registry() -> SettingsRegistry:
    """The process-wide registry (workspace of this code, live os.environ, the user's settings file)."""
    global _default
    if _default is None:
        with _dlock:
            if _default is None:
                _default = SettingsRegistry()
    return _default


def set_registry(reg: SettingsRegistry | None) -> SettingsRegistry | None:
    """Replace the process-wide registry (tests); returns the previous one."""
    global _default
    prev, _default = _default, reg
    return prev


def get(key: str, default: Any = None, run: str | None = None) -> Any:
    """Effective value of one setting; ``default`` when the registry cannot resolve it (never raises)."""
    try:
        return registry().get(key, default, run)
    except Exception:
        return default
