"""Every model config of the reference project, for the config pickers (owner request 2026-12-04).

The list comes from the registry file ``config_collection.py`` of the reference checkout (the same registry the
capture uses: ``load_raw_config(MULTIMODAL_CONFIGS, ..., config_name)``), read with ``ast`` like the Loomy browser
does (``loomy_browser/utilities.py load_model_config_options``): nothing is imported or executed, so no torch is
needed and the reference stays untouched (read only). Every registry name becomes a choice, grouped by the
dictionary it is declared in (``_RELEASE_CONFIGS`` -> "release", ...), with its builder function, the builder's
module, the override registry and a deprecation marker.

Where the file is: the setting ``configs.collection_path`` (Settings > Model configs), else
``<reference>/xtorch_usecases/src/xtorch_usecases/multimodal/configs/config_collection.py`` (reference path from
config/reference_project(.local).toml or $GTDEBUG_REFERENCE_PATH). The parse is cached by (path, mtime, size).
Python stdlib only.
"""
from __future__ import annotations

import ast
import os
import threading
from pathlib import Path
from typing import Any

DEFAULT_REL = os.path.join("xtorch_usecases", "src", "xtorch_usecases", "multimodal", "configs", "config_collection.py")
MAX_BYTES = 4 * 1024 * 1024
# fallback when the registry cannot be read (the configs the scripts default to)
FALLBACK = ("sparse_detection_temporal_1v5r_loomy_trifocal", "sparse_detection_temporal_ground_truth_loomy")

SETTINGS: list[dict] = [   # W25 declaration (named in builtin_plugins/integ.ref.toml)
    {"key": "configs.collection_path", "locked": True, "type": "str", "default": "", "group": "model",
     "label": "Config registry file",
     "description": "config_collection.py whose registry names fill every Config picker (Run Control). Empty = "
                    "<reference>/" + DEFAULT_REL.replace(os.sep, "/") + ". Read with the Python parser only: "
                    "nothing is imported, the reference is not changed.",
     "owner": "integrations/gtwb_integ_ref/configs.py"},
    {"key": "configs.favorites", "locked": True, "type": "list", "items": "str", "default": [], "group": "model",
     "label": "My configs",
     "description": "Configs you use often: shown first in every Config picker (Run Control). Add or remove one with "
                    "the star next to the picker, or edit the list here (one config name per entry).",
     "owner": "frontend/js/tabs/ext/launcher.js (config picker)"},
    {"key": "configs.show_deprecated", "type": "bool", "default": False, "group": "model",
     "label": "Show deprecated configs",
     "description": "List configs whose builder is deprecated_config_marker(...) (they fail when built).",
     "owner": "integrations/gtwb_integ_ref/configs.py"},
]

MAX_FILES = 8
_lock = threading.RLock()
_cache: dict[str, tuple[tuple[float, int], dict]] = {}
_managed: Any = None


def _registered() -> Any:
    """The parse cache, registered with the resources registry (bounded, visible in the Resources tab)."""
    global _managed
    if _managed is None:
        try:
            from gtdebug_backend.resources.registry import MappingCache
            _managed = MappingCache("configs.registry", _cache, max_items=MAX_FILES, lock=_lock)
        except Exception:   # registry unavailable (scripts): the cache still works, bounded by MAX_FILES
            _managed = False
    return _managed or None


def collection_path(setting: str | None = None, reference: str | None = None) -> str | None:
    """The registry file to read: the setting wins, else the reference default (None when neither is known)."""
    s = (setting or "").strip()
    if s:
        return os.path.expanduser(s)
    if reference:
        return os.path.join(reference, DEFAULT_REL)
    return None


def _group_of(var: str) -> str:
    """``_SPARSE_DETECTION_GROUND_TRUTH_CONFIGS`` -> ``sparse detection ground truth``."""
    g = var.strip("_")
    if g.endswith("_CONFIGS"):
        g = g[: -len("_CONFIGS")]
    return g.lower().replace("_", " ") or "other"


def _name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):   # override_registry_x() -> override_registry_x
        return _name(node.func)
    return None


def _entry(value: ast.AST) -> dict[str, Any]:
    """Builder / override registry / deprecation of one registry value (``_make_config(b, reg())``,
    ``MultimodalConfigWithOverride(build_config=b, override_registry=reg())`` or any similar call)."""
    out: dict[str, Any] = {"builder": None, "override_registry": None, "deprecated": False, "alternative": None,
                           "wrapper": _name(value.func) if isinstance(value, ast.Call) else None}
    if not isinstance(value, ast.Call):
        return out
    builder: ast.AST | None = value.args[0] if value.args else None
    registry: ast.AST | None = value.args[1] if len(value.args) > 1 else None
    for kw in value.keywords:
        if kw.arg == "build_config":
            builder = kw.value
        elif kw.arg == "override_registry":
            registry = kw.value
    if isinstance(builder, ast.Call) and _name(builder.func) == "deprecated_config_marker":
        out["deprecated"] = True
        alt = builder.args[0] if builder.args else next(
            (k.value for k in builder.keywords if k.arg == "alternative_config_name"), None)
        if isinstance(alt, ast.Constant) and isinstance(alt.value, str):
            out["alternative"] = alt.value
    else:
        out["builder"] = _name(builder)
    if isinstance(registry, ast.Dict):
        out["override_registry"] = "none" if not registry.keys else "inline"
    else:
        out["override_registry"] = _name(registry)
    return out


def parse(source: str, path: str = "config_collection.py") -> dict[str, Any]:
    """Registry names of a config_collection.py source -> {configs, groups, default, registry}."""
    tree = ast.parse(source, filename=path)
    imports: dict[str, str] = {}
    dicts: dict[str, list[tuple[str, ast.expr]]] = {}
    merged: list[tuple[str, list[str]]] = []   # (variable, [dict variables spread into it])
    default = None
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                imports[a.asname or a.name] = node.module
            continue
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            var, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            var, value = node.targets[0].id, node.value
        else:
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str) and var.startswith("DEFAULT"):
            default = value.value
        if not isinstance(value, ast.Dict):
            continue
        items = [(k.value, v) for k, v in zip(value.keys, value.values, strict=False)
                 if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        spreads = [v.id for k, v in zip(value.keys, value.values, strict=False) if k is None and isinstance(v, ast.Name)]
        if items:
            dicts[var] = items
        if spreads:
            merged.append((var, spreads))
    # the registry: the merged dict that spreads the most groups (MULTIMODAL_CONFIGS), else every string-keyed dict
    reg_var, order = None, list(dicts)
    if merged:
        reg_var, spread = max(merged, key=lambda m: len(m[1]))
        order = [v for v in spread if v in dicts] + ([reg_var] if reg_var in dicts else [])
    configs, groups, seen = [], [], set()
    for var in order:
        g = _group_of(var) if var != reg_var else "registry"
        n = 0
        for name, value in dicts[var]:
            if name in seen:
                continue
            seen.add(name)
            e = _entry(value)
            e.update(name=name, group=g, module=imports.get(e["builder"] or ""))
            configs.append(e)
            n += 1
        if n:
            groups.append({"id": g, "var": var, "count": n})
    return {"configs": configs, "groups": groups, "default": default, "registry": reg_var}


def discover(path: str | None) -> dict[str, Any]:
    """The configs of the registry file at ``path`` (cached by mtime and size); ``error`` explains a failure."""
    base: dict[str, Any] = {"path": path, "configs": [], "groups": [], "default": None, "registry": None}
    if not path:
        return dict(base, error="no reference project configured (config/reference_project.local.toml or "
                                "$GTDEBUG_REFERENCE_PATH) and no Settings > Model configs > Config registry file")
    try:
        st = os.stat(path)
    except OSError as e:
        return dict(base, error=f"cannot read {path}: {e.strerror or e}")
    stamp = (st.st_mtime, st.st_size)
    m = _registered()
    with _lock:
        hit = _cache.get(path)
        if m is not None:
            m.touch(bool(hit and hit[0] == stamp))
        if hit and hit[0] == stamp:
            return hit[1]
    if st.st_size > MAX_BYTES:
        return dict(base, error=f"{path} is larger than {MAX_BYTES // (1024 * 1024)} MB")
    try:
        with open(path, encoding="utf-8") as fh:
            src = fh.read()
        res = dict(base, **parse(src, path))
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as e:
        return dict(base, error=f"cannot parse {path}: {type(e).__name__}: {e}")
    if not res["configs"]:
        res["error"] = f"no config registry (a dict of config names) found in {path}"
    with _lock:
        _cache.pop(path, None)
        _cache[path] = (stamp, res)
        while m is None and len(_cache) > MAX_FILES:
            _cache.pop(next(iter(_cache)))
    if m is not None:
        m.added(path)
    return res


def _settings_get(key: str, default: Any) -> Any:
    try:
        from gtdebug_backend.settings.registry import get
        return get(key, default)
    except Exception:   # settings not initialised (tests, scripts): built-in default
        return default


def candidates(setting: str | None, reference: str | None, workspace: str | None,
               env: str | None = None) -> list[str]:
    """Where config_collection.py may be, in order: the setting, $GTDEBUG_REFERENCE_PATH, the configured reference,
    and the folders above the workspace (on the GPU machine the workspace may sit inside the reference checkout)."""
    out: list[str] = []
    s = (setting or "").strip()
    if s:
        out.append(os.path.expanduser(s))
    for root in (env, reference):
        if root:
            out.append(os.path.join(root, DEFAULT_REL))
    if workspace:
        cur = Path(workspace).resolve()
        for parent in list(cur.parents)[:8]:
            out.append(str(parent / DEFAULT_REL))
    seen: set[str] = set()
    return [c for c in out if not (c in seen or seen.add(c))]


def for_app(app: Any = None) -> dict[str, Any]:
    """The configs as the pickers use them: the first existing candidate file, deprecated ones filtered."""
    from gtdebug_backend import workspace
    from gtdebug_backend.resources.config import reference_root

    ws = getattr(app, "workspace_root", None)
    try:
        ref = reference_root(Path(ws)) if ws else reference_root()
    except Exception:
        ref = None
    setting = _settings_get("configs.collection_path", "")
    tried = candidates(setting, ref, ws or str(workspace.root()),
                       os.environ.get("GTDEBUG_REFERENCE_PATH"))
    if (setting or "").strip():
        path: str | None = tried[0]   # an explicit setting is used as it is (a missing file is reported, not replaced)
    else:
        path = next((c for c in tried if os.path.isfile(c)), None)
    res = dict(discover(path))
    if path is None:
        res["error"] = ("config_collection.py not found; looked in: " + "; ".join(tried[:6])
                        + ". Set Settings > Model configs > Config registry file")
    res["tried"] = tried
    show_dep = bool(_settings_get("configs.show_deprecated", False))
    res["configs"] = [c for c in res["configs"] if show_dep or not c["deprecated"]]
    res["names"] = [c["name"] for c in res["configs"]] or list(FALLBACK)
    res["source"] = "registry" if res["configs"] else "fallback"
    return res
