"""Layer contract (decision 0013, card P0.1): imports point inward only.

Every module of ``gtdebug_backend`` belongs to one layer (longest dotted prefix in ``LAYER``). A module may import its
own layer and the layers below it, never a layer above:

    api (L0 contracts) < kernel (infra) < data (bundle store) < feature (domain + integration) < app (wiring)

Inside the feature layer every package belongs to a *group* (the future plugin it becomes: ``det3d``, ``sensors``,
``camera``, ``aeb``, ``diagnostics``, ``integ``). A group may import itself and the groups it declares in
``GROUP_REQUIRES``, nothing sideways. (Edges inside ``det3d``, e.g. ``analysis`` -> ``explain.common``, are split when
that group splits into task / model family / analyses in Phase 2.)

Known violations are listed in ``ALLOWED`` with the migration card that removes them
(roadmap/PLUGIN_MIGRATION_PLAN.md). A new violation fails; a fixed one fails too until its entry is deleted, so the
list only shrinks. A new top-level module must be given a layer here (a deliberate decision, not a default).

The scan reads static imports, ``importlib.import_module("<literal>")`` (relative ones with ``package=__name__`` /
``__package__``), and the module-name lists in ``STRING_IMPORTS`` (imported by name at run time); lazy imports inside
functions count.
It also pins the two cross-package seams: which adapter files import the backend, which backend modules import the
adapters.
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path

import helpers
import pytest

WS = helpers.WS
PKG = "gtdebug_backend"
BACKEND_DIR = os.path.join(WS, "backend", PKG)
INTEG_PKG = "gtwb_integ_ref"
INTEG_DIR = os.path.join(WS, "integrations", INTEG_PKG)      # P7.1: the reference integration, its own package
ADAPTERS_DIR = os.path.join(WS, "adapters")
# Import names of the adapter packages: every adapters/<name>/<package>/__init__.py (derived, cannot drift).
ADAPTER_PACKAGES = tuple(sorted(
    pkg for a in (os.listdir(ADAPTERS_DIR) if os.path.isdir(ADAPTERS_DIR) else [])
    if os.path.isdir(os.path.join(ADAPTERS_DIR, a))
    for pkg in os.listdir(os.path.join(ADAPTERS_DIR, a))
    if os.path.isfile(os.path.join(ADAPTERS_DIR, a, pkg, "__init__.py"))))

# Adapter folders of the product (the ones ADAPTER_IMPORTS_BACKEND speaks about); other folders belong to an integration.
PRODUCT_ADAPTERS = ("capture", "live", "perfkit")

RANK = {"api": 0, "kernel": 1, "data": 2, "feature": 3, "app": 4}

# Dotted module prefix below gtdebug_backend -> layer. "" is the package root (schema constants, version).
LAYER: dict[str, str] = {
    "": "api",
    "api": "api",
    # kernel: guard, resources, settings, jobs, hardware, process plumbing
    "guard": "kernel", "hardware": "kernel", "stages": "kernel", "resources": "kernel", "settings": "kernel",
    "jobs": "kernel", "codeversion": "kernel", "workspace": "kernel", "writer": "kernel", "startup": "kernel", "perf": "kernel",
    "recorder": "kernel", "layouts": "kernel", "paths_page": "kernel", "docs_pages": "kernel", "plugins": "kernel", "solutions": "kernel", "procrun": "kernel",
    # data: the bundle store and what builds directly on it
    "store": "data", "store_virtual": "data", "bundle": "data", "multiroot_store": "data", "storage": "data", "sessions": "data", "lineage": "data", "patches": "data",
    "parallel": "data",
    # feature: domain analyses, sensors, model family, integration-specific features
    "profile": "feature", "fov": "feature", "geometry": "feature", "matching": "feature", "hypotheses": "feature",
    "analysis": "feature", "summary": "feature", "compare": "feature", "tracks": "feature", "explain": "feature",
    "evidence": "feature", "studies": "feature", "sensors": "feature", "diagnostics": "feature",
    "added_results": "feature", "night_results": "feature", "night_compare": "feature", "restart": "feature",
    "radar_scans": "feature", "radar_attrs": "feature", "featuremaps": "feature", "negative_effects": "feature", "run_diff": "feature",
    "sensor_state_view": "feature", "result_layers": "feature", "label_review": "feature",
    "det3d_common": "feature", "det3d_jobs": "feature", "det3d_track_history": "feature",
    "aeb": "feature", "refpoints": "feature", "trainprobe": "feature", "headstats": "feature", "training_logs": "feature",
    "live": "feature", "integ_ref": "feature", "launcher": "feature", "launcher_browse": "feature",
    "launcher_memory": "feature", "launcher_stop": "feature", "replay_presets": "feature",
    # bundle namespaces: each belongs to the plugin that owns its fields; loaded by name through the manifests
    **dict.fromkeys(("namespaces", "namespaces.det3d", "namespaces.sq", "namespaces.sensors"), "feature"),
    # app: composition roots that wire everything together
    "server": "app", "__main__": "app", "ext": "app", "jobs.http": "app",
    "ext._origin": "kernel",   # the shared same-origin / launch guards (imports only api.errors); plugins outside ext use them
}

# Feature packages -> group (the plugin they become, PRODUCT_ARCHITECTURE §4).
GROUP: dict[str, str] = {
    **dict.fromkeys(("fov", "geometry"), "camera"),
    **dict.fromkeys(("sensors", "radar_scans"), "sensors"),
    **dict.fromkeys(("profile", "matching", "hypotheses", "analysis", "summary", "compare", "tracks", "explain",
                     "evidence", "studies", "trainprobe", "headstats", "featuremaps", "refpoints", "negative_effects", "run_diff",
                     "radar_attrs", "det3d_common", "det3d_jobs", "det3d_track_history"), "det3d"),
    **dict.fromkeys(("namespaces", "namespaces.det3d", "namespaces.sq"), "det3d"),
    "namespaces.sensors": "sensors",
    "aeb": "aeb",
    "sensor_state_view": "sensor_state",   # the optional Sensor state plug-in (task.sensor_state): needs the api and the kernel only
    "result_layers": "result_layers",      # task.result_layers: several models on one recording; reads the store of the sensor state
    "label_review": "label_review",        # task.label_review: judges the cases of the ground truth check
    **dict.fromkeys(("night_results", "night_compare", "added_results"), "nights"),   # finished nights and added result folders: Run Control and the model layers list them
    "diagnostics": "diagnostics",
    "integ_ref": "integ_ref",   # the reference integration: its own group, it may use the sensors group (radar filter rules)
    **dict.fromkeys(("launcher", "launcher_browse", "launcher_memory", "launcher_stop", "replay_presets",
                     "training_logs", "live", "restart"), "integ"),
}
# group -> groups it may import (its declared `requires`)
GROUP_REQUIRES: dict[str, set[str]] = {
    "camera": set(),
    "sensors": {"camera"},
    "det3d": {"camera", "sensors"},
    "aeb": {"det3d", "camera"},
    "diagnostics": {"det3d", "sensors", "camera"},
    "sensor_state": set(),
    "nights": {"sensor_state"},
    "result_layers": {"sensor_state", "integ", "nights"},   # integ: the guarded folder browser of Run Control (launcher_browse)
    "label_review": {"sensor_state"},
    "integ": {"nights"},
    "integ_ref": {"integ", "sensors"},
}

# Modules that import other modules by name from a module-level tuple of strings: {module: variable}.
STRING_IMPORTS: dict[str, str] = {"settings.registry": "DECLARING_MODULES"}

# (importer module, imported module prefix) -> card that removes it.
ALLOWED: dict[tuple[str, str], str] = {
    ("live.synthetic", "explain"): "P5.4 live server on the plugin interfaces",
}

# Adapter files that import gtdebug_backend -> card / reason.
ADAPTER_IMPORTS_BACKEND: dict[str, str] = {
    "adapters/capture/gtdebug_capture/probe/index.py": "optional W24 path resolver, guarded by try/except",
    "adapters/capture/gtdebug_capture/radar_point_filter.py": "shared stdlib rule module; P5.3 (sensor.radar)",
    "adapters/live/gtdebug_live/choices_table.py": "shared stdlib matching rules: one definition of found / false box; HR-3",
    "adapters/live/gtdebug_live/hwprofile.py": "shared stdlib hardware policy (kernel); P7.1 installed packages",
    "adapters/live/gtdebug_live/timing.py": "shared stdlib module; P7.1 installed packages",
}

# Backend modules that import an adapter package -> card / reason.
BACKEND_IMPORTS_ADAPTERS: dict[str, str] = {
    "ext.live": "P5.4 live server on the capture interfaces; P7.1 installed packages",
    "live": "P5.4 live server on the capture interfaces; P7.1 installed packages",
    "live.synthetic": "P5.4 live server on the capture interfaces; P7.1 installed packages",
}


# ------------------------------------------------------------------------------------------------ scanner


def _py_files(root: str) -> Iterable[str]:
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in {"__pycache__", ".venv", "node_modules", ".git"})
        for f in sorted(files):
            if f.endswith(".py"):
                yield os.path.join(d, f)


def _module_name(path: str) -> tuple[str, bool]:
    """Dotted name below gtdebug_backend ('' = root) and whether the file is a package __init__."""
    rel = os.path.relpath(path, BACKEND_DIR)[:-3].replace(os.sep, ".")
    if rel == "__init__":
        return "", True
    if rel.endswith(".__init__"):
        return rel[: -len(".__init__")], True
    return rel, False


def _is_module(dotted: str) -> bool:
    base = os.path.join(BACKEND_DIR, *dotted.split(".")) if dotted else BACKEND_DIR
    return os.path.isfile(base + ".py") or os.path.isfile(os.path.join(base, "__init__.py"))


def imported_modules(source: str, module: str, is_pkg: bool, filename: str = "<src>") -> set[str]:
    """Absolute dotted names (full, e.g. ``gtdebug_backend.store``) imported by one source file."""
    tree = ast.parse(source, filename=filename)
    out: set[str] = set()
    pkg_parts = [PKG] + ([p for p in module.split(".") if p] if module else [])
    if not is_pkg:
        pkg_parts = pkg_parts[:-1]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                base = pkg_parts[: len(pkg_parts) - (n.level - 1)]
                mod = ".".join(base + ([n.module] if n.module else []))
            else:
                mod = n.module or ""
            out.add(mod)
            # `from pkg import sub` imports the submodule when it is one
            for a in n.names:
                out.add(f"{mod}.{a.name}")
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name == "import_module" and n.args and isinstance(n.args[0], ast.Constant) \
                    and isinstance(n.args[0].value, str):
                target = n.args[0].value
                if not target.startswith("."):
                    out.add(target)
                else:  # relative: anchored at package=__name__ (this module) or __package__ (its package)
                    anchor = next((k.value.id for k in n.keywords if k.arg == "package"
                                   and isinstance(k.value, ast.Name) and k.value.id in ("__name__", "__package__")),
                                  None)
                    if anchor is not None:
                        here = [PKG] + [p for p in module.split(".") if p] if anchor == "__name__" else pkg_parts
                        rest = target.lstrip(".")
                        base = here[: len(here) - (len(target) - len(rest) - 1)]
                        out.add(".".join(base + ([rest] if rest else [])))
    return out


def string_imports(source: str, variable: str) -> set[str]:
    """The string constants of a module-level ``variable = (...)`` tuple/list (module names imported at run time)."""
    for n in ast.parse(source).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == variable for t in n.targets) \
                and isinstance(n.value, (ast.Tuple, ast.List)):
            return {e.value for e in n.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    raise AssertionError(f"{variable} not found as a module-level tuple")


def layer_of(module: str) -> tuple[str, str] | None:
    """(matching LAYER prefix, layer) for a dotted module below gtdebug_backend, longest prefix first."""
    parts = module.split(".") if module else []
    for i in range(len(parts), -1, -1):
        prefix = ".".join(parts[:i])
        if prefix in LAYER and (i > 0 or not module):
            return prefix, LAYER[prefix]
    return None


def _backend_target(full: str) -> str | None:
    """The deepest existing gtdebug_backend module named by an import target ('' = root), else None."""
    if full != PKG and not full.startswith(PKG + "."):
        return None
    if full == f"{PKG}.integ_ref" or full.startswith(f"{PKG}.integ_ref."):
        return None      # a relative import resolved inside the integration: it is not a core module
    parts = full.split(".")[1:]
    while parts and not _is_module(".".join(parts)):
        parts.pop()
    return ".".join(parts)


def layer_violations(sources: Mapping[str, tuple[str, bool, str]]) -> tuple[set[tuple[str, str]], list[str]]:
    """For {module: (source, is_pkg, filename)}: the set of (importer, imported prefix) going upwards, and the
    modules no LAYER prefix covers."""
    bad: set[tuple[str, str]] = set()
    unclassified: list[str] = []
    for module, (src, is_pkg, filename) in sources.items():
        own = layer_of(module)
        if own is None:
            unclassified.append(module or "<root>")
            continue
        names = imported_modules(src, module, is_pkg, filename)
        if module in STRING_IMPORTS:
            names |= string_imports(src, STRING_IMPORTS[module])
        for full in names:
            target = _backend_target(full)
            if target is None or target == module:
                continue
            theirs = layer_of(target)
            if theirs is None:
                unclassified.append(target)
                continue
            if RANK[theirs[1]] > RANK[own[1]]:
                bad.add((module, theirs[0]))
            elif own[1] == theirs[1] == "feature":
                g_own, g_theirs = _group(own[0]), _group(theirs[0])
                if g_own is None or g_theirs is None:
                    unclassified.append(f"{module if g_own is None else target} (no GROUP)")
                elif g_own != g_theirs and g_theirs not in GROUP_REQUIRES[g_own]:
                    bad.add((module, theirs[0]))
    return bad, sorted(set(unclassified))


def _group(prefix: str) -> str | None:
    return GROUP.get(prefix) or GROUP.get(prefix.split(".")[0])


def _backend_sources() -> dict[str, tuple[str, bool, str]]:
    out: dict[str, tuple[str, bool, str]] = {}
    for p in _py_files(BACKEND_DIR):
        module, is_pkg = _module_name(p)
        with open(p, encoding="utf-8") as fh:
            out[module] = (fh.read(), is_pkg, p)
    return out


def _integration_sources() -> dict[str, tuple[str, bool, str]]:
    """The files of the integration package as modules ``integ_ref.*``: it imports the core by absolute name only."""
    out: dict[str, tuple[str, bool, str]] = {}
    for p in _py_files(INTEG_DIR):
        rel = os.path.relpath(p, INTEG_DIR)[:-3].replace(os.sep, ".")
        is_pkg = rel == "__init__" or rel.endswith(".__init__")
        module = ".".join(x for x in ("integ_ref", rel.removesuffix("__init__").rstrip(".")) if x)
        with open(p, encoding="utf-8") as fh:
            out[module] = (fh.read(), is_pkg, p)
    return out


def _absolute_roots(path: str) -> set[str]:
    """Top-level names of the absolute imports of a file outside the backend (relative ones stay in its package)."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.add(n.module.split(".")[0])
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name == "import_module" and n.args and isinstance(n.args[0], ast.Constant) \
                    and isinstance(n.args[0].value, str):
                out.add(n.args[0].value.split(".")[0])
    return out


# ------------------------------------------------------------------------------------------------ tests


def test_every_backend_module_has_a_layer():
    _, unclassified = layer_violations({**_backend_sources(), **_integration_sources()})
    assert unclassified == [], "give these modules a layer in LAYER (tests/backend/test_layers.py)"


def test_imports_point_inward_only():
    bad, _ = layer_violations({**_backend_sources(), **_integration_sources()})
    new = sorted(bad - set(ALLOWED))
    stale = sorted(set(ALLOWED) - bad)
    assert new == [], "upward imports (importer, imported): move the code down or invert the dependency"
    assert stale == [], "these violations are gone: delete their ALLOWED entries"


def test_an_upward_import_is_caught():
    """Acceptance of P0.1: the kernel importing a feature package fails."""
    src = "from __future__ import annotations\nimport gtdebug_backend.explain\n"
    bad, _ = layer_violations({"guard.limits": (src, False, "limits.py")})
    assert ("guard.limits", "explain") in bad
    lazy = "def f():\n    from ..explain import common\n    return common\n"
    bad, _ = layer_violations({"guard.limits": (lazy, False, "limits.py")})
    assert ("guard.limits", "explain") in bad
    dyn = "import importlib\nM = importlib.import_module('gtdebug_backend.studies')\n"
    bad, _ = layer_violations({"jobs.core": (dyn, False, "core.py")})
    assert ("jobs.core", "studies") in bad


def test_a_sideways_feature_import_is_caught():
    bad, _ = layer_violations({"aeb.x": ("from ..sensors import points\n", False, "x.py")})
    assert ("aeb.x", "sensors") in bad
    ok, _ = layer_violations({"aeb.x": ("from ..evidence import domain\n", False, "x.py")})
    assert ok == set()


def test_names_imported_from_string_lists_count():
    src = "DECLARING_MODULES = ('gtdebug_backend.analysis', 'gtdebug_backend.resources.config')\n"
    bad, _ = layer_violations({"settings.registry": (src, False, "registry.py")})
    assert bad == {("settings.registry", "analysis")}


def test_relative_import_module_is_resolved():
    src = "import importlib\nM = importlib.import_module('..explain', package=__package__)\n"
    bad, _ = layer_violations({"guard.x": (src, False, "x.py")})
    assert ("guard.x", "explain") in bad


def test_groups_cover_every_feature_package_and_requires_are_known():
    feature = {p for p, layer in LAYER.items() if layer == "feature"}
    assert feature == set(GROUP), "every feature package needs a GROUP"
    assert set(GROUP_REQUIRES) == set(GROUP.values())
    assert all(r <= set(GROUP_REQUIRES) for r in GROUP_REQUIRES.values())


def test_adapter_package_names_are_derived():
    assert {"gtdebug_live", "perfkit"} <= set(ADAPTER_PACKAGES)      # the integration's own adapters: tests/integration


def test_downward_and_same_layer_imports_pass():
    src = "from ..store import Run\nfrom . import common\nfrom .. import SCHEMA_VERSION\nfrom ..api import errors\n"
    bad, unclassified = layer_violations({"explain.x": (src, False, "x.py")})
    assert bad == set() and unclassified == []


def test_only_known_adapter_files_import_the_backend():
    found = {}
    for p in _py_files(ADAPTERS_DIR):
        rel = os.path.relpath(p, WS).replace(os.sep, "/")
        if rel.split("/")[1] not in PRODUCT_ADAPTERS:      # an integration's adapter: tests/integration/test_adapter_layers.py
            continue
        if "/tests/" in rel or rel.split("/")[-1].startswith("test_"):
            continue
        if PKG in _absolute_roots(p):
            found[rel] = True
    assert sorted(set(found) - set(ADAPTER_IMPORTS_BACKEND)) == [], "adapters must not import the backend"
    present = {p for p in ADAPTER_IMPORTS_BACKEND if os.path.isfile(os.path.join(WS, p))}      # adapters/capture is not in the product export
    assert sorted(present - set(found)) == [], "stale ADAPTER_IMPORTS_BACKEND entries"


def test_only_known_backend_modules_import_the_adapters():
    found = set()
    for module, (src, is_pkg, filename) in _backend_sources().items():
        roots = {m.split(".")[0] for m in imported_modules(src, module, is_pkg, filename) if m}
        if roots & set(ADAPTER_PACKAGES):
            found.add(module)
    assert sorted(found - set(BACKEND_IMPORTS_ADAPTERS)) == [], "the backend must not import the adapters"
    assert sorted(set(BACKEND_IMPORTS_ADAPTERS) - found) == [], "stale BACKEND_IMPORTS_ADAPTERS entries"


def test_the_core_never_imports_the_reference_integration():
    """Cards P6.1 / P7.1: ``gtwb_integ_ref`` (integrations/) is reached by name through the plugin manifest
    (``[provides.data]``), never imported, so it can be installed on its own."""
    found = sorted(m for m, (src, is_pkg, filename) in _backend_sources().items()
                   if INTEG_PKG in {n.split(".")[0] for n in imported_modules(src, m, is_pkg, filename)})
    assert found == [], "read the integration through plugins.registry().data_module(name), do not import it"


def test_the_integration_package_is_not_inside_the_core():
    """(That it exists is checked in tests/integration: the product export has no integrations/ folder.)"""
    assert not os.path.exists(os.path.join(BACKEND_DIR, "integ_ref"))


MODULES_DIR = os.path.join(WS, "modules")


def _module_packages() -> dict[str, str]:
    """Self-contained modules (``modules/<name>/src/<package>``): package name -> its folder."""
    out: dict[str, str] = {}
    for name in sorted(os.listdir(MODULES_DIR)) if os.path.isdir(MODULES_DIR) else []:
        src = os.path.join(MODULES_DIR, name, "src")
        for pkg in sorted(os.listdir(src)) if os.path.isdir(src) else []:
            if os.path.isfile(os.path.join(src, pkg, "__init__.py")):
                out[pkg] = os.path.join(src, pkg)
    return out


# Which of our libraries a library may import (modules/README.md, rule 1). A new module needs an entry: a deliberate decision.
ALLOWED_LIBRARY_IMPORTS: dict[str, set[str]] = {
    "split_quality": set(),
    "sensor_state": set(),
    "sensor_state_loomy": {"sensor_state"},
    "sensor_state_project_match": {"sensor_state"},
}


def _declared(package_dir: str) -> str:
    """Everything the module declares as a dependency, as one text with ``_`` for ``-``."""
    root = os.path.dirname(os.path.dirname(package_dir))
    with open(os.path.join(root, "pyproject.toml"), "rb") as fh:
        found = list(tomllib.load(fh)["project"].get("dependencies", []))
    for name in ("requirements.txt", "requirements_internal.txt"):
        path = os.path.join(root, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                found += fh.read().splitlines()
    return "\n".join(found).replace("-", "_")


def library_violations(packages: Mapping[str, str]) -> list[str]:
    """For {package: folder}: what imports another library without being allowed to, or without declaring it."""
    bad = [f"{pkg}: no entry in ALLOWED_LIBRARY_IMPORTS" for pkg in packages if pkg not in ALLOWED_LIBRARY_IMPORTS]
    for pkg, folder in packages.items():
        used = {name for p in _py_files(folder) for name in _top_imports(p) if name in packages and name != pkg}
        bad += [f"{pkg} imports {name}" for name in sorted(used - ALLOWED_LIBRARY_IMPORTS.get(pkg, set()))]
        bad += [f"{pkg} does not declare {name}" for name in sorted(used) if not re.search(rf"^(xflow_)?{name}\b", _declared(folder), re.MULTILINE)]
    return bad


def _top_imports(path: str) -> set[str]:
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_the_core_never_imports_a_self_contained_module():
    """Repository layout (PRODUCT_ARCHITECTURE.md §7): modules reach the workbench through files and a plugin only."""
    mods = set(_module_packages())
    found = sorted(m for m, (src, is_pkg, filename) in _backend_sources().items()
                   if mods & {n.split(".")[0] for n in imported_modules(src, m, is_pkg, filename)})
    assert found == [], f"the core imports a module package ({sorted(mods)}); connect it by files or a plugin"


def test_a_self_contained_module_never_imports_the_workbench():
    banned = {PKG, INTEG_PKG, *ADAPTER_PACKAGES}
    found = []
    for folder in _module_packages().values():
        for p in _py_files(folder):
            hits = banned & _top_imports(p)
            if hits:
                found.append(f"{os.path.relpath(p, WS)}: {sorted(hits)}")
    assert found == [], "modules/ stays self-contained (modules/README.md)"


def test_libraries_import_only_what_the_table_allows():
    assert library_violations(_module_packages()) == []


def test_a_planted_library_import_is_found(tmp_path: Path):
    packages = _module_packages()
    if "split_quality" not in packages:
        pytest.skip("modules/split_quality is not in this checkout")
    there = tmp_path / "split_quality"
    shutil.copytree(os.path.dirname(os.path.dirname(packages["split_quality"])), there, ignore=shutil.ignore_patterns("__pycache__"))
    package = there / "src" / "split_quality"
    packages = {**packages, "split_quality": str(package)}
    assert library_violations(packages) == []
    (package / "planted.py").write_text("def f():\n    from sensor_state.core import model\n", encoding="utf-8")
    assert library_violations(packages) == ["split_quality imports sensor_state", "split_quality does not declare sensor_state"]
    assert library_violations({"brand_new": str(package)})[0] == "brand_new: no entry in ALLOWED_LIBRARY_IMPORTS"
