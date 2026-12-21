"""Discovery and state of the plugins (decision 0013, card P2.1).

Four sources, in this order (an id, route or tab claimed twice belongs to the first one):

- ``builtin``    ``gtdebug_backend/builtin_plugins/*.toml``: the manifests of the packages of this workbench;
- ``workspace``  ``<workspace>/integrations/<package>/`` (in git: the integrations that ship with this repository);
- ``installed``  Python packages with an entry point in the group ``gtwb.plugins`` (its value names the package);
- ``local``      ``<workspace>/plugins/<package>/`` (not in git; for development and private plugins).

``workspace`` and ``local`` are read by the same code (a link, a name that is no package name, or a name that shadows
another module makes the plugin unusable). A package may hold several plugins: ``plugin.toml`` and every
``plugin.d/*.toml`` next to it. A package that is both in ``integrations/`` and installed loads once, as ``workspace``:
the same folder (an editable install) is one copy; a separate installed copy (a wheel) is left unused with a note on the
plugin, and the folder in ``integrations/`` is imported (``PluginRegistry._pin``), so the code that runs is the code whose
manifest was read.

There is no other source: no network, no path from a request or a setting. Discovery only *reads* manifests. Plugin
code is imported when one of its targets is first used, and a failure is recorded on that plugin (``runtime``) instead
of reaching the caller, so a broken plugin never takes the workbench or another plugin down.

Plugins are trusted code: enabling one runs it with the rights of the workbench (PRODUCT_ARCHITECTURE §8).

The set of plugins is read once per process (a new plugin needs a restart); whether one is switched on is evaluated on
every call, so the ``plugins.disabled`` setting works at once.
"""
from __future__ import annotations

import dataclasses
import importlib
import importlib.machinery
import importlib.util
import logging
import re
import sys
import threading
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from .. import workspace
from ..api import PLUGIN_API_VERSION
from . import manifest as M

log = logging.getLogger("gtdebug.plugins")

PACKAGE = "gtdebug_backend"
BACKEND = Path(__file__).resolve().parents[1]
WS = workspace.root()
BUILTIN_DIR = BACKEND / "builtin_plugins"
WORKSPACE_DIR = WS / "integrations"
LOCAL_DIR = WS / "plugins"
EXTRA_MANIFESTS = "plugin.d"
# Plugins outside builtin_plugins/ that the workbench treats as required (cannot be switched off, keep their claimed names
# even when they have problems): plugin id -> the one package that may hold it. Decided here, never by a manifest key.
CORE_REQUIRED = {"integ.ref": "gtwb_integ_ref"}
GROUP = "gtwb.plugins"
MAX_PLUGINS = 200
MAX_ID_TEXT = 80
_FILE_NOTE = re.compile(r" \((?:[A-Za-z]:)?[\\/][^()]*\)$")     # "cannot import name 'x' from 'y' (/path/y.py)"


@dataclass
class Plugin:
    """One discovered plugin. ``manifest`` is None when it does not validate."""
    id: str                                   # the manifest id, else the file / package name
    origin: str                               # builtin | workspace | installed | local
    package: str
    root: Path                                # package folder
    manifest: M.Manifest | None = None
    problems: list[str] = field(default_factory=list)       # found at discovery: the plugin never loads
    runtime: dict[str, str] = field(default_factory=dict)   # target -> why its import failed
    logged: set[tuple[str, str]] = field(default_factory=set)   # (target, error) already written to the log
    notes: list[str] = field(default_factory=list)          # worth reading, not a problem (e.g. an unused installed copy)
    pinned: bool = False                      # an installed copy of the package exists too: import this folder, not that one

    @property
    def shipped(self) -> bool:
        """Part of this repository (built-in or tracked integration), or the required integration installed from the package
        the core names for it (same id and package as ``CORE_REQUIRED``): its bundle namespaces are read as the core's own."""
        return self.origin in ("builtin", "workspace") or (self.origin == "installed" and CORE_REQUIRED.get(self.id) == self.package)


def _setting(key: str, default: Any) -> Any:
    from ..settings.registry import get
    return get(key, default)


def _installed_entry_points() -> Iterable[Any]:
    from importlib import metadata  # slow to import; needed once, at discovery
    return metadata.entry_points(group=GROUP)


class PluginRegistry:
    """The plugins of one process. The arguments are for tests; :func:`registry` is the shared instance."""

    def __init__(self, builtin_dir: Path | None = None, local_dir: Path | None = None,
                 entry_points: Callable[[], Iterable[Any]] | None = None,
                 get_setting: Callable[[str, Any], Any] = _setting, workspace_dir: Path | None = None):
        self._builtin_dir, self._local_dir = Path(builtin_dir or BUILTIN_DIR), Path(local_dir or LOCAL_DIR)
        # a given built-in folder (tests build their own set) brings no integrations unless one is named; the real one does
        self._workspace_dir = Path(workspace_dir or (self._builtin_dir.with_name("integrations") if builtin_dir else WORKSPACE_DIR))
        self._entry_points = entry_points or _installed_entry_points
        self._get = get_setting
        self._lock = threading.RLock()
        self._plugins: tuple[Plugin, ...] | None = None

    # ------------------------------------------------------------------------------------------ discovery
    def plugins(self) -> tuple[Plugin, ...]:
        """Every plugin found, valid or not, in discovery order."""
        with self._lock:
            if self._plugins is None:
                installed = self._installed_packages()
                tracked = self._folders(self._workspace_dir, "workspace", installed)
                found = [*self._builtin(), *tracked, *self._installed(tracked), *self._folders(self._local_dir, "local")]
                self._check_claims(found)
                self._check_requirements(found)
                for p in found:
                    if p.problems:
                        log.warning("plugin %s (%s) not usable: %s", p.id, p.origin, "; ".join(p.problems))
                self._plugins = tuple(found)
            return self._plugins

    def _builtin(self) -> list[Plugin]:
        files = sorted(self._builtin_dir.glob("*.toml")) if self._builtin_dir.is_dir() else []
        return [self._read(f.stem, "builtin", PACKAGE, BACKEND, f) for f in files]

    def _installed_packages(self) -> set[str]:
        """The package names the entry points of installed distributions name (nothing is imported)."""
        try:
            return {str(ep.value) for ep in self._entry_points() if str(ep.value).isidentifier()}
        except Exception:      # reported once, by ``_installed``
            return set()

    def _installed(self, tracked: list[Plugin]) -> list[Plugin]:
        out: list[Plugin] = []
        known = {(p.package, p.root.resolve()) for p in tracked}      # already read as ``workspace``
        pinned = {p.package: p for p in tracked if p.pinned}
        try:
            eps = sorted(self._entry_points(), key=lambda e: str(e.name))
        except Exception as e:     # broken package metadata somewhere in the environment
            log.warning("installed plugins not listed: %s: %s", type(e).__name__, e)
            return out
        for ep in eps[:MAX_PLUGINS]:
            name, package = str(ep.name)[:MAX_ID_TEXT], str(ep.value)
            bad = Plugin(name, "installed", package[:MAX_ID_TEXT], Path())
            if not package.isidentifier():
                bad.problems.append(f"entry point: expected a top-level package name, got {package[:MAX_ID_TEXT]!r}")
                out.append(bad)
                continue
            try:
                spec = importlib.util.find_spec(package)      # a top-level name: nothing is imported
            except (ImportError, ValueError) as e:
                spec = None
                bad.problems.append(f"{type(e).__name__}: {e}")
            where = list(spec.submodule_search_locations or []) if spec else []
            if not where:
                bad.problems = bad.problems or [f"package {package!r} not found"]
                out.append(bad)
                continue
            root = Path(where[0])
            if (package, root.resolve()) in known:
                continue
            if package in pinned:
                note = f"an installed copy of {package!r} ({root}) is not used: the copy in {self._workspace_dir.name}/ is"
                for p in tracked:
                    if p.package == package and note not in p.notes:
                        p.notes.append(note)
                        log.info("plugin %s: %s", p.id, note)
                continue
            out += self._package(name, "installed", package, root)
        return out

    def _folders(self, folder: Path, origin: str, installed: Collection[str] = ()) -> list[Plugin]:
        """The plugin packages in ``folder`` (``workspace`` or ``local``): one subfolder each, with a ``plugin.toml``.
        ``installed``: package names of installed distributions; a ``workspace`` folder of such a name is that package's
        preferred copy (see the module note), not a shadow of it."""
        if not folder.is_dir():
            return []
        out: list[Plugin] = []
        base = folder.resolve()
        try:
            folders = sorted(base.iterdir())[:MAX_PLUGINS]
        except OSError as e:
            log.warning("%s plugins not listed: %s", origin, e.strerror or type(e).__name__)
            return out
        for d in folders:
            try:
                if not (d / "plugin.toml").is_file():
                    continue
                found = self._package(d.name[:MAX_ID_TEXT], origin, d.name, d)
                linked = d.resolve() != d
            except OSError as e:       # e.g. a folder of another user: that plugin's problem only
                out.append(Plugin(d.name[:MAX_ID_TEXT], origin, d.name, d, problems=[f"not readable: {e.strerror or type(e).__name__}"]))
                continue
            out += found
            for p in found:
                if linked:
                    p.problems.append(f"the plugin folder is a link; copy it into {folder.name}/")
                elif not d.name.isidentifier():
                    p.problems.append(f"folder name {d.name[:MAX_ID_TEXT]!r} is not a valid package name")
                elif origin == "workspace" and d.name in installed and d.name not in sys.stdlib_module_names:
                    for p in found:
                        p.pinned = True
                elif self._shadows(d):
                    p.problems.append(f"a Python package or module named {d.name!r} already exists; rename the folder, or "
                                      "uninstall the other copy")
        if out and str(base) not in sys.path:
            sys.path.append(str(base))      # last: a plugin can never replace an installed or standard module
        return out

    def _package(self, name: str, origin: str, package: str, root: Path) -> list[Plugin]:
        """The plugins of one package: ``plugin.toml``, then every ``plugin.d/*.toml`` (a package may hold several)."""
        out = [self._read(name, origin, package, root, root / "plugin.toml")]
        extra = root / EXTRA_MANIFESTS
        try:
            files = sorted(extra.glob("*.toml"))[:MAX_PLUGINS] if extra.is_dir() else []
        except OSError as e:
            files = []
            out[0].problems.append(f"{EXTRA_MANIFESTS}/: {e.strerror or type(e).__name__}")
        for f in files:
            if f.is_symlink():
                out.append(Plugin(f.stem[:MAX_ID_TEXT], origin, package, root, problems=[f"{EXTRA_MANIFESTS}/{f.name} is a link"]))
            else:
                out.append(self._read(f.stem[:MAX_ID_TEXT], origin, package, root, f))
        return out

    @staticmethod
    def _shadows(d: Path) -> bool:
        if d.name in sys.stdlib_module_names:
            return True
        try:
            spec = importlib.util.find_spec(d.name)
        except (ImportError, ValueError):
            return True
        here = d.resolve()
        return spec is not None and here not in [Path(x).resolve() for x in spec.submodule_search_locations or []]

    @staticmethod
    def _read(name: str, origin: str, package: str, root: Path, file: Path) -> Plugin:
        p = Plugin(name, origin, package, root)
        try:
            with open(file, "rb") as fh:
                data = fh.read(M.MAX_MANIFEST_BYTES + 1)
            m = M.parse(data, package, PLUGIN_API_VERSION, builtin=origin == "builtin")
        except OSError as e:
            p.problems.append(f"{file.name}: {e.strerror or type(e).__name__}")
            return p
        except M.ManifestError as e:
            p.problems.extend(e.problems)
            return p
        if origin in ("workspace", "installed") and CORE_REQUIRED.get(m.id) == package:
            m = dataclasses.replace(m, required=True)
        p.id, p.manifest = m.id, m
        for mod in dict.fromkeys(m.modules()):
            base = root.joinpath(*mod.split(".")[1:])
            if not (base / "__init__.py").is_file() and (base == root or not base.with_name(base.name + ".py").is_file()):
                p.problems.append(f"module {mod!r} does not exist")
        for t in m.tabs:
            if t.module and not (root / "static" / t.module).is_file():
                p.problems.append(f"tab {t.id!r}: static/{t.module} does not exist")
        return p

    @staticmethod
    def _check_claims(found: list[Plugin]) -> None:
        owner: dict[tuple[str, str], str] = {}
        for p in sorted(found, key=lambda x: not (x.manifest is not None and x.manifest.required)):    # required ones first
            if p.manifest is None:
                continue
            m = p.manifest
            claims = [("plugin id", m.id), *(("route", r) for r in m.routes), *(("data", d) for d in m.data),
                      *(("tab", t.id) for t in m.tabs)]
            p.problems += [f"{c[0]} {c[1]!r} already belongs to {owner[c]}" for c in claims if c in owner]
            if not p.problems or m.required:       # a broken required plugin keeps its names
                for c in claims:
                    owner.setdefault(c, f"{m.id} ({p.origin})")

    @staticmethod
    def _check_requirements(found: list[Plugin]) -> None:
        """Missing requirements and cycles, repeated until nothing changes: what needs a broken plugin is broken too."""
        changed = True
        while changed:
            changed = False
            good = {p.id: p.manifest for p in found if p.manifest is not None and not p.problems}
            tokens = {c for m in good.values() for c in m.capabilities}
            for p in found:
                m = p.manifest
                if m is None or p.problems:
                    continue
                p.problems += [f"requires plugin {r!r}, which is missing or not usable"
                               for r in m.requires_plugins if r not in good]
                p.problems += [f"requires capability {c!r}, which no plugin provides"
                               for c in m.requires_capabilities if c not in tokens]
                if not p.problems and p.id in _reachable(good, p.id):
                    p.problems.append("requires itself through other plugins (cycle)")
                changed |= bool(p.problems)

    # ------------------------------------------------------------------------------------------ state
    def _off(self) -> set[str]:
        raw = self._get("plugins.disabled", [])
        return {x for x in raw if isinstance(x, str)} if isinstance(raw, (list, tuple)) else set()

    def ignored_ids(self) -> list[str]:
        """Entries of ``plugins.disabled`` without effect: unknown ids and plugins that cannot be switched off."""
        can = {p.id for p in self.plugins() if p.manifest is None or not p.manifest.required}
        return sorted(self._off() - can)

    def states(self) -> dict[str, tuple[str, str | None]]:
        """Plugin id -> (``active`` | ``disabled`` | ``error``, reason), for the valid plugins; evaluated now."""
        valid = self.valid()
        off = self._off()
        out: dict[str, tuple[str, str | None]] = {
            p.id: ("disabled", "switched off in Settings") for p, m in valid if p.id in off and not m.required}
        changed = True
        while changed:           # what needs a plugin (or a capability only it provides) that is off, is off too
            changed = False
            tokens = {c for p, m in valid if p.id not in out for c in m.capabilities}
            for p, m in valid:
                if p.id in out:
                    continue
                gone = next((r for r in m.requires_plugins if r in out), None) or \
                    next((c for c in m.requires_capabilities if c not in tokens), None)
                if gone is not None:
                    out[p.id] = ("disabled", f"needs {gone}, which is switched off")
                    changed = True
        for p, _ in valid:
            errors = "; ".join(f"{t}: {e}" for t, e in list(p.runtime.items()))
            out.setdefault(p.id, ("error", errors) if errors else ("active", None))
        return out

    def valid(self) -> list[tuple[Plugin, M.Manifest]]:
        """Plugins without a discovery problem, switched off or not (their settings and job kinds stay declared, so
        switching one off and on again needs no restart and loses no stored value)."""
        return [(p, p.manifest) for p in self.plugins() if p.manifest is not None and not p.problems]

    def enabled(self) -> list[Plugin]:
        """Valid plugins that are not switched off (one whose import failed is included: its other targets may work)."""
        st = self.states()
        return [p for p in self.plugins() if not p.problems and st[p.id][0] != "disabled"]

    def available(self) -> list[dict[str, Any]]:
        """Every plugin with its state, for the GUI."""
        st, off = self.states(), self._off()
        out = []
        for p in self.plugins():
            m = p.manifest
            broken = bool(p.problems) or m is None
            if not broken:
                state, reason = st[p.id]
            elif p.id in off and (m is None or not m.required):
                state, reason = "disabled", "switched off in Settings (and not usable: " + "; ".join(p.problems) + ")"
            else:
                state, reason = "error", "; ".join(p.problems)
            row: dict[str, Any] = {"id": p.id, "origin": p.origin, "state": state, "reason": reason,
                                   "usable": not broken and state != "disabled"}
            if m is not None:
                row |= {"kind": m.kind, "version": m.version, "api": m.api, "description": m.description,
                        "required": m.required, "requires": list(m.requires_plugins), "routes": list(m.routes),
                        "notes": list(p.notes),
                        "tabs": [{"id": t.id} if t.module is None else
                                 {"id": t.id, "label": t.label, "section": t.section, "module": t.module,
                                  "title": t.title, "needs": list(t.needs)} for t in m.tabs
                                 if t.module or p.shipped or not broken]}
            out.append(row)
        return out

    def schema_targets(self) -> list[tuple[Plugin, str]]:
        """The bundle namespaces to use: all of the shipped plugins (built-in, tracked integrations), of the others those that are switched on."""
        on = {p.id for p in self.enabled()} if any(not p.shipped and m.schemas for p, m in self.valid()) else set()
        return [(p, t) for p, m in self.valid() if p.shipped or p.id in on for t in m.schemas]

    # ------------------------------------------------------------------------------------------ routes
    def route_module(self, name: str) -> ModuleType | None:
        """The extension module behind ``/api/x/<name>``; None when unknown, switched off or failing to import."""
        for p in self.enabled():
            if p.manifest is not None and name in p.manifest.routes:
                return self._extension(p, p.manifest.routes[name])
        return None

    def _extension(self, p: Plugin, module: str) -> ModuleType | None:
        mod = self.load_module(p, module)
        return mod if mod is not None and self.load(p, f"{module}:handle") is not None else None

    def why_no_route(self, name: str) -> str:
        """One line for the 404 of ``/api/x/<name>``; imports nothing."""
        st = self.states()
        for p in self.plugins():
            if p.manifest is None or name not in p.manifest.routes:
                continue
            if not p.problems and st[p.id][0] == "disabled":
                return f"extension {name!r} is off (plugin {p.id}: {st[p.id][1]})"
            return f"extension {name!r} is not usable: {'; '.join(p.problems) or st[p.id][1] or 'not loaded'}"
        return f"no extension {name!r}"

    def routes(self) -> list[dict[str, Any]]:
        """Every route that is not switched off, imported: ``{name, plugin, loaded, description, error}``."""
        st, off = self.states(), self._off()
        out: dict[str, dict[str, Any]] = {}
        for p in self.plugins():
            if p.manifest is None or (p.id in off if p.problems else st[p.id][0] == "disabled"):
                continue
            for name, module in p.manifest.routes.items():
                mod = None if p.problems else self._extension(p, module)
                error = None if mod is not None else (
                    "; ".join(p.problems) or p.runtime.get(module) or p.runtime.get(f"{module}:handle"))
                out.setdefault(name, {"name": name, "plugin": p.id, "loaded": mod is not None,
                                      "description": str(getattr(mod, "DESCRIPTION", "")), "error": error})
        return list(out.values())

    # ------------------------------------------------------------------------------------------ data
    def data_module(self, name: str) -> ModuleType | None:
        """The module a switched-on plugin offers under ``[provides.data] <name>``: how a kernel feature reads what an
        integration contributes without importing it. None when no plugin offers it, it is off, or it fails to import."""
        for p in self.enabled():
            if p.manifest is not None and name in p.manifest.data:
                return self.load_module(p, p.manifest.data[name])
        return None

    # ------------------------------------------------------------------------------------------ targets
    def _pin(self, plugin: Plugin) -> None:
        """Make ``sys.modules[package]`` the plugin's own folder, never an installed copy of the same name: the package is
        created from that folder, without touching ``sys.path`` (so nothing can come in front of an installed or standard
        module). Raises ImportError when another copy was imported before."""
        package, root = plugin.package, plugin.root.resolve()
        with self._lock:
            cur = sys.modules.get(package)
            if cur is not None:
                where = [Path(x).resolve() for x in getattr(cur, "__path__", [])]
                if root not in where:
                    raise ImportError(f"package {package!r} was imported from {where[0] if where else '?'} before the copy in {root}")
                return
            init = root / "__init__.py"
            spec = (importlib.util.spec_from_file_location(package, init, submodule_search_locations=[str(root)])
                    if init.is_file() else importlib.machinery.ModuleSpec(package, None, is_package=True))
            if spec is None:
                raise ImportError(f"cannot read package {package!r} from {root}")
            spec.submodule_search_locations = [str(root)]
            mod = importlib.util.module_from_spec(spec)
            sys.modules[package] = mod
            try:
                if spec.loader is not None:
                    spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop(package, None)
                raise

    def load_module(self, plugin: Plugin, module: str) -> ModuleType | None:
        """Import one target module of ``plugin``; None (and the error on the plugin) when that fails."""
        try:
            if plugin.pinned:
                self._pin(plugin)
            mod = importlib.import_module(module)
        except (Exception, SystemExit) as e:       # any error of plugin code stays with the plugin
            self.report(plugin, module, f"{type(e).__name__}: {e}")
            return None
        plugin.runtime.pop(module, None)
        return mod

    def load(self, plugin: Plugin, target: str) -> Any:
        """The object behind ``module:attribute``; None (and the error on the plugin) when that fails."""
        module, _, attr = target.partition(":")
        mod = self.load_module(plugin, module)
        if mod is None:
            return None
        try:
            value = getattr(mod, attr)
        except AttributeError as e:
            self.report(plugin, target, f"{type(e).__name__}: {e}")
            return None
        plugin.runtime.pop(target, None)
        return value

    @staticmethod
    def report(plugin: Plugin, target: str, error: str) -> None:
        """Record that ``target`` of ``plugin`` is not usable: shown as the plugin's error."""
        text = _FILE_NOTE.sub("", error)
        if (target, text) not in plugin.logged and len(plugin.logged) < 100:      # once per distinct error, not per request
            plugin.logged.add((target, text))
            log.warning("plugin %s: %s not loaded: %s", plugin.id, target, text)
        plugin.runtime[target] = text


def _reachable(good: dict[str, M.Manifest], start: str) -> set[str]:
    seen: set[str] = set()
    todo = list(good[start].requires_plugins)
    while todo:
        x = todo.pop()
        if x not in seen:
            seen.add(x)
            todo += good[x].requires_plugins if x in good else ()
    return seen


_shared: PluginRegistry | None = None
_shared_lock = threading.Lock()


def registry() -> PluginRegistry:
    """The plugin registry of this process."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = PluginRegistry()
        return _shared


def set_registry(reg: PluginRegistry | None) -> PluginRegistry | None:
    """Tests: replace the shared registry (None = rebuild on next use). Returns the previous one."""
    global _shared
    with _shared_lock:
        prev, _shared = _shared, reg
        return prev


__all__ = ["GROUP", "Plugin", "PluginRegistry", "registry", "set_registry"]
