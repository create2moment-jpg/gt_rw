"""``plugin.toml``: parsing and validation. Pure data: nothing here imports or runs plugin code.

A manifest that does not validate raises :class:`ManifestError` with every problem found, so one look is enough to fix
the file. Unknown keys are problems too (a typo must not silently drop a contribution).

    [plugin]
    id = "app.example"             # unique, dotted
    kind = "application"           # one of KINDS
    version = "1.0.0"
    api = ">=1,<2"                 # range of the workbench plugin API (api.PLUGIN_API_VERSION)
    description = "One line"

    [requires]                     # optional
    plugins = ["task.det3d"]
    capabilities = []              # tokens another plugin provides

    [provides]                     # every key optional
    capabilities = ["example"]
    settings = ["gtwb_example.settings:SETTINGS"]
    jobs = ["gtwb_example.jobs:JOB_KINDS"]
    schemas = ["gtwb_example.schema:NAMESPACE"]    # api.bundle.Namespace: fields of a run the plugin owns (API 1.1)

    [provides.routes]              # /api/x/<name> -> extension module (contract: ext/__init__.py)
    example = "gtwb_example.http"

    [provides.data]                # name -> module a kernel feature reads by name (plugins.registry().data_module)
    example = "gtwb_example.catalog"

    [[provides.tabs]]
    id = "example"
    label = "Example"
    section = "debug"
    module = "tab.js"              # inside the package's static/ folder
    needs = ["temporal_memory"]    # what the open run must have (optional): TAB_NEEDS

Every target lies inside the plugin's own package. A tab may be only an ``id`` when the workbench's frontend already has
it (``frontend/js/tabs/registry.js``): the plugin then owns its switch, not its code. ``required`` is for built-in plugins.

One package may hold several manifests: ``plugin.toml`` and ``plugin.d/*.toml`` (plugins/loader.py).
"""
from __future__ import annotations

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

MAX_MANIFEST_BYTES = 64 * 1024
KINDS = ("kernel", "task", "model_family", "sensor", "camera_model", "application", "dataset", "integration")
SECTIONS = ("run", "results", "debug", "model", "data", "training", "workbench")   # frontend tabs/registry.js SECTIONS
TAB_NEEDS = ("temporal_memory", "self_attention", "slot_groups")      # frontend core/profile.js CAPABILITY_REASONS

ID_RE = re.compile(r"[a-z][a-z0-9_]{0,31}(\.[a-z][a-z0-9_]{0,31}){0,3}")
NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")                    # route name (as ext/__init__.py) and capability token
TAB_ID_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}")
VERSION_RE = re.compile(r"\d{1,5}\.\d{1,5}\.\d{1,5}([-+.][0-9A-Za-z.]{1,32})?")
MODULE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
ATTR_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
ASSET_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*(/[A-Za-z0-9_][A-Za-z0-9_-]*)*\.js")
API_CLAUSE_RE = re.compile(r"(>=|<=|==|<|>)\s*(\d{1,4})(?:\.(\d{1,4}))?")


class ManifestError(ValueError):
    """The manifest is not valid; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Tab:
    id: str
    label: str = ""
    section: str = ""
    module: str | None = None         # path below static/; None = a tab the frontend already has
    title: str = ""
    needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Manifest:
    id: str
    kind: str
    version: str
    api: str
    description: str
    required: bool = False            # built-in only: cannot be switched off
    requires_plugins: tuple[str, ...] = ()
    requires_capabilities: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    routes: Mapping[str, str] = field(default_factory=dict)     # name -> module
    data: Mapping[str, str] = field(default_factory=dict)       # name -> module read by a kernel feature
    settings: tuple[str, ...] = ()                              # module:attr
    jobs: tuple[str, ...] = ()
    schemas: tuple[str, ...] = ()
    tabs: tuple[Tab, ...] = ()

    def modules(self) -> list[str]:
        """Every module a target names (existence check of the loader)."""
        return [*self.routes.values(), *self.data.values(), *(t.partition(":")[0] for t in (*self.settings, *self.jobs, *self.schemas))]


def api_matches(spec: str, version: tuple[int, int]) -> bool:
    """Whether ``version`` satisfies every clause of ``spec`` (">=1,<2"). ValueError on a malformed range."""
    ok = True
    for part in spec.split(","):
        m = API_CLAUSE_RE.fullmatch(part.strip())
        if not m:
            raise ValueError(f"malformed API range {spec!r} (expected e.g. \">=1,<2\")")
        op, major, minor = m.group(1), int(m.group(2)), m.group(3)
        # without a minor, a clause compares majors only: "<=1" and "==1" hold for 1.7, ">1" does not
        have = version if minor is not None else (version[0], 0)
        want = (major, int(minor or 0))
        ok &= {">=": have >= want, "<=": have <= want, "==": have == want, "<": have < want, ">": have > want}[op]
    return ok


class _Reader:
    """Collects problems while reading one manifest."""

    def __init__(self, package: str, builtin: bool):
        self.package, self.builtin = package, builtin
        self.problems: list[str] = []

    def bad(self, text: str) -> None:
        self.problems.append(text)

    def table(self, doc: Mapping[str, Any], key: str, allowed: set[str]) -> dict[str, Any]:
        t = doc.get(key, {})
        if not isinstance(t, dict):
            self.bad(f"[{key}]: expected a table")
            return {}
        self.unknown(t, allowed, f"[{key}]")
        return t

    def unknown(self, t: Mapping[str, Any], allowed: set[str], where: str) -> None:
        for k in sorted(set(t) - allowed):
            self.bad(f"{where}: unknown key {k!r}")

    def text(self, t: Mapping[str, Any], key: str, where: str, pattern: re.Pattern[str] | None = None,
             required: bool = True, limit: int = 300) -> str:
        v = t.get(key)
        if v is None and not required:
            return ""
        if not isinstance(v, str) or not v.strip() or len(v) > limit or not v.isprintable():
            self.bad(f"{where}.{key}: expected one line of text (at most {limit} characters)")
            return ""
        if pattern is not None and not pattern.fullmatch(v):
            self.bad(f"{where}.{key}: {v!r} does not match {pattern.pattern}")
            return ""
        return v

    def names(self, t: Mapping[str, Any], key: str, where: str, pattern: re.Pattern[str]) -> tuple[str, ...]:
        v = t.get(key, [])
        if not isinstance(v, list) or any(not isinstance(x, str) or not pattern.fullmatch(x) for x in v):
            self.bad(f"{where}.{key}: expected a list of names matching {pattern.pattern}")
            return ()
        if len(set(v)) != len(v):
            self.bad(f"{where}.{key}: a name is listed twice")
        return tuple(v)

    def module(self, v: Any, where: str) -> str:
        if not isinstance(v, str) or not MODULE_RE.fullmatch(v):
            self.bad(f"{where}: expected a module name, got {v!r}")
            return ""
        if v != self.package and not v.startswith(self.package + "."):
            self.bad(f"{where}: {v!r} is outside the plugin's package {self.package!r}")
            return ""
        return v

    def targets(self, t: Mapping[str, Any], key: str) -> tuple[str, ...]:
        v = t.get(key, [])
        where = f"[provides].{key}"
        if not isinstance(v, list):
            self.bad(f"{where}: expected a list of \"module:attribute\"")
            return ()
        out: list[str] = []
        for x in v:
            mod, sep, attr = x.partition(":") if isinstance(x, str) else ("", "", "")
            if not sep or not ATTR_RE.fullmatch(attr):
                self.bad(f"{where}: expected \"module:attribute\", got {x!r}")
            elif self.module(mod, where):
                out.append(x)
        return tuple(out)

    def tabs(self, v: Any) -> tuple[Tab, ...]:
        if not isinstance(v, list) or any(not isinstance(x, dict) for x in v):
            self.bad("[[provides.tabs]]: expected an array of tables")
            return ()
        out: list[Tab] = []
        for x in v:
            where = f"tab {x.get('id')!r}"
            self.unknown(x, {"id", "label", "section", "module", "title", "needs"}, where)
            tid = self.text(x, "id", where, TAB_ID_RE)
            if set(x) == {"id"}:
                out.append(Tab(tid))
                continue
            section = self.text(x, "section", where)
            if section and section not in SECTIONS:
                self.bad(f"{where}.section: {section!r} is not one of {', '.join(SECTIONS)}")
            needs = self.names(x, "needs", where, NAME_RE)
            for n in needs:
                if n not in TAB_NEEDS:
                    self.bad(f"{where}.needs: {n!r} is not one of {', '.join(TAB_NEEDS)}")
            out.append(Tab(tid, self.text(x, "label", where, limit=40), section, self.text(x, "module", where, ASSET_RE),
                           self.text(x, "title", where, required=False), needs))
        if len({t.id for t in out}) != len(out):
            self.bad("[[provides.tabs]]: a tab id is listed twice")
        return tuple(out)


def parse(data: bytes, package: str, api_version: tuple[int, int], builtin: bool = False) -> Manifest:
    """The validated manifest of the plugin whose code lives in ``package``. :class:`ManifestError` lists all problems."""
    if len(data) > MAX_MANIFEST_BYTES:
        raise ManifestError([f"plugin.toml is larger than {MAX_MANIFEST_BYTES} bytes"])
    try:
        doc = tomllib.loads(data.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, RecursionError) as e:
        raise ManifestError([f"not valid TOML: {e}"]) from e
    r = _Reader(package, builtin)
    r.unknown(doc, {"plugin", "requires", "provides"}, "plugin.toml")
    p = r.table(doc, "plugin", {"id", "kind", "version", "api", "description", *(("required",) if builtin else ())})
    req = r.table(doc, "requires", {"plugins", "capabilities"})
    prov = r.table(doc, "provides", {"capabilities", "settings", "jobs", "schemas", "routes", "data", "tabs"})
    kind = r.text(p, "kind", "[plugin]")
    if kind and kind not in KINDS:
        r.bad(f"[plugin].kind: {kind!r} is not one of {', '.join(KINDS)}")
    api = r.text(p, "api", "[plugin]")
    if api:
        try:
            if not api_matches(api, api_version):
                r.bad(f"[plugin].api: needs plugin API {api}, this workbench has {api_version[0]}.{api_version[1]}")
        except ValueError as e:
            r.bad(f"[plugin].api: {e}")
    required = p.get("required", False)
    if not isinstance(required, bool):
        r.bad("[plugin].required: expected true or false")
    routes = prov.get("routes", {})
    if not isinstance(routes, dict):
        r.bad("[provides.routes]: expected a table of name = \"module\"")
        routes = {}
    for name in routes:
        if not NAME_RE.fullmatch(name):
            r.bad(f"[provides.routes]: route name {name!r} does not match {NAME_RE.pattern}")
    provided = prov.get("data", {})
    if not isinstance(provided, dict):
        r.bad("[provides.data]: expected a table of name = \"module\"")
        provided = {}
    for name in provided:
        if not NAME_RE.fullmatch(name):
            r.bad(f"[provides.data]: name {name!r} does not match {NAME_RE.pattern}")
    m = Manifest(
        id=r.text(p, "id", "[plugin]", ID_RE), kind=kind, version=r.text(p, "version", "[plugin]", VERSION_RE), api=api,
        description=r.text(p, "description", "[plugin]"), required=required is True,
        requires_plugins=r.names(req, "plugins", "[requires]", ID_RE),
        requires_capabilities=r.names(req, "capabilities", "[requires]", NAME_RE),
        capabilities=r.names(prov, "capabilities", "[provides]", NAME_RE),
        routes={n: r.module(v, f"[provides.routes].{n}") for n, v in routes.items()},
        data={n: r.module(v, f"[provides.data].{n}") for n, v in provided.items()},
        settings=r.targets(prov, "settings"), jobs=r.targets(prov, "jobs"), schemas=r.targets(prov, "schemas"),
        tabs=r.tabs(prov.get("tabs", [])))
    if m.id and m.id in m.requires_plugins:
        r.bad("[requires].plugins: the plugin requires itself")
    if r.problems:
        raise ManifestError(r.problems)
    return m
