"""Plugin manifests, discovery and state (card P2.1). Every manifest rule, and: a broken plugin is listed with its error
while the others keep working."""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import helpers  # noqa: F401  (puts backend/ on sys.path)
import pytest
from gtdebug_backend.plugins import PluginRegistry
from gtdebug_backend.plugins import manifest as M
from gtdebug_backend.plugins.loader import Plugin

GOOD = """
[plugin]
id = "app.demo"
kind = "application"
version = "1.0.0"
api = ">=1,<2"
description = "Demo"

[provides]
capabilities = ["demo"]
settings = ["demo_pkg.settings:SETTINGS"]
jobs = ["demo_pkg.jobs:JOB_KINDS"]

[provides.routes]
demo = "demo_pkg.http"

[[provides.tabs]]
id = "demo"
label = "Demo"
section = "debug"
module = "tab.js"
needs = ["temporal_memory"]
"""


def parse(text: str, package: str = "demo_pkg", builtin: bool = False) -> M.Manifest:
    return M.parse(text.encode(), package, (1, 0), builtin)


# ------------------------------------------------------------------------------------------- manifest


def test_a_full_manifest_is_read():
    m = parse(GOOD)
    assert (m.id, m.kind, m.version, m.capabilities) == ("app.demo", "application", "1.0.0", ("demo",))
    assert m.routes == {"demo": "demo_pkg.http"} and m.settings == ("demo_pkg.settings:SETTINGS",)
    assert m.tabs == (M.Tab("demo", "Demo", "debug", "tab.js", "", ("temporal_memory",)),)
    assert m.modules() == ["demo_pkg.http", "demo_pkg.settings", "demo_pkg.jobs"]


@pytest.mark.parametrize(("old", "new", "message"), [
    ('id = "app.demo"', 'id = "App Demo"', "[plugin].id"),
    ('id = "app.demo"', 'id = "a.b.c.d.e"', "[plugin].id"),
    ('id = "app.demo"', 'id = "app.demo\\n"', "[plugin].id"),
    ('id = "app.demo"', "", "[plugin].id"),
    ('kind = "application"', 'kind = "virus"', "[plugin].kind"),
    ('version = "1.0.0"', 'version = "one"', "[plugin].version"),
    ('description = "Demo"', 'description = ""', "[plugin].description"),
    ('api = ">=1,<2"', 'api = ">=2"', "needs plugin API >=2"),
    ('api = ">=1,<2"', 'api = "1.x"', "malformed API range"),
    ('description = "Demo"', 'description = "Demo"\nrequired = true', "unknown key 'required'"),
    ('description = "Demo"', 'description = "Demo"\ncolour = "red"', "unknown key 'colour'"),
    ("[provides]", "[provides]\nstudys = []", "unknown key 'studys'"),
    ("[provides]", "[extra]\nx = 1\n[provides]", "unknown key 'extra'"),
    ("[provides]", '[requires]\nplugins = ["app.demo"]\n[provides]', "requires itself"),
    ("[provides]", '[requires]\nplugins = "task.x"\n[provides]', "[requires].plugins"),
    ('"demo_pkg.settings:SETTINGS"', '"os:environ"', "outside the plugin's package"),
    ('"demo_pkg.settings:SETTINGS"', '"demo_pkg_evil.settings:SETTINGS"', "outside the plugin's package"),
    ('"demo_pkg.settings:SETTINGS"', '"demo_pkg.settings"', 'expected "module:attribute"'),
    ('"demo_pkg.settings:SETTINGS"', '"demo_pkg.settings:__dict__"', 'expected "module:attribute"'),
    ('"demo_pkg.http"', '"demo_pkg..http"', "expected a module name"),
    ('"demo_pkg.http"', "3", "expected a module name"),
    ('demo = "demo_pkg.http"', '"De mo" = "demo_pkg.http"', "route name"),
    ('module = "tab.js"', 'module = "../tab.js"', ".module"),
    ('module = "tab.js"', 'module = "/tab.js"', ".module"),
    ('module = "tab.js"', 'module = "http://x/tab.js"', ".module"),
    ('module = "tab.js"', "", ".module"),
    ('section = "debug"', 'section = "nowhere"', ".section"),
    ('needs = ["temporal_memory"]', 'needs = ["Temporal Memory"]', ".needs"),
    ('needs = ["temporal_memory"]', 'needs = ["gt"]', "is not one of temporal_memory"),
    ('needs = ["temporal_memory"]', "mount = 1", "unknown key 'mount'"),
    ('capabilities = ["demo"]', 'capabilities = ["demo", "demo"]', "listed twice"),
])
def test_each_rule_reports_its_problem(old, new, message):
    assert GOOD.count(old) == 1
    with pytest.raises(M.ManifestError) as e:
        parse(GOOD.replace(old, new))
    assert any(message in p for p in e.value.problems), e.value.problems


def test_all_problems_are_reported_at_once():
    with pytest.raises(M.ManifestError) as e:
        parse(GOOD.replace('kind = "application"', 'kind = "x"').replace('version = "1.0.0"', 'version = "x"'))
    assert len(e.value.problems) == 2


@pytest.mark.parametrize("data", [b"\xff\xfe", b"[plugin", b"x = " + b"[" * 5000, b"#" * (M.MAX_MANIFEST_BYTES + 1), b""],
                         ids=["not-utf8", "not-toml", "nested", "too-big", "empty"])
def test_unreadable_manifests_raise_only_manifest_error(data):
    with pytest.raises(M.ManifestError):
        M.parse(data, "demo_pkg", (1, 0))


@pytest.mark.parametrize(("spec", "version", "ok"), [
    (">=1,<2", (1, 0), True), (">=1,<2", (1, 7), True), (">=1,<2", (2, 0), False), (">=1.2", (1, 1), False),
    (">=1.2", (1, 2), True), ("==1", (1, 9), True), ("==1.0", (1, 9), False), ("<=1", (1, 9), True), (">1", (1, 5), False)])
def test_api_ranges(spec, version, ok):
    assert M.api_matches(spec, version) is ok


def test_only_a_builtin_may_be_required_or_name_a_bare_tab():
    text = ('[plugin]\nid="k.a"\nkind="kernel"\nversion="1.0.0"\napi=">=1"\ndescription="d"\nrequired=true\n'
            '[[provides.tabs]]\nid="overview"\n')
    m = parse(text, "gtdebug_backend", builtin=True)
    assert m.required and m.tabs == (M.Tab("overview"),)
    with pytest.raises(M.ManifestError):
        parse(text)


# ------------------------------------------------------------------------------------------- discovery


def manifest(pid: str, requires: str = "", provides: str = "") -> str:
    return (f'[plugin]\nid = "{pid}"\nkind = "application"\nversion = "1.0.0"\napi = ">=1,<2"\ndescription = "x"\n'
            f"[requires]\n{requires}\n[provides]\n{provides}\n")


class Env:
    """A workspace with local plugins; each package name is unique, so sys.modules never mixes tests."""
    n = 0

    def __init__(self, tmp: Path):
        self.dir = tmp / "plugins"
        self.dir.mkdir()
        self.settings: dict[str, object] = {"plugins.disabled": []}
        self.eps: list[object] = []

    def add(self, pid: str, requires: str = "", provides: str = "", files: dict[str, str] | None = None) -> str:
        Env.n += 1
        package = f"gtwb_test_{Env.n:04d}"
        d = self.dir / package
        d.mkdir()
        (d / "__init__.py").write_text("")
        (d / "plugin.toml").write_text(manifest(pid, requires, provides.replace("PKG", package)))
        for name, text in (files or {}).items():
            (d / name).write_text(text)
        return package

    def registry(self) -> PluginRegistry:
        return PluginRegistry(self.dir.parent / "none", self.dir, lambda: self.eps, lambda k, d: self.settings.get(k, d))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    yield Env(tmp_path)
    for m in [m for m in sys.modules if m.startswith("gtwb_test_")]:
        del sys.modules[m]


def rows(reg: PluginRegistry) -> dict[str, dict]:
    return {r["id"]: r for r in reg.available()}


SETTINGS = 'settings = ["PKG.s:SETTINGS"]'


def test_discovery_runs_no_plugin_code(env):
    pkg = env.add("app.a", provides=SETTINGS, files={"s.py": "raise SystemExit(3)"})
    assert rows(env.registry())["app.a"]["state"] == "active"
    assert not [m for m in sys.modules if m.startswith(pkg)]


def test_without_a_plugins_folder_nothing_changes(env):
    env.dir.rmdir()
    assert env.registry().available() == [] and str(env.dir.resolve()) not in sys.path


def test_a_broken_plugin_is_listed_and_the_others_load(env):
    env.add("app.good", provides=SETTINGS, files={"s.py": "SETTINGS = [1]"})
    env.add("app.boom", provides=SETTINGS, files={"s.py": "1 / 0"})
    env.add("app.exit", provides=SETTINGS, files={"s.py": "raise SystemExit(3)"})
    env.add("app.noattr", provides=SETTINGS, files={"s.py": ""})
    env.add("app.nofile", provides=SETTINGS)
    bad = env.add("app.x")
    (env.dir / bad / "plugin.toml").write_text("[plugin")
    reg = env.registry()
    got = {p.id: [reg.load(p, t) for t in p.manifest.settings] for p in reg.enabled() if p.manifest}
    assert got == {"app.good": [[1]], "app.boom": [None], "app.exit": [None], "app.noattr": [None]}
    r = rows(reg)
    assert r["app.good"]["state"] == "active"
    assert "ZeroDivisionError" in r["app.boom"]["reason"] and "SETTINGS" in r["app.noattr"]["reason"]
    assert "does not exist" in r["app.nofile"]["reason"] and "not valid TOML" in r[bad]["reason"]
    assert {v["state"] for k, v in r.items() if k != "app.good"} == {"error"}


def test_a_failed_import_recovers(env):
    pkg = env.add("app.a", provides=SETTINGS, files={"s.py": "1 / 0"})
    reg = env.registry()
    p = reg.plugins()[0]
    assert reg.load(p, f"{pkg}.s:SETTINGS") is None and rows(reg)["app.a"]["state"] == "error"
    (env.dir / pkg / "s.py").write_text("SETTINGS = [1, 2, 3]")
    assert reg.load(p, f"{pkg}.s:SETTINGS") == [1, 2, 3] and rows(reg)["app.a"]["state"] == "active"


def test_requirements_cycles_and_what_depends_on_them(env):
    env.add("app.base", provides='capabilities = ["cap"]')
    env.add("app.ok", 'plugins = ["app.base"]\ncapabilities = ["cap"]')
    env.add("app.onbroken", 'plugins = ["app.missing"]')
    env.add("app.missing", 'plugins = ["app.nowhere"]')
    env.add("app.nocap", 'capabilities = ["nocap"]')
    env.add("app.c1", 'plugins = ["app.c2"]')
    env.add("app.c2", 'plugins = ["app.c1"]')
    r = rows(env.registry())
    assert {k for k, v in r.items() if v["state"] == "active"} == {"app.base", "app.ok"}
    assert "app.nowhere" in r["app.missing"]["reason"] and "app.missing" in r["app.onbroken"]["reason"]
    assert "nocap" in r["app.nocap"]["reason"] and "cycle" in r["app.c1"]["reason"] and "cycle" in r["app.c2"]["reason"]


def test_the_first_claim_of_an_id_or_route_wins(env):
    route = '[provides.routes]\nsame = "PKG.h"'
    env.add("app.first", provides=route, files={"h.py": ""})
    env.add("app.second", provides=route, files={"h.py": ""})
    env.add("app.first")
    reg = env.registry()
    got = [(p.id, p.problems) for p in reg.plugins()]
    assert got[0] == ("app.first", [])
    assert got[1] == ("app.second", ["route 'same' already belongs to app.first (local)"])
    assert "plugin id 'app.first' already belongs" in got[2][1][0]
    assert [p.package for p in reg.enabled()] == [reg.plugins()[0].package]


def test_a_broken_required_builtin_keeps_its_names():
    text = '[plugin]\nid = "%s"\nkind = "application"\nversion = "1.0.0"\napi = ">=1,<2"\ndescription = "x"\n%s[provides.data]\nlaunch = "%s.d"\n'
    core = Plugin("core", "builtin", "core_pkg", Path())
    core.manifest = parse(text % ("integ.core", "required = true\n", "core_pkg"), "core_pkg", builtin=True)
    core.problems = ["module 'core_pkg.d' does not exist"]
    other = Plugin("other", "local", "other_pkg", Path())
    other.manifest = parse(text % ("app.other", "", "other_pkg"), "other_pkg")
    PluginRegistry._check_claims([core, other])
    assert other.problems == ["data 'launch' already belongs to integ.core (builtin)"]


def test_a_data_module_is_found_by_name_while_its_plugin_is_on(env):
    data = '[provides.data]\ncatalog = "PKG.cat"'
    env.add("app.cat", provides=data, files={"cat.py": "VALUE = 7"})
    env.add("app.dup", provides=data, files={"cat.py": "VALUE = 8"})
    env.add("app.broken", provides='[provides.data]\nother = "PKG.cat"', files={"cat.py": "1 / 0"})
    reg = env.registry()
    mod = reg.data_module("catalog")
    assert mod is not None and mod.VALUE == 7                    # the first claim wins
    assert [p.problems for p in reg.plugins()][1] == ["data 'catalog' already belongs to app.cat (local)"]
    assert reg.data_module("nothing") is None and reg.data_module("other") is None   # unknown / failing import
    assert "ZeroDivisionError" in rows(reg)["app.broken"]["reason"]
    env.settings["plugins.disabled"] = ["app.cat"]
    assert reg.data_module("catalog") is None                    # switched off: no longer offered


def test_data_names_are_validated():
    with pytest.raises(M.ManifestError, match=r"provides\.data"):
        parse(GOOD.replace("[provides.routes]", '[provides.data]\nBad-Name = "demo_pkg.x"\n[provides.routes]'))
    with pytest.raises(M.ManifestError, match=r"outside the plugin's package"):
        parse(GOOD.replace("[provides.routes]", '[provides.data]\nok = "other.x"\n[provides.routes]'))


def test_switching_off_is_live_and_reaches_dependents(env):
    env.add("app.base", provides='capabilities = ["cap"]')
    env.add("app.user", 'plugins = ["app.base"]')
    env.add("app.token", 'capabilities = ["cap"]')
    env.add("app.other")
    reg = env.registry()
    assert len(reg.enabled()) == 4
    env.settings["plugins.disabled"] = ["app.base", 5]
    assert [p.id for p in reg.enabled()] == ["app.other"]
    r = rows(reg)
    assert "needs app.base" in r["app.user"]["reason"] and "needs cap" in r["app.token"]["reason"]
    env.settings["plugins.disabled"] = "app.base"        # a malformed value switches nothing off
    assert len(reg.enabled()) == 4


def test_a_required_builtin_cannot_be_switched_off(tmp_path):
    (tmp_path / "k.toml").write_text(manifest("kernel.a").replace("[requires]", "required = true\n[requires]"))
    reg = PluginRegistry(tmp_path, tmp_path / "none", list, lambda k, d: ["kernel.a"] if k == "plugins.disabled" else d)
    assert [p.id for p in reg.enabled()] == ["kernel.a"]


def test_a_local_folder_cannot_take_an_existing_module_name(env):
    pkg = env.add("app.json")
    (env.dir / pkg).rename(env.dir / "json")
    p = env.registry().plugins()[0]
    assert any("already exists" in x for x in p.problems)


def test_a_linked_plugin_folder_is_refused(env, tmp_path):
    pkg = env.add("app.link")
    out = tmp_path / "outside"
    (env.dir / pkg).rename(out)
    try:
        (env.dir / pkg).symlink_to(out, target_is_directory=True)
    except OSError:
        pytest.skip("no permission to create links")
    assert any("link" in x for x in env.registry().plugins()[0].problems)


def test_installed_plugins_come_from_entry_points(env, tmp_path, monkeypatch):
    pkg = env.add("app.inst")
    site = tmp_path / "site"
    site.mkdir()
    (env.dir / pkg).rename(site / pkg)
    monkeypatch.setattr(sys, "path", [*sys.path, str(site)])
    env.eps = [SimpleNamespace(name="app.inst", value=pkg), SimpleNamespace(name="gone", value="no_such_pkg_xyz"),
               SimpleNamespace(name="attr", value="os:environ")]
    r = rows(env.registry())
    assert (r["app.inst"]["origin"], r["app.inst"]["state"]) == ("installed", "active")
    assert "not found" in r["gone"]["reason"] and "top-level package" in r["attr"]["reason"]


def test_broken_package_metadata_does_not_break_discovery(tmp_path):
    def boom():
        raise RuntimeError("bad metadata")
    assert PluginRegistry(tmp_path, tmp_path, boom, lambda k, d: d).available() == []


def test_the_listing_holds_no_absolute_path(env, tmp_path):
    env.add("app.a")
    env.add("app.b", provides='settings = ["PKG.gone:X"]')
    assert tmp_path.name not in repr(env.registry().available())


def test_concurrent_first_use_discovers_once(env):
    env.add("app.a")
    reg = env.registry()
    got: list[object] = []
    ts = [threading.Thread(target=lambda: got.append(reg.plugins())) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert len(got) == 8 and all(g is got[0] for g in got)


def test_an_unreadable_folder_is_the_problem_of_that_plugin_only(env, monkeypatch):
    env.add("app.good")
    bad = env.add("app.bad")
    real = Path.is_file

    def is_file(self, *a, **k):
        if self.parent.name == bad:
            raise PermissionError(13, "Permission denied")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "is_file", is_file)
    r = rows(env.registry())
    assert r["app.good"]["state"] == "active" and "Permission denied" in r[bad]["reason"]


def test_an_unreadable_plugins_folder_is_skipped(env, monkeypatch):
    def iterdir(self):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert env.registry().available() == []


def test_a_broken_plugin_can_be_switched_off(env):
    env.add("app.broken", 'plugins = ["app.nowhere"]', '[provides.routes]\nbroken = "PKG.h"', {"h.py": ""})
    reg = env.registry()
    assert rows(reg)["app.broken"]["state"] == "error" and len(reg.routes()) == 1
    env.settings["plugins.disabled"] = ["app.broken", "app.typo"]
    r = rows(reg)["app.broken"]
    assert (r["state"], r["usable"]) == ("disabled", False) and "app.nowhere" in r["reason"]
    assert reg.routes() == [] and reg.ignored_ids() == ["app.typo"]


def test_a_route_module_without_handle_is_an_error_of_the_plugin(env):
    env.add("app.a", provides='[provides.routes]\nnohandle = "PKG.h"', files={"h.py": "NAME = 'nohandle'"})
    reg = env.registry()
    assert reg.route_module("nohandle") is None and rows(reg)["app.a"]["state"] == "error"
    assert "handle" in reg.why_no_route("nohandle") and reg.why_no_route("xyz") == "no extension 'xyz'"


def test_an_import_error_names_no_file(env, tmp_path):
    env.add("app.a", provides=SETTINGS, files={"s.py": "from json import nothing_like_this"})
    reg = env.registry()
    p = reg.plugins()[0]
    assert p.manifest and reg.load(p, p.manifest.settings[0]) is None
    reason = rows(reg)["app.a"]["reason"]
    assert "nothing_like_this" in reason and ".py" not in reason
