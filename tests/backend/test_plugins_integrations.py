"""Card P7.1: the tracked ``integrations/`` folder, packages with several manifests, one load when found twice, and
the protection of the required integration (decided by the core, not by a manifest key)."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import helpers  # (puts backend/ on sys.path)
import pytest
from gtdebug_backend.plugins import PluginRegistry


def toml(pid: str, extra: str = "") -> str:
    return (f'[plugin]\nid = "{pid}"\nkind = "integration"\nversion = "1.0.0"\napi = ">=1,<2"\ndescription = "x"\n{extra}')


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    (tmp_path / "builtin").mkdir()
    yield tmp_path
    for m in [m for m in sys.modules if m.startswith("gtwb_t7_")]:
        del sys.modules[m]


def package(root, name: str, first: str, others: dict[str, str] | None = None, **extra) -> None:
    d = root / "integrations" / name
    (d / "plugin.d").mkdir(parents=True)
    (d / "__init__.py").write_text("")
    (d / "plugin.toml").write_text(toml(first, **extra))
    for pid, text in (others or {}).items():
        (d / "plugin.d" / f"{pid}.toml").write_text(text)


def registry(root, eps=()) -> PluginRegistry:
    return PluginRegistry(root / "builtin", root / "plugins", lambda: list(eps), lambda k, d: d)


def test_a_package_with_several_manifests_gives_several_plugins(tree):
    package(tree, "gtwb_t7_a", "app.one", {"app.two": toml("app.two")})
    rows = {p.id: p for p in registry(tree).plugins()}
    assert set(rows) == {"app.one", "app.two"} and {p.origin for p in rows.values()} == {"workspace"}
    assert [p.problems for p in rows.values()] == [[], []]


def test_found_by_folder_and_entry_point_it_loads_once(tree):
    package(tree, "gtwb_t7_b", "app.one", {"app.two": toml("app.two")})
    ep = SimpleNamespace(name="b", value="gtwb_t7_b")
    reg = registry(tree, [ep])
    got = reg.plugins()
    assert sorted(p.id for p in got) == ["app.one", "app.two"] and all(not p.problems for p in got)


def test_the_same_checks_as_the_local_folder(tree):
    package(tree, "json", "app.shadow")             # a standard module of that name
    package(tree, "not-a-name", "app.bad")
    got = {p.id: p.problems for p in registry(tree).plugins()}
    assert "already exists" in got["app.shadow"][0] and "not a valid package name" in got["app.bad"][0]


def test_required_comes_from_the_core_not_from_the_manifest(tree):
    package(tree, "gtwb_t7_c", "integ.ref")                       # id and package of the protected one: not this package
    package(tree, "gtwb_integ_ref", "integ.ref")
    reg = registry(tree)
    by_pkg = {p.package: p for p in reg.plugins()}
    m_ref, m_c = by_pkg["gtwb_integ_ref"].manifest, by_pkg["gtwb_t7_c"].manifest
    assert m_ref is not None and m_ref.required is True
    assert by_pkg["gtwb_t7_c"].problems and (m_c is None or not m_c.required)
    package(tree, "gtwb_t7_d", "app.d", extra="required = true\n")
    assert any("unknown key 'required'" in x for p in registry(tree).plugins() if p.package == "gtwb_t7_d" for x in p.problems)


def test_a_refused_plugin_does_not_offer_a_core_tab_it_only_names(tree):
    """The page removes the tabs of a switched-off plugin: a refused one must not take a tab of the core with it."""
    d = tree / "plugins" / "gtwb_t7_taker"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("")
    (d / "plugin.toml").write_text(toml("app.taker", '[requires]\nplugins = ["app.nowhere"]\n[[provides.tabs]]\nid = "settings"\n'))
    row = next(r for r in registry(tree).available() if r["id"] == "app.taker")
    assert row["usable"] is False and row["tabs"] == []


@pytest.mark.skipif(not helpers.INTEGRATION_PRESENT, reason="needs the integration package (not in the product export)")
def test_the_required_integration_keeps_its_names_and_cannot_be_switched_off(tree):
    d = tree / "plugins" / "gtwb_t7_e"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("")
    (d / "plugin.toml").write_text(toml("app.thief", '[provides.data]\nlaunch = "gtwb_t7_e"\n'))
    reg = PluginRegistry(local_dir=tree / "plugins", entry_points=list, get_setting=lambda k, d: ["integ.ref"] if k == "plugins.disabled" else d)
    by = {p.id: p for p in reg.plugins()}
    assert by["integ.ref"].origin == "workspace" and not by["integ.ref"].problems
    assert any("launch" in x for x in by["app.thief"].problems)
    assert reg.states()["integ.ref"][0] == "active" and reg.ignored_ids() == ["integ.ref"]
