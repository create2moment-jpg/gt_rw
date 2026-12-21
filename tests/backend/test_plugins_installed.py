"""Card P7.2 (preparation): installed packages next to the tracked ``integrations/`` folder.

* the required integration installed from the package the core names for it is read with the trust of a workspace copy;
  an installed or local plugin with any other id or package never is;
* a package that is in ``integrations/`` AND installed as a separate (non-editable) copy: the workspace copy wins and
  works, the installed one gets a note, and the module Python imports is the one whose manifest was read, without a
  folder being put in front of anything on ``sys.path``.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import helpers  # noqa: F401  (puts backend/ on sys.path)
import pytest
from gtdebug_backend.plugins import PluginRegistry


def toml(pid: str, extra: str = "") -> str:
    return f'[plugin]\nid = "{pid}"\nkind = "integration"\nversion = "1.0.0"\napi = ">=1,<2"\ndescription = "x"\n{extra}'


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    (tmp_path / "builtin").mkdir()
    (tmp_path / "site").mkdir()
    monkeypatch.syspath_prepend(str(tmp_path / "site"))      # where a wheel is unpacked
    yield tmp_path
    for m in [m for m in sys.modules if m.startswith(("gtwb_t72_", "gtwb_integ_ref"))]:
        if m.startswith("gtwb_t72_") or getattr(sys.modules[m], "__file__", "").startswith(str(tmp_path)):
            del sys.modules[m]


def package(parent: Path, name: str, pid: str, mark: str, extra: str = "") -> Path:
    d = parent / name
    d.mkdir(parents=True)
    (d / "__init__.py").write_text(f"MARK = {mark!r}\n")
    (d / "mod.py").write_text(f"MARK = {mark!r}\n")
    (d / "plugin.toml").write_text(toml(pid, extra))
    return d


def registry(root: Path, eps) -> PluginRegistry:
    return PluginRegistry(root / "builtin", root / "plugins", lambda: list(eps), lambda k, d: d)


def ep(package_name: str):
    return SimpleNamespace(name=package_name, value=package_name)


def test_the_required_integration_installed_from_its_package_is_trusted_like_a_workspace_copy(tree):
    package(tree / "site", "gtwb_integ_ref", "integ.ref", "site")        # the package the core names
    by = {p.id: p for p in registry(tree, [ep("gtwb_integ_ref")]).plugins()}
    ref = by["integ.ref"]
    assert ref.origin == "installed" and not ref.problems and ref.shipped
    assert ref.manifest is not None and ref.manifest.required


def test_any_other_installed_or_local_plugin_is_never_trusted(tree):
    package(tree / "site", "gtwb_t72_other", "integ.ref", "x")            # the core's id, another package
    package(tree / "site", "gtwb_t72_plain", "app.plain", "x")             # another id
    package(tree / "plugins", "gtwb_integ_ref", "integ.ref", "x")        # the right pair, but a local folder
    got = registry(tree, [ep("gtwb_t72_other"), ep("gtwb_t72_plain")]).plugins()
    assert got and not any(p.shipped for p in got if p.origin in ("installed", "local"))
    assert all(not (p.manifest and p.manifest.required) for p in got)


def test_both_copies_one_wins_and_works(tree):
    ws_dir = package(tree / "integrations", "gtwb_t72_both", "app.both", "workspace", '[provides.data]\nthing = "gtwb_t72_both.mod"\n')
    package(tree / "site", "gtwb_t72_both", "app.both", "site", '[provides.data]\nthing = "gtwb_t72_both.mod"\n')
    before = list(sys.path)
    reg = registry(tree, [ep("gtwb_t72_both")])
    rows = [p for p in reg.plugins() if p.package == "gtwb_t72_both"]
    assert [(p.origin, p.problems) for p in rows] == [("workspace", [])]            # one copy, not two refused ones
    assert any("installed copy" in n and "is not used" in n for n in rows[0].notes)
    mod = reg.data_module("thing")
    assert mod is not None and mod.MARK == "workspace" and Path(str(mod.__file__)).parent == ws_dir
    assert sys.modules["gtwb_t72_both"].MARK == "workspace"
    # nothing was put in front: the path only grew at the end (and not by the folder holding the standard library)
    assert sys.path[: len(before)] == before
    assert any("installed copy" in str(r.get("notes")) for r in reg.available() if r["id"] == "app.both")


def test_the_other_copy_imported_first_is_reported_not_run_silently(tree):
    package(tree / "integrations", "gtwb_t72_late", "app.late", "workspace", '[provides.data]\nthing = "gtwb_t72_late.mod"\n')
    package(tree / "site", "gtwb_t72_late", "app.late", "site", '[provides.data]\nthing = "gtwb_t72_late.mod"\n')
    importlib.import_module("gtwb_t72_late")      # the installed copy, imported by something else first
    reg = registry(tree, [ep("gtwb_t72_late")])
    assert reg.data_module("thing") is None
    row = next(p for p in reg.plugins() if p.package == "gtwb_t72_late")
    assert any("imported from" in e for e in row.runtime.values())


def test_a_folder_that_shadows_something_not_installed_as_a_plugin_is_still_refused(tree):
    package(tree / "integrations", "gtwb_t72_dup", "app.dup", "workspace")
    package(tree / "site", "gtwb_t72_dup", "app.dup", "site")          # importable, but no entry point names it
    rows = [p for p in registry(tree, []).plugins() if p.package == "gtwb_t72_dup"]
    assert rows and rows[0].problems and "already exists" in rows[0].problems[0]


def test_the_standard_library_is_never_overridden_by_a_twin(tree):
    package(tree / "integrations", "json", "app.json", "workspace")
    rows = [p for p in registry(tree, [ep("json")]).plugins() if p.package == "json"]
    assert rows and all(p.problems for p in rows) and not any(p.pinned for p in rows)
    import json
    assert not hasattr(json, "MARK")
