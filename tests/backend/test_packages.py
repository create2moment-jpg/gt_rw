"""Card P7.1: the two installable packages (backend/pyproject.toml, integrations/pyproject.toml) match the tree, and the
core lists name nothing of the integration. Wheels cannot be built here; this checks the files they are made from."""
from __future__ import annotations

import importlib
import os
import tomllib
from pathlib import Path

import helpers
from gtdebug_backend import plugins

WS = helpers.WS


def load(*parts: str) -> dict:
    with open(os.path.join(WS, *parts, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)


def test_both_files_parse_and_use_hatchling():
    for d in ("backend", "integrations"):
        doc = load(d)
        assert doc["build-system"]["build-backend"] == "hatchling.build"
    assert load("backend")["project"]["name"] == "gtwb" and load("integrations")["project"]["name"] == "gtwb-integ-ref"


def test_the_core_names_existing_packages_and_files_and_nothing_of_the_integration():
    doc = load("backend")
    wheel = doc["tool"]["hatch"]["build"]["targets"]["wheel"]
    for pkg in wheel["packages"]:
        assert os.path.isfile(os.path.join(WS, "backend", pkg, "__init__.py"))
    for src in wheel["force-include"]:
        assert os.path.exists(os.path.normpath(os.path.join(WS, "backend", src))), src
    module, _, func = doc["project"]["scripts"]["gtwb"].partition(":")
    assert callable(getattr(importlib.import_module(module), func))
    assert "gtwb-integ-ref" not in doc["project"]["dependencies"]
    listed = [*wheel["packages"], *wheel["force-include"], *wheel["force-include"].values()]
    assert not [x for x in listed if "integ" in x.lower()]
    old = Path(WS, "backend", "gtdebug_backend", "integ_ref")      # a pull may leave an empty folder with __pycache__
    assert not list(old.rglob("*.py"))
    assert not [f for f in os.listdir(os.path.join(WS, "backend", "gtdebug_backend", "builtin_plugins")) if f.startswith(("integ.ref", "integ.mf"))]


def test_the_integration_names_its_package_modules_and_entry_point():
    doc = load("integrations")
    assert "gtwb" in doc["project"]["dependencies"]
    pkgs = doc["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert pkgs == ["gtwb_integ_ref"] and os.path.isfile(os.path.join(WS, "integrations", "gtwb_integ_ref", "__init__.py"))
    eps = doc["project"]["entry-points"]["gtwb.plugins"]
    assert set(eps.values()) == {"gtwb_integ_ref"}
    assert plugins.loader.GROUP == "gtwb.plugins"
    # every module the manifests of the package name exists (the loader checks it as well: no problems)
    rows = [p for p in plugins.registry().plugins() if p.package == "gtwb_integ_ref"]
    assert {p.id for p in rows} == {"integ.ref", "integ.mf_bridge"}
    assert [p.problems for p in rows] == [[], []] and {p.origin for p in rows} == {"workspace"}
