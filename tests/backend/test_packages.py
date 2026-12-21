"""Card P7.1: the installable core package (backend/pyproject.toml) matches the tree and its lists name nothing of the
integration. Wheels cannot be built here; this checks the files they are made from. The integration's own package file is
checked in tests/integration/test_packages_integration.py (the product export has no integrations/ folder)."""
from __future__ import annotations

import importlib
import os
import tomllib
from pathlib import Path

import helpers

WS = helpers.WS


def load(*parts: str) -> dict:
    with open(os.path.join(WS, *parts, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)


def test_the_file_parses_and_uses_hatchling():
    doc = load("backend")
    assert doc["build-system"]["build-backend"] == "hatchling.build"
    assert doc["project"]["name"] == "gtwb"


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
