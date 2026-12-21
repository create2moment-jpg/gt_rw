"""Card P7.1: the integration's installable package (integrations/pyproject.toml) matches its tree.

Moved from tests/backend/test_packages.py (``test_both_files_parse_and_use_hatchling``, the integration half, and
``test_the_integration_names_its_package_modules_and_entry_point``): the product export has no integrations/ folder.
"""
from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for p in (WS / "backend", WS / "integrations"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
sys.dont_write_bytecode = True

from gtdebug_backend import plugins  # noqa: E402


def load(*parts: str) -> dict:
    with open(os.path.join(WS, *parts, "pyproject.toml"), "rb") as fh:
        return tomllib.load(fh)


def test_the_file_parses_and_uses_hatchling():
    doc = load("integrations")
    assert doc["build-system"]["build-backend"] == "hatchling.build"
    assert doc["project"]["name"] == "gtwb-integ-ref"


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
