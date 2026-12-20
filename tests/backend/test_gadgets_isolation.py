"""Gadgets isolation (static): the frontend package js/gadgets is reached only through main.js (a lazy import of host.js) and settings.js
(through ctx.gadgets), Layouts never imports it, the package builds no HTML from strings, runs no eval, names no http URL, imports only what it
may and stays in small files. No backend route belongs to it (the placement is a field of the layout schema)."""
from __future__ import annotations

import os
import re

import helpers

FRONT = os.path.join(helpers.WS, "frontend")
JS = os.path.join(FRONT, "js")
PKG = os.path.join(JS, "gadgets")
CSS = os.path.join(FRONT, "css", "gadgets.css")
MAX_LINES = 500

STATIC_IMPORT = re.compile(r"""^\s*(?:import|export)\b[^'"\n;]*?\bfrom\s*['"]([^'"]+)['"]""", re.M)
SIDE_IMPORT = re.compile(r"""^\s*import\s*['"]([^'"]+)['"]""", re.M)
DYNAMIC_IMPORT = re.compile(r"""\bimport\s*\(\s*([^)]*)\)""")
FORBIDDEN_API = re.compile(r"\b(innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval|new\s+Function)\b|\bsetTimeout\s*\(\s*['\"]")
URL = re.compile(r"https?://", re.I)
#: modules of the app the package may import (everything else would couple it to a tab or to the add-ons)
ALLOWED_OUTSIDE = ("core/", "components/", "layouts/layouts_logic.js", "tabs/_shared.js")


def _js_files(root: str):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in {"node_modules", ".git"}]
        for f in files:
            if f.endswith(".js"):
                yield os.path.join(d, f)


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _code(path: str) -> str:
    """Source without comments (JSDoc type imports such as import('../x.js').T are not module loads)."""
    src = re.sub(r"/\*[\s\S]*?\*/", "", _read(path))
    return re.sub(r"(?m)(^|\s)//.*$", "", src)


def _rel(path: str) -> str:
    return os.path.relpath(path, JS).replace(os.sep, "/")


def _pkg_files() -> list[str]:
    return sorted(_js_files(PKG))


def test_the_package_exists_with_the_expected_files():
    names = {os.path.basename(p) for p in _pkg_files()}
    assert {"registry.js", "host_logic.js", "host.js", "menu.js", "settings_section.js", "g_camera.js", "g_bev.js", "g_frame.js"} <= names
    assert os.path.isfile(CSS)


def test_only_main_js_and_settings_js_may_reach_the_package_and_main_only_lazily():
    """Nothing outside the package imports it statically; a dynamic import is allowed in main.js, of host.js only (settings.js uses ctx.gadgets)."""
    for path in _js_files(JS):
        if path.startswith(PKG + os.sep):
            continue
        src = _code(path)
        rel = _rel(path)
        statics = [m for m in STATIC_IMPORT.findall(src) + SIDE_IMPORT.findall(src) if "gadgets/" in m]
        assert statics == [], f"{rel} imports the gadgets package statically: {statics}"
        for arg in DYNAMIC_IMPORT.findall(src):
            if "gadgets/" in arg:
                assert rel == "main.js", f"{rel} may not load the gadgets package (main.js does, lazily; settings.js goes through ctx.gadgets)"
                assert re.fullmatch(r"""['"]\./gadgets/host\.js['"]""", arg.strip()), f"main.js may only import ./gadgets/host.js, not {arg!r}"


def test_layouts_never_import_the_package():
    for path in _js_files(os.path.join(JS, "layouts")):
        src = _code(path)
        assert "gadgets/" not in "\n".join(STATIC_IMPORT.findall(src) + SIDE_IMPORT.findall(src) + DYNAMIC_IMPORT.findall(src)), _rel(path)


def test_the_package_builds_no_html_from_strings_and_runs_no_eval():
    for path in _pkg_files():
        m = FORBIDDEN_API.search(_read(path))
        assert m is None, f"{_rel(path)}: {m and m.group(0)}"


def test_no_http_urls_in_the_package_or_its_css():
    for path in [*_pkg_files(), CSS]:
        assert URL.search(_read(path)) is None, os.path.basename(path)


def test_dynamic_imports_name_a_literal_file_of_the_package_never_a_value_from_a_layout():
    for path in _pkg_files():
        for arg in DYNAMIC_IMPORT.findall(_code(path)):
            assert re.fullmatch(r"""['"]\./[a-z_]+\.js['"]""", arg.strip()), f"{_rel(path)}: import({arg}) is not a literal ./file.js"
    # every gadget module of the registry is reached through a `load: () => import('./g_x.js')` row, nothing else
    reg = _code(os.path.join(PKG, "registry.js"))
    assert re.findall(r"load:\s*\(\)\s*=>\s*import\('\./(g_[a-z_]+\.js)'\)", reg), "registry rows must load their module with a literal import"


def test_the_package_imports_only_core_components_and_its_own_files():
    for path in _pkg_files():
        src = _code(path)
        for spec in STATIC_IMPORT.findall(src) + SIDE_IMPORT.findall(src):
            if spec.startswith("./"):
                assert os.path.isfile(os.path.join(PKG, spec[2:])), f"{_rel(path)}: {spec}"
                continue
            target = os.path.normpath(os.path.join(os.path.dirname(path), spec)).replace(os.sep, "/")
            rel = target.split("/js/", 1)[1] if "/js/" in target else target
            assert rel.startswith(ALLOWED_OUTSIDE), f"{_rel(path)} imports {spec}"


def test_every_package_file_is_small():
    for path in [*_pkg_files(), CSS]:
        n = len(_read(path).splitlines())
        assert n < MAX_LINES, f"{os.path.basename(path)} has {n} lines"


def test_no_backend_route_or_module_belongs_to_gadgets():
    """The placement is a field of the layout schema (layouts/model.py); there is no gadgets route, extension or store."""
    backend = os.path.join(helpers.WS, "backend", "gtdebug_backend")
    for d, dirs, files in os.walk(backend):
        dirs[:] = [x for x in dirs if x not in {"__pycache__", ".venv"}]
        for f in files:
            if f.endswith(".py"):
                path = os.path.join(d, f)
                rel = os.path.relpath(path, backend).replace(os.sep, "/")
                assert "gadget" not in f.lower(), rel
                if rel != "layouts/model.py":
                    assert "/api/x/gadgets" not in _read(path), rel
