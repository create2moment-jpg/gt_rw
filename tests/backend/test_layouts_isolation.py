"""Layouts add-on isolation: nothing in the core imports it, it imports only what it may, stdlib declarations, DOM-only frontend, off by default."""
from __future__ import annotations

import ast
import os
import re
import sys

import helpers

WS = helpers.WS
BACKEND = os.path.join(WS, "backend", "gtdebug_backend")
PKG = os.path.join(BACKEND, "layouts")
FRONT = os.path.join(WS, "frontend", "js")
FRONT_FILES = [os.path.join(FRONT, "layouts", f) for f in ("layouts_logic.js", "layouts_api.js", "manager.js", "settings_section.js")] + \
    [os.path.join(FRONT, "components", "SplitPane.js")]
ALLOWED_IMPORTERS = {os.path.join(BACKEND, "ext", "layouts.py")}
SIBLINGS = {"", "files", "model", "settings"}


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _py(root: str):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in {".venv", "__pycache__", ".git", "node_modules"}]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(d, f)


def _imports(path: str):
    for n in ast.walk(ast.parse(_read(path))):
        if isinstance(n, ast.ImportFrom):
            yield n.level, n.module or "", [a.name for a in n.names]
        elif isinstance(n, ast.Import):
            for a in n.names:
                yield 0, a.name, []


def _imports_layouts(path: str) -> bool:
    for level, mod, names in _imports(path):
        parts = mod.split(".")
        if "layouts" in parts and (level > 0 or parts[0] == "gtdebug_backend"):
            return True
        if level > 0 and mod == "" and "layouts" in names:
            return True
    return False


def test_nothing_outside_the_extension_imports_the_package():
    bad = []
    for root in (BACKEND, os.path.join(WS, "tools"), os.path.join(WS, "adapters")):
        for p in _py(root):
            if p.startswith(PKG + os.sep) or p in ALLOWED_IMPORTERS:
                continue
            if _imports_layouts(p):
                bad.append(os.path.relpath(p, WS))
    assert bad == []


def test_the_core_modules_do_not_import_the_package_or_the_extension():
    for name in ("store.py", "analysis.py", "matching.py", "server.py", "sessions.py", "compare.py", "writer.py"):
        for _lv, mod, names in _imports(os.path.join(BACKEND, name)):
            assert "layouts" not in mod.split(".") and "layouts" not in names, name


def test_the_package_is_stdlib_only_and_imports_only_its_siblings():
    seen = 0
    for p in _py(PKG):
        for level, mod, _names in _imports(p):
            seen += 1
            if level == 0:
                assert mod.split(".")[0] in set(sys.stdlib_module_names), f"{p}: {mod}"
            else:
                assert level == 1 and mod.split(".")[0] in SIBLINGS, f"{p}: {'.' * level}{mod}"
    assert seen > 10


def test_the_extension_reaches_the_settings_registry_only_lazily():
    tree = ast.parse(_read(os.path.join(BACKEND, "ext", "layouts.py")))
    top = {("." * n.level) + (n.module or "") for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert not top & {"..settings.registry", "..settings"}


def test_the_switch_is_off_by_default_and_declared_once():
    sys.path.insert(0, os.path.join(WS, "backend"))
    from gtdebug_backend.layouts import settings as S
    assert [(s["key"], s["default"]) for s in S.SETTINGS] == [("layouts.enabled", False)]
    assert "gtdebug_backend.layouts.settings:SETTINGS" in _read(os.path.join(BACKEND, "builtin_plugins", "kernel.layouts.toml"))


def test_writes_stay_inside_the_local_folder_helper():
    t = _read(os.path.join(PKG, "files.py"))
    assert t.count("os.replace(") == 1 and t.count("os.remove(") == 2 and "shutil" not in t and "subprocess" not in t
    assert "rmtree" not in t


def test_the_frontend_is_lazy_in_main_and_dom_only():
    main = _read(os.path.join(FRONT, "main.js"))
    assert "import('./layouts/manager.js')" in main
    assert not re.search(r"^import .*layouts/", main, re.M)
    for p in FRONT_FILES:
        t = _read(p)
        assert "innerHTML" not in t and "outerHTML" not in t and "insertAdjacentHTML" not in t and "eval(" not in t, p
        assert not re.search(r"https?://", t), p


def test_new_files_stay_small():
    new = [*_py(PKG), os.path.join(BACKEND, "ext", "layouts.py"), *FRONT_FILES]
    counts = {os.path.relpath(p, WS): _read(p).count("\n") + 1 for p in new}
    assert {k: n for k, n in counts.items() if n > 500} == {}
