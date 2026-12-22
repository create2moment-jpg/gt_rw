"""Storage add-on isolation (decision 0011): nothing in the core imports it, it imports only what it may, stdlib declarations, DOM-only tab."""
from __future__ import annotations

import ast
import os
import re

import helpers

WS = helpers.WS
BACKEND = os.path.join(WS, "backend", "gtdebug_backend")
PKG = os.path.join(BACKEND, "storage")
FRONT = os.path.join(WS, "frontend", "js", "tabs", "ext")
FRONT_FILES = ("storage.js", "storage_logic.js", "storage_api.js", "storage_results.js")
ALLOWED_IMPORTERS = {os.path.join(BACKEND, "ext", "storage.py")}
ALLOWED_REL = {"store": {"RUN_ID_RE", "BadRequest", "NotFound", "SchemaError", "StoreError", "validate_manifest"}}
SIBLINGS = {"", "inventory", "ops", "settings", "sizes", "state"}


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
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            yield n.level, n.module or "", [a.name for a in n.names]
        elif isinstance(n, ast.Import):
            for a in n.names:
                yield 0, a.name, []


def _imports_storage(path: str) -> bool:
    for level, mod, names in _imports(path):
        parts = mod.split(".")
        if "storage" in parts and (level > 0 or parts[0] == "gtdebug_backend"):
            return True
        if level > 0 and mod == "" and "storage" in names:
            return True
    return False


def test_nothing_outside_the_extension_imports_the_package():
    bad = []
    for root in (BACKEND, os.path.join(WS, "tools"), os.path.join(WS, "adapters")):
        for p in _py(root):
            if p.startswith(PKG + os.sep) or p in ALLOWED_IMPORTERS:
                continue
            if _imports_storage(p):
                bad.append(os.path.relpath(p, WS))
    assert bad == []


def test_the_core_modules_do_not_import_the_package_or_the_extension():
    for name in ("store.py", "analysis.py", "matching.py", "server.py", "sessions.py", "compare.py", "writer.py"):
        for _lv, mod, names in _imports(os.path.join(BACKEND, name)):
            assert "storage" not in mod.split(".") and "storage" not in names, name


def test_the_package_imports_only_its_siblings_and_the_store_errors():
    seen = 0
    for p in _py(PKG):
        for level, mod, names in _imports(p):
            seen += 1
            if level == 0:
                assert mod.split(".")[0] not in ("gtdebug_backend", "gtdebug_capture", "adapters"), f"{p}: {mod}"
                continue
            if level == 1:
                assert mod.split(".")[0] in SIBLINGS, f"{p}: {mod}"
                continue
            assert level == 2 and mod == "store" and set(names) <= ALLOWED_REL["store"], f"{p}: ..{mod} {names}"
    assert seen > 15


def test_the_extension_reaches_model_forensic_resources_and_settings_only_lazily_and_guarded():
    with open(os.path.join(BACKEND, "ext", "storage.py"), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    top = {("." * n.level) + (n.module or "") for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert not any("integ_ref" in t for t in top)
    assert not top & {"..plugins", "..resources", "..settings.registry", "..resources.api", "..resources.config"}
    text = _read(os.path.join(BACKEND, "ext", "storage.py"))
    assert re.search(r'try:\n\s+from \.\.plugins import registry\n\s+D = registry\(\)\.data_module\("mf_discovery"\)', text)   # no import: the add-on is read through the plugin registry


def test_the_declarations_are_stdlib_only():
    for name in ("__init__.py", "settings.py"):
        assert not [1 for lv, m, _n in _imports(os.path.join(PKG, name)) if lv > 0 or m.split(".")[0] != "__future__"], name


def test_the_deletes_are_confined_to_the_storage_package():
    with open(os.path.join(PKG, "ops.py"), encoding="utf-8") as fh:
        t = fh.read()
    assert t.count("shutil.rmtree") == 1 and "os.remove(" in t
    with open(os.path.join(BACKEND, "ext", "storage.py"), encoding="utf-8") as fh:
        e = fh.read()
    assert "rmtree" not in e and "os.remove" not in e and "subprocess" not in e


def test_the_frontend_tab_is_lazy_dom_only_and_has_no_external_urls():
    reg = _read(os.path.join(WS, "frontend", "js", "tabs", "registry.js"))
    assert "import('./ext/storage.js')" in reg and "ext/storage" not in re.sub(r"import\('\./ext/storage\.js'\)", "", reg)
    for f in FRONT_FILES:
        t = _read(os.path.join(FRONT, f))
        assert "innerHTML" not in t and "outerHTML" not in t and "insertAdjacentHTML" not in t and "eval(" not in t, f
        assert not re.search(r"https?://", t.replace("http://localhost", "")), f
