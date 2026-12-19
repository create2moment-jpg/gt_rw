"""Radar attribute analysis isolation (W40): one-way imports, a feature switch, fault isolation, size limits. No run data needed."""
from __future__ import annotations

import ast
import http.client
import json
import os
import re
import subprocess
import sys
import threading
from typing import Any

import helpers
import pytest
from gtdebug_backend import ext
from gtdebug_backend.server import App, make_server

WS = helpers.WS
BACKEND = os.path.join(WS, "backend", "gtdebug_backend")
PKG = os.path.join(BACKEND, "radar_attrs")
FRONT = os.path.join(WS, "frontend", "js", "tabs", "ext")
ALLOWED_IMPORTERS = {os.path.join(BACKEND, "ext", "radar_attrs.py")}
# files outside the package that may MENTION radar_attrs (the extension registry, the settings registry, a docstring)
ALLOWED_MENTIONS = {"ext/radar_attrs.py", "ext/__init__.py", "ext/_origin.py", "settings/registry.py",
                   "sensors/stats.py"}   # stats.py: only the output key box_stats()["radar_attrs"]
# what the package may import from the rest of the backend (top-level module -> allowed submodules, None = any)
ALLOWED_REL = {"jobs": {"core"}, "analysis": None, "sensors": None, "studies": {"stats"}, "resources": {"persist"}, "parallel": None,
               "guard": None, "stages": None, "store": None, "settings": {"registry"}, "matching": None,
               "radar_scans": {"kernel", "params"}}


def _py_files(root: str):
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in {".venv", "__pycache__", ".git", "node_modules"}]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(d, f)


def _imports(path: str) -> list[tuple[int, str, list[str]]]:
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    out: list[tuple[int, str, list[str]]] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            out.append((n.level, n.module or "", [a.name for a in n.names]))
        elif isinstance(n, ast.Import):
            out += [(0, a.name, []) for a in n.names]
    return out


def _imports_radar_attrs(path: str) -> bool:
    for level, mod, names in _imports(path):
        parts = mod.split(".")
        if "radar_attrs" in parts and (level > 0 or parts[0] == "gtdebug_backend"):
            return True
        if level > 0 and mod == "" and "radar_attrs" in names:
            return True
    return False


def _string_imports(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    hits = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("import_module", "__import__"):
                text = "".join(c.value for a in n.args[:1] for c in ast.walk(a) if isinstance(c, ast.Constant) and isinstance(c.value, str))
                if re.search(r"(^|\.)radar_attrs(\.|$)", text):
                    hits.append(f"{path}:{n.lineno}")
    return hits


def test_nothing_outside_the_extension_imports_the_package():
    offenders = []
    for root in (BACKEND, os.path.join(WS, "tools"), os.path.join(WS, "adapters")):
        for p in _py_files(root):
            if p.startswith(PKG + os.sep) or p in ALLOWED_IMPORTERS:
                continue
            if _imports_radar_attrs(p) or _string_imports(p):
                offenders.append(os.path.relpath(p, WS))
    assert offenders == []


def test_only_the_registries_mention_the_package():
    offenders = []
    for p in _py_files(BACKEND):
        rel = os.path.relpath(p, BACKEND).replace(os.sep, "/")
        if p.startswith(PKG + os.sep) or rel in ALLOWED_MENTIONS:
            continue
        with open(p, encoding="utf-8") as fh:
            if "radar_attrs" in fh.read():
                offenders.append(rel)
    assert offenders == []


def test_the_package_imports_no_aeb_no_extension_and_only_the_listed_modules():
    for p in _py_files(PKG):
        rel = os.path.relpath(p, PKG)
        for level, mod, names in _imports(p):
            if level == 0:
                assert mod.split(".")[0] not in ("gtdebug_backend", "gtdebug_capture", "adapters"), f"{rel}: absolute import {mod}"
                continue
            if level == 1:                                    # a sibling inside the package
                assert (mod.split(".")[0] or "") in {"", "features", "groups", "job", "presets", "separability", "settings", "track"}, f"{rel}: {mod}"
                continue
            assert level == 2, f"{rel}: import leaves the backend package"
            if mod == "":                                     # "from .. import parallel": every imported name is a module
                assert set(names) <= set(ALLOWED_REL), f"{rel}: imports {names} from the backend package"
                continue
            head, sub = [*mod.split("."), ""][:2]
            assert head not in ("aeb", "ext", "launcher", "server", "adapters"), f"{rel}: imports {mod}"
            assert head in ALLOWED_REL, f"{rel}: imports ..{mod}"
            allowed = ALLOWED_REL[head]
            if allowed is not None:
                assert sub in allowed or (sub == "" and set(names) <= allowed), f"{rel}: imports ..{mod} {names}"


def test_the_declaration_modules_are_stdlib_only():
    for name in ("__init__.py", "settings.py"):
        roots = {m.split(".")[0] for level, m, _n in _imports(os.path.join(PKG, name)) if level == 0}
        assert roots <= set(sys.stdlib_module_names), (name, roots)
        assert not [1 for level, _m, _n in _imports(os.path.join(PKG, name)) if level > 0]


def test_importing_the_package_and_the_extension_does_not_load_numpy():
    code = (f"import sys; sys.path.insert(0, {os.path.join(WS, 'backend')!r}); sys.dont_write_bytecode = True\n"
            "import gtdebug_backend.radar_attrs, gtdebug_backend.radar_attrs.settings, gtdebug_backend.radar_attrs.job\n"
            "import gtdebug_backend.ext.radar_attrs\n"
            "print('numpy' in sys.modules)\n")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("False"), "numpy is loaded only when an analysis runs"


def test_new_files_stay_small_and_the_big_shared_files_do_not_grow():
    new = [p for p in _py_files(PKG)] + [os.path.join(BACKEND, "ext", "radar_attrs.py"),
                                          os.path.join(WS, "tools", "synth", "radar_attrs_synth.py")]
    new += [os.path.join(FRONT, f) for f in ("radar_attrs.js", "radar_attrs_logic.js", "radar_attrs_api.js")]
    big = {}
    for p in new:
        with open(p, encoding="utf-8") as fh:
            n = sum(1 for _ in fh)
        if n > 500:
            big[os.path.relpath(p, WS)] = n
    assert big == {}
    with open(os.path.join(BACKEND, "jobs", "kinds.py"), encoding="utf-8") as fh:
        kinds = fh.read()
    assert "radar" not in kinds.lower() and kinds.count("\n") <= 470                       # was 460: no new kind there
    with open(os.path.join(FRONT, "player.js"), encoding="utf-8") as fh:
        n = sum(1 for _ in fh)
    assert n <= 1322 + 40, f"player.js grew to {n} lines: keep the radar attribute hooks small"


# ------------------------------------------------------------------------------------------------ switch and faults


class _Server:
    def __init__(self, tmp_path) -> None:
        runs = tmp_path / "runs"
        runs.mkdir(exist_ok=True)
        self.srv = make_server(App(str(runs), str(tmp_path / "sessions"), os.path.join(WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def get(self, path: str) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, json.loads(body or b"null") if "json" in (r.getheader("Content-Type") or "") else body

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def clean_ext(monkeypatch):
    monkeypatch.setattr(ext, "_cache", dict(ext._cache))
    monkeypatch.setattr(ext, "_errors", {})


def test_the_workbench_works_with_the_extension_switched_off(monkeypatch, clean_ext, tmp_path):
    monkeypatch.setattr(ext, "EXTENSIONS", tuple(n for n in ext.EXTENSIONS if n != "radar_attrs"))
    ext._cache.pop("radar_attrs", None)
    s = _Server(tmp_path)
    try:
        st, doc = s.get("/api/x")
        names = {e["name"] for e in doc["extensions"]}
        assert st == 200 and "radar_attrs" not in names and {"player", "jobs", "aeb"} <= names
        st, body = s.get("/api/x/radar_attrs/runs/x/catalogue")
        assert st == 404 and body["error"]["code"] == "not_found"
        assert s.get("/api/x/player/fields")[0] == 200 and s.get("/")[0] == 200
    finally:
        s.close()


def test_a_failing_extension_breaks_nothing_else(monkeypatch, clean_ext, tmp_path):
    real = ext.importlib.import_module

    def boom(name, *a, **k):
        if name.endswith(".radar_attrs"):
            raise RuntimeError("simulated broken radar_attrs module")
        return real(name, *a, **k)

    monkeypatch.setattr(ext.importlib, "import_module", boom)
    ext._cache.pop("radar_attrs", None)
    s = _Server(tmp_path)
    try:
        st, doc = s.get("/api/x")
        by = {e["name"]: e for e in doc["extensions"]}
        assert st == 200 and by["radar_attrs"]["loaded"] is False and "simulated broken radar_attrs module" in by["radar_attrs"]["error"]
        assert by["player"]["loaded"] and by["jobs"]["loaded"] and by["aeb"]["loaded"]
        st, body = s.get("/api/x/radar_attrs/runs/x/catalogue")
        assert st == 404 and "radar_attrs" in body["error"]["message"]
        assert s.get("/api/x/player/fields")[0] == 200
    finally:
        s.close()


def test_route_errors_are_json_errors_not_crashes(tmp_path):
    s = _Server(tmp_path)
    try:
        st, body = s.get("/api/x/radar_attrs/runs/no_such_run/catalogue")
        assert st == 404 and body["error"]["code"] == "not_found"
        st, body = s.get("/api/x/radar_attrs/bogus")
        assert st == 404
        assert s.get("/api/x/player/fields")[0] == 200
    finally:
        s.close()


def test_the_frontend_tab_is_loaded_lazily_and_builds_dom_nodes_only():
    with open(os.path.join(WS, "frontend", "js", "tabs", "registry.js"), encoding="utf-8") as fh:
        reg = fh.read()
    assert "load: () => import('./ext/radar_attrs.js')" in reg
    assert "from './ext/radar_attrs" not in reg and 'from "./ext/radar_attrs' not in reg
    for f in ("radar_attrs.js", "radar_attrs_logic.js", "radar_attrs_api.js"):
        with open(os.path.join(FRONT, f), encoding="utf-8") as fh:
            src = fh.read()
        assert "innerHTML" not in src and "insertAdjacentHTML" not in src and "document.write" not in src, f
