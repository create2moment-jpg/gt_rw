"""Model Forensic bridge isolation (decision 0010): one-way imports, no Model Forensic imports, no shell, a feature switch and fault isolation."""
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
from gtdebug_backend.mf_bridge import discovery as D
from gtdebug_backend.server import App, make_server

WS = helpers.WS
BACKEND = os.path.join(WS, "backend", "gtdebug_backend")
PKG = os.path.join(BACKEND, "mf_bridge")
FRONT = os.path.join(WS, "frontend", "js", "tabs", "ext")
ALLOWED_IMPORTERS = {os.path.join(BACKEND, "ext", "mf_bridge.py"), os.path.join(BACKEND, "ext", "storage.py")}   # storage: lazy, optional, read-only (decision 0011)
# files outside the package that may MENTION mf_bridge (the extension registry, the settings registry)
ALLOWED_MENTIONS = {"ext/mf_bridge.py", "ext/storage.py", "ext/__init__.py", "ext/_origin.py", "settings/registry.py"}   # _origin.py: a docstring
SIBLINGS = {"", "discovery", "runs", "runner", "settings", "mask", "venv", "export", "search"}
MF_ROOTS = ("model_forensic", "model_forensic_pipeline_v2", "mf")
FRONT_FILES = ("mf_bridge.js", "mf_bridge_logic.js", "mf_bridge_api.js")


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


def _imports_mf_bridge(path: str) -> bool:
    for level, mod, names in _imports(path):
        parts = mod.split(".")
        if "mf_bridge" in parts and (level > 0 or parts[0] == "gtdebug_backend"):
            return True
        if level > 0 and mod == "" and "mf_bridge" in names:
            return True
    return False


def _dynamic_imports(path: str) -> list[str]:
    """Constant strings given to import_module / __import__ / importlib calls."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("import_module", "__import__"):
                out += [c.value for a in n.args[:1] for c in ast.walk(a) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
    return out


def test_nothing_outside_the_extension_imports_the_package():
    offenders = []
    for root in (BACKEND, os.path.join(WS, "tools"), os.path.join(WS, "adapters")):
        for p in _py_files(root):
            if p.startswith(PKG + os.sep) or p in ALLOWED_IMPORTERS:
                continue
            if _imports_mf_bridge(p) or any(re.search(r"(^|\.)mf_bridge(\.|$)", s) for s in _dynamic_imports(p)):
                offenders.append(os.path.relpath(p, WS))
    assert offenders == []


def test_only_the_registries_mention_the_package():
    offenders = []
    for p in _py_files(BACKEND):
        rel = os.path.relpath(p, BACKEND).replace(os.sep, "/")
        if p.startswith(PKG + os.sep) or rel in ALLOWED_MENTIONS:
            continue
        with open(p, encoding="utf-8") as fh:
            if "mf_bridge" in fh.read():
                offenders.append(rel)
    assert offenders == []


def test_the_package_and_the_extension_import_nothing_from_model_forensic():
    files = [*_py_files(PKG), os.path.join(BACKEND, "ext", "mf_bridge.py")]
    assert len(files) >= 6
    for p in files:
        rel = os.path.relpath(p, WS)
        for level, mod, _names in _imports(p):
            if level == 0:
                root = mod.split(".")[0]
                assert root not in MF_ROOTS, f"{rel}: imports {mod}"
                assert root in sys.stdlib_module_names, f"{rel}: imports the non-standard module {mod}"
        for s in _dynamic_imports(p):
            assert s.split(".")[0] not in MF_ROOTS and not s.startswith("gtdebug_backend"), f"{rel}: dynamic import of {s}"


def test_the_package_imports_only_its_siblings_and_the_settings_registry():
    for p in _py_files(PKG):
        rel = os.path.relpath(p, PKG)
        for level, mod, names in _imports(p):
            if level == 0:
                continue
            if level == 1:
                head = mod.split(".")[0]
                assert head in SIBLINGS and (head or set(names) <= SIBLINGS), f"{rel}: {mod} {names}"
                continue
            assert level == 2 and mod == "settings.registry", f"{rel}: imports ..{mod} {names}"


def test_the_extension_imports_only_the_package_the_store_and_the_ext_helpers():
    for level, mod, names in _imports(os.path.join(BACKEND, "ext", "mf_bridge.py")):
        if level == 0:
            continue
        assert (level, mod.split(".")[0]) in {(2, "mf_bridge"), (2, "store"), (1, ""), (1, "_origin")}, (level, mod, names)


def test_no_shell_no_system_call_and_no_other_subcommand():
    for p in _py_files(PKG):
        with open(p, encoding="utf-8") as fh:
            src = fh.read()
        assert "shell=True" not in src and "os.system" not in src and "os.popen" not in src and "eval(" not in src, p
    with open(os.path.join(PKG, "runner.py"), encoding="utf-8") as fh:
        runner = fh.read()
    assert runner.count('*bridge.argv, "download"') == 4 and 'shell=False' in runner and runner.count("subprocess.Popen(") == 1      # the download, its --plan, --list and --path
    # setup addendum: besides "download", only "doctor [--live]" (a job) and "--help" (the Test button) are ever run
    assert runner.count('*bridge.argv, "doctor"') == 1 and runner.count("subprocess.Popen(") == 1
    # the run index: "sync" (a job) and "search" (search.py, its query always after "--", so it can never be an option)
    assert runner.count('[*bridge.argv, "sync"]') == 1 and runner.count('"sync"') == 2       # SYNC_STEP and the argv
    with open(os.path.join(PKG, "search.py"), encoding="utf-8") as fh:
        search = fh.read()
    assert '[*program, "search", "--limit", str(limit), "--json", "--", query]' in search and "subprocess" not in search
    for sub in ("serve", "cache-clear", "init"):
        assert f'"{sub}"' not in runner and f'"{sub}"' not in search


def test_process_starts_are_pinned_to_two_call_sites_and_three_argument_shapes():
    """Setup addendum: processes start only through ``_popen`` (a download / doctor job step, and the one-shot Test), the Test only with
    ``--help``, ``--live`` only in the doctor argv; setup.py, discovery.py and the extension never import subprocess."""
    with open(os.path.join(PKG, "runner.py"), encoding="utf-8") as fh:
        runner = fh.read()
    assert runner.count("_popen(") - runner.count("def _popen(") == 3                        # a job step, the one-shot Test, the run search
    assert "_popen(SR.argv_for(bridge.argv, q, n), bridge.path)" in runner
    # "What will it fetch?": exactly this argv, and it can never download (no --yes, no profile written into it that is not validated)
    assert runner.count('"--plan"') == 1
    assert '[*bridge.argv, "download", job.run, "--profile", R.PROFILES[job.profile][0], "--plan", *self._json_flag(bridge)]' in runner
    assert 'return ["--json"] if bridge.argv and self.single_file_support(bridge.argv[0]) is True else []' in runner
    assert [ln for ln in runner.splitlines() if '"--plan"' in ln and '"--yes"' in ln] == []
    # single files: the list shape and the path shape (addresses only from the last list of that run, each after its own --path, never an option)
    assert runner.count('"--list"') == 1 and '[*bridge.argv, "download", job.run, "--list", "--json"]' in runner
    assert runner.count('"--path"') == 1 and '[*bridge.argv, "download", job.run, *_path_args(job.paths), "--yes", "--json"]' in runner
    assert 'for x in ("--path", p)' in runner and "p.startswith(\"-\")" in runner and "p not in lst[\"refs\"]" in runner
    assert "MF_ARTIFACTS_DIR" not in runner and "--artifacts-dir" not in runner      # the bridge never repoints MF's download folder
    assert runner.count('"--live"') == 1 and '"doctor", *(["--live"] if profile == "doctor_live" else [])' in runner
    with open(os.path.join(BACKEND, "ext", "mf_bridge.py"), encoding="utf-8") as fh:
        ext = fh.read()
    assert ext.count("run_once(") == 2 and 'run_once([*argv, "--help"]' in ext and 'run_once([*argv, "download", "--help"]' in ext
    for path in (os.path.join(PKG, "setup.py"), os.path.join(PKG, "discovery.py"), os.path.join(BACKEND, "ext", "mf_bridge.py")):
        assert not [m for _lvl, m, _n in _imports(path) if m.split(".")[0] == "subprocess"], path
        with open(path, encoding="utf-8") as fh:
            assert "subprocess" not in fh.read().replace("subprocess)", ""), path


def test_the_declarations_are_stdlib_only_and_importing_loads_no_model_forensic_and_no_numpy():
    for name in ("__init__.py", "settings.py"):
        assert not [1 for level, _m, _n in _imports(os.path.join(PKG, name)) if level > 0]
    code = (f"import sys; sys.path.insert(0, {os.path.join(WS, 'backend')!r}); sys.dont_write_bytecode = True\n"
            "import gtdebug_backend.mf_bridge, gtdebug_backend.mf_bridge.settings, gtdebug_backend.mf_bridge.discovery\n"
            "import gtdebug_backend.mf_bridge.runs, gtdebug_backend.mf_bridge.runner, gtdebug_backend.ext.mf_bridge\n"
            "print('numpy' in sys.modules, any(m.split('.')[0] == 'model_forensic' for m in sys.modules))\n")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("False False")


def test_settings_are_declared_in_the_registry():
    from gtdebug_backend.settings import registry
    assert "gtdebug_backend.mf_bridge.settings" in registry.DECLARING_MODULES
    rows = registry.registry().resolve()
    for key in ("mf.enabled", "mf.path", "mf.command", "mf.cache_dir", "mf.timeout_s"):
        assert key in rows, key
    assert rows["mf.enabled"]["value"] is True and rows["mf.path"]["value"] == "" and rows["mf.timeout_s"]["value"] == 7200
    cfg = D.load_config()
    assert cfg.enabled is True and cfg.timeout_s >= 30


def test_the_frontend_tab_is_lazy_dom_only_and_has_no_external_urls():
    with open(os.path.join(WS, "frontend", "js", "tabs", "registry.js"), encoding="utf-8") as fh:
        reg = fh.read()
    assert "load: () => import('./ext/mf_bridge.js')" in reg and "from './ext/mf_bridge" not in reg
    for f in FRONT_FILES:
        with open(os.path.join(FRONT, f), encoding="utf-8") as fh:
            src = fh.read()
        assert "innerHTML" not in src and "insertAdjacentHTML" not in src and "document.write" not in src and "eval(" not in src, f
        assert not re.search(r"https?://", src), f"{f}: an external URL"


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
    monkeypatch.setattr(ext, "EXTENSIONS", tuple(n for n in ext.EXTENSIONS if n != "mf_bridge"))
    ext._cache.pop("mf_bridge", None)
    s = _Server(tmp_path)
    try:
        st, doc = s.get("/api/x")
        assert st == 200 and "mf_bridge" not in {e["name"] for e in doc["extensions"]}
        st, body = s.get("/api/x/mf_bridge/status")
        assert st == 404 and body["error"]["code"] == "not_found"
        assert s.get("/api/x/player/fields")[0] == 200 and s.get("/")[0] == 200
    finally:
        s.close()


def test_a_failing_extension_breaks_nothing_else(monkeypatch, clean_ext, tmp_path):
    real = ext.importlib.import_module

    def boom(name, *a, **k):
        if name.endswith(".mf_bridge"):
            raise RuntimeError("simulated broken mf_bridge module")
        return real(name, *a, **k)

    monkeypatch.setattr(ext.importlib, "import_module", boom)
    ext._cache.pop("mf_bridge", None)
    s = _Server(tmp_path)
    try:
        st, doc = s.get("/api/x")
        by = {e["name"]: e for e in doc["extensions"]}
        assert st == 200 and by["mf_bridge"]["loaded"] is False and "simulated broken mf_bridge module" in by["mf_bridge"]["error"]
        assert by["player"]["loaded"] and by["jobs"]["loaded"] and by["launcher"]["loaded"]
        assert s.get("/api/x/mf_bridge/status")[0] == 404
        assert s.get("/api/x/player/fields")[0] == 200
    finally:
        s.close()


def test_a_crash_inside_a_route_is_a_json_error_and_the_server_goes_on(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise RuntimeError("simulated discovery crash")

    monkeypatch.setattr(D, "discover", boom)
    s = _Server(tmp_path)
    try:
        st, body = s.get("/api/x/mf_bridge/status")
        assert st == 500 and body["error"]["code"] == "internal_error"
        assert s.get("/api/x/player/fields")[0] == 200 and s.get("/api/x/jobs")[0] == 200
    finally:
        s.close()


def test_the_routes_are_off_when_the_switch_is_off(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "load_config", lambda getter=None: D.Config(enabled=False))
    s = _Server(tmp_path)
    try:
        st, doc = s.get("/api/x/mf_bridge/status")
        assert st == 200 and doc["enabled"] is False and doc["available"] is False
        assert s.get("/api/x/mf_bridge/runs")[0] == 404
    finally:
        s.close()
