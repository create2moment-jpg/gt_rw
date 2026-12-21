"""Radar scan analysis isolation: a leaf package with one-way imports, a feature switch, fault isolation, size limits."""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys

import helpers

WS = helpers.WS
BACKEND = os.path.join(WS, "backend", "gtdebug_backend")
PKG = os.path.join(BACKEND, "radar_scans")
FRONT = os.path.join(WS, "frontend", "js", "tabs", "ext")
# modules that may import the package
ALLOWED_IMPORTERS = {"sensors/derived.py", "sensors/stats.py", "det3d_track_history.py", "radar_attrs/features.py"}
# the command table of the integration package: the GUI check of the radar point filter rules (point_filter only)
INTEG_IMPORTERS = {os.path.join(WS, "integrations", "gtwb_integ_ref", "launch_commands.py")}
# modules that may MENTION it (the importers, the settings registry and the persistent-producer code lists that name it as a string)
ALLOWED_MENTIONS = ALLOWED_IMPORTERS | {"settings/registry.py", "radar_attrs/job.py"}
PKG_FILES = {"__init__.py", "kernel.py", "params.py", "boxes.py", "settings.py", "point_filter.py"}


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


def _imports_scans(path: str) -> bool:
    for level, mod, names in _imports(path):
        parts = mod.split(".")
        if "radar_scans" in parts and (level > 0 or parts[0] == "gtdebug_backend"):
            return True
        if level > 0 and mod == "" and "radar_scans" in names:
            return True
    return False


def _rel(p: str) -> str:
    return os.path.relpath(p, BACKEND).replace(os.sep, "/")


def test_the_package_has_exactly_the_planned_modules():
    assert {f for f in os.listdir(PKG) if f.endswith(".py")} == PKG_FILES


def test_only_the_listed_modules_import_the_package():
    offenders = []
    for root in (BACKEND, os.path.join(WS, "integrations"), os.path.join(WS, "tools"), os.path.join(WS, "adapters")):
        for p in _py_files(root):
            if p.startswith(PKG + os.sep) or (root == BACKEND and _rel(p) in ALLOWED_IMPORTERS) or p in INTEG_IMPORTERS:
                continue
            if _imports_scans(p):
                offenders.append(os.path.relpath(p, WS))
    assert offenders == []


def test_only_the_registries_and_importers_mention_the_package():
    offenders = []
    for p in _py_files(BACKEND):
        if p.startswith(PKG + os.sep) or _rel(p) in ALLOWED_MENTIONS:
            continue
        with open(p, encoding="utf-8") as fh:
            if "radar_scans" in fh.read():
                offenders.append(_rel(p))
    assert offenders == []


def test_the_package_imports_nothing_from_the_backend_except_sensors_vec():
    for p in _py_files(PKG):
        rel = os.path.relpath(p, PKG)
        for level, mod, names in _imports(p):
            if level == 0:
                assert mod.split(".")[0] not in ("gtdebug_backend", "gtdebug_capture", "adapters"), f"{rel}: absolute import {mod}"
                continue
            if level == 1:                                            # a sibling inside the package
                assert (mod.split(".")[0] or "") in {"", "kernel", "params", "boxes", "settings"}, f"{rel}: {mod}"
                continue
            assert level == 2 and ((mod == "sensors" and names == ["vec"]) or mod == "sensors.vec"), \
                f"{rel}: imports {'.' * level}{mod} {names}"


def test_the_declaration_modules_are_stdlib_only():
    for name in ("__init__.py", "settings.py", "params.py", "boxes.py"):
        roots = {m.split(".")[0] for level, m, _n in _imports(os.path.join(PKG, name)) if level == 0}
        assert roots <= set(sys.stdlib_module_names), (name, roots)
    assert not [1 for level, _m, _n in _imports(os.path.join(PKG, "settings.py")) if level > 0]


def test_importing_the_package_does_not_load_numpy():
    code = (f"import sys; sys.path.insert(0, {os.path.join(WS, 'backend')!r}); sys.dont_write_bytecode = True\n"
            "import gtdebug_backend.radar_scans, gtdebug_backend.radar_scans.settings, gtdebug_backend.radar_scans.params, "
            "gtdebug_backend.radar_scans.boxes, gtdebug_backend.radar_scans.kernel\n"
            "print('numpy' in sys.modules)\n")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("False"), "numpy is loaded only when a kernel runs"


def test_the_pure_python_path_needs_no_numpy():
    """The kernel's pure path runs with numpy blocked (the capture / live adapters have none)."""
    code = (f"import sys; sys.path.insert(0, {os.path.join(WS, 'backend')!r}); sys.dont_write_bytecode = True\n"
            "sys.modules['numpy'] = None\n"
            "from array import array\n"
            "from gtdebug_backend.radar_scans import kernel as K, params as P\n"
            "n = ('x','y','z','radial_velocity_over_ground','rcs','delta_t','device_role','device_model')\n"
            "c = {k: array('f', [0.0, 1.0]) for k in n}; c['delta_t'] = array('f', [-0.1, -0.2])\n"
            "r = K.compute(c, P.ScanParams())\n"
            "print(list(r.scan_age), list(r.model_used))\n")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("[0.0, 0.0] [1.0, 1.0]")


def test_the_settings_are_declared_resolved_and_valid():
    from gtdebug_backend.radar_scans.settings import SETTINGS
    from gtdebug_backend.settings.registry import SettingsRegistry
    reg = SettingsRegistry(WS)
    schema = reg.schema()
    assert {d["key"] for d in SETTINGS} <= set(schema)
    assert not [e for e in reg.errors if "radar_scans" in str(e)]
    assert schema["radar_scans.enabled"].default is True
    assert (schema["radar_scans.fresh_max_age"].default, schema["radar_scans.old_min_age"].default) == (1, 3)


def test_new_files_stay_small_and_the_big_shared_files_do_not_grow():
    new = [p for p in _py_files(PKG)] + [os.path.join(FRONT, f) for f in ("player_scans.js", "player_scans_logic.js")]
    big = {}
    for p in new:
        with open(p, encoding="utf-8") as fh:
            n = sum(1 for _ in fh)
        if n > 400:
            big[os.path.relpath(p, WS)] = n
    assert big == {}
    with open(os.path.join(FRONT, "player.js"), encoding="utf-8") as fh:
        n = sum(1 for _ in fh)
    assert n <= 1322 + 40, f"player.js grew to {n} lines: keep the scan hooks small"


def test_the_frontend_builds_dom_nodes_only_and_no_vendor_names():
    for f in ("player_scans.js", "player_scans_logic.js"):
        with open(os.path.join(FRONT, f), encoding="utf-8") as fh:
            src = fh.read()
        assert "innerHTML" not in src and "insertAdjacentHTML" not in src and "document.write" not in src, f
    for p in _py_files(PKG):
        with open(p, encoding="utf-8") as fh:
            assert not re.search(r"bosch|hella", fh.read(), re.IGNORECASE), p
