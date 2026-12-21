"""Card P7.2 (preparation): the ``gtwb`` wheel works without a checkout.

The layout of an installed wheel is simulated in a temporary folder from the build file ``backend/pyproject.toml`` itself
(package, ``force-include`` map: browser files, live protocol, default data), the server is started from an EMPTY folder
on 127.0.0.1 (port chosen by the OS, ``--ephemeral``), and the default data (config, solutions, AEB profiles) must come from
the packaged copy, while a file in the workspace folder always wins. Real wheels are built by the owner.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

import helpers
import pytest

WS = Path(helpers.WS)
BOOT = "import sys; sys.path.insert(0, sys.argv[1]); from gtdebug_backend.server import main; main(sys.argv[2:])"


def _ignore(_d, names):
    return [n for n in names if n in {"__pycache__", "artifacts"} or n.endswith(".pyc")]


def text(doc: object) -> str:
    """The JSON text of an answer with Windows paths readable (json doubles each backslash)."""
    return json.dumps(doc).replace("\\\\", "\\")


def build_site(site: Path) -> None:
    """What ``uv build --wheel`` puts next to each other, from the build file (a wrong path in it fails here)."""
    doc = tomllib.loads((WS / "backend" / "pyproject.toml").read_text("utf-8"))
    wheel = doc["tool"]["hatch"]["build"]["targets"]["wheel"]
    for pkg in wheel["packages"]:
        shutil.copytree(WS / "backend" / pkg, site / pkg, ignore=_ignore)
    for src, dst in wheel["force-include"].items():
        s = (WS / "backend" / src).resolve()
        if s.is_dir():
            shutil.copytree(s, site / dst, ignore=_ignore)
        else:
            (site / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(s, site / dst)


class Server:
    def __init__(self, site: Path, cwd: Path):
        runs = cwd / "artifacts" / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GTWB_", "GTDEBUG_"))}
        env["APPDATA"] = env["LOCALAPPDATA"] = env["XDG_CONFIG_HOME"] = env["XDG_RUNTIME_DIR"] = str(cwd / "home")
        env["HOME"] = env["USERPROFILE"] = str(cwd / "home")
        self.cwd = cwd
        self.proc = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", BOOT, str(site), "--host", "127.0.0.1", "--port", "0", "--ephemeral",
             "--runs-dir", str(runs), "--sessions-dir", str(cwd / "sessions")],
            cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.lines: list[str] = []
        self.port = 0
        threading.Thread(target=self._pump, daemon=True).start()
        deadline = time.time() + 90
        while not self.port and time.time() < deadline and self.proc.poll() is None:
            time.sleep(0.1)
        if not self.port:
            self.stop()
            raise AssertionError("server did not start:\n" + "".join(self.lines)[-3000:])

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.append(line)
            m = re.search(r"on http://127\.0\.0\.1:(\d+)", line)
            if m and not self.port:
                self.port = int(m.group(1))

    def get(self, path: str) -> tuple[int, object]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            c.request("GET", path)
            r = c.getresponse()
            body = r.read()
            return r.status, json.loads(body) if "json" in (r.getheader("Content-Type") or "") else body
        finally:
            c.close()

    def stop(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> Path:
    s = tmp_path_factory.mktemp("wheel").resolve() / "site"
    s.mkdir()
    build_site(s)
    return s


@pytest.fixture
def started(site, tmp_path):
    made: list[Server] = []

    def start(workspace_files: dict[str, str] | None = None) -> Server:
        cwd = tmp_path.resolve() / "work"
        cwd.mkdir()
        for rel, text in (workspace_files or {}).items():
            (cwd / rel).parent.mkdir(parents=True, exist_ok=True)
            (cwd / rel).write_text(text, "utf-8")
        made.append(Server(site, cwd))
        return made[-1]

    yield start
    for s in made:
        s.stop()


def test_the_layout_has_the_default_data_and_no_checkout(site):
    for rel in ("config/hardware.toml", "config/aeb/default.toml", "config/layouts/full.toml", "solutions/sparse_detection.toml"):
        assert (site / "gtwb_data" / rel).is_file(), rel
    assert not (site / "gtwb_data" / "config" / "reference_project.toml").exists()      # per machine: never shipped
    assert (site / "gtwb_frontend" / "index.html").is_file()


def test_an_empty_folder_starts_the_server_with_the_packaged_defaults(started, site):
    srv = started()
    assert srv.get("/api/health")[1]["ok"] is True                        # type: ignore[index]
    st, page = srv.get("/")
    assert st == 200 and b"<html" in bytes(page).lower()                  # type: ignore[arg-type]
    st, doc = srv.get("/api/x/solution")
    assert st == 200 and "sparse_detection" in {s["id"] for s in doc["solutions"]}        # type: ignore[index]
    st, prof = srv.get("/api/x/aeb/profiles")
    assert st == 200 and "default" in text(prof)
    st, hw = srv.get("/api/hardware")
    assert st == 200 and str(site / "gtwb_data" / "config" / "hardware.toml") in text(hw)
    assert not any("Traceback" in ln for ln in srv.lines), "".join(srv.lines)[-2000:]


def test_a_file_in_the_workspace_wins(started, site):
    srv = started({"config/hardware.toml": "[apply]\nenabled = true\n"})
    st, hw = srv.get("/api/hardware")
    assert st == 200 and str(srv.cwd / "config" / "hardware.toml") in text(hw) and str(site) not in text(hw)


def test_data_path_prefers_the_workspace_then_the_packaged_copy_then_the_workspace_path(tmp_path, monkeypatch):
    from gtdebug_backend import workspace
    ws, packaged = tmp_path / "ws", tmp_path / "pkg"
    (packaged / "config").mkdir(parents=True)
    (packaged / "config" / "a.toml").write_text("x = 1")
    (packaged / "config" / "b.toml").write_text("x = 1")
    (ws / "config").mkdir(parents=True)
    (ws / "config" / "a.toml").write_text("x = 2")
    monkeypatch.setattr(workspace, "PACKAGED_DATA", packaged)
    assert workspace.data_path("config", "a.toml", root=ws) == ws / "config" / "a.toml"
    assert workspace.data_path("config", "b.toml", root=ws) == packaged / "config" / "b.toml"
    assert workspace.data_path("config", "c.toml", root=ws) == ws / "config" / "c.toml"
    monkeypatch.setattr(workspace, "PACKAGED_DATA", tmp_path / "none")        # a checkout: no packaged copy
    assert workspace.data_path("config", "b.toml", root=ws) == ws / "config" / "b.toml"


def test_the_packaged_parts_that_load_by_path_find_their_data_without_the_backend_package(site, tmp_path):
    code = ("import importlib.util, sys\n"
            "def load(name, path):\n"
            "    s = importlib.util.spec_from_file_location(name, path)\n"
            "    m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m\n"
            "import os\n"
            f"site = {str(site)!r}\n"
            "pol = load('hwp', os.path.join(site, 'gtdebug_backend', 'hardware', 'policy.py'))\n"
            "print(pol.load_policy(measured=False)['_file'])\n")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == str(site / "gtwb_data" / "config" / "hardware.toml")
    pkg = ("import sys, importlib, importlib.machinery as mc\n"
           "from types import ModuleType\n"
           "import os\n"
           "folder = os.path.join(sys.argv[1], 'gtdebug_backend', 'aeb')\n"
           "m = ModuleType('gtwb_aeb_p'); m.__path__ = [folder]; m.__spec__ = mc.ModuleSpec('gtwb_aeb_p', None, is_package=True)\n"
           "sys.modules['gtwb_aeb_p'] = m\n"
           "params = importlib.import_module('gtwb_aeb_p.params')\n"
           "print(params.CONFIG_DIR); print(params.load_profile('default').name)\n")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", pkg, str(site)], cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split("\n")[:2] == [str(site / "gtwb_data" / "config" / "aeb"), "default"]
