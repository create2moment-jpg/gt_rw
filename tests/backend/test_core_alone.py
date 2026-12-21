"""Card P7.1: the workbench core starts and works without the integration package.

A copy of what the core needs (backend/, frontend/, config/, adapters/live/) WITHOUT integrations/ goes to a temporary
folder; the server runs there as a subprocess on 127.0.0.1, port chosen by the OS (never 8765 or 8799), ``--ephemeral``.
Only that process is stopped. No network beyond loopback.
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

import helpers
import pytest

WS = helpers.WS
CORE_DIRS = ("backend", "frontend", "config", os.path.join("adapters", "live"))
SEQ = "seq_0001"


def _ignore(_d, names):
    return [n for n in names if n in {"__pycache__", ".venv", "artifacts"} or n.endswith(".pyc")]


class Server:
    def __init__(self, root: str, runs: str, env: dict[str, str]):
        self.root = root
        self.proc = subprocess.Popen(
            [sys.executable, "-I", "-B", os.path.join(root, "backend", "run_backend.py"), "--host", "127.0.0.1", "--port", "0",
             "--ephemeral", "--runs-dir", runs, "--sessions-dir", os.path.join(root, "sessions")],
            cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
def core(tmp_path_factory):
    root = tmp_path_factory.mktemp("core_alone")
    for d in CORE_DIRS:
        shutil.copytree(os.path.join(WS, d), root / d, ignore=_ignore)
    assert not (root / "integrations").exists()
    runs = root / "artifacts" / "runs"
    runs.mkdir(parents=True)
    shutil.copytree(helpers.fixture_run("core_alone", seed=21, n_seq=1, n_frames=16, images=False, quiet=True), runs / "synth")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GTWB_", "GTDEBUG_"))}
    env["APPDATA"] = env["LOCALAPPDATA"] = env["XDG_CONFIG_HOME"] = env["XDG_RUNTIME_DIR"] = str(root / "home")
    env["HOME"] = env["USERPROFILE"] = str(root / "home")
    s = Server(str(root), str(runs), env)
    try:
        yield s
    finally:
        s.stop()


def test_health_and_the_run_list(core):
    assert core.get("/api/health")[1]["ok"] is True
    st, runs = core.get("/api/runs")
    assert st == 200 and [r["run_id"] for r in runs] == ["synth"]


def test_a_synthetic_run_opens_and_serves_a_frame(core):
    st, man = core.get("/api/runs/synth/manifest")
    assert st == 200 and man["run_id"] == "core_alone"
    st, _ = core.get("/api/runs/synth/summary")
    assert st == 200
    st, frame = core.get(f"/api/runs/synth/frames/{SEQ}/0")
    assert st == 200 and isinstance(frame, dict)


def test_the_plugin_list_has_no_integration_and_no_mf_tab(core):
    st, doc = core.get("/api/plugins")
    rows = {p["id"]: p for p in doc["plugins"]}
    assert st == 200 and rows and {p["origin"] for p in rows.values()} == {"builtin"}
    assert "integ.ref" not in rows and "integ.mf_bridge" not in rows
    assert all(p["usable"] for p in rows.values() if p["state"] != "disabled")
    assert core.get("/api/x/mf_bridge/status")[0] == 404


def test_run_control_offers_no_commands_and_configs_say_why(core):
    st, cat = core.get("/api/x/launcher/catalog")
    assert st == 200 and cat["commands"] == []
    st, cf = core.get("/api/x/launcher/configs")
    assert st == 200 and cf["configs"] == [] and "no config catalog" in cf["error"]


def test_training_explains_that_no_profile_provider_exists(tmp_path):
    """The loss analysis names the missing plugin (a clear 400) instead of failing, when no integration is installed."""
    from gtdebug_backend import plugins
    from gtdebug_backend.plugins import PluginRegistry
    from gtdebug_backend.store import BadRequest
    from gtdebug_backend.training_logs import analysis as A

    (tmp_path / "builtin").mkdir()
    prev = plugins.set_registry(PluginRegistry(tmp_path / "builtin", tmp_path / "none", list, lambda k, d: d))
    try:
        with pytest.raises(BadRequest, match="no loss profile provider"):
            A.analyze(type("L", (), {"classification": {}, "meta": {}})())   # fails at the provider check, before the log is read further
    finally:
        plugins.set_registry(prev)


def test_no_supplier_module_is_importable_in_that_folder(core):
    code = ("import sys, importlib.util; sys.path[:0] = ['backend']\n"
            "print([importlib.util.find_spec(n) is not None for n in ('gtwb_integ_ref', 'gtdebug_backend.integ_ref')])\n")
    r = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=core.root, capture_output=True, text=True, check=False, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "[False, False]", r.stderr
