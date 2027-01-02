"""The built-in plugins (cards P2.1b, P2.2): the manifests declare exactly what the workbench has, switching one off hides
its tab and routes, and the browser files of a plugin are served safely."""
from __future__ import annotations

import http.client
import json
import os
import re
import threading

import helpers
import pytest
from gtdebug_backend import ext, plugins
from gtdebug_backend.jobs import registry as jobs
from gtdebug_backend.plugins import PluginRegistry
from gtdebug_backend.plugins import manifest as M
from gtdebug_backend.server import App, make_server
from gtdebug_backend.settings.registry import SettingsRegistry

WS = helpers.WS
EXTENSIONS = {"player", "evidence", "insights", "training", "explain", "live", "recorder", "patches", "featuremaps", "resources",
              "trainprobe", "headstats", "launcher", "jobs", "update", "aeb", "aeb_review", "radar_attrs", "negative_effects", "run_diff",
              "sensor_state", "storage", "refpoints", "layouts", "solution", "result_layers", "label_review", "paths", "docs"}
if helpers.INTEGRATION_PRESENT:      # what the integration package adds (absent in the product export)
    EXTENSIONS |= {"mf_bridge"}
REQUIRED = {"kernel.workbench", "task.det3d", "integ.launcher", "integ.ref", "kernel.solution"}


def frontend(name: str) -> str:
    with open(os.path.join(WS, "frontend", "js", "tabs", "registry.js"), encoding="utf-8") as fh:
        src = fh.read()
    return re.split(r"\n\];", src.split(f"export const {name} = [", 1)[1], maxsplit=1)[0]


def test_every_builtin_plugin_is_valid():
    rows = {p.id: p for p in plugins.registry().plugins() if p.origin == "builtin"}
    assert {k: p.problems for k, p in rows.items() if p.problems} == {}
    assert {k for k, p in rows.items() if p.manifest and p.manifest.required} == REQUIRED - {"integ.ref"}
    names = {f[:-5] for f in os.listdir(os.path.join(helpers.BACKEND, "gtdebug_backend", "builtin_plugins"))}
    assert names == set(rows), "a manifest file is named after its plugin id"


def test_the_manifests_declare_the_same_routes_as_before_and_all_load():
    rows = {e["name"]: e for e in ext.available()}
    assert set(rows) == EXTENSIONS
    assert {k: e["error"] for k, e in rows.items() if not e["loaded"]} == {}
    files = {f[:-3] for f in os.listdir(os.path.join(helpers.BACKEND, "gtdebug_backend", "ext"))
             if f.endswith(".py") and not f.startswith("_")}
    assert files == EXTENSIONS - {"mf_bridge"}, "an extension module without a [provides.routes] entry"   # mf_bridge: integrations/gtwb_integ_ref/mf_bridge_ext.py


def test_every_frontend_tab_belongs_to_one_builtin_plugin():
    ids = re.findall(r"\{ id: '([^']+)'", frontend("TABS"))
    owned = [t.id for p in plugins.registry().plugins() if p.shipped and p.manifest for t in p.manifest.tabs]   # mf_bridge: the integration package
    ids = [i for i in ids if helpers.INTEGRATION_PRESENT or i != "mf_bridge"]
    assert len(ids) > 25 and sorted(owned) == sorted(ids)
    with open(os.path.join(WS, "frontend", "js", "core", "profile.js"), encoding="utf-8") as fh:
        reasons = re.split(r"\n\};", fh.read().split("CAPABILITY_REASONS = {", 1)[1], maxsplit=1)[0]
    assert tuple(re.findall(r"^  (\w+):", reasons, re.M)) == M.TAB_NEEDS
    assert tuple(re.findall(r"\{ id: '([^']+)'", frontend("SECTIONS"))) == M.SECTIONS


def test_settings_and_jobs_come_from_the_manifests_without_errors():
    """Exactly the modules and kinds of the hand-kept lists the manifests replaced (DECLARING_MODULES, PROVIDERS)."""
    rows = [p.manifest for p in plugins.registry().plugins() if p.shipped and p.manifest]
    assert sorted(t for m in rows for t in m.settings) == sorted([*(f"gtdebug_backend.{m}:SETTINGS" for m in (
        "ext.insights", "analysis", "diagnostics.timing", "sensors.health", "launcher", "radar_attrs.settings",
        "negative_effects.settings", "run_diff.settings", "storage.settings", "radar_scans.settings", "refpoints.settings",
        "layouts.settings", "aeb.settings", "sensor_state_view.settings", "result_layers.settings")), *(["gtwb_integ_ref.configs:SETTINGS", "gtwb_integ_ref.mf_bridge.settings:SETTINGS"] if helpers.INTEGRATION_PRESENT else [])])
    reg = SettingsRegistry()
    assert {"plugins.disabled", "layouts.enabled", "aeb.vehicle_classes", *(["mf.enabled"] if helpers.INTEGRATION_PRESENT else [])} <= set(reg.declarations())
    assert reg.errors == []
    assert jobs.errors() == {}
    assert sorted(jobs.kinds()) == ["aeb", "aeb_screen", "fp_clusters", "signatures", "studies", "summary", "tracks"]


def test_the_settings_of_a_switched_off_plugin_stay_declared(monkeypatch):
    helpers.switch_off_plugins(monkeypatch, "app.aeb")
    assert "aeb.vehicle_classes" in SettingsRegistry().declarations()


def test_a_broken_settings_target_is_reported_and_the_rest_stays(monkeypatch, tmp_path):
    (tmp_path / "x.toml").write_text('[plugin]\nid="app.x"\nkind="application"\nversion="1.0.0"\napi=">=1"\ndescription="x"\n'
                                     '[provides]\nsettings=["gtdebug_backend.analysis:NO_SUCH"]\njobs=["gtdebug_backend.analysis:SETTINGS"]\n')
    prev = plugins.set_registry(PluginRegistry(tmp_path, tmp_path / "none", list))
    try:
        reg = SettingsRegistry()
        assert "plugins.disabled" in reg.declarations()
        assert len(reg.errors) == 1 and "app.x" in reg.errors[0]["error"] and "NO_SUCH" in reg.errors[0]["error"]
    finally:
        plugins.set_registry(prev)


def test_settings_and_plugins_do_not_deadlock_on_first_use(clean_ext):
    """Settings read the manifests and the plugin state reads a setting: both first uses at once must finish."""
    for _ in range(5):
        plugins.set_registry(None)
        reg = SettingsRegistry()
        ts = [threading.Thread(target=f, daemon=True) for f in (reg.declarations, lambda: plugins.registry().states()) * 3]
        for t in ts:
            t.start()
        for t in ts:
            t.join(30)
        assert not any(t.is_alive() for t in ts)


# ------------------------------------------------------------------------------------------- HTTP


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A backend with the built-in plugins and one local plugin ``app.demo``."""
    root = tmp_path / "plugins"
    pkg = root / "gtwb_demo_http"
    (pkg / "static" / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("SECRET = 1")
    (pkg / "plugin.toml").write_text(
        '[plugin]\nid="app.demo"\nkind="application"\nversion="1.0.0"\napi=">=1,<2"\ndescription="Demo"\n'
        '[[provides.tabs]]\nid="demo"\nlabel="Demo"\nsection="debug"\nmodule="tab.js"\n')
    (pkg / "static" / "tab.js").write_text("export function mount() { return { unmount() {} }; }")
    (pkg / "static" / "sub" / "a.css").write_text("a{}")
    (pkg / "static" / "page.html").write_text("<script>1</script>")
    (pkg / "static" / "secret.py").write_text("x = 1")
    (pkg / "outside.js").write_text("no")
    off: list[str] = []
    monkeypatch.setattr("sys.path", [*__import__("sys").path])
    prev = plugins.set_registry(PluginRegistry(local_dir=root, entry_points=list,
                                               get_setting=lambda k, d: off if k == "plugins.disabled" else d))
    (tmp_path / "runs").mkdir()
    srv = make_server(App(str(tmp_path / "runs"), str(tmp_path / "sessions"), os.path.join(WS, "frontend")), "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(path: str, method: str = "GET"):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
        c.request(method, path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, dict(r.getheaders()), body
    yield get, off, pkg
    srv.shutdown()
    srv.server_close()
    plugins.set_registry(prev)


def test_the_plugin_listing(server):
    get, off, _ = server
    off.append("app.aeb")
    st, _, body = get("/api/plugins")
    doc = json.loads(body)
    rows = {p["id"]: p for p in doc["plugins"]}
    assert st == 200 and doc["api_version"] == "1.1" and len(rows) == (31 if helpers.INTEGRATION_PRESENT else 29)
    assert (rows["app.aeb"]["state"], rows["app.aeb"]["usable"]) == ("disabled", False)
    assert (rows["app.aeb_review"]["state"], rows["task.det3d"]["usable"]) == ("disabled", True)
    assert rows["app.demo"]["tabs"] == [{"id": "demo", "label": "Demo", "section": "debug", "module": "tab.js", "title": "", "needs": []}]
    assert rows["app.aeb"]["tabs"] == [{"id": "aeb"}]
    assert get("/api/plugins", "POST")[0] >= 400


def test_switching_a_plugin_off_hides_its_routes_at_once(server):
    get, off, _ = server
    assert get("/api/x/aeb/profiles")[0] == 200
    off.append("app.aeb")
    st, _, body = get("/api/x/aeb/profiles")
    assert st == 404 and "app.aeb" in json.loads(body)["error"]["message"] and b"switched off" in body
    assert b"needs app.aeb" in get("/api/x/aeb_review")[2]
    names = {e["name"] for e in json.loads(get("/api/x")[2])["extensions"]}
    assert names == EXTENSIONS - {"aeb", "aeb_review"}
    off[:] = ["integ.launcher", "kernel.workbench"]      # required: stay
    assert get("/api/x/launcher/configs")[0] == 200 and get("/api/x/resources")[0] == 200


def test_plugin_files_are_served_with_a_fixed_type(server):
    get, off, _ = server
    st, head, body = get("/plugins/app.demo/static/tab.js")
    assert st == 200 and body.startswith(b"export") and head["Content-Type"].startswith("text/javascript")
    assert head["X-Content-Type-Options"] == "nosniff" and head["Cache-Control"] == "no-cache"
    assert get("/plugins/app.demo/static/sub/a.css")[1]["Content-Type"].startswith("text/css")
    off.append("app.demo")
    assert get("/plugins/app.demo/static/tab.js")[0] == 404


@pytest.mark.parametrize("path", [
    "/plugins/app.demo/static/../outside.js", "/plugins/app.demo/static/%2e%2e/outside.js", "/plugins/app.demo/static/..%2foutside.js",
    "/plugins/app.demo/static/..%5coutside.js", "/plugins/app.demo/static//outside.js/../../outside.js",
    "/plugins/app.demo/static/C:/Windows/x.js", "/plugins/app.demo/static/secret.py", "/plugins/app.demo/static/page.html",
    "/plugins/app.demo/static/secret.py%00.js", "/plugins/app.demo/static/secret.py::$DATA.js", "/plugins/app.demo/static/",
    "/plugins/app.demo/static", "/plugins/app.demo/plugin.toml", "/plugins/app.demo/static/missing.js",
    "/plugins/app.nope/static/tab.js", "/plugins/task.det3d/static/tab.js", "/plugins/../plugins", "/plugins"])
def test_nothing_else_is_served(server, path):
    st, _, body = server[0](path)
    assert 400 <= st < 500 and b"SECRET" not in body and body != b"no"


def test_a_plugin_file_cannot_be_written(server):
    assert server[0]("/plugins/app.demo/static/tab.js", "POST")[0] >= 400


def test_a_link_out_of_the_static_folder_is_refused(server, tmp_path):
    get, _, pkg = server
    (tmp_path / "far").mkdir()
    (tmp_path / "far" / "x.js").write_text("far")
    try:
        (pkg / "static" / "link.js").symlink_to(tmp_path / "far" / "x.js")
        (pkg / "static" / "dir").symlink_to(tmp_path / "far", target_is_directory=True)
    except OSError:
        pytest.skip("no permission to create links")
    assert get("/plugins/app.demo/static/link.js")[0] == 403 and get("/plugins/app.demo/static/dir/x.js")[0] == 403
