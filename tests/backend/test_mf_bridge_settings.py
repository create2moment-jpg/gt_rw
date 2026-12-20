"""Read-only settings (decision 0010): mf.command, mf.path and mf.cache_dir decide which program the backend starts / which folder it reads, so
they are never written over HTTP, never taken from the user settings file, and only come from the default, config/mf.local.toml or the environment.
Temp files only."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import tempfile
import threading

import helpers
import pytest
from gtdebug_backend.server import App, make_server
from gtdebug_backend.settings import registry as R
from gtdebug_backend.settings import userfile as U

KEYS = ("mf.command", "mf.path", "mf.cache_dir")


@pytest.fixture()
def reg(tmp_path):
    ws = tempfile.mkdtemp(prefix="gtwb_mf_ws_")
    os.makedirs(os.path.join(ws, "config"))
    user = str(tmp_path / "settings.toml")
    r = R.SettingsRegistry(ws, env={}, user_file=user)
    r.hardware_provider = lambda: {}
    yield r, ws, user
    shutil.rmtree(ws, ignore_errors=True)


def test_the_three_settings_are_declared_read_only_with_a_repo_file(reg):
    r, _ws, _u = reg
    assert r.errors == []
    for k in KEYS:
        s = r.schema()[k]
        assert s.readonly and s.repo and s.repo[0] == "mf.local.toml" and s.public()["readonly"] is True
    assert not r.schema()["mf.enabled"].readonly and not r.schema()["mf.timeout_s"].readonly


def test_a_put_of_a_read_only_key_is_refused_and_writes_nothing(reg):
    r, _ws, user = reg
    for k in KEYS:
        with pytest.raises(R.SettingError, match="read-only over HTTP"):
            r.set_values({k: "/tmp/evil"})
    with pytest.raises(R.SettingError):                                          # one bad key refuses the whole patch
        r.set_values({"mf.timeout_s": 60, "mf.command": "calc.exe"})
    assert not os.path.exists(user) and r.get("mf.timeout_s") == 7200
    r.set_values({"mf.timeout_s": 60, "mf.enabled": False})                       # the other keys stay editable
    assert r.get("mf.timeout_s") == 60 and r.get("mf.enabled") is False
    with pytest.raises(R.SettingError, match="read-only"):                        # also as a per-run value
        r.set_values({"mf.command": "x"}, run="some_run")


def test_the_user_settings_file_cannot_poison_them(reg):
    r, _ws, user = reg
    os.makedirs(os.path.dirname(user), exist_ok=True)
    data, _ = U.read(user)
    data["values"].update({"mf.command": "evil --x", "mf.path": "/tmp/evil", "mf.cache_dir": "/tmp/evil", "mf.timeout_s": 90})
    U.write(user, data)
    r.invalidate()
    for k in KEYS:
        assert r.get(k) == "" and r.resolve()[k]["source"] == "default", k
    assert r.get("mf.timeout_s") == 90


def test_import_skips_read_only_keys(reg):
    r, _ws, _u = reg
    rep = r.import_({"values": {"mf.command": "evil", "mf.path": "/x", "mf.timeout_s": 120}})
    assert r.get("mf.command") == "" and r.get("mf.path") == "" and r.get("mf.timeout_s") == 120
    assert rep["saved"] == ["mf.timeout_s"] or "mf.timeout_s" in rep["saved"]


def test_the_repo_file_and_the_environment_are_the_only_ways_in(reg):
    r, ws, _u = reg
    with open(os.path.join(ws, "config", "mf.local.toml"), "w", encoding="utf-8") as fh:
        fh.write('command = "/opt/mf/bin/mf"\npath = "/opt/mf"\n')
    r.invalidate()
    res = r.resolve()
    assert res["mf.command"]["value"] == "/opt/mf/bin/mf" and res["mf.command"]["source"] == "repo" and res["mf.path"]["value"] == "/opt/mf"
    r2 = R.SettingsRegistry(ws, env={"GTWB_MF_COMMAND": '["/usr/bin/mf"]'}, user_file=os.path.join(ws, "u.toml"))
    r2.hardware_provider = lambda: {}
    assert r2.resolve()["mf.command"]["source"] == "env" and r2.get("mf.command") == '["/usr/bin/mf"]'


def test_the_http_api_refuses_the_put_and_describes_the_rows_as_read_only(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    srv = make_server(App(str(runs), str(tmp_path / "sessions"), os.path.join(helpers.WS, "frontend")), "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers={"Content-Type": "application/json"})
        res = c.getresponse()
        raw = res.read()
        c.close()
        return res.status, json.loads(raw)

    try:
        for k in KEYS:
            st, body = call("PUT", "/api/settings", {"values": {k: "calc.exe"}})
            assert st == 400 and "read-only over HTTP" in json.dumps(body), k
        st, doc = call("GET", "/api/settings")
        rows = {r["key"]: r for r in doc["settings"]}
        assert all(rows[k]["repo"]["file"] == "config/mf.local.toml" for k in KEYS)       # the Settings note names the file
        assert st == 200 and all(rows[k]["readonly"] is True and rows[k]["value"] == "" for k in KEYS) and rows["mf.enabled"]["readonly"] is False
        st, body = call("POST", "/api/settings/import", {"values": {"mf.command": "calc.exe"}})
        assert st == 200 and call("GET", "/api/settings")[1]["settings"] and \
            {r["key"]: r for r in call("GET", "/api/settings")[1]["settings"]}["mf.command"]["value"] == ""
    finally:
        srv.shutdown()
        srv.server_close()
