"""Setup of the Model Forensic bridge from the GUI (decision 0010 addendum): the gated POST, folder validation, candidate-only commands, the atomic
write of config/mf.local.toml, precedence, the bounded folder search, clear, discovery refresh, Test and doctor. Temp dirs only; MF is never run
(a fake ``mf`` script stands in)."""
from __future__ import annotations

import json
import os
import sys
import time
import tomllib

import mf_bridge_helpers as MH
import pytest
from gtdebug_backend.integ_ref.mf_bridge import discovery as D
from gtdebug_backend.integ_ref.mf_bridge import runner as RN
from gtdebug_backend.integ_ref.mf_bridge import setup as S
from gtdebug_backend.settings import registry as SR
from test_mf_bridge import _Server

P = "/api/x/mf_bridge"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    for k in (D.ENV_PATH, "MF_DATA_DIR", "MF_HOME", "MF_CONFIG", "GTWB_MF_PATH", "GTWB_MF_COMMAND", "GTWB_MF_CACHE_DIR", "FAKE_MF_MODE", "GTWB_ALLOW_LAUNCH"):
        monkeypatch.delenv(k, raising=False)
    ws = tmp_path / "gt_rw"
    (ws / "config").mkdir(parents=True)
    return {"ws": str(ws), "tmp": tmp_path}


@pytest.fixture()
def server(env, tmp_path, monkeypatch):
    """A server whose workspace is the temp one, with the real settings registry over it (so config/mf.local.toml is really read)."""
    reg = SR.SettingsRegistry(env["ws"], env={}, user_file=str(tmp_path / "settings.toml"))
    reg.hardware_provider = lambda: {}
    real = D.load_config
    monkeypatch.setattr(D, "load_config", lambda getter=None, resolve=None: real(reg.get, reg.resolve))
    monkeypatch.setattr(S, "refresh_registry", reg.invalidate)
    s = _Server(tmp_path)
    s.app.workspace_root = env["ws"]
    yield s
    s.close()


def _mf(tmp, name="model_forensic_pipeline_v2"):
    return MH.make_mf_folder(str(tmp), name)


def _local(env):
    return S.read_local(S.local_file(env["ws"]))[0]


# ------------------------------------------------------------------------------------------------ the gates
def test_setup_posts_are_gated(env, server, tmp_path, monkeypatch):
    mf = _mf(tmp_path)
    body = {"path": mf}
    st, doc = server.req("POST", f"{P}/setup", body, {"Origin": "http://evil.example"})
    assert st == 403 and "cross-origin" in doc["error"]["message"]
    st, doc = server.req("POST", f"{P}/setup", body, {"Content-Type": "text/plain"})
    assert st == 403
    server.app.bind_host = "0.0.0.0"
    for method, path, b in (("POST", "setup", body), ("POST", "setup/clear", {}), ("POST", "setup/test", {}), ("POST", "doctor", {}),
                            ("GET", "setup", None), ("GET", "setup/detect", None), ("GET", "setup/browse", None)):
        st, doc = server.req(method, f"{P}/{path}", b)
        assert st == 403, path
    assert _local(env) == {}
    st, doc = server.req("GET", f"{P}/status")                     # the status stays readable and says why
    assert st == 200 and doc["launch_allowed"] is False and doc["bind_host"] == "0.0.0.0"
    monkeypatch.setenv("GTWB_ALLOW_LAUNCH", "1")                  # undone by pytest even if an assertion fails or the test is interrupted
    assert server.req("POST", f"{P}/setup", body)[0] == 200


# ------------------------------------------------------------------------------------------------ writes
def test_save_folder_validates_and_refreshes_discovery_without_restart(env, server, tmp_path):
    st, doc = server.req("GET", f"{P}/status")
    assert doc["enabled"] and not doc["found"] and not doc["available"]
    lone = tmp_path / "elsewhere"
    lone.mkdir()
    for bad in (str(lone), str(tmp_path / "missing"), "", "x" * 2000, "a\0b"):
        st, _e = server.req("POST", f"{P}/setup", {"path": bad})
        assert st == 400 or (bad == "" and st == 200), bad
    assert _local(env) == {}
    mf = _mf(tmp_path / "lone2") if (tmp_path / "lone2").mkdir() is None else ""
    st, doc = server.req("POST", f"{P}/setup", {"path": mf})
    assert st == 200 and doc["status"]["found"] and doc["status"]["path"] == os.path.abspath(mf) and doc["status"]["source"] == "config/mf.local.toml"
    assert _local(env) == {"path": os.path.abspath(mf)}
    assert server.req("GET", f"{P}/status")[1]["available"] is True          # no restart
    assert any(r["used"] and "mf.local.toml" in r["what"] for r in doc["locations"])


def test_a_command_string_is_refused_only_candidates_by_id(env, server, tmp_path):
    mf = _mf(tmp_path)
    assert server.req("POST", f"{P}/setup", {"path": mf, "command": "calc.exe"})[0] == 400
    assert server.req("POST", f"{P}/setup", {"command_id": "calc.exe"})[0] == 400
    assert server.req("POST", f"{P}/setup", {"command_id": "folder_venv"})[0] == 400          # candidate that does not exist
    assert server.req("POST", f"{P}/setup", {"command_id": ["x"]})[0] == 400
    assert server.req("POST", f"{P}/setup", {"foo": "x"})[0] == 400
    assert _local(env) == {}
    exe = os.path.join(mf, ".venv", *(("Scripts", "mf.exe") if os.name == "nt" else ("bin", "mf")))
    os.makedirs(os.path.dirname(exe))
    with open(exe, "w") as fh:
        fh.write("x")
    st, doc = server.req("GET", f"{P}/setup")
    cand = {c["id"]: c for c in doc["candidates"]}
    assert cand["folder_venv"]["exists"] and cand["folder_venv"]["program"] == exe and not cand["backend_venv"]["exists"]
    assert "argv" not in cand["folder_venv"]
    st, doc = server.req("POST", f"{P}/setup", {"command_id": "folder_venv"})
    assert st == 200 and _local(env)["command"] == json.dumps([exe])
    assert doc["status"]["command_source"] == "config/mf.local.toml" and doc["status"]["command"] == [exe]
    assert next(c for c in doc["candidates"] if c["id"] == "folder_venv")["selected"]
    st, doc = server.req("POST", f"{P}/setup", {"command_id": "auto"})
    assert st == 200 and "command" not in _local(env) and doc["status"]["command_source"] == "the .venv of the Model Forensic folder"


def test_backend_venv_is_an_automatic_candidate(env, server, tmp_path):
    mf = _mf(tmp_path)
    exe = os.path.join(mf, "backend", ".venv", *(("Scripts", "mf.exe") if os.name == "nt" else ("bin", "mf")))
    os.makedirs(os.path.dirname(exe))
    with open(exe, "w") as fh:
        fh.write("x")
    st = server.req("GET", f"{P}/status")[1]
    assert st["command"] == [exe] and "backend" in st["command_source"]


def test_cache_dir_must_exist_and_is_cleared_with_empty(env, server, tmp_path):
    _mf(tmp_path)
    assert server.req("POST", f"{P}/setup", {"cache_dir": str(tmp_path / "nope")})[0] == 400
    art = tmp_path / "art"
    art.mkdir()
    st, doc = server.req("POST", f"{P}/setup", {"cache_dir": str(art)})
    assert st == 200 and doc["status"]["cache_dir"] == str(art) and doc["status"]["cache_source"] == "config/mf.local.toml"
    st, doc = server.req("POST", f"{P}/setup", {"cache_dir": ""})
    assert st == 200 and "cache_dir" not in _local(env) and doc["status"]["cache_source"] != "config/mf.local.toml"


def test_atomic_write_keeps_other_keys_round_trips_and_leaves_no_temp(env, tmp_path):
    f = S.local_file(env["ws"])
    with open(f, "w", encoding="utf-8") as fh:
        fh.write('other = "keep"\nflag = true\n')
    weird = 'C:\\Users\\a "b"\\mf'
    S.write_local(f, {"path": weird})
    with open(f, encoding="utf-8") as fh:
        loaded = tomllib.loads(fh.read())
    assert loaded == {"other": "keep", "flag": True, "path": weird}
    assert [n for n in os.listdir(os.path.dirname(f)) if n.endswith(".tmp")] == []
    S.write_local(f, {"path": None})
    assert S.read_local(f)[0] == {"other": "keep", "flag": True}
    os.remove(f)
    S.write_local(f, {"path": "x"})
    S.write_local(f, {"path": None})
    assert not os.path.exists(f)                                                      # empty: the file goes
    with open(f, "w", encoding="utf-8") as fh:
        fh.write("[table]\na = 1\n")
    with pytest.raises(S.SetupError):
        S.write_local(f, {"path": "x"})
    with open(f, "w", encoding="utf-8") as fh:
        fh.write("not toml = = =\n")
    with pytest.raises(S.SetupError):
        S.write_local(f, {"path": "x"})
    with open(f, encoding="utf-8") as fh:
        assert "not toml" in fh.read()                             # a broken file is never overwritten


def test_clear_removes_gui_values(env, server, tmp_path):
    mf = _mf(tmp_path)
    art = tmp_path / "art"
    art.mkdir()
    server.req("POST", f"{P}/setup", {"path": mf, "cache_dir": str(art)})
    assert set(_local(env)) == {"path", "cache_dir"}
    assert server.req("POST", f"{P}/setup/clear", {"keys": ["bogus"]})[0] == 400
    st, doc = server.req("POST", f"{P}/setup/clear", {"keys": ["cache_dir"]})
    assert st == 200 and set(_local(env)) == {"path"}
    st, doc = server.req("POST", f"{P}/setup/clear", {})
    assert st == 200 and _local(env) == {} and not os.path.exists(S.local_file(env["ws"]))
    assert doc["status"]["source"] == "sibling folder"


# ------------------------------------------------------------------------------------------------ precedence
def test_precedence_and_the_environment_note(env, server, tmp_path, monkeypatch):
    gui = _mf(tmp_path / "g") if (tmp_path / "g").mkdir() is None else ""
    other = _mf(tmp_path / "o") if (tmp_path / "o").mkdir() is None else ""
    gt = _mf(tmp_path / "t") if (tmp_path / "t").mkdir() is None else ""
    server.req("POST", f"{P}/setup", {"path": gui})
    monkeypatch.setenv("GTDEBUG_MF_PATH", other)                                       # below the GUI value
    doc = server.req("GET", f"{P}/setup")[1]
    assert doc["status"]["path"] == os.path.abspath(gui) and doc["shadowed"] == {}
    by = {r["what"]: r for r in doc["locations"]}
    gtdebug = next(r for w, r in by.items() if "GTDEBUG_MF_PATH" in w)
    toml = next(r for w, r in by.items() if "mf.local.toml" in w)
    assert gtdebug["overridden"] and toml["used"]
    assert S.shadowed({"path": gui}, {"GTWB_MF_PATH": gt}) == {"path": "GTWB_MF_PATH"}
    assert S.shadowed({"path": gui}, {}) == {} and S.shadowed({}, {"GTWB_MF_PATH": gt}) == {}
    locs = S.locations(str(tmp_path / "gt_rw"), {"path": gui}, {"GTWB_MF_PATH": gt}, D.discover(D.Config(path=gt), str(tmp_path / "gt_rw"), {}))
    assert locs[0]["used"] and locs[1]["overridden"] and locs[3]["overridden"] is True


def test_env_report_masks_secret_like_names_and_lists_gtwb_mf(monkeypatch):
    rep = {r["name"]: r for r in S.env_report({"GTWB_MF_API_KEY": "s3cr3t-value", "MF_HOME": "/home/x", "GTWB_MF_PATH": "", "GTWB_MF_NEW": "1"})}
    assert rep["GTWB_MF_API_KEY"]["set"] and rep["GTWB_MF_API_KEY"]["value"] == "[masked]"
    assert rep["MF_HOME"]["value"] == "/home/x" and not rep["GTWB_MF_PATH"]["set"] and rep["GTWB_MF_NEW"]["value"] == "1"
    assert {"GTDEBUG_MF_PATH", "MF_DATA_DIR", "MF_CONFIG", "GTWB_ALLOW_LAUNCH", "GTWB_MF_COMMAND", "GTWB_MF_CACHE_DIR"} <= set(rep)


# ------------------------------------------------------------------------------------------------ the bounded search
def test_find_folders_looks_in_the_listed_places_only(tmp_path):
    ws = tmp_path / "up" / "gt_rw"
    ws.mkdir(parents=True)
    a = MH.make_mf_folder(str(tmp_path / "up"), "model_forensic_a")
    home = tmp_path / "home"
    (home / "work").mkdir(parents=True)
    b = MH.make_mf_folder(str(home / "work"), "Model_Forensic_b")                          # HOME/* depth 2, case-insensitive
    deep = home / "work" / "x" / "y"
    deep.mkdir(parents=True)
    MH.make_mf_folder(str(deep), "model_forensic_deep")                                     # too deep
    (home / "work" / "model_forensic_notmf").mkdir()                                       # named right, not an MF folder
    (home / "work" / "other").mkdir()
    ck = tmp_path / "ck"
    ck.mkdir()
    c = MH.make_mf_folder(str(ck), "model_forensic_ck")
    res = S.find_folders(str(ws), [str(ck)], str(home), risky=lambda p: False)
    assert sorted(f["path"] for f in res["folders"]) == sorted([a, b, c]) and not res["timed_out"]
    assert all(f["version"] == "9.9.9" for f in res["folders"])


@pytest.mark.skipif(os.name == "nt" and not hasattr(os, "symlink"), reason="no symlinks")
def test_find_folders_never_follows_symlinks(tmp_path):
    real = MH.make_mf_folder(str(tmp_path / "r") if (tmp_path / "r").mkdir() is None else "", "model_forensic_real")
    ws = tmp_path / "up" / "gt_rw"
    ws.mkdir(parents=True)
    try:
        os.symlink(real, tmp_path / "up" / "model_forensic_link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks here")
    res = S.find_folders(str(ws), [], "", risky=lambda p: False)
    assert res["folders"] == []


def test_find_folders_stops_at_the_time_budget_and_never_searches_a_root(tmp_path):
    ws = tmp_path / "up" / "gt_rw"
    ws.mkdir(parents=True)
    ticks = iter(range(0, 1000))
    res = S.find_folders(str(ws), [str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path), budget_s=2.5, clock=lambda: float(next(ticks)), risky=lambda p: False)
    assert res["timed_out"] is True
    root = os.path.abspath(os.sep)
    res = S.find_folders(root, [root], "", risky=lambda p: False)
    assert root not in res["searched"]


def test_detect_route_marks_the_folder_in_use(env, server, tmp_path, monkeypatch):
    mf = _mf(tmp_path)
    monkeypatch.setattr(S, "checkpoint_roots", lambda: [])
    monkeypatch.setattr(S, "is_risky_place", lambda p: False)           # the temp folder of the test is a risky place by name
    monkeypatch.setattr(os.path, "expanduser", lambda p: str(tmp_path / "nohome") if p == "~" else p)
    doc = server.req("GET", f"{P}/setup/detect")[1]
    assert [f["path"] for f in doc["folders"]] == [os.path.abspath(mf)] and doc["folders"][0]["current"] is True


def test_browse_lists_folders_and_marks_mf(env, server, tmp_path):
    mf = _mf(tmp_path)
    doc = server.req("GET", f"{P}/setup/browse?path={tmp_path}")[1]
    names = {d["name"]: d for d in doc["dirs"]}
    assert names["model_forensic_pipeline_v2"]["mf"] is True and names["gt_rw"]["mf"] is False and doc["parent"]
    assert server.req("GET", f"{P}/setup/browse?path={mf}")[1]["is_mf"] is True
    assert server.req("GET", f"{P}/setup/browse?path={tmp_path / 'nope'}")[0] == 400


# ------------------------------------------------------------------------------------------------ test and doctor
def test_setup_test_runs_help_and_reports_failure(env, server, tmp_path, monkeypatch):
    mf = _mf(tmp_path)
    cmd = json.loads(MH.make_fake_mf(mf))
    monkeypatch.setattr(S, "command_candidates", lambda folder, which=None: [
        {"id": "folder_venv", "label": "x", "program": cmd[-1], "exists": True, "argv": cmd}])
    st, doc = server.req("POST", f"{P}/setup", {"command_id": "folder_venv"})
    assert st == 200 and doc["status"]["runnable"]
    assert server.req("POST", f"{P}/setup/test", {})[0] == 409                       # chosen here: not confirmed yet
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    st, t = server.req("POST", f"{P}/setup/test", {})
    assert st == 200 and t["ok"] and "Usage: mf" in t["output"] and t["exit_code"] == 0
    assert [x["argv"] for x in MH.argv_log(mf)[-2:]] == [["--help"], ["download", "--help"]]          # the second start asks what `download` can do
    assert MH.argv_log(mf)[-2]["cwd"].lower() == os.path.abspath(mf).lower()
    st, t = server.req("POST", f"{P}/setup/test", {"command_id": "folder_venv"})
    assert st == 200 and t["ok"]
    assert server.req("POST", f"{P}/setup/test", {"command_id": "rm -rf /"})[0] == 400
    monkeypatch.setenv("FAKE_MF_MODE", "badhelp")
    t = server.req("POST", f"{P}/setup/test", {})[1]
    assert t["ok"] is False and t["exit_code"] == 1


def test_run_once_times_out_and_masks():
    r = RN.run_once([sys.executable, "-c", "import time; time.sleep(30)"], os.getcwd(), timeout_s=0.5)
    assert r["timed_out"] and not r["ok"]
    r = RN.run_once([sys.executable, "-c", "print('token=abcdefgh12345')"], os.getcwd(), timeout_s=20)
    assert r["ok"] and "abcdefgh12345" not in r["output"]
    r = RN.run_once(["/definitely/not/a/program"], os.getcwd())
    assert not r["ok"] and "could not start" in r["output"]


def test_doctor_runs_as_a_job_with_live(env, server, tmp_path, monkeypatch):
    mf = _mf(tmp_path)
    cmd = json.loads(MH.make_fake_mf(mf))
    monkeypatch.setattr(S, "command_candidates", lambda folder, which=None: [{"id": "folder_venv", "label": "x", "program": cmd[-1], "exists": True, "argv": cmd}])
    server.req("POST", f"{P}/setup", {"command_id": "folder_venv"})
    assert server.req("POST", f"{P}/doctor", {"live": True})[0] == 409
    server.req("POST", f"{P}/setup/confirm", {})
    st, job = server.req("POST", f"{P}/doctor", {"live": True})
    assert st == 200 and job["run"] == "doctor" and job["steps"] == ["doctor_live"]
    t = time.time()
    while not job["finished"] and time.time() - t < 30:
        time.sleep(0.1)
        job = server.req("GET", f"{P}/downloads/{job['id']}")[1]
    assert job["state"] == "done" and any("doctor ok --live" in x for x in job["log"])
    assert MH.argv_log(mf)[-1]["argv"] == ["doctor", "--live"]
    monkeypatch.setenv("FAKE_MF_MODE", "baddoctor")
    job = server.req("POST", f"{P}/doctor", {"live": False})[1]
    assert job["steps"] == ["doctor"]
    t = time.time()
    while not job["finished"] and time.time() - t < 30:
        time.sleep(0.1)
        job = server.req("GET", f"{P}/downloads/{job['id']}")[1]
    assert job["state"] == "failed"


def test_doctor_without_mf_is_404(env, server):
    assert server.req("POST", f"{P}/doctor", {})[0] == 404


def test_the_unreadable_local_file_is_reported_and_not_overwritten(env, server, tmp_path):
    mf = _mf(tmp_path)
    with open(S.local_file(env["ws"]), "w", encoding="utf-8") as fh:
        fh.write("path = = =\n")
    doc = server.req("GET", f"{P}/setup")[1]
    assert doc["local_error"]
    assert server.req("POST", f"{P}/setup", {"path": mf})[0] == 400
    with open(S.local_file(env["ws"]), encoding="utf-8") as fh:
        assert fh.read() == "path = = =\n"


def test_settings_rows_carry_the_action_to_the_setup_card():
    reg = SR.SettingsRegistry(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), env={})
    for k in ("mf.path", "mf.command", "mf.cache_dir"):
        a = reg.schema()[k].public()["action"]
        assert a["tab"] == "mf_bridge" and a["state"] == {"setupOpen": True}
    assert "action" not in reg.schema()["mf.timeout_s"].public()
    with pytest.raises(ValueError):
        SR.make_setting({"key": "a.b", "type": "str", "default": "", "group": "advanced", "action": {"tab": 5}})


# ------------------------------------------------------------------------------------------------ review fixes: P1 guards, UNC, enabled off
SETUP_GETS = ("setup", "setup/detect", "setup/browse?path=C:/Users", "setup?folder=x")


def test_every_setup_route_checks_host_origin_and_fetch_site_for_every_method(env, server):
    bad_headers = ({"Host": "evil.example"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}, {"Origin": "http://evil.example"})
    for path in SETUP_GETS:
        for h in bad_headers:
            st, _doc = server.req("GET", f"{P}/{path}", None, h)
            assert st == 403, (path, h)
        assert server.req("GET", f"{P}/{path}", None, {"Sec-Fetch-Site": "same-origin"})[0] != 403, path        # what the page itself sends
    for path in ("setup", "setup/clear", "setup/test", "setup/confirm", "setup/repair"):
        for h in bad_headers:
            assert server.req("POST", f"{P}/{path}", {}, h)[0] == 403, (path, h)
    assert server.req("GET", f"{P}/status", None, {"Sec-Fetch-Site": "cross-site"})[0] == 200          # the plain status stays readable


UNC = ("\\\\attacker\\x", "//attacker/x", "\\\\?\\C:\\Users", "\\\\.\\pipe\\x", "//?/C:/Users", "/\\attacker/x", "\\\\attacker/x")


def test_unc_and_device_paths_are_refused_before_any_filesystem_call(env, server, tmp_path, monkeypatch):
    seen: list[str] = []
    real = {n: getattr(os.path, n) for n in ("isdir", "isfile", "exists", "realpath")}
    real_stat, real_scandir = os.stat, os.scandir

    def spy(name):
        def f(p, *a, **k):
            seen.append(os.fspath(p))
            return real[name](p, *a, **k)
        return f
    for n in real:
        monkeypatch.setattr(os.path, n, spy(n))
    monkeypatch.setattr(os, "stat", lambda p, *a, **k: (seen.append(os.fspath(p)), real_stat(p, *a, **k))[1])
    monkeypatch.setattr(os, "scandir", lambda p=".": (seen.append(os.fspath(p)), real_scandir(p))[1])
    for u in UNC:
        assert server.req("POST", f"{P}/setup", {"path": u})[0] == 400, u
        assert server.req("POST", f"{P}/setup", {"cache_dir": u})[0] == 400, u
        assert server.req("GET", f"{P}/setup/browse?path={u.replace(chr(92), '%5C')}")[0] == 400, u
        st, doc = server.req("GET", f"{P}/setup?folder={u.replace(chr(92), '%5C')}")
        assert st == 200 and doc["preview_problem"] and doc["candidates"] == [], u
    bad = [x for x in seen if x.replace("/", "\\").startswith("\\\\")]
    assert bad == [], bad
    with pytest.raises(S.SetupError):
        S.check_folder(UNC[0])
    assert S.find_folders(str(tmp_path / "gt_rw"), [UNC[0], UNC[1]], "", risky=lambda p: False)["folders"] == []


def test_all_setup_routes_answer_404_when_the_addon_is_off(env, server, monkeypatch):
    monkeypatch.setattr(D, "load_config", lambda *a, **k: D.Config(enabled=False))
    for method, path, b in (("GET", "setup", None), ("GET", "setup/detect", None), ("GET", "setup/browse", None), ("POST", "setup", {"path": "x"}),
                            ("POST", "setup/clear", {}), ("POST", "setup/test", {}), ("POST", "setup/confirm", {}), ("POST", "setup/repair", {}), ("POST", "doctor", {})):
        assert server.req(method, f"{P}/{path}", b)[0] == 404, path
    assert server.req("GET", f"{P}/status")[1]["enabled"] is False


# ------------------------------------------------------------------------------------------------ P2: planted programs
def test_risky_places_are_not_offered_and_foreign_owners_are_refused(tmp_path, monkeypatch):
    for p in ("/home/me/Downloads/x", "C:\\Users\\me\\Desktop", "C:\\Users\\me\\OneDrive - Corp\\x", "/home/me/Dropbox/y", "/tmp/x", "/var/tmp/x",
              "C:\\Users\\me\\AppData\\Local\\Temp\\x", "/home/me/Google Drive/mf"):
        assert S.is_risky_place(p), p
    assert not S.is_risky_place("/home/me/work/model_forensic")
    ws = tmp_path / "up" / "gt_rw"
    ws.mkdir(parents=True)
    MH.make_mf_folder(str(tmp_path / "up"), "model_forensic_a")
    assert S.find_folders(str(ws), [], "")["folders"] == []                       # the pytest temp folder is a temp folder: not offered
    assert len(S.find_folders(str(ws), [], "", risky=lambda p: False)["folders"]) == 1
    monkeypatch.setattr(S, "owned_by_me", lambda p: False)
    assert S.find_folders(str(ws), [], "", risky=lambda p: False)["folders"] == []
    with pytest.raises(S.SetupError, match="another user"):
        S.check_folder(str(tmp_path / "up" / "model_forensic_a"))


def test_a_program_chosen_in_the_tab_needs_one_confirmation(env, server, tmp_path, monkeypatch):
    mf = _mf(tmp_path / "g") if (tmp_path / "g").mkdir() is None else ""
    cmd = json.loads(MH.make_fake_mf(mf))
    monkeypatch.setattr(S, "command_candidates", lambda folder, which=None: [{"id": "folder_venv", "label": "x", "program": cmd[-1], "exists": True, "argv": cmd}])
    _st, doc = server.req("POST", f"{P}/setup", {"path": mf, "command_id": "folder_venv"})
    assert doc["status"]["needs_confirm"] is True and doc["status"]["confirmed"] is False and doc["status"]["program"] == cmd[0]
    assert server.req("POST", f"{P}/downloads", {"run_id": "ws1:r", "profile": "configs"})[0] == 409
    assert "confirm the program first" in server.req("POST", f"{P}/doctor", {})[1]["error"]["message"]
    assert server.req("POST", f"{P}/setup/confirm", {"command_id": "nope"})[0] == 400
    doc = server.req("POST", f"{P}/setup/confirm", {})[1]
    assert doc["status"]["confirmed"] is True and _local(env)["confirmed_command"] == cmd[0]
    assert server.req("POST", f"{P}/setup/test", {})[0] == 200
    other = _mf(tmp_path / "h") if (tmp_path / "h").mkdir() is None else ""
    doc = server.req("POST", f"{P}/setup", {"path": other})[1]                      # another folder: confirmation and command are gone
    assert "confirmed_command" not in _local(env) and "command" not in _local(env) and doc["status"]["confirmed"] is False
    server.req("POST", f"{P}/setup/clear", {})
    assert _local(env) == {}


def test_values_from_the_sibling_or_the_environment_need_no_confirmation(env, server, tmp_path):
    _mf(tmp_path)
    st = server.req("GET", f"{P}/status")[1]
    assert st["found"] and st["needs_confirm"] is False
    b = D.discover(D.Config(), env["ws"], {})
    assert S.confirm_state({}, b) == (False, False)
    b2 = D.Bridge(enabled=True, found=True, source="config/mf.local.toml", argv=("/x/mf",))
    assert S.confirm_state({}, b2) == (True, False) and S.confirm_state({"confirmed_command": sys.executable, "confirmed_identity": S.program_identity(sys.executable)}, D.Bridge(enabled=True, found=True, source="config/mf.local.toml", argv=(sys.executable,))) == (True, True)


def test_changing_the_folder_clears_the_command_unless_one_is_chosen_with_it(env, server, tmp_path, monkeypatch):
    a = _mf(tmp_path / "a") if (tmp_path / "a").mkdir() is None else ""
    b = _mf(tmp_path / "b") if (tmp_path / "b").mkdir() is None else ""
    seen: list[str] = []

    def cands(folder, which=None):
        seen.append(folder)
        return [{"id": "folder_venv", "label": "x", "program": os.path.join(folder, "mf"), "exists": True, "argv": [os.path.join(folder, "mf")]}]
    monkeypatch.setattr(S, "command_candidates", cands)
    server.req("POST", f"{P}/setup", {"path": a, "command_id": "folder_venv"})
    assert json.loads(_local(env)["command"]) == [os.path.join(os.path.abspath(a), "mf")]
    assert seen[-1] == os.path.abspath(a)                                              # resolved against the folder now in use
    server.req("POST", f"{P}/setup", {"path": b})
    assert "command" not in _local(env) and _local(env)["path"] == os.path.abspath(b)
    server.req("POST", f"{P}/setup", {"path": a, "command_id": "folder_venv"})
    assert json.loads(_local(env)["command"]) == [os.path.join(os.path.abspath(a), "mf")] and _local(env)["path"] == os.path.abspath(a)
    before = _local(env)
    st, _d = server.req("POST", f"{P}/setup", {"path": b, "command_id": "bogus"})        # all or nothing
    assert st == 400 and _local(env) == before


def test_the_command_is_resolved_against_the_folder_an_environment_override_selects(env, tmp_path, monkeypatch):
    a = _mf(tmp_path / "a") if (tmp_path / "a").mkdir() is None else ""
    reg = SR.SettingsRegistry(env["ws"], env={"GTWB_MF_PATH": a}, user_file=str(tmp_path / "s.toml"))
    reg.hardware_provider = lambda: {}
    cfg = D.load_config(reg.get, reg.resolve)
    assert cfg.path_src == "env GTWB_MF_PATH" and cfg.command_src == "setting"
    with open(S.local_file(env["ws"]), "w", encoding="utf-8") as fh:
        fh.write('command = "[\\"x\\"]"\n')
    reg.invalidate()
    assert D.load_config(reg.get, reg.resolve).command_src == "config/mf.local.toml"
    b = D.discover(D.load_config(reg.get, reg.resolve), env["ws"], {})
    assert b.source == "env GTWB_MF_PATH" and b.path == os.path.abspath(a)


# ------------------------------------------------------------------------------------------------ P3
def test_unreadable_file_can_be_moved_aside_and_undecodable_bytes_are_reported(env, server, tmp_path):
    f = S.local_file(env["ws"])
    with open(f, "wb") as fh:
        fh.write(b'path = "\xff\xfe\xfa"\n')
    doc = server.req("GET", f"{P}/setup")[1]
    assert "UnicodeDecodeError" in doc["local_error"]
    assert server.req("POST", f"{P}/setup", {"cache_dir": str(tmp_path)})[0] == 400
    st, doc = server.req("POST", f"{P}/setup/repair", {})
    assert st == 200 and doc["local_error"] == "" and not os.path.exists(f) and ".broken-" in doc["moved_to"] and os.path.isfile(doc["moved_to"])
    assert server.req("POST", f"{P}/setup/repair", {})[0] == 400                      # nothing to move aside


def test_write_quotes_unusual_keys_and_leaves_unique_temp_files_out(env):
    f = S.local_file(env["ws"])
    with open(f, "w", encoding="utf-8") as fh:
        fh.write('"odd key" = "v"\nplain-key = 1\n')
    S.write_local(f, {"path": "x"})
    assert S.read_local(f)[0] == {"odd key": "v", "plain-key": 1, "path": "x"}
    assert [n for n in os.listdir(os.path.dirname(f)) if n.endswith(".tmp")] == []


def test_a_test_takes_the_single_slot_and_is_killed_at_shutdown(tmp_path):
    r = RN.Runner()
    r.begin_test()
    with pytest.raises(RN.Busy):
        r.begin_test()
    with pytest.raises(RN.Busy):
        RN.run_once([sys.executable, "-c", "print(1)"], os.getcwd(), runner=r)
    r.end_test()
    mf = _mf(tmp_path)
    b = D.discover(D.Config(command=MH.make_fake_mf(mf)), str(tmp_path / "gt_rw"), {})
    r.start_doctor(b, True)
    with pytest.raises(RN.Busy):
        RN.run_once([sys.executable, "-c", "print(1)"], os.getcwd(), runner=r)
    deadline = time.time() + 20
    while r.running() and time.time() < deadline:
        time.sleep(0.05)
    import threading
    out: dict = {}
    t = threading.Thread(target=lambda: out.update(RN.run_once([sys.executable, "-c", "import time; time.sleep(30)"], os.getcwd(), timeout_s=60, runner=r)), daemon=True)
    t.start()
    for _ in range(100):
        if r._test_proc is not None:
            break
        time.sleep(0.05)
    r.shutdown()
    t.join(timeout=20)
    assert not t.is_alive() and out["ok"] is False
    assert r._testing is False


def test_doctor_prunes_finished_jobs_and_live_is_only_a_real_true(env, server, tmp_path, monkeypatch):
    mf = _mf(tmp_path)
    b = D.discover(D.Config(command=MH.make_fake_mf(mf)), env["ws"], {})
    r = RN.Runner()
    monkeypatch.setattr(RN, "KEEP_JOBS", 3)
    for _ in range(6):
        j = r.start_doctor(b, False)
        t = time.time()
        while not j.finished and time.time() - t < 30:
            time.sleep(0.05)
    assert len(r.snapshot()) <= 4
    _mf_srv = _mf(tmp_path / "x") if (tmp_path / "x").mkdir() is None else ""
    server.req("POST", f"{P}/setup", {"path": _mf_srv})
    cmd = json.loads(MH.make_fake_mf(_mf_srv))
    monkeypatch.setattr(S, "command_candidates", lambda folder, which=None: [{"id": "folder_venv", "label": "x", "program": cmd[-1], "exists": True, "argv": cmd}])
    server.req("POST", f"{P}/setup", {"command_id": "folder_venv"})
    server.req("POST", f"{P}/setup/confirm", {})
    for val, steps in (("yes", ["doctor"]), (1, ["doctor"]), ("true", ["doctor"]), (True, ["doctor_live"]), (None, ["doctor"])):
        st, job = server.req("POST", f"{P}/doctor", {"live": val})
        assert st == 200 and job["steps"] == steps, val
        t = time.time()
        while not job["finished"] and time.time() - t < 30:
            time.sleep(0.05)
            job = server.req("GET", f"{P}/downloads/{job['id']}")[1]


def test_the_search_checks_its_budget_inside_each_folder_and_the_picker_is_capped(tmp_path, monkeypatch):
    ws = tmp_path / "up" / "gt_rw"
    ws.mkdir(parents=True)
    for i in range(8):
        MH.make_mf_folder(str(tmp_path / "up"), f"model_forensic_{i}")
    calls = {"n": 0}

    def clock():
        calls["n"] += 1
        return 0.0 if calls["n"] < 8 else 100.0
    res = S.find_folders(str(ws), [], "", budget_s=1.0, clock=clock, risky=lambda p: False)
    assert res["timed_out"] is True and len(res["folders"]) < 8
    monkeypatch.setattr(S, "BROWSE_SHOW_MAX", 3)
    big = tmp_path / "big"
    for i in range(10):
        (big / f"d{i:02d}").mkdir(parents=True)
    doc = S.browse(str(big), str(ws))
    assert doc["truncated"] is True and len(doc["dirs"]) == 3
    monkeypatch.setattr(S, "BROWSE_SCAN_MAX", 4)
    assert S.browse(str(big), str(ws))["truncated"] is True


def test_a_client_declaration_cannot_carry_an_action(tmp_path):
    reg = SR.SettingsRegistry(str(tmp_path), env={}, user_file=str(tmp_path / "s.toml"))
    rep = reg.register_client([{"key": "ui.sample_x", "type": "str", "default": "", "group": "advanced", "action": {"tab": "settings", "label": "x"}}])
    assert rep["registered"] == 1
    assert "action" not in reg.schema()["ui.sample_x"].public()
