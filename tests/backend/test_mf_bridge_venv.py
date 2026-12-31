"""Python environment (uv / venv) choice of the Model Forensic bridge (decision 0010 addendum): validation of a chosen folder, candidate detection
(parent chain, VIRTUAL_ENV, PATH), broken interpreters (exit code 127), the automatic choice, and the confirmation flow. Temp dirs only; no mf is run."""
from __future__ import annotations

import json
import os
import sys

import mf_bridge_helpers as MH
import pytest
import test_mf_bridge_setup as T
from gtwb_integ_ref.mf_bridge import discovery as D
from gtwb_integ_ref.mf_bridge import setup as S
from gtwb_integ_ref.mf_bridge import venv as V

P = T.P
env = T.env                  # the fixtures of the setup tests (a temp workspace, a server over it)
server = T.server
REL = ("Scripts", "mf.exe") if os.name == "nt" else ("bin", "mf")
GOOD = f"#!{sys.executable}\nprint('mf')\n"


def make_venv(parent, name=".venv", shebang: str | None = GOOD, cfg=True, program=True):
    v = os.path.join(str(parent), name)
    os.makedirs(os.path.join(v, REL[0]), exist_ok=True)
    if cfg:
        with open(os.path.join(v, "pyvenv.cfg"), "w", encoding="utf-8") as fh:
            fh.write("home = /usr/bin\n")
    prog = os.path.join(v, *REL)
    if program:
        with open(prog, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(shebang if shebang is not None else "")
        os.chmod(prog, 0o755)
    return v, prog


def can_symlink(tmp_path) -> bool:
    """True where this process may create symlinks (POSIX; Windows with developer mode or a privilege)."""
    try:
        target = tmp_path / "_symtarget"
        target.write_text("x")
        os.symlink(target, tmp_path / "_symlink")
    except (OSError, NotImplementedError):
        return False
    return True


@pytest.fixture(autouse=True)
def _no_risky(monkeypatch):
    monkeypatch.setattr(V, "is_risky_place", lambda p: False)       # the temp folder of a test is a risky place by name
    monkeypatch.setattr(S, "is_risky_place", lambda p: False)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)


# ------------------------------------------------------------------------------------------------ validation
def test_valid_venv_gives_its_own_program(tmp_path):
    v, prog = make_venv(tmp_path)
    assert S.check_venv(v) == (os.path.abspath(v), [prog])


@pytest.mark.parametrize("what", ["no_cfg", "no_program", "not_a_folder"])
def test_venv_without_pyvenv_cfg_or_program_or_folder_is_refused(tmp_path, what):
    if what == "no_cfg":
        v, _p = make_venv(tmp_path, cfg=False)
        match = "pyvenv.cfg"
    elif what == "no_program":
        v, _p = make_venv(tmp_path, program=False)
        match = "no 'mf' program"
    else:
        v, match = str(tmp_path / "nope"), "not a folder"
    with pytest.raises(S.SetupError, match=match):
        S.check_venv(v)


def test_the_parent_of_a_venv_is_refused_with_a_hint(tmp_path):
    make_venv(tmp_path)
    with pytest.raises(S.SetupError, match="did you mean"):
        S.check_venv(str(tmp_path))


def test_unc_and_device_paths_are_refused_before_any_filesystem_call(monkeypatch):
    touched: list[str] = []
    monkeypatch.setattr(V.os.path, "isdir", lambda p: touched.append(p) or True)
    for bad in ("\\\\host\\share\\.venv", "//host/share/.venv", "\\\\?\\C:\\x", "\\\\.\\pipe\\x"):
        with pytest.raises(S.SetupError, match="network"):
            S.check_venv(bad)
    assert touched == []


def test_shebang_interpreters_on_network_paths_are_never_looked_up(tmp_path, monkeypatch):
    """A committed .venv/bin/mf must not make the backend touch a network share: no isfile / exists / which on such a string."""
    seen: list[str] = []
    real_isfile, real_exists, real_which = V.os.path.isfile, V.os.path.exists, V._which_in_path

    def guard(fn):
        def inner(p, *a, **k):
            seen.append(str(p))
            return fn(p, *a, **k)
        return inner
    monkeypatch.setattr(V.os.path, "isfile", guard(real_isfile))
    monkeypatch.setattr(V.os.path, "exists", guard(real_exists))
    monkeypatch.setattr(V, "_which_in_path", guard(real_which))
    cases = {
        "#!\\\\host\\share\\python\n": "network path",
        "#!//host/share/python\n": "network path",
        "#!/usr/bin/env //host/share/python\n": "env names a path",
        "#!/usr/bin/env \\\\host\\share\\python\n": "env names a path",
        "#!/bin/sh\n'''exec' \"//host/share/python\" \"$0\" \"$@\"\n' '''\n": "network path",
        "#!\\??\\UNC\\host\\share\\python.exe\n": "network path",
    }
    for i, (text, expect) in enumerate(cases.items()):
        f = tmp_path / f"mf{i}"
        f.write_text(text)
        seen.clear()
        assert expect in V.shebang_problem(str(f)), text
        assert not [x for x in seen if x.replace("/", "\\").startswith("\\\\") or "host" in x], (text, seen)
    assert "network" in V.venv_problem("\\\\host\\share\\.venv")
    assert "network" in V.venv_problem("//host/share/.venv")
    assert "network" in V.venv_problem("\\??\\UNC\\host\\share\\.venv")
    local = {"confirmed_command": "x", "confirmed_identity": "y", "venv": "\\\\host\\share\\.venv"}
    seen.clear()
    assert S.confirm_changed(local, "x") is True and not [x for x in seen if "host" in x]


def test_a_program_that_is_a_symlink_out_of_the_folder_is_refused(tmp_path):
    if not can_symlink(tmp_path):
        pytest.skip("this process cannot create symlinks")
    outside = tmp_path / "outside_mf"
    outside.write_text(GOOD)
    v, prog = make_venv(tmp_path, program=False)
    os.symlink(outside, prog)
    with pytest.raises(S.SetupError, match="outside"):
        S.check_venv(v)


def test_a_broken_shebang_is_reported_and_refused(tmp_path):
    v, prog = make_venv(tmp_path, shebang="#!/nonexistent/venv/bin/python\n")
    assert V.shebang_problem(prog) == "interpreter /nonexistent/venv/bin/python missing"
    assert V.venv_problem(v) == "broken (interpreter /nonexistent/venv/bin/python missing)"
    with pytest.raises(S.SetupError, match="broken"):
        S.check_venv(v)


def test_shebang_forms(tmp_path):
    f = tmp_path / "s"
    f.write_text("#!/bin/sh\n'''exec' \"/gone/python\" \"$0\" \"$@\"\n' '''\n")
    assert V.shebang_interpreter(str(f)) == "/gone/python"
    f.write_text(f"#!/usr/bin/env {os.path.basename(sys.executable)}\n")
    assert V.shebang_interpreter(str(f))                        # resolved through the PATH, or the bare name
    f.write_bytes(b"MZ\x90\x00binary")
    assert V.shebang_problem(str(f)) == ""                       # not a script: not checked
    f.write_text("#!/usr/bin/env definitely-not-installed-python\n")
    assert "missing" in V.shebang_problem(str(f))


@pytest.mark.skipif(os.name == "nt", reason="POSIX owner check")
def test_a_venv_of_another_user_is_refused(tmp_path, monkeypatch):
    v, _p = make_venv(tmp_path)
    monkeypatch.setattr(V, "owned_by_me", lambda p: False)
    with pytest.raises(S.SetupError, match="another user"):
        S.check_venv(v)


# ------------------------------------------------------------------------------------------------ candidates
def test_a_venv_in_a_parent_folder_is_detected(tmp_path):
    home = tmp_path / "home"
    root = home / "dev" / "monorepo"
    mf = root / "tools" / "model_forensic_pipeline_v2"
    mf.mkdir(parents=True)
    v, prog = make_venv(root)
    cands = V.command_candidates(str(mf), which=lambda n: None, environ={}, home=str(home))
    parent = [c for c in cands if c["id"].startswith("parent_venv_")]
    assert [c["program"] for c in parent] == [prog] and parent[0]["venv"] == v and not parent[0]["broken"]
    assert [c["id"] for c in cands][:2] == ["folder_venv", "backend_venv"] and cands[-1]["id"] == "path"


def test_the_parent_chain_stops_at_home_and_is_not_searched_outside_home(tmp_path):
    home = tmp_path / "home"
    mf = home / "a" / "b" / "mf"
    mf.mkdir(parents=True)
    make_venv(tmp_path)                                         # above home: never offered
    make_venv(home)
    assert len(V._parent_venvs(str(mf), str(home))) == 3        # b, a, home
    assert V._parent_venvs(str(mf), str(tmp_path / "elsewhere")) == []


def test_a_risky_parent_venv_is_skipped(tmp_path, monkeypatch):
    root = tmp_path / "dl"
    mf = root / "mf"
    mf.mkdir(parents=True)
    make_venv(root)
    monkeypatch.setattr(V, "is_risky_place", lambda p: "dl" in p)
    cands = V.command_candidates(str(mf), which=lambda n: None, environ={}, home=str(tmp_path))
    assert not [c for c in cands if c["id"].startswith("parent_venv_")]


def test_virtual_env_and_the_environment_of_mf_on_the_path_are_candidates(tmp_path):
    mf = tmp_path / "mf"
    mf.mkdir()
    ve, ve_prog = make_venv(tmp_path / "ve_home", name="ve") if (tmp_path / "ve_home").mkdir() is None else ("", "")
    pv, pv_prog = make_venv(tmp_path / "path_home", name="pv") if (tmp_path / "path_home").mkdir() is None else ("", "")
    cands = V.command_candidates(str(mf), which=lambda n: pv_prog, environ={"VIRTUAL_ENV": ve}, home=str(tmp_path / "x"))
    by = {c["id"].split("_")[0] + ("_" + c["id"].split("_")[1] if c["id"].startswith("virtual") else ""): c for c in cands}
    assert by["virtual_env"]["program"] == ve_prog and by["virtual_env"]["venv"] == ve
    assert by["path"]["program"] == pv_prog and by["path"]["venv"] == pv


def test_a_broken_candidate_is_marked_and_cannot_be_picked(tmp_path, monkeypatch):
    mf = MH.make_mf_folder(str(tmp_path), "model_forensic_pipeline_v2")
    make_venv(mf, shebang="#!/gone/venv/bin/python\n")
    cands = S.command_candidates(mf, which=lambda n: None)
    fv = next(c for c in cands if c["id"] == "folder_venv")
    assert fv["exists"] and fv["broken"] == "interpreter /gone/venv/bin/python missing"
    assert S.public_candidate(fv)["broken"]
    with pytest.raises(S.SetupError, match="broken"):
        S.pick(mf, "folder_venv")


# ------------------------------------------------------------------------------------------------ automatic choice
def test_auto_skips_a_broken_venv_and_takes_one_that_runs(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / "mono"
    ws = tmp_path / "ws"
    ws.mkdir()
    mf = MH.make_mf_folder(str(root), "model_forensic_pipeline_v2")
    make_venv(mf, shebang="#!/gone/python\n")                    # the MF folder's own venv is broken
    _good, good_prog = make_venv(root)                           # the monorepo root one works
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(D.shutil, "which", lambda n: None)
    b = D.discover(D.Config(path=mf), str(ws), {})
    assert b.argv == (good_prog,) and not b.reason and b.runnable
    assert ".venv" in b.command_source or "mono" in b.command_source


def test_auto_with_only_broken_candidates_keeps_the_first_and_says_why(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    mf = MH.make_mf_folder(str(tmp_path), "model_forensic_pipeline_v2")
    _v, prog = make_venv(mf, shebang="#!/gone/python\n")
    monkeypatch.setattr(D.shutil, "which", lambda n: None)
    b = D.discover(D.Config(path=mf), str(ws), {})
    assert b.argv == (prog,) and "interpreter /gone/python missing" in b.reason


# ------------------------------------------------------------------------------------------------ the route
def _folder(server, tmp_path):
    mf = MH.make_mf_folder(str(tmp_path), "model_forensic_pipeline_v2")
    assert server.req("POST", f"{P}/setup", {"path": mf})[0] == 200
    return mf


def test_choosing_a_venv_writes_its_program_and_needs_confirmation(env, server, tmp_path):
    _folder(server, tmp_path)
    v, prog = make_venv(tmp_path / "elsewhere") if (tmp_path / "elsewhere").mkdir() is None else ("", "")
    st, doc = server.req("POST", f"{P}/setup", {"venv": v})
    assert st == 200, doc
    local = S.read_local(S.local_file(env["ws"]))[0]
    assert local["venv"] == os.path.abspath(v) and json.loads(local["command"]) == [prog]
    status = doc["status"]
    assert status["command"] == [prog] and status["command_source"] == "config/mf.local.toml"
    assert status["needs_confirm"] is True and status["confirmed"] is False and status["program"] == prog
    assert doc["local"]["venv"] == os.path.abspath(v) and doc["venv_problem"] == ""
    st, doc = server.req("POST", f"{P}/setup/test", {})                  # not confirmed: refused
    assert st == 409 and prog in doc["error"]["message"]
    st, doc = server.req("POST", f"{P}/doctor", {})
    assert st == 409
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    assert server.req("POST", f"{P}/setup/test", {})[0] == 200


def test_a_bad_venv_is_a_400_and_changes_nothing(env, server, tmp_path):
    _folder(server, tmp_path)
    before = S.read_local(S.local_file(env["ws"]))[0]
    for bad in (str(tmp_path / "nope"), str(tmp_path), "\\\\host\\share\\v", "x" * 2000):
        st, _doc = server.req("POST", f"{P}/setup", {"venv": bad})
        assert st == 400, bad
    v, _p = make_venv(tmp_path / "broken_home", name="v") if (tmp_path / "broken_home").mkdir() is None else ("", "")
    make_venv(tmp_path / "broken_home", name="v", shebang="#!/gone/python\n")
    assert server.req("POST", f"{P}/setup", {"venv": v})[0] == 400
    assert S.read_local(S.local_file(env["ws"]))[0] == before
    assert server.req("POST", f"{P}/setup", {"venv": v, "command_id": "auto"})[0] == 400      # one or the other
    assert server.req("POST", f"{P}/setup", {"command": "rm -rf /"})[0] == 400                 # a typed command is still refused


def test_a_typed_venv_can_be_cleared_and_clearing_the_command_clears_it(env, server, tmp_path):
    _folder(server, tmp_path)
    v, _p = make_venv(tmp_path / "e") if (tmp_path / "e").mkdir() is None else ("", "")
    server.req("POST", f"{P}/setup", {"venv": v})
    st, _doc = server.req("POST", f"{P}/setup", {"venv": ""})
    assert st == 200 and "venv" not in S.read_local(S.local_file(env["ws"]))[0] and "command" not in S.read_local(S.local_file(env["ws"]))[0]
    server.req("POST", f"{P}/setup", {"venv": v})
    server.req("POST", f"{P}/setup/clear", {"keys": ["command"]})
    assert "venv" not in S.read_local(S.local_file(env["ws"]))[0]
    server.req("POST", f"{P}/setup", {"venv": v})
    server.req("POST", f"{P}/setup/clear", {"keys": ["venv"]})
    loc = S.read_local(S.local_file(env["ws"]))[0]
    assert "venv" not in loc and "command" not in loc


def test_picking_a_detected_parent_venv_by_id_records_the_environment(env, server, tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / "mono"
    mf = MH.make_mf_folder(str(root), "model_forensic_pipeline_v2")
    v, prog = make_venv(root)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(S.shutil, "which", lambda n: None)
    assert server.req("POST", f"{P}/setup", {"path": mf})[0] == 200
    doc = server.req("GET", f"{P}/setup")[1]
    cand = next(c for c in doc["candidates"] if c["id"].startswith("parent_venv_"))
    assert cand["program"] == prog and cand["venv"] == v and cand["broken"] == ""
    st, doc = server.req("POST", f"{P}/setup", {"command_id": cand["id"]})
    assert st == 200 and doc["local"]["venv"] == v and doc["status"]["command"] == [prog]
    assert next(c for c in doc["candidates"] if c["id"] == cand["id"])["selected"] is True


def test_a_parent_venv_that_is_a_symlink_into_a_risky_place_is_skipped(tmp_path, monkeypatch):
    if not can_symlink(tmp_path):
        pytest.skip("this process cannot create symlinks")
    home = tmp_path / "home"
    mf = home / "mono" / "mf"
    mf.mkdir(parents=True)
    real_v, _p = make_venv(home / "danger_zone" if (home / "danger_zone").mkdir() is None else "", name="v")
    os.symlink(real_v, home / "mono" / ".venv", target_is_directory=True)
    monkeypatch.setattr(V, "is_risky_place", lambda p: "danger_zone" in p)
    cands = V.command_candidates(str(mf), which=lambda n: None, environ={}, home=str(home))
    assert not [c for c in cands if c["id"].startswith("parent_venv_")]


@pytest.mark.skipif(os.name != "nt", reason="Windows program names")
def test_windows_prefers_mf_exe_and_never_takes_an_extensionless_scripts_mf(tmp_path):
    v = tmp_path / ".venv"
    (v / "Scripts").mkdir(parents=True)
    (v / "pyvenv.cfg").write_text("home = x\n")
    (v / "Scripts" / "mf").write_text("#!/x\n")
    assert V.script_in(str(v)) == ""
    (v / "Scripts" / "mf.exe").write_bytes(b"MZ")
    assert V.script_in(str(v)) == str(v / "Scripts" / "mf.exe")


# ------------------------------------------------------------------------------------------------ confirmation
def test_an_environment_outside_the_mf_folder_that_the_automatic_choice_takes_is_confirmed_like_a_gui_choice(env, server, tmp_path, monkeypatch):
    """Probe G: a sibling MF without its own .venv and a .venv under HOME: found by the automatic choice, but confirmed once."""
    home = tmp_path
    mf = MH.make_mf_folder(str(home), "model_forensic_pipeline_v2")           # the sibling of the workspace, no .venv of its own
    _v, prog = make_venv(home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(D.shutil, "which", lambda n: None)
    assert os.path.isdir(mf)
    st, status = server.req("GET", f"{P}/status")
    assert st == 200 and status["command"] == [prog]
    assert status["needs_confirm"] is True and status["confirmed"] is False and status["program"] == prog
    assert server.req("POST", f"{P}/setup/test", {})[0] == 409
    assert server.req("POST", f"{P}/doctor", {})[0] == 409
    assert server.req("POST", f"{P}/downloads", {"run_id": "ws1:r", "profile": "configs"})[0] == 409
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    assert server.req("GET", f"{P}/status")[1]["confirmed"] is True
    assert server.req("POST", f"{P}/setup/test", {})[0] == 200


def test_testing_a_parent_venv_candidate_by_id_needs_confirmation(env, server, tmp_path, monkeypatch):
    """Probe G3: the MF folder's own .venv is in use (no confirmation needed), but Test on a parent .venv candidate is a 409 until confirmed."""
    home = tmp_path
    mf = MH.make_mf_folder(str(home), "model_forensic_pipeline_v2")
    make_venv(home)                                                          # <HOME>/.venv: a parent candidate
    make_venv(mf)                                                            # the MF folder's own .venv, the automatic choice
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(D.shutil, "which", lambda n: None)
    st, status = server.req("GET", f"{P}/status")
    assert st == 200 and status["needs_confirm"] is False
    cands = server.req("GET", f"{P}/setup")[1]["candidates"]
    parent = [c["id"] for c in cands if str(c.get("id", "")).startswith("parent_venv_")]
    assert parent, cands
    assert server.req("POST", f"{P}/setup/test", {"command_id": parent[0]})[0] == 409


def _confirmed_venv(env, server, tmp_path, name="e"):
    MH.make_mf_folder(str(tmp_path), "model_forensic_pipeline_v2")
    (tmp_path / name).mkdir()
    v, prog = make_venv(tmp_path / name)
    assert server.req("POST", f"{P}/setup", {"venv": v})[0] == 200
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    assert server.req("POST", f"{P}/setup/test", {})[0] == 200
    local = S.read_local(S.local_file(env["ws"]))[0]
    assert local["confirmed_identity"].startswith(os.path.normcase(os.path.realpath(prog)) + "|")
    return v, prog


def test_a_rewritten_program_is_unconfirmed_again(env, server, tmp_path):
    _v, prog = _confirmed_venv(env, server, tmp_path)
    with open(prog, "a", encoding="utf-8", newline="\n") as fh:
        fh.write("# changed\n")
    st, doc = server.req("POST", f"{P}/setup/test", {})
    assert st == 409 and "changed" in doc["error"]["message"]
    assert server.req("GET", f"{P}/status")[1]["confirmed"] is False
    assert server.req("POST", f"{P}/doctor", {})[0] == 409
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200               # confirming again restores it
    assert server.req("POST", f"{P}/setup/test", {})[0] == 200


def test_a_replaced_program_file_is_unconfirmed_again(env, server, tmp_path):
    _v, prog = _confirmed_venv(env, server, tmp_path)
    other = prog + ".new"
    with open(other, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(GOOD + "# other\n")
    os.replace(other, prog)
    assert server.req("POST", f"{P}/setup/test", {})[0] == 409


def test_a_symlink_swapped_to_another_file_is_unconfirmed_again(env, server, tmp_path):
    if not can_symlink(tmp_path):
        pytest.skip("this process cannot create symlinks")
    MH.make_mf_folder(str(tmp_path), "model_forensic_pipeline_v2")
    (tmp_path / "e").mkdir()
    v, prog = make_venv(tmp_path / "e", program=False)
    one, two = prog + ".one", prog + ".two"
    for f in (one, two):
        with open(f, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(GOOD)
    os.symlink(one, prog)
    assert server.req("POST", f"{P}/setup", {"venv": v})[0] == 200
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    assert server.req("POST", f"{P}/setup/test", {})[0] == 200
    os.remove(prog)
    os.symlink(two, prog)                                                        # same name, same content, another file
    st, doc = server.req("POST", f"{P}/setup/test", {})
    assert st == 409 and "changed" in doc["error"]["message"]
    os.remove(prog)
    outside = tmp_path / "outside_mf"
    outside.write_text(GOOD)
    os.symlink(outside, prog)                                                    # now it points out of the environment
    assert server.req("POST", f"{P}/setup/test", {})[0] == 409


def test_a_confirmation_without_an_identity_does_not_count(env):
    b = D.Bridge(enabled=True, found=True, source="config/mf.local.toml", argv=(sys.executable,))
    assert S.confirm_state({"confirmed_command": sys.executable}, b) == (True, False)
    local = {"confirmed_command": sys.executable, "confirmed_identity": S.program_identity(sys.executable)}
    assert S.confirm_state(local, b) == (True, True)


# ------------------------------------------------------------------------------------------------ started through the python of the environment
SITE = ("Lib", "site-packages") if os.name == "nt" else ("lib", "python3.12", "site-packages")
PY = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
MOVED = "#!/old/place/.venv/bin/python\n"


def add_python(v, without=()):
    """A python and the packages Model Forensic needs, as empty folders."""
    prog = os.path.join(v, *PY)
    with open(prog, "w", encoding="utf-8") as fh:
        fh.write("")
    os.chmod(prog, 0o755)
    for name, rel in V.PACKAGES.items():
        if name not in without:
            os.makedirs(os.path.join(v, *SITE, *rel.split("/")), exist_ok=True)
    return prog


def mono(tmp_path, monkeypatch, deep="a/b/c/d/e/f/g"):
    """HOME/mono (a git project) with the Model Forensic folder deep inside it."""
    home = tmp_path / "home"
    root = home / "mono"
    (root / ".git").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(D.shutil, "which", lambda n: None)
    (root / deep).mkdir(parents=True)
    return root, MH.make_mf_folder(str(root / deep), "model_forensic_pipeline_v2")


def look(mf, local=None, **cfg):
    b = D.discover(D.Config(path=mf, **cfg), mf, {})
    return b, {r["id"]: r for r in S.environments(mf, S.command_candidates(mf), local or {}, b)}


def test_a_moved_environment_is_started_through_its_python(tmp_path, monkeypatch):
    _root, mf = mono(tmp_path, monkeypatch)
    v, _prog = make_venv(mf, shebang=MOVED)
    python = add_python(v)
    b, rows = look(mf)
    assert b.runnable and b.argv == (python, "-m", V.MODULE) and not b.reason and not b.auto_confirm
    assert rows["folder"]["state"] == "ready" and rows["folder"]["selected"] and rows["folder"]["automatic"] and "moved" in rows["folder"]["detail"]
    assert S.state_of(b, False, False)[0] == "ready"


def test_the_project_root_is_found_however_deep_and_needs_no_mf_program(tmp_path, monkeypatch):
    root, mf = mono(tmp_path, monkeypatch)
    (root / "a" / "b" / ".git").mkdir()                       # a repository inside the project is not the project
    assert V.project_root(mf) == str(root)
    v, _prog = make_venv(root, program=False)
    python = add_python(v)
    b, rows = look(mf)
    assert b.argv == (python, "-m", V.MODULE) and b.auto_confirm                    # outside the MF folder: confirmed once
    assert S.state_of(b, True, False)[0] == "confirm" and S.state_of(b, True, True)[0] == "ready"
    assert rows["root"]["selected"] and rows["root"]["path"] == v and rows["root"]["command_id"].startswith("parent_venv_")
    assert rows["folder"]["state"] == "missing" and "uv venv" in rows["folder"]["fix"] and rows["custom"]["state"] == "unset"


def test_missing_packages_are_named_with_the_command_that_adds_them(tmp_path, monkeypatch):
    root, mf = mono(tmp_path, monkeypatch)
    v, _prog = make_venv(root, program=False)
    add_python(v, without=("typer", "azure-ai-ml"))
    b, rows = look(mf)
    assert not b.runnable and b.broken and S.state_of(b, True, True)[0] == "broken"
    r = rows["root"]
    assert r["state"] == "packages" and r["missing"] == ["typer", "azure-ai-ml"] and r["command_id"] == "" and "uv pip install" in r["fix"]
    with pytest.raises(S.SetupError, match="packages missing: typer"):
        S.check_venv(v)


def test_an_old_python_is_refused(tmp_path, monkeypatch):
    root, mf = mono(tmp_path, monkeypatch)
    v, _prog = make_venv(root, program=False)
    add_python(v)
    with open(os.path.join(v, "pyvenv.cfg"), "a", encoding="utf-8") as fh:
        fh.write("version_info = 3.9.18\n")
    assert "too old" in V.venv_problem(v) and not look(mf)[0].runnable


def test_a_script_out_of_the_folder_is_refused_even_with_a_good_python(tmp_path, monkeypatch):
    if not can_symlink(tmp_path):
        pytest.skip("this process cannot create symlinks")
    outside = tmp_path / "outside_mf"
    outside.write_text(GOOD)
    v, prog = make_venv(tmp_path, program=False)
    add_python(v)
    os.symlink(outside, prog)
    with pytest.raises(S.SetupError, match="outside"):
        S.check_venv(v)


def test_the_code_of_the_folder_runs_whatever_the_environment_holds(tmp_path, monkeypatch):
    from gtwb_integ_ref.mf_bridge import runner as RN
    mf = MH.make_mf_folder(str(tmp_path), "model_forensic_pipeline_v2")
    src = os.path.join(mf, "backend", "src")
    monkeypatch.setenv("PYTHONPATH", "/other")
    assert RN.child_env(mf)["PYTHONPATH"] == os.pathsep.join((src, "/other")) and RN.child_env()["PYTHONPATH"] == "/other"
    pkg = os.path.join(src, "model_forensic", "cli")
    os.makedirs(pkg, exist_ok=True)
    for d in (os.path.dirname(pkg), pkg):
        with open(os.path.join(d, "__init__.py"), "w", encoding="utf-8"):
            pass
    with open(os.path.join(pkg, "main.py"), "w", encoding="utf-8") as fh:
        fh.write("print('from', __file__)\n")
    out = RN.run_once([sys.executable, "-m", V.MODULE, "--help"], mf)
    assert out["ok"] and mf in out["output"]


def test_choosing_an_environment_without_mf_needs_its_python_confirmed_once(env, server, tmp_path):
    _folder(server, tmp_path)
    (tmp_path / "elsewhere").mkdir()
    v, _prog = make_venv(tmp_path / "elsewhere", program=False)
    python = add_python(v)
    st, doc = server.req("POST", f"{P}/setup", {"venv": v})
    assert st == 200 and doc["status"]["state"] == "confirm" and doc["status"]["program"] == python, doc
    assert doc["environments"][2]["selected"] and doc["environments"][2]["path"] == v
    st, doc = server.req("POST", f"{P}/setup/confirm", {})
    assert st == 200 and doc["status"]["state"] == "ready", doc
    st, status = server.req("GET", f"{P}/status")
    assert status["environment"] == {"id": "custom", "path": v, "how": "python"} and status["runnable"]
    with open(python, "w", encoding="utf-8") as fh:
        fh.write("another one")                                                       # replaced: confirmed again
    assert server.req("GET", f"{P}/status")[1]["state"] == "confirm"
