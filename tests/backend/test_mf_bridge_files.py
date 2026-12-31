"""Single-file downloads (``mf download RUN --list --json`` then ``--path``), and an MF that
is too old for either. Fake ``mf`` only (tests/backend/mf_bridge_helpers.py)."""
from __future__ import annotations

import json
import os
import time

import mf_bridge_helpers as MH
import test_mf_bridge_setup as T
from gtwb_integ_ref.mf_bridge import runner as RN
from gtwb_integ_ref.mf_bridge import setup as S

P = T.P
env = T.env
server = T.server

CK = "stage_output/checkpoints/"
STAGE_RUN = "ws1:r1-train"


def _ready(env, server, tmp_path, confirm=True):
    mf = MH.make_mf_folder(str(tmp_path), "model_forensic_pipeline_v2")
    S.write_local(S.local_file(env["ws"]), {"path": mf, "command": MH.make_fake_mf(mf)})
    S.refresh_registry()
    if confirm:
        assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    return mf


def _wait(server, job):
    t = time.time()
    while not job["finished"] and time.time() - t < 30:
        time.sleep(0.05)
        job = server.req("GET", f"{P}/downloads/{job['id']}")[1]
    return job


def _list(server, run="ws1:r1"):
    st, job = server.req("POST", f"{P}/list", {"run_id": run})
    assert st == 200, job
    return _wait(server, job)


def _ref(path):
    return f"{STAGE_RUN}::{path}"


# ------------------------------------------------------------------------------------------------ list
def test_list_is_409_until_confirmed_and_runs_only_the_list_argv(env, server, tmp_path):
    mf = _ready(env, server, tmp_path, confirm=False)
    st, doc = server.req("POST", f"{P}/list", {"run_id": "ws1:r1"})
    assert st == 409 and "confirm the program first" in doc["error"]["message"] and MH.argv_log(mf) == []
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    job = _list(server)
    assert job["state"] == "done" and job["steps"] == ["list"] and job["result"] == {"listed": 5, "total": 5, "truncated": False}
    assert MH.argv_log(mf)[-1]["argv"] == ["download", "ws1:r1", "--list", "--json"]
    st, doc = server.req("GET", f"{P}/files?run=ws1%3Ar1")
    assert st == 200 and doc["total"] == 5 and doc["files"][0] == {"path": CK + "last.ckpt", "ref": _ref(CK + "last.ckpt"), "stage": "train", "size": 4, "kind": "checkpoint", "cached": False}
    assert server.req("GET", f"{P}/files?run=ws1%3Aother")[0] == 404
    assert server.req("GET", f"{P}/files?run=--help")[0] == 400


def test_a_list_that_is_not_json_fails_and_keeps_nothing(env, server, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "badlist")
    _ready(env, server, tmp_path)
    job = _list(server)
    assert job["state"] == "failed" and "could not be read" in job["error"]
    assert server.req("GET", f"{P}/files?run=ws1%3Ar1")[0] == 404


def test_the_list_parser_never_trusts_the_shape():
    r = RN.Runner()
    job = RN.Job("ws1:r1", "list", ("list",), 60)
    job.capture = ['{"files": [1, {"path": "a", "ref": "-bad"}, {"path": "b", "ref": "x::b\\u0000"}, {"path": "c.ckpt", "ref": "x::c.ckpt", "size": true, '
                   '"kind": 5, "cached": "yes", "stage": 3}], "total": 9, "truncated": true}\n']

    class B:
        argv = ("mf",)
    r._finish_list(job, B())  # type: ignore[arg-type]
    assert job.state == "done" and job.capture is None                                    # the raw answer is not kept
    assert r.listing("ws1:r1") == {"run": "ws1:r1", "files": [{"path": "c.ckpt", "ref": "x::c.ckpt", "stage": "", "size": None, "kind": "other", "cached": False}],
                                    "total": 9, "truncated": True}


def test_a_file_that_is_listed_twice_is_one_file():
    r = RN.Runner()
    job = RN.Job("ws1:r1", "list", ("list",), 60)
    cfg = "stage_output/summaries/train/composed_config.yaml"
    job.capture = [json.dumps({"files": [{"path": cfg, "ref": f"x::{cfg}", "stage": "train", "size": None, "cached": False},
                                         {"path": cfg, "ref": f"x::{cfg}", "stage": "train", "size": 24, "cached": True},
                                         {"path": cfg, "ref": f"y::{cfg}", "stage": "evaluate_torch", "size": 25}], "total": 3}) + "\n"]

    class B:
        argv = ("mf",)
    r._finish_list(job, B())  # type: ignore[arg-type]
    got = r.listing("ws1:r1")
    assert got is not None
    assert [(f["ref"], f["size"], f["cached"]) for f in got["files"]] == [(f"x::{cfg}", 24, True), (f"y::{cfg}", 25, False)]
    assert got["total"] == 2 and job.result == {"listed": 2, "total": 2, "truncated": False}


# ------------------------------------------------------------------------------------------------ download chosen files
def test_download_files_takes_only_addresses_of_the_last_list_and_runs_the_path_argv(env, server, tmp_path):
    mf = _ready(env, server, tmp_path)
    run = "ws1:r1"
    assert server.req("POST", f"{P}/download_files", {"run_id": run, "paths": [_ref(CK + "last.ckpt")]})[0] == 400      # no list yet
    _list(server)
    last, cfg = _ref(CK + "last.ckpt"), _ref("stage_output/summaries/train/composed_config.yaml")
    bad = [["--help"], [last, "-x"], [last + "\n"], [""], [5], "x", [], [f"{STAGE_RUN}::f{i}" for i in range(51)], ["ws1:r1-train::nothing"], [last, "x" * 600]]
    for paths in bad:
        st, doc = server.req("POST", f"{P}/download_files", {"run_id": run, "paths": paths})
        assert st == 400, (paths, doc)
    assert server.req("POST", f"{P}/download_files", {"run_id": "ws1:zzz", "paths": [last]})[0] == 400       # the list belongs to another run
    st, started = server.req("POST", f"{P}/download_files", {"run_id": run, "paths": [last, cfg, last]})       # a repeated address is sent once
    assert st == 200, started
    job = _wait(server, started)
    assert job["state"] == "done", job.get("error")
    argv = MH.argv_log(mf)[-1]["argv"]
    assert argv == ["download", run, "--path", last, "--path", cfg, "--yes", "--json"]
    assert job["paths"] == [last, cfg] and job["result"]["checkpoint"]["name"] == "last.ckpt"
    assert job["summary"]["files"] == 2


def test_download_files_is_409_until_confirmed(env, server, tmp_path):
    _ready(env, server, tmp_path, confirm=False)
    assert server.req("POST", f"{P}/download_files", {"run_id": "ws1:r1", "paths": ["x"]})[0] == 409


def test_non_text_run_id_is_400_for_list_and_download_files(env, server, tmp_path):
    _ready(env, server, tmp_path)
    for route, body in (("list", {"run_id": 5}), ("list", {"run_id": ["a"]}), ("download_files", {"run_id": None, "paths": ["x"]})):
        assert server.req("POST", f"{P}/{route}", body)[0] == 400


# ------------------------------------------------------------------------------------------------ a folder that MF did not write to
def test_a_mf_that_writes_elsewhere_is_explained_and_its_folder_offered(env, server, tmp_path, monkeypatch):
    wrote = str(tmp_path / "mf_own")
    monkeypatch.setenv("FAKE_MF_ARTIFACTS", wrote)                                           # MF keeps its own folder, not the one set here
    _ready(env, server, tmp_path)
    mine = tmp_path / "my_downloads"
    mine.mkdir()
    assert server.req("POST", f"{P}/setup", {"cache_dir": str(mine)})[0] == 200
    job = _wait(server, server.req("POST", f"{P}/downloads", {"run_id": "ws1:r1", "profile": "configs"})[1])
    assert job["state"] == "failed" and "wrote to" in job["error"] and "set mf.cache_dir to" in job["error"]
    assert os.path.normcase(job["result"]["wrote_to"]) == os.path.normcase(wrote)
    assert os.path.normcase(server.req("GET", f"{P}/status")[1]["mf_wrote_to"]) == os.path.normcase(wrote)
    st, doc = server.req("POST", f"{P}/setup", {"cache_dir": wrote})                       # "Use this folder"
    assert st == 200 and os.path.normcase(doc["status"]["cache_dir"]) == os.path.normcase(os.path.abspath(wrote))


# ------------------------------------------------------------------------------------------------ an MF without --list / --path
def test_an_old_mf_is_detected_by_the_test_and_blocks_only_the_file_buttons(env, server, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_OLD", "1")
    mf = _ready(env, server, tmp_path)
    assert server.req("GET", f"{P}/status")[1]["single_file"] is None                       # not known yet: nothing blocked, no extra start
    assert server.req("POST", f"{P}/setup/test", {})[0] == 200
    assert server.req("GET", f"{P}/status")[1]["single_file"] is False
    n = len(MH.argv_log(mf))
    st, doc = server.req("POST", f"{P}/list", {"run_id": "ws1:r1"})
    assert st == 400 and "no single-file download" in doc["error"]["message"] and "mf download --path" in doc["error"]["message"]
    assert len(MH.argv_log(mf)) == n                                                         # refused without starting MF
    assert _wait(server, server.req("POST", f"{P}/downloads", {"run_id": "ws1:r1", "profile": "configs"})[1])["state"] == "done"      # profiles keep working


def test_a_failed_list_with_no_such_option_marks_the_mf_as_old(env, server, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_OLD", "1")
    _ready(env, server, tmp_path)
    job = _list(server)
    assert job["state"] == "failed" and "no single-file download" in job["error"]
    assert server.req("GET", f"{P}/status")[1]["single_file"] is False


def test_a_new_mf_is_detected_by_the_test(env, server, tmp_path):
    _ready(env, server, tmp_path)
    assert server.req("POST", f"{P}/setup/test", {})[0] == 200
    assert server.req("GET", f"{P}/status")[1]["single_file"] is True


# ------------------------------------------------------------------------------------------------ review fixes
def test_a_changed_program_forgets_what_it_could_do(tmp_path):
    prog = tmp_path / "mf"
    prog.write_text("a")
    r = RN.Runner()
    r.set_single_file_support(str(prog), False)
    assert r.single_file_support(str(prog)) is False
    prog.write_text("a longer file, i.e. updated")
    assert r.single_file_support(str(prog)) is None
    r.set_single_file_support(str(prog), True)
    assert r.single_file_support(str(prog)) is True


def test_listings_are_kept_least_recently_used(tmp_path):
    r = RN.Runner()
    with r._lock:
        for i in range(RN.KEEP_LISTINGS):
            r._listings[f"ws:r{i}"] = {"files": [], "refs": {"x"}, "total": 0, "truncated": False}
    assert r.check_paths("ws:r0", ["x"]) == ["x"]                                       # r0 is used: now the newest
    with r._lock:
        r._listings["ws:new"] = {"files": [], "refs": {"x"}, "total": 0, "truncated": False}
        for old in list(r._listings)[:-RN.KEEP_LISTINGS]:
            del r._listings[old]
    assert "ws:r0" in r._listings and "ws:r1" not in r._listings
