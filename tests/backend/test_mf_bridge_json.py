"""MF's ``--json`` result (``mf download ... --json``, ``--plan --json``; Model Forensic a8106a1 or newer) and the text fallback for an MF that
prints text. Fake ``mf`` only (tests/backend/mf_bridge_helpers.py)."""
from __future__ import annotations

import json

import mf_bridge_helpers as MH
import test_mf_bridge_files as TF
import test_mf_bridge_setup as T
from gtdebug_backend.integ_ref.mf_bridge import runner as RN

P = T.P
env = T.env
server = T.server
CK = TF.CK


def _download_last(server):
    TF._list(server)
    st, job = server.req("POST", f"{P}/download_files", {"run_id": "ws1:r1", "paths": [TF._ref(CK + "last.ckpt")]})
    assert st == 200, job
    return TF._wait(server, job)


def test_a_download_is_read_from_the_json_result(env, server, tmp_path):
    mf = TF._ready(env, server, tmp_path)
    job = _download_last(server)
    assert MH.argv_log(mf)[-1]["argv"][-2:] == ["--yes", "--json"]
    assert job["state"] == "done", job
    assert job["summary"] == {"files": 1, "cached": 0, "failed": 0}
    assert any(ln.startswith("1 files (0 already cached, 0 failed) in ") for ln in job["log"])
    assert not any(ln.startswith('{"run"') for ln in job["log"])                      # the raw JSON (40 long paths) is not dumped into the log


def test_failed_files_in_the_json_result_fail_the_job_with_retry(env, server, tmp_path, monkeypatch):
    TF._ready(env, server, tmp_path)
    monkeypatch.setenv("FAKE_MF_MODE", "partial")
    job = _download_last(server)
    assert job["state"] == "failed" and "1 file(s) failed" in job["error"]
    assert "failed: x.ckpt: 403" in job["log"]


def test_an_mf_that_prints_text_still_works(env, server, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_TEXT", "1")                                            # --json accepted but ignored (Model Forensic d35c1e8)
    TF._ready(env, server, tmp_path)
    job = _download_last(server)
    assert job["state"] == "done" and job["summary"] == {"files": 1, "cached": 0, "failed": 0}


def test_the_plan_uses_json_once_the_mf_is_known_to_have_it(env, server, tmp_path):
    mf = TF._ready(env, server, tmp_path)
    job = TF._wait(server, server.req("POST", f"{P}/plan", {"run_id": "ws1:r1", "profile": "configs"})[1])
    assert "--json" not in MH.argv_log(mf)[-1]["argv"] and job["result"]["plan"][0]["files"] == 21        # unknown yet: text
    TF._list(server)
    job = TF._wait(server, server.req("POST", f"{P}/plan", {"run_id": "ws1:r1", "profile": "configs"})[1])
    assert MH.argv_log(mf)[-1]["argv"][-1] == "--json"
    assert job["result"]["plan"] == [{"profile": "checkpoint_only", "files": 21, "bytes": 2012300000, "unknown_size": 0, "cached": 3},
                                     {"profile": "configs", "files": 2, "bytes": 100000, "unknown_size": 1, "cached": 0}]


def test_take_json_never_trusts_the_shape():
    job = RN.Job("ws1:r", "paths", ("paths",), 60)
    for bad in ("{", "[1]", '{"x": 1}', '{"run_folder": 5, "files": 1}', '{"run_folder": "/a", "files": "1"}'):
        assert job.take_json(bad) is False, bad
    assert job.take_json(json.dumps({"plan": [1, {"profile": "-x"}, {"profile": "ok", "files": -1, "bytes": True, "cached": 2}]}))
    assert job.plan_rows == [{"profile": "ok", "files": 0, "bytes": 0, "unknown_size": 0, "cached": 2}]
    assert job.take_json(json.dumps({"run_folder": "/m/runs/ws1/r", "files": 3, "cached": 1, "failed": -4, "failures": [5, {"path": "a", "error": "e"}]}))
    assert job.summary == {"files": 3, "cached": 1, "failed": 0} and job.run_folder == "/m/runs/ws1/r" and "failed: a: e" in job.lines
    job.add_line("9 files (9 already cached, 9 failed)")                              # after the JSON result the text is not counted twice
    job.add_line("run folder: /elsewhere")
    assert job.summary["files"] == 3 and job.run_folder == "/m/runs/ws1/r"
