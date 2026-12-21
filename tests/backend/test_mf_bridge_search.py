"""The run search (``mf search --limit N --json -- QUERY``, no job slot) and the index update (``mf sync``, a job). Fake ``mf`` only
(tests/backend/mf_bridge_helpers.py)."""
from __future__ import annotations

import json

import mf_bridge_helpers as MH
import pytest
import test_mf_bridge_files as TF
import test_mf_bridge_setup as T
from gtdebug_backend.integ_ref.mf_bridge import search as SR

P = T.P
env = T.env
server = T.server


def test_search_is_409_until_confirmed_then_runs_the_pinned_argv_and_returns_only_checked_runs(env, server, tmp_path):
    mf = TF._ready(env, server, tmp_path, confirm=False)
    st, doc = server.req("POST", f"{P}/search", {"query": "sparse"})
    assert st == 409 and MH.argv_log(mf) == []
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    st, doc = server.req("POST", f"{P}/search", {"query": "--yes sparse", "limit": 5})
    assert st == 200, doc
    assert MH.argv_log(mf)[-1]["argv"] == ["search", "--limit", "5", "--json", "--", "--yes sparse"]      # the query never becomes an option
    assert [r["run"] for r in doc["runs"]] == ["ws1:r1", "ws1:r2"]                                         # "-rf" is dropped
    r1 = doc["runs"][0]
    assert r1 == {"run": "ws1:r1", "backend": "ws1", "run_id": "r1", "name": "sleepy bread", "experiment": "sparse", "status": "completed", "kind": "",
                  "user": "me", "created_at": "2026-12-01T10:00:00", "metric": {"name": "NDS", "value": 0.61}}                  # properties never pass
    assert doc["runs"][1]["metric"] is None and doc["query"] == "--yes sparse" and doc["limit"] == 5


def test_search_refuses_bad_input_before_starting_anything(env, server, tmp_path):
    mf = TF._ready(env, server, tmp_path)
    for body in ({"query": "a\nb"}, {"query": 5}, {"query": "x" * 201}, {"limit": 0}, {"limit": 101}, {"limit": True}, {"limit": "5"}):
        assert server.req("POST", f"{P}/search", body)[0] == 400, body
    assert MH.argv_log(mf) == []


def test_a_failed_search_reports_the_mf_error(env, server, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "badsearch")
    TF._ready(env, server, tmp_path)
    st, doc = server.req("POST", f"{P}/search", {"query": ""})
    assert st == 400 and "not signed in [auth]" in doc["error"]["message"]


def test_search_does_not_take_the_job_slot(env, server, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "hang")
    TF._ready(env, server, tmp_path)
    st, job = server.req("POST", f"{P}/downloads", {"run_id": "ws1:r1", "profile": "configs"})
    assert st == 200 and not job["finished"]
    monkeypatch.setenv("FAKE_MF_MODE", "ok")
    st, doc = server.req("POST", f"{P}/search", {"query": ""})
    assert st == 200 and len(doc["runs"]) == 2
    server.req("POST", f"{P}/downloads/{job['id']}/cancel", {})


def test_sync_is_a_job_in_the_single_slot(env, server, tmp_path):
    mf = TF._ready(env, server, tmp_path)
    st, job = server.req("POST", f"{P}/sync", {})
    assert st == 200 and job["steps"] == ["sync"]
    job = TF._wait(server, job)
    assert job["state"] == "done" and "indexed 3 runs" in job["log"]
    assert MH.argv_log(mf)[-1]["argv"] == ["sync"]


def test_the_parser_finds_the_list_after_notes_and_never_trusts_the_shape():
    out = "note: x\n[\n" + json.dumps([{"ref": {"backend": "w", "run_id": "a"}, "summary_metrics": {"NDS": float("inf"), "mAP": 0.3}, "name": 7},
                                       {"ref": "w:a"}, 5, {"ref": {"backend": "", "run_id": "b"}, "status": ["x"]},
                                       {"ref": {"backend": "w", "run_id": "a"}}])[1:]
    runs = SR.parse(out)
    assert [r["run"] for r in runs] == ["w:a", "b"]                         # duplicates and bad refs dropped
    assert runs[0]["metric"] == {"name": "mAP", "value": 0.3} and runs[0]["name"] == "" and runs[1]["status"] == ""
    for bad in ("", "no list here", "[not json"):
        with pytest.raises(ValueError):
            SR.parse(bad)
    assert SR.argv_for(["mf"], "-x", 3) == ["mf", "search", "--limit", "3", "--json", "--", "-x"]
