"""Model Forensic bridge (decision 0010): discovery, run ids, manifest parsing, path containment, the download job against a fake ``mf``
program (success, failure, timeout, cancel, masked output, size cap) and the HTTP routes. MF itself is never run."""
from __future__ import annotations

import http.client
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from typing import Any

import helpers
import mf_bridge_helpers as MH
import pytest
from gtdebug_backend.server import App, make_server
from gtwb_integ_ref.mf_bridge import discovery as D
from gtwb_integ_ref.mf_bridge import runner as RN
from gtwb_integ_ref.mf_bridge import runs as R


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """tmp/gt_rw (the workspace) next to tmp/model_forensic_pipeline_v2 (the fake MF folder) with the fake program set as mf.command."""
    for k in (D.ENV_PATH, "MF_DATA_DIR", "FAKE_MF_MODE", "FAKE_MF_ARTIFACTS"):
        monkeypatch.delenv(k, raising=False)
    ws = tmp_path / "gt_rw"
    ws.mkdir()
    mf = MH.make_mf_folder(str(tmp_path))
    cmd = MH.make_fake_mf(mf)
    return {"ws": str(ws), "mf": mf, "cmd": cmd, "tmp": str(tmp_path)}


def _bridge(env, **kw) -> D.Bridge:
    return D.discover(D.Config(command=env["cmd"], **kw), env["ws"], {})


def _wait(job, seconds: float = 30.0):
    t = time.time()
    while not job.finished and time.time() - t < seconds:
        time.sleep(0.05)
    assert job.finished, job.public()
    return job.public()


# ------------------------------------------------------------------------------------------------ discovery


def test_discovery_precedence_setting_then_env_then_sibling(env, tmp_path):
    sib = env["mf"]
    other_env = MH.make_mf_folder(str(tmp_path / "e"), "from_env") if (tmp_path / "e").mkdir() is None else ""
    other_set = MH.make_mf_folder(str(tmp_path / "s"), "from_setting") if (tmp_path / "s").mkdir() is None else ""
    b = D.discover(D.Config(), env["ws"], {})
    assert b.found and b.path == os.path.abspath(sib) and b.source == "sibling folder" and b.version == "9.9.9"
    b = D.discover(D.Config(), env["ws"], {D.ENV_PATH: other_env})
    assert b.path == os.path.abspath(other_env) and b.source == "env GTDEBUG_MF_PATH"
    b = D.discover(D.Config(path=other_set), env["ws"], {D.ENV_PATH: other_env})
    assert b.path == os.path.abspath(other_set) and b.source == "setting"


def test_a_wrong_configured_path_is_reported_not_skipped(env, tmp_path):
    (tmp_path / "nothing").mkdir()
    b = D.discover(D.Config(path=str(tmp_path / "nothing")), env["ws"], {})     # the sibling exists but must not be used
    assert not b.found and not b.available and "not a Model Forensic folder" in b.reason
    b = D.discover(D.Config(), env["ws"], {D.ENV_PATH: str(tmp_path / "nothing")})
    assert not b.found and D.ENV_PATH in b.reason


def test_not_found_and_switched_off(env, tmp_path):
    lone = tmp_path / "lone" / "gt_rw"
    lone.mkdir(parents=True)
    b = D.discover(D.Config(), str(lone), {})
    assert not b.found and not b.available and not b.runnable and "model_forensic_pipeline_v2" in b.reason
    off = D.discover(D.Config(enabled=False, path=env["mf"]), env["ws"], {})
    assert not off.available and not off.found and "mf.enabled" in off.reason


def test_command_auto_detection_and_override(env, tmp_path, monkeypatch):
    monkeypatch.setattr(D.shutil, "which", lambda name: None)
    b = D.discover(D.Config(), env["ws"], {})
    assert b.found and not b.runnable and "no 'mf' program" in b.reason
    venv = os.path.join(env["mf"], ".venv", "bin")
    os.makedirs(venv)
    prog = os.path.join(venv, "mf")
    open(prog, "w").close()
    b = D.discover(D.Config(), env["ws"], {})
    assert b.runnable and b.argv == (prog,) and ".venv" in b.command_source
    monkeypatch.setattr(D.shutil, "which", lambda name: "/usr/bin/mf" if name == "mf" else None)
    os.remove(prog)
    assert D.discover(D.Config(), env["ws"], {}).argv == ("/usr/bin/mf",)
    b = D.discover(D.Config(command=json.dumps([sys.executable, "-c", "pass"])), env["ws"], {})
    assert b.runnable and b.argv == (sys.executable, "-c", "pass")
    b = D.discover(D.Config(command="definitely-not-a-program --x"), env["ws"], {})
    assert b.found and not b.runnable and "not found" in b.reason
    b = D.discover(D.Config(command="[1, 2]"), env["ws"], {})
    assert not b.runnable and "JSON list" in b.reason


def test_cache_dir_follows_what_mf_itself_would_use(env):
    mf = env["mf"]
    assert D.discover(D.Config(), env["ws"], {}).cache_dir == os.path.join(mf, ".mf", "artifacts")
    with open(os.path.join(mf, "model-forensic.yaml"), "w", encoding="utf-8") as fh:
        fh.write("data_dir: mydata   # comment\nread_only: true\n")
    assert D.discover(D.Config(), env["ws"], {}).cache_dir == os.path.join(mf, "mydata", "artifacts")
    assert D.discover(D.Config(), env["ws"], {"MF_DATA_DIR": "/mnt/d"}).cache_dir == os.path.join(os.path.abspath("/mnt/d"), "artifacts")
    os.makedirs(os.path.join(mf, "config"))
    with open(os.path.join(mf, "config", "storage.local.yaml"), "w", encoding="utf-8") as fh:
        fh.write("storage:\n  # artifacts_dir: /nope\n  artifacts_dir: \"bulk/arts\"\n")
    b = D.discover(D.Config(), env["ws"], {"MF_DATA_DIR": "/mnt/d"})
    assert b.cache_dir == os.path.join(mf, "bulk", "arts") and "storage.local.yaml" in b.cache_source
    b = D.discover(D.Config(cache_dir="rel/cache"), env["ws"], {})
    assert b.cache_dir == os.path.join(mf, "rel", "cache") and b.cache_source == "setting"


def test_cache_dir_matches_mf_settings_load_in_detail(env):
    mf = env["mf"]
    with open(os.path.join(mf, "model-forensic.yaml"), "w", encoding="utf-8") as fh:
        fh.write("data_dir: top_data\nbackends:\n  - kind: local\n    options:\n      data_dir: nested_ignored\nstorage:\n  other: 1\n  artifacts_dir: from_main\n")
    b = D.discover(D.Config(), env["ws"], {})
    assert b.cache_dir == os.path.join(mf, "from_main") and "model-forensic.yaml storage.artifacts_dir" in b.cache_source   # the nested data_dir is not top level
    with open(os.path.join(mf, "model-forensic.yaml"), "w", encoding="utf-8") as fh:
        fh.write("data_dir: top_data\nbackends:\n  - options:\n      data_dir: nested_ignored\n")
    assert D.discover(D.Config(), env["ws"], {}).cache_dir == os.path.join(mf, "top_data", "artifacts")
    other = os.path.join(env["tmp"], "other.yaml")
    with open(other, "w", encoding="utf-8") as fh:
        fh.write("data_dir: via_mf_config\n")
    assert D.discover(D.Config(), env["ws"], {"MF_CONFIG": other}).cache_dir == os.path.join(mf, "via_mf_config", "artifacts")
    home = os.path.join(env["tmp"], "home")
    assert D.discover(D.Config(), env["ws"], {"MF_HOME": home}).cache_dir == os.path.join(home, ".mf", "artifacts")
    os.makedirs(os.path.join(home, "config"))
    with open(os.path.join(home, "config", "storage.local.yaml"), "w", encoding="utf-8") as fh:
        fh.write("storage:\n  artifacts_dir: bulk\n")
    assert D.discover(D.Config(), env["ws"], {"MF_HOME": home}).cache_dir == os.path.join(home, "bulk")


def test_the_public_status_has_no_environment(env, monkeypatch):
    monkeypatch.setenv("FAKE_SECRET_TOKEN", "do-not-leak-this-value")
    doc = json.dumps(_bridge(env).public())
    assert "do-not-leak-this-value" not in doc and '"available": true' in doc
    tokened = D.discover(D.Config(command=json.dumps([sys.executable, "--token=abcdefgh12345678"])), env["ws"], {})
    assert "abcdefgh12345678" not in json.dumps(tokened.public()) and "[masked]" in json.dumps(tokened.public())


# ------------------------------------------------------------------------------------------------ run ids


@pytest.mark.parametrize("good", ["a", "sleepy_bread_4kz9", "ws-1:run.2_x", "A1" * 60])
def test_valid_run_ids(good):
    assert R.validate_run_id(good) == good


@pytest.mark.parametrize("bad", ["", "-rf", "--profile", "a b", "a;b", "$(id)", "../x", ".hidden", "a/b", "a\\b", "ws:", ":run", "a:b:c",
                                 "x\n", "a" * 129, "w" * 65 + ":r", None, 5, "run\0x", "é"])
def test_invalid_run_ids_are_refused(bad):
    with pytest.raises(ValueError):
        R.validate_run_id(bad)


# ------------------------------------------------------------------------------------------------ manifest and containment


def _put(root, run_dir: str, rel: str, data: bytes = b"x") -> str:
    p = os.path.join(root, "runs", "ws1", run_dir, *rel.split("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as fh:
        fh.write(data)
    return p


def _manifest(root, run_dir: str, entries: list[dict]) -> None:
    d = os.path.join(root, "runs", "ws1", run_dir)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, R.MANIFEST), "w", encoding="utf-8") as fh:
        json.dump({"run": f"ws1:{run_dir}", "updated_at": "2026-12-20T10:00:00+00:00", "files": entries}, fh)


def test_manifest_parsing_uses_rel_path_and_ignores_local_path(tmp_path):
    cache = str(tmp_path / "arts")
    ck = _put(cache, "r1", "stage_output/checkpoints/last.ckpt", b"CK")
    _put(cache, "r1", "stage_output/checkpoints/epoch=3.ckpt")
    c1 = _put(cache, "r1", "summaries/evaluate_torch_offline/composed_config.yaml")
    c2 = _put(cache, "r1", "summaries/train/composed_config.yaml")
    _manifest(cache, "r1", [
        {"rel_path": "stage_output/checkpoints/epoch=3.ckpt", "local_path": "/linux/abs/x"},
        {"rel_path": "stage_output/checkpoints/last.ckpt", "local_path": "/linux/abs/y"},
        {"rel_path": "summaries/evaluate_torch_offline/composed_config.yaml", "local_path": "/elsewhere/1"},
        {"rel_path": "summaries/train/composed_config.yaml", "local_path": "/elsewhere/2"},
        {"rel_path": "logs/std_log.txt", "local_path": "/elsewhere/3"},          # not a checkpoint or config
        {"rel_path": "stage_output/checkpoints/gone.ckpt"},                      # listed but missing on disk
        {"local_path": "/only/local/path/last.ckpt"},                            # no rel_path: never used
    ])
    got = R.resolve(cache, "ws1:r1")
    assert got["run"] == "ws1:r1" and got["checkpoint"]["path"] == os.path.realpath(ck) and got["checkpoint"]["size"] == 2
    assert [c["name"] for c in got["configs"]] == ["train", "evaluate_torch_offline"]
    assert [c["path"] for c in got["configs"]] == [os.path.realpath(c2), os.path.realpath(c1)]
    assert [f["rel_path"] for f in got["checkpoints"]] == ["stage_output/checkpoints/last.ckpt", "stage_output/checkpoints/epoch=3.ckpt"]
    # the config it was trained with: the top-level name only, the training before the evaluation
    assert got["config_name"] == ""
    pathlib.Path(c1).write_text("config_name: eval_config\n", encoding="utf-8")
    assert R.resolve(cache, "ws1:r1")["config_name"] == "eval_config"
    pathlib.Path(c2).write_text("data:\n  config_name: NOT_THIS\naugmentation_config_name: NOR_THIS\nconfig_name: gt_lightweight\nmodel: X\n", encoding="utf-8")
    assert R.resolve(cache, "ws1:r1")["config_name"] == "gt_lightweight"
    assert R.resolve(cache, "r1")["run"] == "ws1:r1"                             # no workspace prefix: found by run id


def test_paths_must_stay_inside_the_cache(tmp_path):
    cache = str(tmp_path / "arts")
    outside = tmp_path / "outside.ckpt"
    outside.write_bytes(b"secret")
    _put(cache, "r2", "ok/last.ckpt")
    _manifest(cache, "r2", [{"rel_path": "../../../../outside.ckpt"}, {"rel_path": str(outside)}, {"rel_path": "ok/../../../../../outside.ckpt"},
                            {"rel_path": "ok/last.ckpt"}])
    got = R.resolve(cache, "ws1:r2")
    assert [f["rel_path"] for f in got["checkpoints"]] == ["ok/last.ckpt"]
    _manifest(cache, "r3", [{"rel_path": "../../../../outside.ckpt"}, {"rel_path": str(outside)}])
    assert R.resolve(cache, "ws1:r3")["checkpoint"] is None


def test_a_symlink_out_of_the_cache_is_refused_and_a_stage_link_inside_is_followed(tmp_path):
    cache = str(tmp_path / "arts")
    stage = _put(cache, "stage_run", "stage_output/checkpoints/last.ckpt")
    run_dir = os.path.join(cache, "runs", "ws1", "pipe")
    os.makedirs(os.path.join(run_dir, "stages"))
    outside = tmp_path / "evil"
    outside.mkdir()
    (outside / "x.ckpt").write_bytes(b"1")
    try:
        os.symlink(os.path.dirname(os.path.dirname(os.path.dirname(stage))), os.path.join(run_dir, "stages", "train"), target_is_directory=True)
        os.symlink(str(outside), os.path.join(run_dir, "stages", "evil"), target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symlinks on this machine")
    _manifest(cache, "pipe", [{"rel_path": "stages/evil/x.ckpt"}, {"rel_path": "stages/train/stage_output/checkpoints/last.ckpt"}])
    got = R.resolve(cache, "ws1:pipe")
    assert [f["rel_path"] for f in got["checkpoints"]] == ["stages/train/stage_output/checkpoints/last.ckpt"]
    assert got["checkpoint"]["path"] == os.path.realpath(stage)


def test_resolve_errors_and_listing(tmp_path):
    cache = str(tmp_path / "arts")
    _put(cache, "a", "x/last.ckpt")
    _manifest(cache, "a", [{"rel_path": "x/last.ckpt"}])
    _manifest(cache, "empty", [])
    os.makedirs(os.path.join(cache, "runs", "ws2", "a"))
    with open(os.path.join(cache, "runs", "ws2", "a", R.MANIFEST), "w", encoding="utf-8") as fh:
        fh.write("{ not json")
    os.makedirs(os.path.join(cache, "runs", "ws1", "nomanifest"))
    with pytest.raises(R.NotDownloaded):
        R.resolve(cache, "ws1:nomanifest")
    with pytest.raises(R.NotDownloaded):
        R.resolve(cache, "missing")
    with pytest.raises(R.NotDownloaded):
        R.resolve(cache, "ws2:a")                                                # a broken manifest is "not downloaded", never a crash
    with pytest.raises(ValueError):
        R.resolve(cache, "../../etc")
    _manifest(cache, "a", [{"rel_path": "x/last.ckpt"}])
    assert [r["run"] for r in R.list_runs(cache)] == ["ws1:a", "ws1:empty"] or {r["run"] for r in R.list_runs(cache)} == {"ws1:a", "ws1:empty"}
    assert R.list_runs(str(tmp_path / "no_such_cache")) == []


def test_a_huge_manifest_is_ignored(tmp_path, monkeypatch):
    cache = str(tmp_path / "arts")
    _manifest(cache, "big", [{"rel_path": "x.ckpt"}])
    monkeypatch.setattr(R, "MAX_MANIFEST_BYTES", 10)
    with pytest.raises(R.NotDownloaded):
        R.resolve(cache, "ws1:big")


# ------------------------------------------------------------------------------------------------ the download job


def test_download_both_profiles_succeeds_and_resolves(env, monkeypatch):
    seen: list[dict] = []
    real = subprocess.Popen

    def spy(args, **kw):
        seen.append({"args": args, **kw})
        return real(args, **kw)

    monkeypatch.setattr(RN.subprocess, "Popen", spy)
    b = _bridge(env)
    job = RN.Runner().start(b, "ws1:run_a", "both")
    doc = _wait(job)
    assert doc["state"] == "done" and doc["exit_code"] == 0 and doc["error"] == "" and doc["step"] == 2
    assert doc["result"]["checkpoint"]["rel_path"] == "stage_output/checkpoints/last.ckpt"
    assert [c["name"] for c in doc["result"]["configs"]] == ["train", "evaluate_torch_offline"]
    assert os.path.isfile(doc["result"]["checkpoint"]["path"])
    log = MH.argv_log(env["mf"])
    assert [x["argv"] for x in log] == [["download", "ws1:run_a", "--profile", "checkpoint_only", "--yes"],
                                        ["download", "ws1:run_a", "--profile", "configs", "--yes"]]
    assert all(os.path.realpath(x["cwd"]) == os.path.realpath(env["mf"]) for x in log) and log[0]["bytecode"] == "1"
    for s in seen:                                                               # how the process is started
        assert isinstance(s["args"], list) and not s.get("shell") and s["cwd"] == b.path and s["stdin"] == subprocess.DEVNULL
    assert "0 files" not in "\n".join(doc["log"]) and any("run folder:" in x for x in doc["log"])


def test_a_run_id_without_workspace_is_found_through_the_run_folder(env):
    doc = _wait(RN.Runner().start(_bridge(env), "run_b", "checkpoint_only"))
    assert doc["state"] == "done" and doc["result"]["run"] == "ws1:run_b"


def test_mf_failure_is_reported_with_its_message(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "fail")
    doc = _wait(RN.Runner().start(_bridge(env), "run_c", "checkpoint_only"))
    assert doc["state"] == "failed" and doc["exit_code"] == 2 and "run not found in the workspace [not_found]" in doc["error"]


def test_files_that_failed_to_download_fail_the_job_although_mf_exits_zero(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "partial")
    doc = _wait(RN.Runner().start(_bridge(env), "run_d", "checkpoint_only"))
    assert doc["state"] == "failed" and doc["exit_code"] == 0 and "1 file(s) failed" in doc["error"]


def test_exit_zero_without_the_files_is_a_failure(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "noop")
    doc = _wait(RN.Runner().start(_bridge(env), "run_e", "checkpoint_only"))
    assert doc["state"] == "failed" and "no checkpoint" in doc["error"]
    doc = _wait(RN.Runner().start(_bridge(env), "ws1:run_e", "configs"))
    assert doc["state"] == "failed" and "no composed_config.yaml" in doc["error"]


def test_a_wrong_cache_dir_is_explained(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_ARTIFACTS", os.path.join(env["tmp"], "mf_own"))      # an MF whose own configuration puts the files elsewhere
    doc = _wait(RN.Runner().start(_bridge(env, cache_dir=os.path.join(env["tmp"], "elsewhere")), "run_g", "checkpoint_only"))
    assert doc["state"] == "failed" and "set mf.cache_dir" in doc["error"]


def test_timeout_stops_the_process(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "hang")
    t0 = time.time()
    job = RN.Runner().start(_bridge(env, timeout_s=2), "run_h", "checkpoint_only")
    doc = _wait(job, 60)
    assert doc["state"] == "timeout" and "time limit" in doc["error"] and time.time() - t0 < 40
    assert "starting" in doc["log"]


def test_cancel_stops_the_process_and_frees_the_slot(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "hang")
    runner = RN.Runner()
    job = runner.start(_bridge(env), "run_i", "checkpoint_only")
    with pytest.raises(RN.Busy):
        runner.start(_bridge(env), "run_j", "checkpoint_only")
    t = time.time()
    while job.public()["log_total"] == 0 and time.time() - t < 20:
        time.sleep(0.05)
    runner.cancel(job.id)
    assert _wait(job, 30)["state"] == "cancelled"
    monkeypatch.setenv("FAKE_MF_MODE", "ok")
    assert _wait(runner.start(_bridge(env), "run_j", "checkpoint_only"))["state"] == "done"


def test_start_validation(env):
    runner = RN.Runner()
    for bad in ("-x", "a b", "../x", ""):
        with pytest.raises(ValueError):
            runner.start(_bridge(env), bad, "both")
    with pytest.raises(ValueError, match="profile"):
        runner.start(_bridge(env), "ok_run", "fast_debug")                      # only the profiles of the bridge, never an arbitrary one
    with pytest.raises(ValueError):
        runner.start(D.discover(D.Config(), str(env["tmp"]) + "/nowhere/x", {}), "ok_run", "both")
    assert MH.argv_log(env["mf"]) == []                                          # nothing was started


def test_secrets_are_masked_in_the_log_and_the_environment_is_not_exposed(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "leak")
    monkeypatch.setenv("FAKE_SECRET_TOKEN", "tok-abcdef-0123456789")
    job = RN.Runner().start(_bridge(env), "run_k", "checkpoint_only")
    doc = _wait(job)
    text = json.dumps(doc)
    for secret in ("tok-abcdef-0123456789", "abcdefghijklmnop12345", "supersecretvalue1", "abcdef123456"):
        assert secret not in text, secret
    assert "[masked]" in text and doc["state"] == "done"


def test_the_log_is_capped_and_a_flood_does_not_block(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "flood")
    doc = _wait(RN.Runner().start(_bridge(env), "run_l", "checkpoint_only"), 90)
    assert doc["state"] == "done" and doc["log_truncated"] is True and doc["log_total"] > 30000
    assert len(doc["log"]) <= RN.TAIL_DEFAULT


def test_run_folder_line_with_a_parenthesis_in_the_path_and_masked_mf_error():
    job = RN.Job("r", "both", ("configs",), 60)
    job.add_line("run folder: /data/mf (copy)/.mf/artifacts/runs/ws/r   (paths below are relative to it)")
    assert job.run_folder == "/data/mf (copy)/.mf/artifacts/runs/ws/r"
    job.add_line("run folder: /plain/runs/ws/r")
    assert job.run_folder == "/plain/runs/ws/r"
    job.add_line("error [auth]: token=abcdef123456789 rejected for Bearer qwertyuiopasdfgh")
    assert "abcdef123456789" not in job.mf_error and "qwertyuiopasdfgh" not in job.mf_error and "[masked]" in job.mf_error


def test_a_secret_beyond_the_line_cut_is_masked_before_truncating_and_bytes_are_counted():
    job = RN.Job("r", "both", ("configs",), 60)
    job.add_line("x" * (RN.MAX_LINE - 4) + " token=SECRETSECRETSECRET")
    assert "SECRET" not in job.lines[-1] and len(job.lines[-1]) <= RN.MAX_LINE
    job2 = RN.Job("r", "both", ("configs",), 60)
    job2.add_line("é" * 100)
    assert job2.log_bytes == 201


def test_child_env_keeps_typer_tracebacks_plain():
    assert RN.child_env()["_TYPER_STANDARD_TRACEBACK"] == "1" and RN.child_env()["PYTHONDONTWRITEBYTECODE"] == "1"


def test_mask_unit():
    assert "[masked]" in RN.mask("Authorization: Bearer abcdefghij0123456789")
    assert RN.mask("x https://h/b?sv=1&sig=AbCdEf%2Bxyz&se=2 y") .count("AbCdEf") == 0
    assert RN.mask("PASSWORD=hunter2hunter2", []) == "PASSWORD=[masked]"
    assert RN.mask("plain line 42 files (1 already cached, 0 failed)", RN.secret_values({"MY_TOKEN": "x"})) == "plain line 42 files (1 already cached, 0 failed)"
    assert RN.mask("value s3cr3t-value-123 here", RN.secret_values({"MY_TOKEN": "s3cr3t-value-123", "HOME": "/home/aneesh/xxxx"})) == "value [masked] here"


# ------------------------------------------------------------------------------------------------ HTTP routes


class _Server:
    def __init__(self, tmp_path) -> None:
        runs = tmp_path / "runs"
        runs.mkdir(exist_ok=True)
        self.app = App(str(runs), str(tmp_path / "sessions"), os.path.join(helpers.WS, "frontend"))
        self.srv = make_server(self.app, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def req(self, method: str, path: str, body: Any = None, headers: dict | None = None) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = json.dumps(body) if body is not None else None
        c.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, json.loads(raw or b"null")

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def _use(monkeypatch, cfg: D.Config, workspace: str | None = None):
    monkeypatch.setattr(D, "load_config", lambda getter=None: cfg)
    if workspace is not None:
        real = D.discover
        monkeypatch.setattr(D, "discover", lambda c, ws, environ=None: real(c, workspace, {}))


def test_routes_report_not_found_without_mf(env, tmp_path, monkeypatch):
    lone = tmp_path / "lone" / "gt_rw"
    lone.mkdir(parents=True)
    _use(monkeypatch, D.Config(), str(lone))
    s = _Server(tmp_path)
    try:
        st, doc = s.req("GET", "/api/x/mf_bridge/status")
        assert st == 200 and doc["found"] is False and doc["available"] is False and "model_forensic_pipeline_v2" in doc["reason"]
        assert s.req("GET", "/api/x/mf_bridge/downloads") == (200, {"jobs": []})            # jobs stay listable and cancellable without MF
        assert s.req("GET", "/api/x/mf_bridge/downloads/mf-x")[0] == 404
        assert s.req("POST", "/api/x/mf_bridge/downloads/mf-x/cancel", {})[0] == 404
        for method, path in (("GET", "runs"), ("GET", "resolve?run=a")):
            st, body = s.req(method, f"/api/x/mf_bridge/{path}")
            assert st == 404 and body["error"]["code"] == "not_found" and "Model Forensic not found" in body["error"]["message"], path
        st, body = s.req("POST", "/api/x/mf_bridge/downloads", {"run_id": "abc", "profile": "both"})
        assert st == 404
    finally:
        s.close()


def test_the_full_flow_over_http(env, tmp_path, monkeypatch):
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    try:
        st, doc = s.req("GET", "/api/x/mf_bridge/status")
        assert st == 200 and doc["available"] and doc["runnable"] and doc["version"] == "9.9.9" and doc["source"] == "sibling folder"
        assert s.req("GET", "/api/x/mf_bridge/runs")[1]["runs"] == []
        st, body = s.req("POST", "/api/x/mf_bridge/downloads", {"run_id": "ws1:flow_1", "profile": "both"})
        assert st == 200 and body["state"] in ("queued", "running", "done") and body["steps"] == ["checkpoint_only", "configs"]
        t = time.time()
        while time.time() - t < 30:
            st, job = s.req("GET", f"/api/x/mf_bridge/downloads/{body['id']}?tail=5")
            if job["finished"]:
                break
            time.sleep(0.1)
        assert job["state"] == "done" and len(job["log"]) <= 5
        assert s.req("GET", "/api/x/mf_bridge/downloads")[1]["jobs"][0]["id"] == body["id"]
        runs = s.req("GET", "/api/x/mf_bridge/runs")[1]["runs"]
        assert [r["run"] for r in runs] == ["ws1:flow_1"] and runs[0]["checkpoint"] and len(runs[0]["configs"]) == 2
        st, res = s.req("GET", "/api/x/mf_bridge/resolve?run=ws1:flow_1")
        assert st == 200 and os.path.isfile(res["checkpoint"]["path"]) and all(os.path.isfile(c["path"]) for c in res["configs"])
        assert s.req("GET", "/api/x/mf_bridge/resolve?run=ws1:never")[0] == 404
        assert s.req("GET", "/api/x/mf_bridge/resolve?run=../../x")[0] == 400
        assert s.req("GET", "/api/x/mf_bridge/downloads/mf-nope")[0] == 404
        assert s.req("POST", "/api/x/mf_bridge/downloads/mf-nope/cancel", {})[0] == 404
    finally:
        s.close()


def test_post_validation_and_the_origin_guard(env, tmp_path, monkeypatch):
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    try:
        for bad in ({"run_id": "-rf", "profile": "both"}, {"run_id": "a b"}, {"run_id": "x", "profile": "fast_debug"}, {"profile": "both"}, {"run_id": ["x"]}):
            st, body = s.req("POST", "/api/x/mf_bridge/downloads", bad)
            assert st == 400 and body["error"]["code"] == "bad_request", bad
        st, body = s.req("POST", "/api/x/mf_bridge/downloads", {"run_id": "ok_run"}, {"Origin": "http://evil.example"})
        assert st == 403
        st, body = s.req("POST", "/api/x/mf_bridge/downloads", {"run_id": "ok_run"}, {"Sec-Fetch-Site": "cross-site"})
        assert st == 403
        assert MH.argv_log(env["mf"]) == []                                      # nothing was started by a refused or invalid request
        st, body = s.req("POST", "/api/x/mf_bridge/downloads", {"run_id": "ok_run"}, {"Origin": f"http://127.0.0.1:{s.port}"})
        assert st == 200
    finally:
        s.close()


def test_nothing_in_a_request_chooses_the_program(env, tmp_path, monkeypatch):
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    try:
        st, body = s.req("POST", "/api/x/mf_bridge/downloads", {"run_id": "ok_run2", "profile": "checkpoint_only", "command": "calc.exe", "argv": ["--evil"],
                                                               "cwd": "/", "path": "/tmp"})
        assert st == 200
        t = time.time()
        while time.time() - t < 30 and not s.req("GET", f"/api/x/mf_bridge/downloads/{body['id']}")[1]["finished"]:
            time.sleep(0.1)
        log = MH.argv_log(env["mf"])
        assert [x["argv"] for x in log] == [["download", "ok_run2", "--profile", "checkpoint_only", "--yes"]]
    finally:
        s.close()


# ------------------------------------------------------------------------------------------------ review fixes: launch gate, orphans, unavailable


def _post(s, body, headers=None):
    return s.req("POST", "/api/x/mf_bridge/downloads", body, headers)


def test_a_lan_bound_backend_refuses_to_start_a_download_and_starts_no_process(env, tmp_path, monkeypatch):
    monkeypatch.delenv("GTWB_ALLOW_LAUNCH", raising=False)
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    try:
        s.app.bind_host = "0.0.0.0"
        st, body = _post(s, {"run_id": "lan_run", "profile": "both"})
        assert st == 403 and "not loopback" in body["error"]["message"] and "GTWB_ALLOW_LAUNCH" in body["error"]["message"]
        assert MH.argv_log(env["mf"]) == [] and s.req("GET", "/api/x/mf_bridge/downloads")[1]["jobs"] == []
        assert s.req("GET", "/api/x/mf_bridge/status")[0] == 200                      # reading still works
        monkeypatch.setenv("GTWB_ALLOW_LAUNCH", "1")                                   # the owner's explicit opt-in
        assert _post(s, {"run_id": "lan_run2", "profile": "checkpoint_only"})[0] == 200
    finally:
        s.close()


def test_posts_must_be_json(env, tmp_path, monkeypatch):
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    try:
        def post(ctype):
            c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
            c.request("POST", "/api/x/mf_bridge/downloads", body='{"run_id": "json_run"}', headers={"Content-Type": ctype} if ctype else {})
            r = c.getresponse()
            r.read()
            c.close()
            return r.status

        for ctype in ("text/plain", "application/x-www-form-urlencoded", None):
            assert post(ctype) == 403, ctype
        assert MH.argv_log(env["mf"]) == []
        assert post("application/json; charset=utf-8") == 200
    finally:
        s.close()


def test_a_second_download_is_a_409_conflict(env, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "hang")
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    try:
        st, first = _post(s, {"run_id": "busy_1", "profile": "checkpoint_only"})
        assert st == 200
        st, body = _post(s, {"run_id": "busy_2"})
        assert st == 409 and body["error"]["code"] == "conflict"
        assert s.req("POST", f"/api/x/mf_bridge/downloads/{first['id']}/cancel", {})[0] == 200
    finally:
        s.close()


def test_job_get_and_cancel_work_when_mf_goes_away_and_the_job_is_cancelled(env, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "hang")
    state = {"cfg": D.Config(command=env["cmd"])}
    monkeypatch.setattr(D, "load_config", lambda getter=None: state["cfg"])
    real = D.discover
    monkeypatch.setattr(D, "discover", lambda c, ws, environ=None: real(c, env["ws"], {}))
    s = _Server(tmp_path)
    try:
        st, job = _post(s, {"run_id": "gone_1", "profile": "checkpoint_only"})
        assert st == 200
        t = time.time()
        while time.time() - t < 20 and s.req("GET", f"/api/x/mf_bridge/downloads/{job['id']}")[1]["log_total"] == 0:
            time.sleep(0.05)
        state["cfg"] = D.Config(enabled=False)                                        # the bridge is switched off while a job runs
        st, doc = s.req("GET", f"/api/x/mf_bridge/downloads/{job['id']}")
        assert st == 200 and doc["id"] == job["id"]                                   # still readable
        assert s.req("GET", "/api/x/mf_bridge/runs")[0] == 404
        t = time.time()
        while time.time() - t < 30 and not s.req("GET", f"/api/x/mf_bridge/downloads/{job['id']}")[1]["finished"]:
            time.sleep(0.1)
        assert s.req("GET", f"/api/x/mf_bridge/downloads/{job['id']}")[1]["state"] == "cancelled"
        assert s.req("POST", f"/api/x/mf_bridge/downloads/{job['id']}/cancel", {})[0] == 200   # cancel of a finished job is harmless
    finally:
        s.close()


def _pid_gone(pid: int, seconds: float = 20.0) -> bool:
    t = time.time()
    while time.time() - t < seconds:
        if not RN.pid_alive(pid):
            return True
        time.sleep(0.1)
    return False


def _child_pid(env) -> int:
    path = os.path.join(env["mf"], "child.pid")
    t = time.time()
    while not os.path.exists(path) and time.time() - t < 20:
        time.sleep(0.05)
    time.sleep(0.2)
    with open(path, encoding="utf-8") as fh:
        return int(fh.read())


def test_cancel_kills_the_grandchild_too(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "hangchild")
    runner = RN.Runner()
    job = runner.start(_bridge(env), "gc_1", "checkpoint_only")
    child = _child_pid(env)
    assert RN.pid_alive(child)
    runner.cancel(job.id)
    assert _wait(job, 30)["state"] == "cancelled"
    assert _pid_gone(child), "the grandchild survived the cancel"


def test_timeout_kills_the_grandchild_too(env, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "hangchild")
    job = RN.Runner().start(_bridge(env, timeout_s=2), "gc_2", "checkpoint_only")
    child = _child_pid(env)
    assert _wait(job, 60)["state"] == "timeout"
    assert _pid_gone(child), "the grandchild survived the time limit"


def test_shutdown_kills_the_running_download_and_its_children(env, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_MF_MODE", "hangchild")
    state = str(tmp_path / "state")
    runner = RN.Runner(state)
    job = runner.start(_bridge(env), "sd_1", "checkpoint_only")
    child = _child_pid(env)
    assert os.path.exists(os.path.join(state, RN.PID_FILE))
    runner.shutdown()
    assert _pid_gone(child) and _wait(job, 30)["finished"]
    assert not os.path.exists(os.path.join(state, RN.PID_FILE))


def test_the_extension_registers_a_shutdown_hook_and_keeps_its_pid_file_in_the_workspace(env, tmp_path, monkeypatch):
    import atexit

    from gtwb_integ_ref import mf_bridge_ext as X
    hooks = []
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: hooks.append(fn))
    s = _Server(tmp_path)
    try:
        r = X._runner(s.app)
        assert r.shutdown in hooks and r._pid_path() == os.path.join(s.app.workspace_root, "artifacts", "mf_bridge", RN.PID_FILE)
        pid_path = r._pid_path()
        assert pid_path is not None and not os.path.abspath(pid_path).startswith(os.path.abspath(env["mf"]))
    finally:
        s.close()


def test_a_download_left_by_a_killed_backend_is_reported_blocks_a_new_one_and_can_be_killed(env, tmp_path, monkeypatch):
    import json as _json
    state = str(tmp_path / "state")
    os.makedirs(state)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    try:
        with open(os.path.join(state, RN.PID_FILE), "w", encoding="utf-8") as fh:
            _json.dump({"pid": sleeper.pid, "run": "ws1:old_run", "job": "mf-old", "server_pid": 1, "started": time.time(), "identity": RN.process_identity(sleeper.pid)}, fh)
        runner = RN.Runner(state)
        found = runner.orphan()
        assert found is not None and found["pid"] == sleeper.pid and found["run"] == "ws1:old_run"
        with pytest.raises(RN.Busy, match="earlier backend"):
            runner.start(_bridge(env), "new_run", "checkpoint_only")
        assert MH.argv_log(env["mf"]) == []
        assert runner.kill_orphan()["killed"]["pid"] == sleeper.pid
        sleeper.wait(timeout=20)
        assert runner.orphan() is None and not os.path.exists(os.path.join(state, RN.PID_FILE))
        with pytest.raises(LookupError):
            runner.kill_orphan()
        assert _wait(runner.start(_bridge(env), "new_run", "checkpoint_only"))["state"] == "done"      # free again
    finally:
        if sleeper.poll() is None:
            sleeper.kill()


def test_a_stale_pid_file_is_removed(tmp_path):
    state = str(tmp_path / "state")
    os.makedirs(state)
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait()
    with open(os.path.join(state, RN.PID_FILE), "w", encoding="utf-8") as fh:
        json.dump({"pid": done.pid, "run": "r", "server_pid": 1}, fh)
    assert RN.Runner(state).orphan() is None and not os.path.exists(os.path.join(state, RN.PID_FILE))
    with open(os.path.join(state, RN.PID_FILE), "w", encoding="utf-8") as fh:
        fh.write("not json")
    assert RN.Runner(state).orphan() is None


def test_the_orphan_routes(env, tmp_path, monkeypatch):
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    try:
        state = os.path.join(s.app.workspace_root, "artifacts", "mf_bridge")
        os.makedirs(state, exist_ok=True)
        pidfile = os.path.join(state, RN.PID_FILE)
        with open(pidfile, "w", encoding="utf-8") as fh:
            json.dump({"pid": sleeper.pid, "run": "ws1:old", "server_pid": 1, "started": time.time(), "identity": RN.process_identity(sleeper.pid)}, fh)
        assert s.req("GET", "/api/x/mf_bridge/status")[1]["orphan"]["pid"] == sleeper.pid
        st, body = _post(s, {"run_id": "blocked"})
        assert st == 409 and "earlier backend" in body["error"]["message"]
        st, body = s.req("POST", "/api/x/mf_bridge/downloads/kill_orphan", {})
        assert st == 200 and body["killed"]["pid"] == sleeper.pid
        sleeper.wait(timeout=20)
        assert s.req("GET", "/api/x/mf_bridge/status")[1]["orphan"] is None
        assert s.req("POST", "/api/x/mf_bridge/downloads/kill_orphan", {})[0] == 404
        assert s.req("POST", "/api/x/mf_bridge/downloads/kill_orphan", {}, {"Origin": "http://evil.example"})[0] == 403
    finally:
        if sleeper.poll() is None:
            sleeper.kill()
        if os.path.exists(pidfile):
            os.remove(pidfile)
        s.close()


def test_process_identity_is_stable_and_differs_between_processes():
    me = RN.process_identity(os.getpid())
    assert me and me == RN.process_identity(os.getpid())
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert RN.process_identity(other.pid) not in (None, me)
    finally:
        other.kill()
        other.wait()
    assert RN.process_identity(0) is None and RN.process_identity(-5) is None


def _pidfile(tmp_path, **rec):
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    (state / RN.PID_FILE).write_text(json.dumps({"server_pid": 1, "started": time.time(), "run": "ws1:r", **rec}), encoding="utf-8")
    return RN.Runner(str(state)), state / RN.PID_FILE


def test_a_reused_pid_of_an_unrelated_live_process_is_not_ours_and_is_never_killed(tmp_path):
    victim = os.getppid() or os.getpid()                    # a live process that is not a download (the test runner's parent / the test itself)
    runner, pidfile = _pidfile(tmp_path, pid=victim, identity="proc:1")      # recorded start time differs: the pid was reused
    assert RN.pid_alive(victim)
    assert runner.orphan() is None and not pidfile.exists() and runner.unverified is None
    runner, pidfile = _pidfile(tmp_path, pid=victim, identity="proc:1")
    with pytest.raises(LookupError):
        runner.kill_orphan()
    assert RN.pid_alive(victim)


def test_a_live_pid_without_a_verifiable_identity_neither_blocks_nor_is_killed(tmp_path, env):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        runner, pidfile = _pidfile(tmp_path, pid=sleeper.pid)               # an old pid file: no identity recorded
        assert runner.orphan() is None and not pidfile.exists()
        assert runner.unverified == {"pid": sleeper.pid, "run": "ws1:r", "kind": "download"}
        with pytest.raises(LookupError):
            runner.kill_orphan()
        assert sleeper.poll() is None
        assert _wait(runner.start(_bridge(env), "free_run", "checkpoint_only"))["state"] == "done"      # not blocked
    finally:
        sleeper.kill()
        sleeper.wait()
    assert runner.unverified is None                                       # gone now


def test_the_kill_orphan_route_is_404_for_a_reused_pid(env, tmp_path, monkeypatch):
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    try:
        state = os.path.join(s.app.workspace_root, "artifacts", "mf_bridge")
        os.makedirs(state, exist_ok=True)
        with open(os.path.join(state, RN.PID_FILE), "w", encoding="utf-8") as fh:
            json.dump({"pid": os.getpid(), "run": "ws1:x", "server_pid": 1, "identity": "proc:1"}, fh)
        assert s.req("GET", "/api/x/mf_bridge/status")[1]["orphan"] is None
        assert s.req("POST", "/api/x/mf_bridge/downloads/kill_orphan", {})[0] == 404
    finally:
        s.close()


def test_every_post_needs_the_launch_gate_on_a_lan_bind(env, tmp_path, monkeypatch):
    monkeypatch.delenv("GTWB_ALLOW_LAUNCH", raising=False)
    monkeypatch.setenv("FAKE_MF_MODE", "hang")
    _use(monkeypatch, D.Config(command=env["cmd"]), env["ws"])
    s = _Server(tmp_path)
    try:
        st, job = _post(s, {"run_id": "gate_1", "profile": "checkpoint_only"})
        assert st == 200
        s.app.bind_host = "0.0.0.0"
        for path in (f"downloads/{job['id']}/cancel", "downloads/kill_orphan", "downloads"):
            st, body = s.req("POST", f"/api/x/mf_bridge/{path}", {"run_id": "x"})
            assert st == 403 and "GTWB_ALLOW_LAUNCH" in body["error"]["message"], path
        assert s.req("GET", f"/api/x/mf_bridge/downloads/{job['id']}")[1]["state"] == "running"       # nothing was cancelled
        s.app.bind_host = "127.0.0.1"
        assert s.req("POST", f"/api/x/mf_bridge/downloads/{job['id']}/cancel", {})[0] == 200
    finally:
        s.close()


def test_the_server_turns_sigterm_into_a_normal_exit():
    with open(os.path.join(os.path.dirname(MH.__file__), "..", "..", "backend", "gtdebug_backend", "server.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "signal.signal(signal.SIGTERM" in src and "sys.exit(0)" in src


def test_status_rows_name_the_repo_file_for_read_only_settings(tmp_path):
    import gtdebug_backend.settings.registry as REG
    r = REG.SettingsRegistry(str(tmp_path), env={}, user_file=str(tmp_path / "u.toml"))
    row = r.schema()["mf.command"].public()
    assert row["readonly"] is True and row["repo"] == {"file": "config/mf.local.toml", "path": "command"}
