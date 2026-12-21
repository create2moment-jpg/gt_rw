"""Checkpoint listing of a downloaded run (every epoch, last.ckpt first, containment, cap, pipeline stage folders under the run's name) and the
"What will it fetch?" plan job (``mf download RUN --profile P --plan``, same confirmation gate). Temp dirs and the fake ``mf`` only."""
from __future__ import annotations

import json
import os
import time

import mf_bridge_helpers as MH
import pytest
import test_mf_bridge_setup as T
from gtdebug_backend.integ_ref.mf_bridge import runner as RN
from gtdebug_backend.integ_ref.mf_bridge import runs as R
from gtdebug_backend.integ_ref.mf_bridge import setup as S

P = T.P
env = T.env
server = T.server


def _manifest(run_dir, rels, extra=None):
    os.makedirs(run_dir, exist_ok=True)
    files = []
    for rel in rels:
        full = os.path.join(run_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as fh:
            fh.write(b"CKPT" * 4)
        files.append({"rel_path": rel, "local_path": "/elsewhere/" + rel})
    files += extra or []
    with open(os.path.join(run_dir, R.MANIFEST), "w", encoding="utf-8") as fh:
        json.dump({"run": "x", "updated_at": "2026-12-20T10:00:00+00:00", "files": files}, fh)


CK = "stages/train/stage_output/checkpoints/"


# ------------------------------------------------------------------------------------------------ parsing and order
def test_epoch_and_step_are_parsed_from_the_name_and_the_stage_from_the_path():
    assert R.parse_ckpt_name(CK + "epoch=3-step=1200.ckpt") == {"name": "epoch=3-step=1200.ckpt", "epoch": 3, "step": 1200, "stage": "train"}
    assert R.parse_ckpt_name("stage_output/checkpoints/last.ckpt") == {"name": "last.ckpt", "epoch": None, "step": None, "stage": ""}
    assert R.parse_ckpt_name("stages\\eval\\x\\epoch=12-step=7-v1.ckpt")["step"] == 7
    assert R.parse_ckpt_name("a/best.ckpt")["epoch"] is None


def test_last_ckpt_first_then_the_highest_step_and_it_is_the_default(tmp_path):
    cache = tmp_path / "art"
    rels = [CK + "epoch=0-step=100.ckpt", CK + "epoch=2-step=300.ckpt", CK + "last.ckpt", CK + "epoch=1-step=200.ckpt", CK + "other.ckpt"]
    _manifest(str(cache / "runs" / "ws" / "r1"), rels)
    doc = R.resolve(str(cache), "ws:r1")
    assert [c["name"] for c in doc["checkpoints"]] == ["last.ckpt", "epoch=2-step=300.ckpt", "epoch=1-step=200.ckpt", "epoch=0-step=100.ckpt", "other.ckpt"]
    assert doc["checkpoint"]["name"] == "last.ckpt" and doc["checkpoints_total"] == 5
    c = doc["checkpoints"][1]
    assert (c["epoch"], c["step"], c["stage"], c["size"]) == (2, 300, "train", 16) and c["mtime"] > 0 and os.path.isfile(c["path"])


def test_without_last_ckpt_the_highest_step_is_the_default(tmp_path):
    cache = tmp_path / "art"
    _manifest(str(cache / "runs" / "ws" / "r1"), [CK + "epoch=0-step=100.ckpt", CK + "epoch=9-step=900.ckpt", CK + "epoch=4-step=400.ckpt"])
    assert R.resolve(str(cache), "ws:r1")["checkpoint"]["step"] == 900


# ------------------------------------------------------------------------------------------------ containment, cap
def test_a_checkpoint_outside_the_download_folder_is_never_listed(tmp_path):
    cache = tmp_path / "art"
    outside = tmp_path / "secret.ckpt"
    outside.write_bytes(b"x")
    run = cache / "runs" / "ws" / "r1"
    _manifest(str(run), [CK + "last.ckpt"], extra=[{"rel_path": "../../../../secret.ckpt"}, {"rel_path": str(outside)}, {"rel_path": "a\0b.ckpt"}])
    doc = R.resolve(str(cache), "ws:r1")
    assert [c["name"] for c in doc["checkpoints"]] == ["last.ckpt"]


def test_a_symlink_out_of_the_cache_is_not_listed(tmp_path):
    cache = tmp_path / "art"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.ckpt").write_bytes(b"x")
    run = cache / "runs" / "ws" / "r1"
    _manifest(str(run), [CK + "last.ckpt"])
    try:
        os.symlink(outside, run / "stages" / "evil", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this process cannot create symlinks")
    with open(run / R.MANIFEST, encoding="utf-8") as fh:
        doc = json.load(fh)
    doc["files"].append({"rel_path": "stages/evil/x.ckpt"})
    with open(run / R.MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    assert [c["name"] for c in R.resolve(str(cache), "ws:r1")["checkpoints"]] == ["last.ckpt"]


def test_the_list_is_capped_and_says_how_many_there_are(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "MAX_CKPTS", 5)
    cache = tmp_path / "art"
    _manifest(str(cache / "runs" / "ws" / "r1"), [CK + f"epoch={i}-step={i * 10}.ckpt" for i in range(12)])
    doc = R.resolve(str(cache), "ws:r1")
    assert len(doc["checkpoints"]) == 5 and doc["checkpoints_total"] == 12
    assert [c["step"] for c in doc["checkpoints"]] == [110, 100, 90, 80, 70]


def test_the_scan_stops_at_its_time_budget(tmp_path, monkeypatch):
    cache = tmp_path / "art"
    for i in range(4):
        _manifest(str(cache / "runs" / "ws" / f"r{i}"), [CK + "last.ckpt"])
    monkeypatch.setattr(R, "SCAN_BUDGET_S", -1.0)
    assert R.list_runs(str(cache)) == []                              # out of time before the first run: nothing, not a hang
    monkeypatch.setattr(R, "SCAN_BUDGET_S", 5.0)
    assert len(R.list_runs(str(cache))) == 4


# ------------------------------------------------------------------------------------------------ uuid folders under the run's name
def test_a_pipeline_runs_stage_folder_is_shown_under_the_run_name_with_the_uuid_as_detail(tmp_path):
    cache = tmp_path / "art"
    uuid = "8d3b3a73-1111-2222-3333-444444444444"
    stage_dir = cache / "runs" / "viper" / uuid
    _manifest(str(stage_dir), ["stage_output/checkpoints/last.ckpt", "stage_output/checkpoints/epoch=1-step=10.ckpt"])        # the stage's own manifest
    named = cache / "runs" / "viper" / "funny_parrot_1"
    _manifest(str(named), ["summaries/train/composed_config.yaml"])
    (named / "stages").mkdir()
    try:
        os.symlink(os.path.relpath(stage_dir, named / "stages"), named / "stages" / "train", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this process cannot create symlinks")
    with open(named / R.MANIFEST, encoding="utf-8") as fh:
        doc = json.load(fh)
    doc["files"] += [{"rel_path": "stages/train/stage_output/checkpoints/last.ckpt"}, {"rel_path": "stages/train/stage_output/checkpoints/epoch=1-step=10.ckpt"}]
    with open(named / R.MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    rows = R.list_runs(str(cache))
    assert [r["run"] for r in rows] == ["viper:funny_parrot_1"]                    # the uuid folder is not a second run
    r = rows[0]
    assert r["stages"] == [{"stage": "train", "folder": uuid, "backend": "viper"}]
    assert [c["name"] for c in r["checkpoints"]] == ["last.ckpt", "epoch=1-step=10.ckpt"] and r["checkpoints"][0]["stage"] == "train"
    # shown as Model Forensic's download prints it: under the run's name, not the uuid folder (the resolved path stays for the actions)
    assert r["checkpoints"][0]["run_path"] == os.path.normpath(named / "stages/train/stage_output/checkpoints/last.ckpt")
    assert uuid in r["checkpoints"][0]["path"] and r["configs"][0]["run_path"] == os.path.normpath(named / "summaries/train/composed_config.yaml")
    # without the run that links to it, the uuid folder is listed on its own
    import shutil
    shutil.rmtree(named)
    assert [x["run"] for x in R.list_runs(str(cache))] == [f"viper:{uuid}"]


# ------------------------------------------------------------------------------------------------ the plan job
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


def test_plan_is_409_until_the_program_is_confirmed_and_never_starts_it(env, server, tmp_path):
    mf = _ready(env, server, tmp_path, confirm=False)
    st, doc = server.req("POST", f"{P}/plan", {"run_id": "ws1:r", "profile": "checkpoint_only"})
    assert st == 409 and "confirm the program first" in doc["error"]["message"]
    assert MH.argv_log(mf) == []


def test_plan_runs_only_the_plan_argv_and_returns_files_and_bytes_per_profile(env, server, tmp_path):
    mf = _ready(env, server, tmp_path)
    st, job = server.req("POST", f"{P}/plan", {"run_id": "ws1:r", "profile": "both"})
    assert st == 200 and job["steps"] == ["plan"]
    job = _wait(server, job)
    assert job["state"] == "done"
    plan = {p["profile"]: p for p in job["result"]["plan"]}
    assert plan["checkpoint_only"] == {"profile": "checkpoint_only", "files": 21, "bytes": 2012300000, "unknown_size": 0, "cached": 3}
    assert plan["configs"]["unknown_size"] == 1
    argv = MH.argv_log(mf)[-1]["argv"]
    assert argv == ["download", "ws1:r", "--profile", "checkpoint_only", "--plan"] and "--yes" not in argv
    assert not os.path.exists(os.path.join(mf, ".mf"))                     # nothing downloaded


def test_plan_rejects_a_bad_run_id_and_profile_and_shares_the_single_slot(env, server, tmp_path):
    _ready(env, server, tmp_path)
    assert server.req("POST", f"{P}/plan", {"run_id": "--help", "profile": "both"})[0] == 400
    assert server.req("POST", f"{P}/plan", {"run_id": "ws1:r", "profile": "everything"})[0] == 400
    r = RN.Runner()
    assert RN.parse_plan(["  checkpoint_only   21 files   2012.3 MB  cached 3", "noise"])[0]["files"] == 21
    assert r.snapshot() == []


def test_a_failing_plan_is_a_failed_job_with_its_log(env, server, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_MODE", "badplan")
    _ready(env, server, tmp_path)
    job = _wait(server, server.req("POST", f"{P}/plan", {"run_id": "ws1:r", "profile": "configs"})[1])
    assert job["state"] == "failed" and job["exit_code"] == 1


def test_a_download_lists_every_epoch_with_last_ckpt_as_default(env, server, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MF_EPOCHS", "3")
    _ready(env, server, tmp_path)
    job = _wait(server, server.req("POST", f"{P}/downloads", {"run_id": "ws1:funny", "profile": "checkpoint_only"})[1])
    assert job["state"] == "done", job
    st, doc = server.req("GET", f"{P}/runs")
    run = next(r for r in doc["runs"] if r["run"] == "ws1:funny")
    assert [c["name"] for c in run["checkpoints"]][:2] == ["last.ckpt", "epoch=2-step=300.ckpt"] and run["checkpoints_total"] == 4
    st, doc = server.req("GET", f"{P}/resolve?run=ws1%3Afunny")
    assert st == 200 and doc["checkpoint"]["name"] == "last.ckpt" and len(doc["checkpoints"]) == 4


# ------------------------------------------------------------------------------------------------ review fixes
def _spy_paths(monkeypatch):
    """Record every path a pathlib call touches (resolve, is_file, is_dir, stat, exists, iterdir) and os.readlink/os.stat."""
    import pathlib
    seen: list[str] = []
    for name in ("resolve", "is_file", "is_dir", "stat", "exists", "iterdir", "lstat"):
        real = getattr(pathlib.Path, name)

        def make(real=real):
            def inner(self, *a, **k):
                seen.append(str(self))
                return real(self, *a, **k)
            return inner
        monkeypatch.setattr(pathlib.Path, name, make())
    return seen


def test_a_network_rel_path_in_a_manifest_never_reaches_the_filesystem(tmp_path, monkeypatch):
    cache = tmp_path / "art"
    bad = ["\\\\host\\share\\x.ckpt", "//host/share/x.ckpt", "\\??\\UNC\\host\\share\\x.ckpt", "C:\\x.ckpt", "C:x.ckpt", "/abs/x.ckpt", "\\rooted\\x.ckpt"]
    _manifest(str(cache / "runs" / "ws" / "r1"), [CK + "last.ckpt"], extra=[{"rel_path": b} for b in bad])
    seen = _spy_paths(monkeypatch)
    doc = R.resolve(str(cache), "ws:r1")
    assert [c["name"] for c in doc["checkpoints"]] == ["last.ckpt"]
    assert not [x for x in seen if "host" in x or x.replace("/", "\\").startswith("\\\\")], seen
    assert R.list_runs(str(cache))[0]["checkpoints_total"] == 1


def test_a_stage_link_to_a_network_path_is_skipped_before_it_is_resolved(tmp_path, monkeypatch):
    cache = tmp_path / "art"
    run = cache / "runs" / "ws" / "r1"
    _manifest(str(run), [CK + "last.ckpt"])
    (run / "stages" / "net").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(R.os, "readlink", lambda p: "\\\\host\\share\\stage" if str(p).endswith("net") else (_ for _ in ()).throw(OSError("no link")))
    seen = _spy_paths(monkeypatch)
    out = R.stages_of(run, cache / "runs")
    assert all(s["stage"] != "net" for s in out)
    resolved = [x for x in seen if x.endswith("net")]
    assert resolved == []                                                # no resolve / is_dir / stat on the link


def _pipeline(cache, uuid_dir_ckpts, link=True):
    """Run ``named`` whose stage link points to ``cache/runs/viper/<uuid>`` (which holds the files); returns (named, stage_dir)."""
    uuid = "8d3b3a73-1111-2222-3333-444444444444"
    stage_dir = cache / "runs" / "viper" / uuid
    _manifest(str(stage_dir), uuid_dir_ckpts)
    named = cache / "runs" / "viper" / "funny_parrot_1"
    _manifest(str(named), [])
    (named / "stages").mkdir()
    if link:
        try:
            os.symlink(os.path.relpath(stage_dir, named / "stages"), named / "stages" / "train", target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("this process cannot create symlinks")
    return named, stage_dir


def test_a_stray_stage_link_does_not_hide_an_unrelated_run(tmp_path):
    cache = tmp_path / "art"
    named, _ = _pipeline(cache, ["stage_output/checkpoints/last.ckpt"])
    # the named run has its own checkpoint (not through the link) and a link to the other folder: the other run is not folded away
    _manifest(str(named), ["own/checkpoints/last.ckpt"])
    runs = {r["run"] for r in R.list_runs(str(cache))}
    assert runs == {"viper:funny_parrot_1", "viper:8d3b3a73-1111-2222-3333-444444444444"}


def test_the_listing_says_when_it_was_cut_and_the_run_limit_stops_the_outer_loops(tmp_path, monkeypatch):
    cache = tmp_path / "art"
    for b in ("a", "b", "c"):
        for i in range(3):
            _manifest(str(cache / "runs" / b / f"r{i}"), [CK + "last.ckpt"])
    assert R.list_runs_doc(str(cache))["truncated"] is False
    monkeypatch.setattr(R, "MAX_RUNS", 4)
    calls = []
    real = R.files_of
    monkeypatch.setattr(R, "files_of", lambda *a, **k: (calls.append(a[0]), real(*a, **k))[1])
    doc = R.list_runs_doc(str(cache))
    assert doc["truncated"] is True and len(doc["runs"]) == 4 and len(calls) == 4      # nothing is scanned after the limit, in any workspace
    monkeypatch.setattr(R, "MAX_RUNS", 300)
    monkeypatch.setattr(R, "SCAN_BUDGET_S", -1.0)
    assert R.list_runs_doc(str(cache)) == {"runs": [], "truncated": True}


def test_resolve_passes_a_deadline_to_the_scan(tmp_path, monkeypatch):
    cache = tmp_path / "art"
    _manifest(str(cache / "runs" / "ws" / "r1"), [CK + "last.ckpt"])
    seen = []
    real = R.files_of
    monkeypatch.setattr(R, "files_of", lambda d, r, deadline=None: (seen.append(deadline), real(d, r, deadline))[1])
    R.resolve(str(cache), "ws:r1")
    assert seen and seen[0] is not None
    monkeypatch.setattr(R, "SCAN_BUDGET_S", -1.0)
    assert R.resolve(str(cache), "ws:r1")["truncated"] is True


# MF's own line (cli/runs.py: f"  {name:<16} {files:>5} files  {MB:>10.1f} MB{unk}  cached {cached}"), built here with the same format spec
def _mf_plan_line(name, files, nbytes, unknown, cached):
    unk = f" (+{unknown} unknown size)" if unknown else ""
    return f"  {name:<16} {files:>5} files  {nbytes / 1e6:>10.1f} MB{unk}  cached {cached}"


def test_the_plan_parser_reads_exactly_the_line_mf_prints():
    lines = [_mf_plan_line("checkpoint_only", 21, 2012.3e6, 0, 3), _mf_plan_line("configs", 2, 0.1e6, 1, 0), _mf_plan_line("fast_debug", 12345, 123456.7e6, 0, 0)]
    assert lines[0] == "  checkpoint_only     21 files      2012.3 MB  cached 3"
    rows = RN.parse_plan(lines)
    assert [(r["profile"], r["files"], r["unknown_size"], r["cached"]) for r in rows] == [("checkpoint_only", 21, 0, 3), ("configs", 2, 1, 0), ("fast_debug", 12345, 0, 0)]
    assert rows[0]["bytes"] == 2012300000 and rows[2]["bytes"] == 123456700000


def test_a_plan_for_both_profiles_shows_both_rows(env, server, tmp_path):
    _ready(env, server, tmp_path)
    job = _wait(server, server.req("POST", f"{P}/plan", {"run_id": "ws1:r", "profile": "both"})[1])
    assert {p["profile"] for p in job["result"]["plan"]} >= {"checkpoint_only", "configs"}
    assert job["profile"] == "both"


def test_non_text_run_id_or_profile_is_a_400(env, server, tmp_path):
    _ready(env, server, tmp_path)
    for route in ("plan", "downloads"):
        for body in ({"run_id": 5, "profile": "both"}, {"run_id": "ws1:r", "profile": ["both"]}, {"run_id": None}, {"run_id": ["a"], "profile": {}}):
            st, doc = server.req("POST", f"{P}/{route}", body)
            assert st == 400, (route, body, st, doc)


def test_an_orphaned_plan_is_reported_as_a_plan(tmp_path):
    import subprocess
    sleeper = subprocess.Popen([os.sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        r1 = RN.Runner(state_dir=str(tmp_path))
        job = RN.Job("ws1:r", "both", (RN.PLAN_STEP,), 60)
        r1._write_pid(job, sleeper.pid)
        r2 = RN.Runner(state_dir=str(tmp_path))
        o = r2.orphan()
        assert o is not None and o["kind"] == "plan"
        assert RN.orphan_text(o).startswith("a plan of 'ws1:r'")
        dl = RN.Job("ws1:r", "both", ("checkpoint_only",), 60)
        r1._write_pid(dl, sleeper.pid)
        again = r2.orphan()
        assert again is not None and RN.orphan_text(again).startswith("a download of")
    finally:
        sleeper.kill()
        sleeper.wait()
