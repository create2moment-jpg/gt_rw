"""Export of a downloaded checkpoint to the owner's checkpoint folder as ``<run name>_<file>``: names, hard link / copy, no overwrite, symlinks,
containment, Setup validation and the route flow; plus the listing of the layout ``<run>/<stage>/...``. Temp dirs and the fake ``mf`` only."""
from __future__ import annotations

import json
import os
import time

import mf_bridge_helpers as MH
import pytest
import test_mf_bridge_setup as T
from gtdebug_backend.integ_ref.mf_bridge import export as X
from gtdebug_backend.integ_ref.mf_bridge import runs as R
from gtdebug_backend.integ_ref.mf_bridge import setup as S

P = T.P
env = T.env
server = T.server


# ------------------------------------------------------------------------------------------------ names
def test_the_export_name_is_run_name_underscore_file_with_only_safe_characters():
    assert X.export_name("keen_chaconia_19q243r203", "stage_output/checkpoints/last.ckpt") == "keen_chaconia_19q243r203_last.ckpt"
    assert X.export_name("keen_chaconia_19q243r203", "x/last.ckpt", "train") == "keen_chaconia_19q243r203_last.ckpt"          # train adds nothing
    assert X.export_name("run", "last.ckpt", "evaluate") == "run_evaluate_last.ckpt"
    assert X.export_name("my run/../x", "epoch=3-step=1200.ckpt") == "my_run_.._x_epoch_3-step_1200.ckpt"
    assert X.export_name("..", ".hidden") == "x_hidden" or not X.export_name("..", ".hidden").startswith(".")
    assert "/" not in X.export_name("a\\b", "c\\d.ckpt") and "\\" not in X.export_name("a\\b", "c\\d.ckpt")
    long = X.export_name("r" * 400, "last.ckpt")
    assert len(long) <= X.MAX_NAME and long.endswith(".ckpt")
    assert X.safe_part("ünï cödé") == "n_c_d"
    assert X.export_name("run", "last.ckpt", "train", with_stage=True) == "run_train_last.ckpt"                   # several files of that name: the stage stays
    assert X.export_name("run", "last.ckpt", "", with_stage=True) == "run_last.ckpt"
    assert X.export_name("run", "notes.", "") == "run_notes" and X.export_name("run", "a. ") == "run_a"
    assert not X.export_name("run", "a. . ").endswith((".", " "))
    with pytest.raises(ValueError):
        X.place("x", "y", "name.")


# ------------------------------------------------------------------------------------------------ placing
def _rb(path):
    with open(path, "rb") as fh:
        return fh.read()


def _src(tmp_path, data=b"CKPT" * 100):
    p = tmp_path / "cache" / "last.ckpt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return str(p)


def _dest(tmp_path):
    d = tmp_path / "ckpts"
    d.mkdir(exist_ok=True)
    return str(d)


@pytest.fixture(autouse=True)
def _copy_unless_linking(request, monkeypatch):
    """The copy path is tested everywhere except in the test_link_* tests: those exercise the default link."""
    if not request.node.name.startswith("test_link_"):
        monkeypatch.setattr(X, "_symlink", lambda *a, **k: None)


def _can_symlink(tmp_path) -> bool:
    try:
        os.symlink(str(tmp_path), str(tmp_path / "probe_link"))
        os.remove(str(tmp_path / "probe_link"))
        return True
    except (OSError, NotImplementedError):
        return False


def test_link_placing_makes_a_symlink_to_the_cached_file_and_again_is_same(tmp_path):
    if not _can_symlink(tmp_path):
        pytest.skip("no symlinks here")
    src, dest = _src(tmp_path), _dest(tmp_path)
    res = X.place(src, dest, "run_last.ckpt")
    assert res["state"] == "placed" and res["how"] == "link"
    assert os.path.islink(res["target"]) and os.path.realpath(res["target"]) == os.path.realpath(src) and _rb(res["target"]) == _rb(src)
    assert X.place(src, dest, "run_last.ckpt")["state"] == "same" and os.listdir(dest) == ["run_last.ckpt"]


def test_link_never_overwrites_a_different_file_and_replace_swaps_it(tmp_path):
    if not _can_symlink(tmp_path):
        pytest.skip("no symlinks here")
    src, dest = _src(tmp_path), _dest(tmp_path)
    other = os.path.join(dest, "run_last.ckpt")
    with open(other, "wb") as fh:
        fh.write(b"mine")
    assert X.place(src, dest, "run_last.ckpt")["state"] == "clash" and _rb(other) == b"mine"
    kept = X.place(src, dest, "run_last.ckpt", on_conflict="keep")
    assert kept["how"] == "link" and kept["name"] == "run_last_2.ckpt" and _rb(other) == b"mine"
    rep = X.place(src, dest, "run_last.ckpt", on_conflict="replace")
    assert rep["how"] == "link" and os.path.islink(other) and _rb(other) == _rb(src)
    assert not [n for n in os.listdir(dest) if n.startswith(".mflink-")]


def test_link_refusal_falls_back_to_a_copy(tmp_path, monkeypatch):
    src, dest = _src(tmp_path), _dest(tmp_path)
    def no(*a, **k):
        raise OSError("symlink not permitted")
    monkeypatch.setattr(X.os, "symlink", no)
    res = X.place(src, dest, "run_last.ckpt")
    assert res["how"] == "copy" and not os.path.islink(res["target"]) and _rb(res["target"]) == _rb(src)


def test_placing_is_an_independent_copy_with_progress_and_leaves_no_temp_file(tmp_path, monkeypatch):
    src, dest = _src(tmp_path), _dest(tmp_path)
    monkeypatch.setattr(X, "CHUNK", 64)
    seen = []
    res = X.place(src, dest, "run_last.ckpt", progress=lambda d, t: seen.append((d, t)))
    assert res["state"] == "placed" and res["how"] == "copy" and res["size"] == 400 and _rb(res["target"]) == _rb(src)
    assert seen[-1] == (400, 400) and len(seen) > 3
    assert not os.path.samefile(src, res["target"]) and os.stat(src).st_nlink == 1 and os.listdir(dest) == ["run_last.ckpt"]     # not a hard link of the cache file


def test_a_cancelled_copy_leaves_nothing_at_the_target(tmp_path, monkeypatch):
    src, dest = _src(tmp_path), _dest(tmp_path)
    monkeypatch.setattr(X, "CHUNK", 64)
    calls = []
    with pytest.raises(X.Cancelled):
        X.place(src, dest, "run_last.ckpt", cancel=lambda: calls.append(1) or len(calls) > 2)
    assert os.listdir(dest) == []


def test_a_file_that_appears_while_copying_is_never_overwritten(tmp_path, monkeypatch):
    src, dest = _src(tmp_path), _dest(tmp_path)
    monkeypatch.setattr(X, "CHUNK", 64)
    target = os.path.join(dest, "run_last.ckpt")

    def appear(done, total):
        if done == 128 and not os.path.exists(target):
            with open(target, "wb") as fh:
                fh.write(b"appeared meanwhile")

    res = X.place(src, dest, "run_last.ckpt", progress=appear)
    assert res["state"] == "clash" and res["existing_size"] == 18 and _rb(target) == b"appeared meanwhile" and os.listdir(dest) == ["run_last.ckpt"]
    os.remove(target)
    with open(target, "wb") as fh:
        fh.write(b"x")
    kept = X.place(src, dest, "run_last.ckpt", "keep", progress=lambda d, t: None)                     # keep takes the next free name, still without overwriting
    assert kept["name"] == "run_last_2.ckpt" and _rb(target) == b"x"


def test_a_copy_that_appears_with_the_same_content_meanwhile_is_already_there(tmp_path, monkeypatch):
    src, dest = _src(tmp_path), _dest(tmp_path)
    monkeypatch.setattr(X, "CHUNK", 64)
    target = os.path.join(dest, "run_last.ckpt")

    def appear(done, total):
        if done == 128 and not os.path.exists(target):
            with open(target, "wb") as fh:
                fh.write(_rb(src))

    assert X.place(src, dest, "run_last.ckpt", progress=appear)["state"] == "same" and os.listdir(dest) == ["run_last.ckpt"]


def test_the_source_must_be_a_plain_file_inside_the_download_folder(tmp_path):
    src, dest = _src(tmp_path), _dest(tmp_path)
    root = str(tmp_path / "cache")
    assert X.place(src, dest, "a.ckpt", root=root)["state"] == "placed"
    outside = tmp_path / "other.ckpt"
    outside.write_bytes(b"x")
    with pytest.raises(OSError, match="not inside"):
        X.place(str(outside), dest, "b.ckpt", root=root)
    with pytest.raises(OSError, match="not a plain file"):
        X.place(str(tmp_path / "cache"), dest, "c.ckpt")                                                  # a folder
    link = tmp_path / "cache" / "link.ckpt"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("this process cannot create symlinks")
    with pytest.raises(OSError):
        X.place(str(link), dest, "d.ckpt")                                                                  # a link, even to a file
    assert sorted(os.listdir(dest)) == ["a.ckpt"]


def test_a_different_file_is_never_overwritten_unless_asked(tmp_path):
    src, dest = _src(tmp_path), _dest(tmp_path)
    other = os.path.join(dest, "run_last.ckpt")
    with open(other, "wb") as fh:
        fh.write(b"someone else's")
    res = X.place(src, dest, "run_last.ckpt")                                    # ask (default)
    assert res["state"] == "clash" and res["existing_size"] == 14 and _rb(other) == b"someone else's" and os.listdir(dest) == ["run_last.ckpt"]
    kept = X.place(src, dest, "run_last.ckpt", "keep")
    assert kept["state"] == "placed" and kept["name"] == "run_last_2.ckpt" and _rb(other) == b"someone else's"
    again = X.place(src, dest, "run_last.ckpt", "keep")                          # the _2 file is the same content: a new clash name is _3
    assert again["name"] == "run_last_3.ckpt"
    done = X.place(src, dest, "run_last.ckpt", "replace")
    assert done["state"] == "placed" and _rb(other) == _rb(src)
    assert sorted(os.listdir(dest)) == ["run_last.ckpt", "run_last_2.ckpt", "run_last_3.ckpt"]


def test_the_same_content_is_already_there(tmp_path):
    src, dest = _src(tmp_path), _dest(tmp_path)
    assert X.place(src, dest, "a.ckpt")["state"] == "placed"
    assert X.place(src, dest, "a.ckpt")["state"] == "same"                         # same size and SHA-256
    assert os.listdir(dest) == ["a.ckpt"]


def test_a_symlink_at_the_target_is_never_followed(tmp_path):
    src, dest = _src(tmp_path), _dest(tmp_path)
    victim = tmp_path / "victim.bin"
    victim.write_bytes(b"precious")
    try:
        os.symlink(victim, os.path.join(dest, "run_last.ckpt"))
    except (OSError, NotImplementedError):
        pytest.skip("this process cannot create symlinks")
    res = X.place(src, dest, "run_last.ckpt")
    assert res["state"] == "clash" and res["why"] == "a link" and victim.read_bytes() == b"precious"
    done = X.place(src, dest, "run_last.ckpt", "replace")                           # replaces the link itself, never what it points to
    assert done["state"] == "placed" and not os.path.islink(done["target"]) and victim.read_bytes() == b"precious"


def test_bad_names_and_folders_are_refused(tmp_path):
    src, dest = _src(tmp_path), _dest(tmp_path)
    for name in ("../x.ckpt", "a/b.ckpt", ".hidden", ""):
        with pytest.raises(ValueError):
            X.place(src, dest, name)
    with pytest.raises(ValueError):
        X.place(src, dest, "a.ckpt", "overwrite")
    with pytest.raises(OSError):
        X.place(src, str(tmp_path / "no_such_folder"), "a.ckpt")


# ------------------------------------------------------------------------------------------------ Setup validation
def test_the_checkpoint_folder_must_be_local_existing_a_folder_and_writable(tmp_path, monkeypatch):
    ok = tmp_path / "ck"
    ok.mkdir()
    assert S.check_writable_dir(str(ok)) == os.path.abspath(str(ok)) and os.listdir(ok) == []              # the probe file is removed
    for bad in ("", "\\\\host\\share\\x", "//host/share/x", "\\??\\UNC\\h\\s", str(tmp_path / "missing"), "a\0b"):
        with pytest.raises(S.SetupError):
            S.check_writable_dir(bad)
    f = tmp_path / "file.txt"
    f.write_text("x")
    with pytest.raises(S.SetupError):
        S.check_writable_dir(str(f))
    monkeypatch.setattr(S.tempfile, "mkstemp", lambda **k: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
    with pytest.raises(S.SetupError, match="not writable"):
        S.check_writable_dir(str(ok))


def _ready(env, server, tmp_path):
    mf = MH.make_mf_folder(str(tmp_path), "model_forensic_pipeline_v2")
    S.write_local(S.local_file(env["ws"]), {"path": mf, "command": MH.make_fake_mf(mf)})
    S.refresh_registry()
    assert server.req("POST", f"{P}/setup/confirm", {})[0] == 200
    return mf


def _wait(server, job):
    t = time.time()
    while not job["finished"] and time.time() - t < 30:
        time.sleep(0.05)
        job = server.req("GET", f"{P}/downloads/{job['id']}")[1]
    return job


def test_setup_saves_and_validates_the_checkpoint_folder_and_clears_it(env, server, tmp_path):
    _ready(env, server, tmp_path)
    ck = tmp_path / "ck"
    ck.mkdir()
    st, doc = server.req("POST", f"{P}/setup", {"checkpoint_dir": str(ck)})
    assert st == 200 and doc["status"]["checkpoint_dir"] == os.path.abspath(str(ck)) and doc["local"]["checkpoint_dir"] == os.path.abspath(str(ck))
    for bad in (str(tmp_path / "nope"), "\\\\host\\share\\x", 5):
        assert server.req("POST", f"{P}/setup", {"checkpoint_dir": bad})[0] == 400
    assert server.req("POST", f"{P}/setup", {"checkpoint_dir": ""})[1]["status"]["checkpoint_dir"] == ""
    assert server.req("POST", f"{P}/setup", {"checkpoint_dir": str(ck)})[0] == 200
    assert server.req("POST", f"{P}/setup/clear", {"keys": ["checkpoint_dir"]})[1]["status"]["checkpoint_dir"] == ""


def test_run_controls_file_browser_offers_the_checkpoint_folder(tmp_path, monkeypatch):
    from gtdebug_backend import launcher as L

    ws = tmp_path / "ws"
    ws.mkdir()
    ck = tmp_path / "ck"
    ck.mkdir()
    monkeypatch.setattr(L, "setting_text", lambda key: str(ck) if key == "mf.checkpoint_dir" else "")
    lc = L.Launcher(str(ws), own_pgid=-1)
    paths = {os.path.normcase(os.path.normpath(r["path"])) for r in lc.browse_roots()["roots"]}
    assert os.path.normcase(os.path.normpath(str(ck))) in paths
    monkeypatch.setattr(L, "setting_text", lambda key: "")
    lc2 = L.Launcher(str(ws), own_pgid=-1)
    assert os.path.normcase(os.path.normpath(str(ck))) not in {os.path.normcase(os.path.normpath(r["path"])) for r in lc2.browse_roots()["roots"]}


# ------------------------------------------------------------------------------------------------ the route
def _download_ckpts(server, monkeypatch, run="ws1:r1"):
    monkeypatch.setenv("FAKE_MF_EPOCHS", "3")
    job = _wait(server, server.req("POST", f"{P}/downloads", {"run_id": run, "profile": "checkpoint_only"})[1])
    assert job["state"] == "done", job
    return server.req("GET", f"{P}/resolve?run={run.replace(':', '%3A')}")[1]


def test_export_needs_a_checkpoint_folder_and_only_the_runs_own_checkpoints(env, server, tmp_path, monkeypatch):
    _ready(env, server, tmp_path)
    res = _download_ckpts(server, monkeypatch)
    last = res["checkpoint"]["path"]
    assert server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": last})[0] == 400                 # no checkpoint folder set
    ck = tmp_path / "ck"
    ck.mkdir()
    assert server.req("POST", f"{P}/setup", {"checkpoint_dir": str(ck)})[0] == 200
    outside = tmp_path / "evil.ckpt"
    outside.write_bytes(b"x")
    for path in (str(outside), os.path.join(os.path.dirname(last), "..", "..", "..", "..", "..", "evil.ckpt"), "last.ckpt", 5, None):
        st, doc = server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": path})
        assert st == 400, (path, doc)
    assert server.req("POST", f"{P}/export", {"run_id": "ws1:nodl", "path": last})[0] == 404
    assert server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": last, "on_conflict": "x"})[0] == 400
    assert os.listdir(ck) == []


def test_two_stages_with_a_last_ckpt_both_carry_the_stage_in_the_name(env, server, tmp_path, monkeypatch):
    _ready(env, server, tmp_path)
    res = _download_ckpts(server, monkeypatch)
    ck = tmp_path / "ck"
    ck.mkdir()
    server.req("POST", f"{P}/setup", {"checkpoint_dir": str(ck)})
    last = next(c for c in res["checkpoints"] if c["name"] == "last.ckpt")
    parts = os.path.normpath(last["path"]).split(os.sep)
    run_dir = os.sep.join([*parts[: parts.index("runs") + 1], "ws1", "r1"]) if os.sep != "\\" else "\\".join([*parts[: parts.index("runs") + 1], "ws1", "r1"])
    rels = ["stages/evaluate/stage_output/checkpoints/last.ckpt", "stages/train/stage_output/checkpoints/last.ckpt"]
    for rel in rels:
        os.makedirs(os.path.dirname(os.path.join(run_dir, rel)), exist_ok=True)
        with open(os.path.join(run_dir, rel), "wb") as fh:
            fh.write(b"EVAL" + rel[7:10].encode())
    mani = os.path.join(run_dir, R.MANIFEST)
    with open(mani, encoding="utf-8") as fh:
        doc = json.load(fh)
    doc["files"].extend({"rel_path": r} for r in rels)
    with open(mani, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    both = [c for c in server.req("GET", f"{P}/resolve?run=ws1%3Ar1")[1]["checkpoints"] if c["name"] == "last.ckpt"]
    assert sorted(c["stage"] for c in both) == ["", "evaluate", "train"]
    for c in both:
        job = _wait(server, server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": c["path"]})[1])
        assert job["state"] == "done", job
    assert sorted(os.listdir(ck)) == ["r1_evaluate_last.ckpt", "r1_last.ckpt", "r1_train_last.ckpt"]      # a train file keeps its stage once the run has several last.ckpt
    other = next(c for c in res["checkpoints"] if c["name"].startswith("epoch="))
    assert _wait(server, server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": other["path"]})[1])["result"]["export"]["name"] == "r1_epoch_2-step_300.ckpt"


def test_export_places_run_name_underscore_file_then_asks_on_a_clash(env, server, tmp_path, monkeypatch):
    _ready(env, server, tmp_path)
    res = _download_ckpts(server, monkeypatch)
    ck = tmp_path / "ck"
    ck.mkdir()
    server.req("POST", f"{P}/setup", {"checkpoint_dir": str(ck)})
    by_name = {c["name"]: c for c in res["checkpoints"]}
    job = _wait(server, server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": by_name["last.ckpt"]["path"]})[1])
    assert job["state"] == "done" and job["steps"] == ["export"]
    ex = job["result"]["export"]
    assert ex["state"] == "placed" and ex["name"] == "r1_last.ckpt" and ex["target"] == os.path.join(os.path.abspath(str(ck)), "r1_last.ckpt")
    assert _rb(ex["target"]) == b"CKPT"
    epoch = by_name["epoch=2-step=300.ckpt"]
    job = _wait(server, server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": epoch["path"]})[1])
    assert job["result"]["export"]["name"] == "r1_epoch_2-step_300.ckpt"                              # stage "train": no stage in the name
    again = _wait(server, server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": by_name["last.ckpt"]["path"]})[1])
    assert again["result"]["export"]["state"] == "same"
    os.remove(ex["target"])                                                                            # (writing into it would write into MF's file: a hard link)
    with open(ex["target"], "wb") as fh:                                                              # now a different file has that name
        fh.write(b"different")
    ask = _wait(server, server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": by_name["last.ckpt"]["path"]})[1])
    assert ask["state"] == "done" and ask["result"]["export"]["state"] == "clash" and _rb(ex["target"]) == b"different"
    keep = _wait(server, server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": by_name["last.ckpt"]["path"], "on_conflict": "keep"})[1])
    assert keep["result"]["export"]["name"] == "r1_last_2.ckpt" and _rb(ex["target"]) == b"different"
    rep = _wait(server, server.req("POST", f"{P}/export", {"run_id": "ws1:r1", "path": by_name["last.ckpt"]["path"], "on_conflict": "replace"})[1])
    assert rep["result"]["export"]["state"] == "placed" and _rb(ex["target"]) == b"CKPT"
    runs = server.req("GET", f"{P}/runs")[1]                                                           # MF's own folder is untouched by all this
    assert [r["run"] for r in runs["runs"]] == ["ws1:r1"] and runs["runs"][0]["checkpoints_total"] == 4


# ------------------------------------------------------------------------------------------------ the layout <run>/<stage>/...
def test_the_listing_reads_the_layout_run_then_stage(tmp_path):
    cache = tmp_path / "art"
    run = cache / "runs" / "viper" / "funny_parrot_1tr1sdxdlj"
    rels = ["train/stage_output/checkpoints/last.ckpt", "train/stage_output/checkpoints/epoch=2-step=300.ckpt", "evaluate/stage_output/checkpoints/last.ckpt",
            "train/stage_output/summaries/train/composed_config.yaml"]
    for rel in rels:
        full = run / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(b"CKPT")
    (run / R.MANIFEST).write_text(json.dumps({"run": "viper:funny_parrot_1tr1sdxdlj", "updated_at": "2026-12-20T10:00:00+00:00", "files": [{"rel_path": r} for r in rels]}))
    got = R.resolve(str(cache), "viper:funny_parrot_1tr1sdxdlj")
    assert [(c["name"], c["stage"]) for c in got["checkpoints"]] == [("last.ckpt", "train"), ("last.ckpt", "evaluate"), ("epoch=2-step=300.ckpt", "train")]
    assert got["checkpoint"]["stage"] == "train"                                    # the default for a recompute is the training stage's last.ckpt
    assert {c["stage"] for c in got["checkpoints"]} == {"train", "evaluate"} and got["stages"] == []
    assert [c["name"] for c in got["configs"]] == ["train"]
    assert [r["run"] for r in R.list_runs(str(cache))] == ["viper:funny_parrot_1tr1sdxdlj"]
    assert R.parse_ckpt_name("stage_output/checkpoints/last.ckpt")["stage"] == "" and R.parse_ckpt_name("stages/train/stage_output/checkpoints/last.ckpt")["stage"] == "train"


def test_stage_reading_and_rank_are_exact():
    assert R.parse_ckpt_name("outputs/summaries/x.ckpt")["stage"] == "" and R.parse_ckpt_name("summaries/stage_output/x.ckpt")["stage"] == ""
    assert R.parse_ckpt_name("evaluate/stage_output/checkpoints/last.ckpt")["stage"] == "evaluate"
    mk = lambda stage: {"rel_path": "x/last.ckpt", "stage": stage}                         # noqa: E731
    assert R._ckpt_rank(mk("train")) < R._ckpt_rank(mk("pretrain_eval")) and R._ckpt_rank(mk("train")) < R._ckpt_rank(mk("training"))
