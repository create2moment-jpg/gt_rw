"""Add results (result_layers/import_job.py): the folder picker and its roots, the check (writes nothing), the background job with a stand-in
for the sensor_state command line (argument lists, append per chunk, match, cancel, time limit). The saver folders are made like
modules/sensor_state/tests/run_sources.py does it; the store is a small synthetic one (catalog, manifest, frame facts)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import helpers
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from gtdebug_backend.api.errors import BadRequest, Forbidden
from gtdebug_backend.result_layers import import_job as J
from gtdebug_backend.sensor_state_view import catalog as CAT
from gtdebug_backend.sensor_state_view import metrics_cli as CLI
from gtdebug_backend.sensor_state_view.metrics_run import Busy

_spec = importlib.util.spec_from_file_location("run_sources", Path(helpers.WS) / "modules" / "sensor_state" / "tests" / "run_sources.py")
assert _spec is not None and _spec.loader is not None
RS = importlib.util.module_from_spec(_spec)
_theirs = Path(helpers.WS) / "modules" / "sensor_state" / "tests"
with pytest.MonkeyPatch.context() as _mp:                         # run_sources imports the `helpers` of the module's own tests, not ours
    _mp.syspath_prepend(str(_theirs.parent / "src"))
    _mp.syspath_prepend(str(_theirs))
    _mp.delitem(sys.modules, "helpers")
    _spec.loader.exec_module(RS)

NS = 1_000_000_000
STEP = NS // 10
FRAMES = 5
FAKE = '''
import json, os, sys, time
a = dict(x[2:].split("=", 1) if "=" in x else (x[2:], "") for x in sys.argv[1:] if x.startswith("--"))
add = "data" in a
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"cmd": "add-run" if add else "match", "args": sys.argv[1:], "recordings": open(a["recordings"]).read().split() if add else None}) + "\\n")
mode = os.environ.get("FAKE_MODE", "")
if os.environ.get("FAKE_SLEEP"):
    time.sleep(float(os.environ["FAKE_SLEEP"]))
if add:
    print(json.dumps({"exit_code": 1 if mode == "problems" else 0, "result": {"status": "added", "run_id": "run1"},
                      "problems": [{"code": "UNMAPPED_CLASS", "text": "one class has no mapping"}] if mode == "problems" else []}))
    sys.exit(1 if mode == "problems" else 0)
if mode == "incomplete":
    root = a["store"]
    os.makedirs(root + "/matches/ms1", exist_ok=True)
    json.dump({"failed_recordings": ["abc"], "rules": {}}, open(root + "/matches/ms1/manifest.json", "w"))
    os.makedirs(root + "/catalog", exist_ok=True)
    json.dump({"kind": "match", "id": "ms1", "run_id": "run1", "manifest": "matches/ms1/manifest.json"}, open(root + "/catalog/m1.json", "w"))
print(json.dumps({"exit_code": 0, "result": {"status": "matched", "match_set_id": "ms1", "run_id": a["run"], "frames_linked": 10, "frames_not_linked": 0}, "problems": []}))
'''


def key(n: int) -> str:
    return hashlib.sha256(str(n).encode()).hexdigest()


def frames(shift_ns: int = 0) -> list[tuple[int, list[dict[str, Any]]]]:
    return [(i * STEP + shift_ns, [RS.pbox(10.0 + i, 0.0, 0.6)]) for i in range(FRAMES)]


def make_store(root: Path, keys: list[str], runs: list[dict[str, Any]] | None = None) -> None:
    (root / "catalog").mkdir(parents=True)
    (root / "datasets" / "d1").mkdir(parents=True)
    (root / "facts").mkdir()
    recs = {}
    for k in keys:
        rel = f"facts/frame_{k[:8]}.parquet"
        pq.write_table(pa.table({"recording_key": [k] * FRAMES, "frame_time_ns": [i * STEP for i in range(FRAMES)], "labelled": [True] * FRAMES}), root / rel)
        recs[k] = {"file": rel, "rows": FRAMES}
    cols = {"recording_key": "text", "frame_time_ns": "int", "labelled": "bool"}
    (root / "datasets" / "d1" / "manifest.json").write_text(json.dumps({"files": {"frame": {"level": "frame", "key": "frame_time_ns", "columns": cols, "recordings": recs, "complete": True}}}))
    (root / "catalog" / "d1.json").write_text(json.dumps({"kind": "dataset", "id": "d1", "created_utc": "2026-01-01", "manifest": "datasets/d1/manifest.json"}))
    for r in runs or []:
        (root / "runs" / r["id"]).mkdir(parents=True)
        (root / "runs" / r["id"] / "manifest.json").write_text(json.dumps(r))
        (root / "catalog" / f"r_{r['id']}.json").write_text(json.dumps({"kind": "run", "id": r["id"], "run_name": r.get("run_name"), "manifest": f"runs/{r['id']}/manifest.json"}))


class Env:
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, store_keys: list[str], runs: list[dict[str, Any]] | None = None, **job: Any) -> None:
        self.allowed = tmp / "allowed"
        self.allowed.mkdir()
        self.store = tmp / "store"
        make_store(self.store, store_keys, runs)
        fake = tmp / "fake.py"
        fake.write_text(FAKE, encoding="utf-8")
        self.log = tmp / "log.jsonl"
        monkeypatch.setenv("FAKE_LOG", str(self.log))
        monkeypatch.setattr(J, "ADD_RUN", (str(fake),))
        monkeypatch.setattr(CLI, "MATCH", (str(fake),))
        monkeypatch.setattr(CLI, "module_source", lambda: tmp)
        self.done: list[dict[str, Any]] = []
        roots: Any = [{"path": str(self.allowed), "label": "allowed", "source": "test", "exists": True, "scan_depth": 0}]
        self.job = J.ImportJob(lambda: roots, lambda: self.store, on_done=self.done.append, **job)
        self.root = J.root_id(str(self.allowed))

    def doc(self, rel: str, **kw: Any) -> dict[str, Any]:
        return {"root": self.root, "rel": rel, "name": "model a", "role": "online", **kw}

    def calls(self) -> list[dict[str, Any]]:
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def wait(self, until: str = "running", timeout: float = 30.0) -> dict[str, Any]:
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = self.job.state()
            if s["state"] != until:
                return s
            time.sleep(0.05)
        raise AssertionError("the job did not end")


def saver(folder: Path, keys: list[str], **kw: Any) -> Path:
    return RS.write_saver_folder(folder, {f"{k}_rec": frames() for k in keys}, **kw)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    return Env(tmp_path, monkeypatch, [key(i) for i in range(4)])


# ------------------------------------------------------------------------------------------------ folders
def test_browse_lists_roots_then_folders_and_marks_saver(env: Env) -> None:
    saver(env.allowed / "one", [key(0)])
    (env.allowed / "plain").mkdir()
    (env.allowed / ".hidden").mkdir()
    roots = env.job.browse()["roots"]
    assert [r["id"] for r in roots] == [env.root]
    got = env.job.browse(env.root, "")
    assert [(d["name"], d["saver"]) for d in got["dirs"]] == [("one", True), ("plain", False)]
    assert env.job.browse(env.root, "one")["here"] == {"kind": "saver", "chunks": 1}


@pytest.mark.parametrize("rel", ["..", "a/../..", "x\\y", "C:", ".ssh", "a/./b", "x" * 300])
def test_browse_refuses_paths_that_climb_or_hide(env: Env, rel: str) -> None:
    with pytest.raises(Forbidden):
        env.job.browse(env.root, rel)


def test_unknown_root_and_free_path_are_refused(env: Env, tmp_path: Path) -> None:
    (tmp_path / "outside").mkdir()
    with pytest.raises(Forbidden):
        env.job.browse("0123456789ab", "")
    with pytest.raises(Forbidden):
        env.job.check(env.doc("") | {"root": str(tmp_path / "outside")})


def test_link_that_leaves_the_root_is_refused(env: Env, tmp_path: Path) -> None:
    out = saver(tmp_path / "outside", [key(0)])
    try:
        os.symlink(out, env.allowed / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("no symbolic links here")
    with pytest.raises(Forbidden):
        env.job.check(env.doc("link"))


# ------------------------------------------------------------------------------------------------ check
def test_check_one_folder(env: Env) -> None:
    saver(env.allowed / "one", [key(0), key(1)])
    got = env.job.check(env.doc("one"))
    assert got["ok"] and got["kind"] == "saver"
    assert got["found"]["recordings"] == 2 and got["found"]["frames"] == 2 * FRAMES and got["found"]["boxes"] == 2 * FRAMES
    assert got["found"]["lowest_score"] == pytest.approx(0.6) and got["found"]["threshold"] == pytest.approx(0.05)
    assert got["found"]["observed_max_boxes"] == 1
    assert got["store"]["recordings"] == 4 and got["store"]["known"] == 2
    assert got["link"]["frames"] == 2 * FRAMES and got["link"]["unlinked"] == 0
    assert got["model"]["mode"] == "new" and got["plan"] == {"steps": 2, "recordings": 2}
    assert not env.log.exists() and not (env.store / "runs").exists()          # nothing written, nothing started


def test_check_chunk_folders_are_one_result(env: Env) -> None:
    saver(env.allowed / "night" / "chunks" / "m_c000" / "dump", [key(0)])
    saver(env.allowed / "night" / "chunks" / "m_c001" / "dump", [key(1), key(2)])
    got = env.job.check(env.doc("night"))
    assert got["ok"] and got["kind"] == "chunks" and len(got["chunks"]) == 2
    assert got["found"]["recordings"] == 3 and got["plan"] == {"steps": 3, "recordings": 3}


def test_folders_that_are_not_one_night_are_listed_not_merged(env: Env) -> None:
    saver(env.allowed / "both" / "online" / "m_c000" / "dump", [key(0)])
    saver(env.allowed / "both" / "offline" / "m_c000" / "dump", [key(1)])
    got = env.job.check(env.doc("both"))
    assert not got["ok"] and any(p["code"] == "SEVERAL_FOLDERS" for p in got["problems"])
    assert [c["parts"] for c in got["candidates"]] == [["both", "offline", "m_c000", "dump"], ["both", "online", "m_c000", "dump"]]
    one = env.job.check(env.doc("both/online/m_c000/dump"))                        # picking one of them works
    assert one["ok"] and one["found"]["recordings"] == 1
    assert env.job.check(env.doc("both", same_model=True))["ok"]                    # or confirm they are parts of one model
    with pytest.raises(BadRequest):
        env.job.start(env.doc("both"))                                              # and the import refuses without the confirmation
    saver(env.allowed / "two" / "a_c000" / "dump", [key(0)])
    saver(env.allowed / "two" / "b_c000" / "dump", [key(1)])
    assert any(p["code"] == "SEVERAL_FOLDERS" for p in env.job.check(env.doc("two"))["problems"])


def test_check_wrong_folders(env: Env) -> None:
    (env.allowed / "empty").mkdir()
    got = env.job.check(env.doc("empty"))
    assert not got["ok"] and got["problems"][0]["code"] == "NO_RESULT" and got["problems"][0]["fix"]
    folder = saver(env.allowed / "nof", [key(0)])
    (folder / "frames.parquet").unlink()
    assert any(p["code"] == "NO_FILE" for p in env.job.check(env.doc("nof"))["problems"])
    folder = saver(env.allowed / "old", [key(0)], schema_version="3.0")
    assert any(p["code"] == "SCHEMA" for p in env.job.check(env.doc("old"))["problems"])
    (env.allowed / "junk").mkdir()
    (env.allowed / "junk" / "predictions.parquet").write_text("not parquet")
    (env.allowed / "junk" / "frames.parquet").write_text("not parquet")
    assert any(p["code"] == "NOT_SAVER" for p in env.job.check(env.doc("junk"))["problems"])


def test_check_recordings_the_store_does_not_know(env: Env) -> None:
    saver(env.allowed / "some", [key(0), key(9)])
    got = env.job.check(env.doc("some"))
    assert got["ok"] and got["store"]["unknown"] == 1 and any(p["code"] == "UNKNOWN_RECORDINGS" for p in got["problems"])
    saver(env.allowed / "none", [key(8), key(9)])
    got = env.job.check(env.doc("none"))
    assert not got["ok"] and any(p["code"] == "NO_OVERLAP" for p in got["problems"])


def test_check_frames_that_do_not_link_by_time(env: Env) -> None:
    RS.write_saver_folder(env.allowed / "late", {f"{key(0)}_rec": frames(shift_ns=5 * NS)})
    got = env.job.check(env.doc("late"))
    assert not got["ok"] and any(p["code"] == "NO_LINK" for p in got["problems"])


def test_check_finds_the_model_already_in_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sha = "ab" * 32
    run = {"id": "r1", "run_name": "m", "checkpoint_sha256": sha, "limits": {"score_min": 0.05, "max_boxes": 224}, "files": {"prediction": {"recordings": {key(0): {}}}}}
    e = Env(tmp_path, monkeypatch, [key(i) for i in range(4)], [run])
    saver(e.allowed / "more", [key(0), key(1)])
    got = e.job.check(e.doc("more", checkpoint_sha256=sha))
    assert got["model"]["mode"] == "append" and got["model"]["by"] == "model facts"
    assert got["model"]["recordings"] == 1 and got["model"]["new"] == 1 and got["prefill"] == {"max_boxes": 224}
    other = e.job.check(e.doc("more", checkpoint_sha256="cd" * 32))
    assert other["model"]["mode"] == "new"
    clash = e.job.check(e.doc("more", checkpoint_sha256=sha, limits={"max_boxes": 100}))
    assert any(p["code"] == "OTHER_LIMITS" for p in clash["problems"])


def test_check_says_what_add_run_will_do_with_the_model_facts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sha = "ab" * 32
    run = {"id": "r1", "run_name": "night", "checkpoint_sha256": sha, "config_name": "cfgX", "limits": {"score_min": 0.05, "max_boxes": 224},
           "files": {"prediction": {"recordings": {key(0): {}}}}}
    e = Env(tmp_path, monkeypatch, [key(i) for i in range(4)], [run])
    saver(e.allowed / "more", [key(0), key(1)])
    hash_only = e.job.check(e.doc("more", checkpoint_sha256=sha))                  # the module would make another family: not an append
    assert hash_only["model"]["mode"] == "new" and hash_only["similar"][0]["differs"] == ["config name"]
    assert any(p["code"] == "SIMILAR_MODEL" for p in hash_only["problems"])
    both = e.job.check(e.doc("more", checkpoint_sha256=sha, config_name="cfgX"))
    assert both["model"]["mode"] == "append" and "similar" not in both
    adopted = e.job.check(e.doc("more", checkpoint_sha256=sha, adopt="r1"))         # "use its values"
    assert adopted["model"]["mode"] == "append" and adopted["model"]["new"] == 1
    e.job.start(e.doc("more", checkpoint_sha256=sha, adopt="r1"))
    assert e.wait()["state"] == "done"
    a = e.calls()[0]["args"]
    assert f"--checkpoint-sha256={sha}" in a and "--config-name=cfgX" in a and "--limit=max_boxes=224" in a
    with pytest.raises(BadRequest):
        e.job.check(e.doc("more", adopt="nothing"))


@pytest.mark.parametrize("bad", [{"name": "-x"}, {"role": "boss"}, {"checkpoint_sha256": "12"}, {"limits": {"max_boxes": 0}},
                                 {"limits": {"range_x_min_m": 5, "range_x_max_m": 1}}, {"limits": {"x": 1}}, {"change_note": "a\nb"}, {"free_path": "/etc"}])
def test_form_values_are_checked(env: Env, bad: dict[str, Any]) -> None:
    saver(env.allowed / "one", [key(0)])
    with pytest.raises(BadRequest):
        env.job.check(env.doc("one") | bad)


# ------------------------------------------------------------------------------------------------ the job
def test_import_per_chunk_then_match_and_repeat(env: Env) -> None:
    saver(env.allowed / "night" / "m_c000" / "dump", [key(0), key(1)])
    saver(env.allowed / "night" / "m_c001" / "dump", [key(1), key(2), key(9)])
    env.job.start(env.doc("night", limits={"max_boxes": 224}, config_name="cfg", change_note="first"))
    s = env.wait()
    assert s["state"] == "done" and s["result"]["run_id"] == "run1" and s["result"]["match_set_id"] == "ms1" and s["result"]["recordings"] == 3
    assert env.done == [s["result"]]
    c = env.calls()
    assert [x["cmd"] for x in c] == ["add-run", "add-run", "match"]
    assert c[0]["recordings"] == [key(0), key(1)] or c[0]["recordings"] == sorted([key(0), key(1)])
    assert c[1]["recordings"] == [key(2)]                    # key(1) is the first chunk's, key(9) is not in the store
    a = c[0]["args"]
    assert "--append=latest" in a and "--config-name=cfg" in a and "--limit=max_boxes=224" in a and "--change-note=first" in a
    assert not any(x.startswith("--model-family") for x in a) and f"--store={env.store}" in a
    assert "--run=run1" in c[2]["args"] and f"--dataset-version={CAT.default_version(env.store)}" in c[2]["args"]        # the facts the tool shows
    env.job.start(env.doc("night", limits={"max_boxes": 224}, config_name="cfg", change_note="first"))        # harmless to repeat
    assert env.wait()["state"] == "done" and len(env.calls()) == 6


def test_name_is_the_model_when_no_hash_or_config(env: Env) -> None:
    saver(env.allowed / "one", [key(0)])
    env.job.start(env.doc("one"))
    assert env.wait()["state"] == "done"
    assert "--model-family=model-a" in env.calls()[0]["args"]


def test_problems_of_the_module_are_shown_not_fatal(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_MODE", "problems")
    saver(env.allowed / "one", [key(0)])
    env.job.start(env.doc("one"))
    s = env.wait()
    assert s["state"] == "done" and s["warnings"] == ["one class has no mapping"]


def test_incomplete_match_is_not_finished(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_MODE", "incomplete")
    saver(env.allowed / "one", [key(0)])
    env.job.start(env.doc("one"))
    s = env.wait()
    assert s["state"] == "incomplete" and s["result"]["failed_recordings"] == 1 and "Import again" in s["message"]
    assert env.done == []                                    # no layer is announced for a half result


def test_cancel_stops_the_command(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_SLEEP", "30")
    saver(env.allowed / "one", [key(0)])
    env.job.start(env.doc("one"))
    for _ in range(100):
        if env.calls():
            break
        time.sleep(0.05)
    with pytest.raises(Busy):
        env.job.start(env.doc("one"))
    env.job.cancel()
    s = env.wait()
    assert s["state"] == "cancelled" and "stays in the store" in s["message"] and env.done == []


def test_time_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    e = Env(tmp_path, monkeypatch, [key(0)], time_limit_s=lambda: 1.0)
    monkeypatch.setenv("FAKE_SLEEP", "30")
    saver(e.allowed / "one", [key(0)])
    e.job.start(e.doc("one"))
    s = e.wait()
    assert s["state"] == "failed" and "time limit" in s["message"]


def test_start_refuses_before_any_command(env: Env, tmp_path: Path) -> None:
    (env.allowed / "empty").mkdir()
    with pytest.raises(BadRequest):
        env.job.start(env.doc("empty"))
    with pytest.raises(BadRequest):
        env.job.start(env.doc("empty") | {"name": ""})
    with pytest.raises(Forbidden):
        env.job.start(env.doc("../..") )
    assert not env.log.exists() and env.job.state()["state"] == "idle"


def test_busy_beside_a_running_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    e = Env(tmp_path, monkeypatch, [key(0)], busy=lambda: True)
    saver(e.allowed / "one", [key(0)])
    with pytest.raises(Busy):
        e.job.start(e.doc("one"))


# ------------------------------------------------------------------------------------------------ the real module
SAMPLE = Path(os.environ.get("GTWB_SAMPLE_STORE") or Path(helpers.WS).parent / "GT_Research_Workspace" / "artifacts" / "sensor_state" / "sample")


def _real_store(tmp: Path) -> tuple[Path, dict[str, list[int]]]:
    """A temp copy of the sample store (in a folder with a space in its name) and its labelled frame times per recording."""
    import shutil
    store = tmp / "my store" / "s"
    shutil.copytree(SAMPLE, store)
    v = CAT.open_version(store, None)
    import duckdb
    times: dict[str, list[int]] = {}
    for k, files in v.groups["frame"].files.items():
        rows = duckdb.connect().execute("SELECT frame_time_ns FROM read_parquet(?) WHERE labelled ORDER BY 1", [[p.as_posix() for p in files]]).fetchall()
        times[k] = [int(r[0]) for r in rows]
    return store, times


def _real_env(tmp: Path) -> tuple[Env, dict[str, list[int]]]:
    store, times = _real_store(tmp)
    e = Env.__new__(Env)
    e.allowed = tmp / "my results"
    e.allowed.mkdir()
    e.store = store
    e.log = tmp / "unused"
    e.done = []
    roots: Any = [{"path": str(e.allowed), "label": "r", "source": "test", "exists": True, "scan_depth": 0}]
    e.job = J.ImportJob(lambda: roots, lambda: store, on_done=e.done.append)
    e.root = J.root_id(str(e.allowed))
    return e, times


def _chunk(folder: Path, key_: str, times: list[int]) -> None:
    boxes = [(t, [RS.pbox(10.0 + i, 1.0, 0.7), RS.pbox(30.0, -4.0, 0.2, track=2)]) for i, t in enumerate(times)]
    RS.write_saver_folder(folder, {f"{key_}_x": boxes})


NEEDS_SAMPLE = pytest.mark.skipif(not (SAMPLE / "store.json").is_file(), reason="the sample store (artifacts/sensor_state/sample) is not here")
SLOW = pytest.mark.skipif(os.environ.get("GTWB_SLOW_TESTS") != "1", reason="about 50 s of real module starts; set GTWB_SLOW_TESTS=1 (overnight)")


def _module_or_skip() -> None:
    try:
        CLI.module_source()
    except Exception as e:
        pytest.skip(f"the sensor_state module cannot run here: {e}")


@NEEDS_SAMPLE
def test_real_module_two_chunks_match_and_repeat(tmp_path: Path) -> None:
    """The real sensor_state command line on a temp copy of the sample store (path with a space): two chunk folders, four distances, same again."""
    from gtdebug_backend.sensor_state_view import results as R
    _module_or_skip()
    e, times = _real_env(tmp_path)
    (k1, t1), (k2, t2) = sorted(times.items())
    night = e.allowed / "night run" / "chunks"
    _chunk(night / "m_c000" / "dump", k1, t1)
    _chunk(night / "m_c001" / "dump", k2, t2)
    body = e.doc("night run", checkpoint_sha256="ab" * 32, limits={"max_boxes": 224})
    assert e.job.browse(e.root, "night run")["here"] == {"kind": "chunks", "chunks": 2}
    rep = e.job.check(body)
    assert rep["ok"] and rep["found"]["recordings"] == 2 and rep["store"]["known"] == 2 and rep["link"]["unlinked"] == 0, rep["problems"]
    before = len(R._entries(e.store, "run"))
    assert before == 1                                          # the check wrote nothing (the sample's own synthetic run)
    e.job.start(body)
    s = e.wait(timeout=120)
    assert s["state"] == "done", s
    sid, rid = s["result"]["match_set_id"], s["result"]["run_id"]
    ms = R.manifest(e.store, "match", sid)
    assert ms["run_id"] == rid and R.distances(ms) == [0.5, 1.0, 2.0, 4.0] and not ms["failed_recordings"]
    assert s["result"]["recordings"] == 2 and s["result"]["frames_linked"] == len(t1) + len(t2)
    run = R.manifest(e.store, "run", rid)
    assert sorted(run["files"]["prediction"]["recordings"]) == [k1, k2] and run["checkpoint_sha256"] == "ab" * 32
    assert run["files"]["prediction_frame"]["rows"] == len(t1) + len(t2) and run["files"]["prediction"]["rows"] == 2 * (len(t1) + len(t2))
    assert len(R._entries(e.store, "run")) == before + 2        # the module writes one run per chunk (appended); only the last is matched
    e.job.start(body)                                           # the same again: nothing new
    s2 = e.wait(timeout=120)
    assert s2["state"] == "done" and s2["result"]["run_id"] == rid and s2["result"]["match_set_id"] == sid
    assert len(R._entries(e.store, "run")) == before + 2 and len(R._entries(e.store, "match")) == 2


@NEEDS_SAMPLE
@SLOW
def test_real_module_append_later_and_cancel(tmp_path: Path) -> None:
    from gtdebug_backend.sensor_state_view import results as R
    _module_or_skip()
    e, times = _real_env(tmp_path)
    (k1, t1), (k2, t2) = sorted(times.items())
    night = e.allowed / "night run" / "chunks"
    _chunk(night / "m_c000" / "dump", k1, t1)
    body = e.doc("night run", checkpoint_sha256="ab" * 32, limits={"max_boxes": 224})
    e.job.start(body)
    s = e.wait(timeout=120)
    assert s["state"] == "done" and s["result"]["recordings"] == 1
    rid = s["result"]["run_id"]
    _chunk(night / "m_c001" / "dump", k2, t2)                   # a second chunk later: the same model, appended
    rep = e.job.check(body)
    assert rep["model"]["mode"] == "append" and rep["model"]["new"] == 1 and rep["prefill"].get("max_boxes") == 224, rep["model"]
    e.job.start(body)
    s3 = e.wait(timeout=120)
    assert s3["state"] == "done" and s3["result"]["run_id"] != rid
    run = R.manifest(e.store, "run", s3["result"]["run_id"])
    assert sorted(run["files"]["prediction"]["recordings"]) == [k1, k2] and run["appended_from"] == [rid]
    other = e.doc("night run", checkpoint_sha256="cd" * 32)     # a cancel in the middle, then a new import ends complete
    e.job.start(other)
    for _ in range(400):
        if e.job._proc is not None:
            break
        time.sleep(0.01)
    e.job.cancel()
    assert e.wait(timeout=120)["state"] in ("cancelled", "done")
    e.job.start(other)
    s5 = e.wait(timeout=120)
    assert s5["state"] == "done" and s5["result"]["recordings"] == 2
    assert not R.manifest(e.store, "match", s5["result"]["match_set_id"])["failed_recordings"]


@NEEDS_SAMPLE
def test_real_module_hash_only_is_a_separate_run_until_its_values_are_adopted(tmp_path: Path) -> None:
    """What Check says is what add-run does: the same hash without the config name is another family; adopting the stored facts appends."""
    from gtdebug_backend.sensor_state_view import results as R
    _module_or_skip()
    e, times = _real_env(tmp_path)
    (k1, t1), (k2, t2) = sorted(times.items())
    night = e.allowed / "night" / "chunks"
    _chunk(night / "m_c000" / "dump", k1, t1)
    full = e.doc("night", checkpoint_sha256="ab" * 32, config_name="cfgX", limits={"max_boxes": 224})
    e.job.start(full)
    s = e.wait(timeout=120)
    assert s["state"] == "done"
    rid = s["result"]["run_id"]
    _chunk(night / "m_c001" / "dump", k2, t2)
    hash_only = e.job.check(e.doc("night", checkpoint_sha256="ab" * 32, limits={"max_boxes": 224}))
    assert hash_only["model"]["mode"] == "new" and hash_only["similar"][0]["run_id"] == rid
    adopt = e.doc("night", checkpoint_sha256="ab" * 32, adopt=rid)                  # no limits typed: the stored ones are used
    assert e.job.check(adopt)["model"]["mode"] == "append"
    e.job.start(adopt)
    s2 = e.wait(timeout=120)
    assert s2["state"] == "done"
    assert R.manifest(e.store, "run", s2["result"]["run_id"])["appended_from"] == [rid]
    e.job.start(e.doc("night", checkpoint_sha256="ab" * 32, limits={"max_boxes": 224}))     # and the hash alone really is another run
    s3 = e.wait(timeout=120)
    assert s3["state"] == "done" and not set(R.manifest(e.store, "run", s3["result"]["run_id"])["appended_from"]) & {rid, s2["result"]["run_id"]}
    assert s3["result"]["run_id"] != s2["result"]["run_id"]
