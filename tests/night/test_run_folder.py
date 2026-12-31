"""Which folder an overnight run writes to (tools/sensor_state/run_folder.py): no dataset, no model, only folders."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sensor_state"))
import run_folder as RF  # pyrefly: ignore[missing-import]

SIG = {"data": "/d", "config": "c", "hashes": "h", "batch": 8, "chunk": 25, "cameras": "fc1", "split": "TEST", "version": "1", "ckpts": [["20260101_000000", "sha_a"]],
       "asked": "k", "environment": "AZURE", "input": "", "max_boxes": 224}


def chunk(status: str = "done", **more) -> dict:
    return {"status": status, "attempts": 1, "asked": "k", **more}


def run(folder: Path, chunks: dict | None = None, said: str = "stopped: run the same command again to continue", work: Path | None = None, **sig) -> Path:
    w = work or folder / "night"
    w.mkdir(parents=True)
    (w / "state.json").write_text(json.dumps({"sig": {**SIG, **sig}, "chunks": chunks or {}, "checkpoint_path": "/ck/last.ckpt"}), encoding="utf-8")
    (w / "status.txt").write_text(f"2026-01-01 00:00:00 {said}\n", encoding="utf-8")
    return folder


def pick(root: Path, mode: str = "resume", rng: list[str] | None = None, **sig) -> RF.Choice:
    return RF.choose(RF.Places("f", str(root), True), mode, {**SIG, **sig}, rng or [])


def test_an_unfinished_run_with_the_same_settings_goes_on_under_whatever_name(tmp_path):
    a = run(tmp_path / "20260101_000000", {"x": chunk(), "y": chunk("stopped")})
    c = pick(tmp_path, ckpts=[["another_name", "sha_a"]])
    assert c.folder == a and c.done == (1, 2)
    assert pick(tmp_path, "new").folder is None


def test_a_run_stopped_while_the_facts_were_built_goes_on(tmp_path):
    a = run(tmp_path / "20260101_000000", said="facts: building")
    assert pick(tmp_path).folder == a


@pytest.mark.parametrize(("key", "value", "word"), [
    ("ckpts", [["n", "sha_b"]], "checkpoint"), ("max_boxes", 100, "box limit"), ("asked", "z", "evaluator options"), ("environment", "LOCAL", "environment"),
    ("data", "/e", "dataset folder"), ("hashes", "g", "recordings"), ("labels", "label_dyo", "labels"), ("batch", 4, "batch")])
def test_another_setting_never_goes_on_and_is_named(tmp_path, key, value, word):
    run(tmp_path / "20260101_000000")
    c = pick(tmp_path, **{key: value})
    assert c.folder is None and word in c.reason


def test_the_newest_fitting_one_is_taken_also_behind_another_model(tmp_path):
    run(tmp_path / "20260101_000000")
    b = run(tmp_path / "20260102_000000")
    run(tmp_path / "20260103_000000", ckpts=[["n", "sha_b"]])
    (tmp_path / "20260104_000000" / "night").mkdir(parents=True)
    (tmp_path / "20260104_000000" / "night" / "state.json").write_text("{ broken", encoding="utf-8")
    assert pick(tmp_path).folder == b


def test_a_run_with_the_date_in_one_piece_goes_on_and_a_new_one_counts_as_newer(tmp_path):
    old = run(tmp_path / "20261230_174639")
    assert pick(tmp_path).folder == old
    new = run(tmp_path / "2026_12_30_180000")
    assert pick(tmp_path).folder == new
    assert re.fullmatch(r"\d{4}_\d\d_\d\d_\d{6}", RF.create(str(tmp_path)).name)


@pytest.mark.parametrize(("c", "ended"), [(chunk(), True), (chunk("incomplete", attempts=2), True), (chunk("incomplete"), False), (chunk("failed", attempts=2), False),
                                          (chunk("failed", mixed=True), True)])
def test_finished_means_that_nothing_would_be_evaluated_again(tmp_path, c, ended):
    a = run(tmp_path / "20260101_000000", {"x": c}, said="finished WITH PROBLEMS: see summary.txt")
    assert (pick(tmp_path).folder is None) == ended
    assert (pick(tmp_path).folder == a) == (not ended)


def test_another_evaluation_range_goes_on_in_the_finished_run(tmp_path):
    a = run(tmp_path / "20260101_000000", {"x": chunk()}, said="finished")
    assert pick(tmp_path).folder is None
    c = pick(tmp_path, rng=["100"])
    assert c.folder == a and "without the GPU" in c.reason


def test_a_run_of_the_time_before_goes_on_in_the_old_way_and_its_chunks_tell_the_options(tmp_path):
    work = tmp_path / "R.night"
    run(tmp_path / "R", {"x": chunk()}, work=work)
    doc = json.loads((work / "state.json").read_text(encoding="utf-8"))
    for k in ("asked", "environment", "input", "max_boxes"):
        del doc["sig"][k]
    (work / "state.json").write_text(json.dumps(doc), encoding="utf-8")
    assert RF.old_run(str(work), SIG, [])
    assert not RF.old_run(str(work), {**SIG, "asked": "z"}, [])
    (work / "status.txt").write_text("2026-01-01 00:00:00 finished\n", encoding="utf-8")
    assert not RF.old_run(str(work), SIG, [])
    assert RF.old_run(str(work), SIG, ["100"]), "only matched again: hundreds of recordings are not evaluated again for another range"


def test_where_facts_and_runs_are(tmp_path):
    r = tmp_path / "R"
    assert RF.places(str(r), "") == RF.Places(str(r / "scene_facts"), str(r), True)
    assert RF.places(str(r), "/base") == RF.Places("/base", str(r), False)
    r.mkdir()
    (r / "store.json").write_text("{}", encoding="utf-8")
    assert RF.places(str(r), "") == RF.Places(str(r), str(r) + "_results", True)
    (r / "link.json").write_text("{}", encoding="utf-8")
    assert RF.places(str(r), "/base").runs == ""


def test_facts_are_never_silently_computed_again(tmp_path):
    m = tmp_path / "R" / "20260101_000000"
    m.mkdir(parents=True)
    (m / "link.json").write_text(json.dumps({"base": {"path": "../../facts"}}), encoding="utf-8")
    with pytest.raises(RF.FolderProblem, match="Sensor state, read-only"):
        RF.places(str(tmp_path / "R"), "")
    s = tmp_path / "S" / "old_store"
    s.mkdir(parents=True)
    (s / "store.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RF.FolderProblem, match="old_store"):
        RF.places(str(tmp_path / "S"), "")
    (tmp_path / "T" / "photos").mkdir(parents=True)
    with pytest.raises(RF.FolderProblem, match="new or empty"):
        RF.places(str(tmp_path / "T"), "")


def test_two_starts_in_one_second_get_two_folders(tmp_path):
    a, b = RF.create(str(tmp_path / "runs")), RF.create(str(tmp_path / "runs"))
    assert a != b and RF.STAMP.fullmatch(a.name) and RF.STAMP.fullmatch(b.name)


def test_the_forecast_of_the_form(tmp_path):
    r = tmp_path / "R"
    v = {"NIGHT_STORE": str(r), "NIGHT_RUNS": "resume", "NIGHT_MODE": "night", "NIGHT_DATA": "/d", "NIGHT_CONFIG": "c", "NIGHT_CHECKPOINT": "/ck/last.ckpt"}
    assert RF.forecast(v)["kind"] == "new" and not r.exists()
    a = run(r / "20260101_000000", {"x": chunk(), "y": chunk("stopped")})
    got = RF.forecast(v)
    assert got["kind"] == "resume" and got["folder"] == str(a) and "1 part done" in got["text"] and "unchanged" in got["text"]
    assert RF.forecast({**v, "NIGHT_CHECKPOINT": "/ck/b.ckpt"})["kind"] == "new"
    assert RF.forecast({**v, "NIGHT_BATCH": "8"})["kind"] == "resume" and RF.forecast({**v, "NIGHT_BATCH": "4"})["kind"] == "new"
    assert RF.forecast({**v, "NIGHT_BATCH": "auto"})["kind"] == "resume", "it keeps its own"
    doc = json.loads((a / "night" / "state.json").read_text(encoding="utf-8"))
    del doc["sig"]["batch"]   # a run that did not note it: no difference, as for the driver
    (a / "night" / "state.json").write_text(json.dumps(doc), encoding="utf-8")
    assert RF.forecast({**v, "NIGHT_BATCH": "4"})["kind"] == "resume"
    assert RF.forecast({**v, "NIGHT_RUNS": "new"})["kind"] == "new"
    assert RF.forecast({**v, "NIGHT_MODE": "rehearse"}) == {} and RF.forecast({**v, "NIGHT_RUNS": ""}) == {} and RF.forecast({}) == {}
    (a / "night" / "status.txt").write_text("2026-01-01 00:00:00 finished\n", encoding="utf-8")
    doc["chunks"] = {"x": chunk()}
    (a / "night" / "state.json").write_text(json.dumps(doc), encoding="utf-8")
    assert RF.forecast(v)["kind"] == "new" and "without the GPU" in RF.forecast({**v, "NIGHT_EVAL_RANGE": "100"})["text"]
    (r / "photos").mkdir()
    assert RF.forecast(v)["kind"] == "problem"
