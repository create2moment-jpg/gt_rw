"""``label`` (DR-44): notes about a run beside it; the run and its id stay."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from contract_check import validate_result
from metrics_fixtures import real_store

from sensor_state import app, cli
from sensor_state.report.render import checkpoint
from sensor_state.sets.label import short_run
from sensor_state.store import catalog_entries, open_existing

TRAINING = "team-a:3f9a12c0-4b7e-4c11-9a55-0d6f7e8b9a01"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    return real_store(tmp_path_factory.mktemp("label"), recs=2, frames=4, runs=(("seed=1",), ("seed=2",)), names=("A", "B"))


def ok(res):
    assert res.exit_code == 0, res.problems
    assert validate_result(cli._envelope(res)) == []
    return res.result


def files_of(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob("*") if p.is_file()}


def test_a_label_changes_nothing_but_the_catalog_and_the_latest_counts(made):
    store, run_id = made["store"], made["run_ids"][0]
    before = files_of(Path(store))
    first = ok(app.label(store=store, run="A", training_run=TRAINING, checkpoint_name="last.ckpt", tags=["long range", "long range", ""]))
    assert first == {"status": "written", "run_id": run_id,
                     "label": {"training_run": TRAINING, "checkpoint_name": "last.ckpt", "tags": ["long range"], "remark": None}}
    after = files_of(Path(store))
    assert {k: after[k] for k in before} == before and all(k.startswith("catalog/") for k in set(after) - set(before))
    assert ok(app.label(store=store, run=run_id[:10], tags=["long range"]))["status"] == "nothing_to_do"
    second = ok(app.label(store=store, run="A", remark="lr halved", tags=[""]))["label"]
    assert second == {"training_run": TRAINING, "checkpoint_name": "last.ckpt", "tags": [], "remark": "lr halved"}
    assert len([e for e in catalog_entries(open_existing(store), "label") if e["run_id"] == run_id]) == 2


@pytest.mark.parametrize(("given", "word"), [
    ({}, "nothing to note"),
    ({"training_run": "r1"}, "belong together"),
    ({"checkpoint_name": "last.ckpt"}, "belong together"),
    ({"training_run": "../r1", "checkpoint_name": "last.ckpt"}, "--training-run"),
    ({"training_run": "r1\n", "checkpoint_name": "last.ckpt"}, "--training-run"),
    ({"training_run": "-r1", "checkpoint_name": "last.ckpt"}, "--training-run"),
    ({"training_run": "r1", "checkpoint_name": "a/last.ckpt"}, "--checkpoint-name"),
    ({"training_run": "r1", "checkpoint_name": "a\\last.ckpt"}, "--checkpoint-name"),
    ({"tags": ["a,b"]}, "--tag"),
    ({"tags": [str(i) for i in range(17)]}, "--tag"),
    ({"remark": "two\nlines"}, "--remark"),
    ({"remark": "x" * 301}, "--remark"),
])
def test_a_bad_value_is_refused_and_nothing_is_written(made, given, word):
    before = files_of(Path(made["store"]))
    res = app.label(store=made["store"], run="B", **given)
    assert res.exit_code == 2 and word in res.problems[0].text
    assert files_of(Path(made["store"])) == before


def test_an_unknown_run_is_refused(made):
    assert app.label(store=made["store"], run="nobody", tags=["x"]).exit_code == 2


def test_the_label_is_in_list_report_and_export_and_goes_along_with_take_run(made, tmp_path, capsys):
    store, run_id = made["store"], made["run_ids"][1]
    assert cli.main(["label", "--store", store, "--run", "B", "--training-run", TRAINING, "--checkpoint-name", "last.ckpt", "--tag", "x1", "--json"]) == 0
    capsys.readouterr()
    listed = ok(app.list_contents(store=store))
    imports = {i["id"]: i["label"] for m in listed["contents"]["models"] for i in m["imports"]}
    assert imports[run_id]["training_run"] == TRAINING and imports[run_id]["tags"] == ["x1"]
    res = ok(app.export(store=store, out=str(tmp_path / "out"), run=run_id))
    assert res["run_id"] == run_id
    assert f"Training run {TRAINING}, checkpoint file last.ckpt." in (tmp_path / "out" / "README.txt").read_text(encoding="utf-8")
    folder = str(tmp_path / "results" / "b")
    ok(app.link(store=folder, base=store))
    assert ok(app.take_run(from_store=store, run="B", store=folder))["status"] == "taken"
    assert ok(app.label(store=folder, run="B", tags=["x1"]))["status"] == "nothing_to_do"
    assert ok(app.take_run(from_store=store, run="B", store=folder))["status"] == "nothing_to_do"


def test_the_words_of_the_report_name_the_training_and_the_file():
    m = {"change_note": "checkpoint last.ckpt", "checkpoint": "0123456789ab", "training_run": short_run(TRAINING), "checkpoint_name": "last.ckpt"}
    assert checkpoint(m) == "training run 3f9a12c0, last.ckpt (0123456789ab)"
    assert checkpoint({**m, "training_run": None}) == "checkpoint last.ckpt (0123456789ab)"
    assert short_run("team:lane_v7") == "lane_v7" and len(short_run("x" * 80)) == 24 and short_run(None) == ""
