"""Subclasses count as their main class (DR-50), for new results and for runs that were imported before the rule."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from run_sources import H1, H2, NS, build_store, pbox, project_reader, write_saver_folder

from sensor_state import app
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points
from sensor_state.runs import run_store
from sensor_state.runs.readers import project_parquet
from sensor_state.store import open_existing, read_group, read_unit

SHA = "c" * 64


def _scene(key: str) -> SceneRecording:
    labels = [box(1, (20.0, 0.0, 0.75), cls="RidableVehicle"), box(2, (40.0, 0.0, 0.75), cls="LargeVehicle")]
    return SceneRecording(key=key, frames=[SceneFrame(NS + i * NS // 2, list(labels), ego_at(), radar_points([]), lidar_points([])) for i in range(2)])


def _saved(folder: Path, key: str) -> str:
    return str(write_saver_folder(folder, {key: [(NS, [pbox(20.1, 0.0, 0.9, cls="unknown_9"), pbox(40.1, 0.0, 0.8, cls="unknown_5"), pbox(10.0, 5.0, 0.7)])]}))


@pytest.fixture
def old_import(monkeypatch):
    """The import as it was before the rule: the names of the saver, no mark in the manifest."""
    with monkeypatch.context() as m:
        m.setattr(project_parquet, "main_class", lambda s: s)
        m.setattr(project_parquet, "own_name", lambda s: s)
        write: Any = run_store.write_run
        m.setattr(run_store, "write_run", lambda *a, **k: write(*a, **{**k, "more": None}))
        yield m


def test_the_reader_counts_a_subclass_as_its_main_class(tmp_path: Path):
    b = project_reader(Path(_saved(tmp_path / "p", H1))).boxes(H1)
    assert sorted(b.pred_class.tolist()) == ["LargeVehicle", "PassengerCar", "RidableVehicle"]
    assert sorted(b.source_class.tolist()) == ["Bicycle", "Bus", "PassengerCar"]


def test_an_old_run_is_corrected_when_it_is_matched_again(tmp_path: Path, old_import):
    store = build_store(tmp_path, _scene(H1))
    old = app.add_run(store=store, reader="project_parquet", data=_saved(tmp_path / "p", H1), checkpoint_sha256=SHA, run_name="night").result
    old_import.undo()
    # the match corrects on its own, whatever asked for it
    right = app.match(store=store, run=old["run_id"], rules=["strict"])
    assert right.exit_code == 0, right.problems
    assert right.result["results"]["strict"] == {"hit": 2, "false": 1}
    new = right.result["run_id"]
    assert new != old["run_id"] and right.result["status"] == "matched"
    loc = open_existing(store)
    made, kept = read_unit(loc, "run", new), read_unit(loc, "run", old["run_id"])
    assert made is not None and kept is not None
    doc, before = made[1], kept[1]
    assert doc["run_family_id"] == before["run_family_id"] and doc["appended_from"] == [old["run_id"]] and doc["run_name"] == "night"
    a, b = (read_group(loc, d, "prediction").to_pylist() for d in (before, doc))
    assert {r["pred_class"] for r in a} == {"unknown_9", "unknown_5", "PassengerCar"}, "the old run is as it was"
    assert [r["prediction_key"] for r in a] == [r["prediction_key"] for r in b] and {r["pred_source_class"] for r in b} == {"Bicycle", "Bus", "PassengerCar"}
    again = app.match(store=store, run=old["run_id"], rules=["strict"]).result
    assert again["status"] == "nothing_to_do" and again["run_id"] == new


def test_a_night_that_goes_on_after_the_update(tmp_path: Path, old_import):
    store = build_store(tmp_path, _scene(H1), _scene(H2))
    app.add_run(store=store, reader="project_parquet", data=_saved(tmp_path / "p1", H1), checkpoint_sha256=SHA)
    old_import.undo()
    grown = app.add_run(store=store, reader="project_parquet", data=_saved(tmp_path / "p2", H2), append="latest", checkpoint_sha256=SHA)
    assert grown.exit_code == 0 and grown.result["recordings"] == 2
    got = app.match(store=store, run=grown.result["run_id"], rules=["strict"])
    assert got.result["results"]["strict"] == {"hit": 4, "false": 2}
    # the same recording once more (a part that was interrupted between the import and its mark)
    twice = app.add_run(store=store, reader="project_parquet", data=_saved(tmp_path / "p1", H1), append=grown.result["run_id"], checkpoint_sha256=SHA)
    assert twice.exit_code == 0, twice.problems


def test_a_run_without_subclasses_stays_the_same(tmp_path: Path, old_import):
    store = build_store(tmp_path, _scene(H1))
    data = str(write_saver_folder(tmp_path / "p", {H1: [(NS, [pbox(20.1, 0.0, 0.9, cls="RidableVehicle")])]}))
    old = app.add_run(store=store, reader="project_parquet", data=data, checkpoint_sha256=SHA).result
    old_import.undo()
    assert app.match(store=store, run=old["run_id"], rules=["strict"]).result["run_id"] == old["run_id"]
