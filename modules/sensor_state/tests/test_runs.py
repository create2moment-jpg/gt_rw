"""Prediction reader, runs and match sets, with values worked out by hand."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from helpers import reader_of
from run_sources import NS, pbox, write_saver_folder

import sensor_state
from sensor_state import app
from sensor_state.core.errors import UsageError
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points
from sensor_state.runs import match_run, readers
from sensor_state.runs.options import build_params
from sensor_state.store import open_existing, read_group, read_unit

H1, H2 = "a" * 64, "b" * 64


def _reader(folder: Path, *options: str):
    spec = readers.discover()["project_parquet"]
    return spec.factory(str(folder), build_params(spec.params, list(options)))


def _scene(key: str = H1) -> SceneRecording:
    """Three evaluated-or-not frames with four cars: A (20, 0), B (40, 0), C (50, 0), D (60, 10, a pedestrian-sized car)."""
    labels = [box(1, (20.0, 0.0, 0.75)), box(2, (40.0, 0.0, 0.75)), box(3, (50.0, 0.0, 0.75)), box(4, (30.0, 8.0, 0.75))]
    frames = [SceneFrame(NS + i * NS // 2, list(labels), ego_at(), radar_points([]), lidar_points([])) for i in range(3)]
    return SceneRecording(key=key, frames=frames)


def _build(tmp_path: Path, *scenes: SceneRecording) -> str:
    store = str(tmp_path / "store")
    res = sensor_state.build(out=store, reader=reader_of(*scenes))
    assert res.exit_code == 0, res.problems
    return store


def _predictions(tmp_path: Path) -> Path:
    t = [NS + i * NS // 2 - 10_000_000 for i in range(3)]  # camera time is 10 ms before the label time
    frame0 = [pbox(20.5, 0.2, 0.9, yaw_deg=10.0, vx=1.0, track=7),  # hit on A
              pbox(10.0, 3.0, 0.6, track=8),  # false (no label near)
              pbox(60.0, 10.0, 0.1, track=9),  # below the strict limit (0.3), no label near: below_score without object
              pbox(50.2, 0.0, 0.2, track=10)]  # pair for C under the limit: C is below_score
    return write_saver_folder(tmp_path / "pred", {H1: [(t[0], frame0), (t[1], None), (t[2], [])]})


def test_the_reader_follows_the_saver_format(tmp_path: Path):
    r = _reader(_predictions(tmp_path))
    info = r.describe()
    assert info.limits.score_min == 0.05 and info.limits.max_boxes is None  # the saver does not store the head limit
    assert "range_x_min_m" in info.limits.unknown()
    assert r.recordings() == [H1]
    frames, boxes = r.frames(H1), r.boxes(H1)
    assert frames.n == 2 and boxes.n == 4  # frame 1 was never evaluated: not listed; frame 2 is evaluated and empty
    assert abs(boxes.yaw_deg[0] - 10.0) < 1e-9 or 10.0 in np.round(boxes.yaw_deg, 6)
    assert set(boxes.pred_class.tolist()) == {"PassengerCar"}


def test_the_reader_refuses_names_and_needs_frames(tmp_path: Path):
    folder = write_saver_folder(tmp_path / "p", {"some_recording_name": [(NS, [pbox(1, 1, 0.9)])]})
    r = _reader(folder)
    assert r.recordings() == []
    assert any(code == "RECORDING_NAME_REFUSED" for code, _ in r.issues())
    assert "some_recording_name" not in json.dumps(r.issues())
    with pytest.raises(UsageError, match=r"frames\.parquet"):
        _reader(write_saver_folder(tmp_path / "q", {H1: [(NS, [])]}, with_frames=False))


def test_the_reader_notices_a_cut_file_and_a_class_map(tmp_path: Path):
    folder = write_saver_folder(tmp_path / "p", {H1: [(NS, [pbox(1, 1, 0.9, cls="PassengerCar")])]}, total_override=5)
    r = _reader(folder, "class_map=PassengerCar=Car")
    assert any(code == "ROW_COUNT" for code, _ in r.issues())
    assert r.boxes(H1).pred_class.tolist() == ["Car"] and r.boxes(H1).source_class.tolist() == ["PassengerCar"]
    assert "Car" in r.describe().limits.classes  # type: ignore[operator]


def test_a_run_and_its_match_by_hand(tmp_path: Path):
    store = _build(tmp_path, _scene())
    run = app.add_run(store=store, reader="project_parquet", data=str(_predictions(tmp_path)), run_name="hand")
    assert run.exit_code == 0, run.problems
    assert run.result["recordings"] == 1 and run.result["evaluated_frames"] == 2 and run.result["predictions"] == 4
    again = app.add_run(store=store, reader="project_parquet", data=str(_predictions(tmp_path)), run_name="hand")
    assert again.result["status"] == "nothing_to_do" and again.result["run_id"] == run.result["run_id"]
    m = app.match(store=store, rules=["strict"])
    assert m.exit_code == 0, m.problems
    assert m.result["frames_linked"] == 2 and m.result["labelled_frames_not_evaluated"] == 1
    # frame 0: A hit, B and D miss, C below_score (pair at 0.2 < 0.3); 1 false box, 1 below_score box without a label.
    # frame 2 (evaluated, empty): 4 misses. Frame 1 (never evaluated): no row at all.
    assert m.result["results"]["strict"] == {"hit": 1, "miss": 6, "below_score": 2, "false": 1}
    loc = open_existing(store)
    unit = read_unit(loc, "match")
    assert unit is not None
    rows = read_group(loc, unit[1], "match").to_pylist()
    hit = next(r for r in rows if r["result"] == "hit")
    assert hit["x_error_m"] == pytest.approx(0.5) and hit["y_error_m"] == pytest.approx(0.2)
    assert hit["yaw_error_deg"] == pytest.approx(10.0, abs=1e-6) and hit["vx_error_m_s"] == pytest.approx(1.0)  # the car stands (track, ego standing): 1.0 - 0
    box_rows = [r for r in rows if r["object_key"] is None]
    assert sorted(r["result"] for r in box_rows) == ["below_score", "false"]
    nothing = app.match(store=store, rules=["strict"])
    assert nothing.result["status"] == "nothing_to_do"


def test_a_rule_below_what_the_run_kept_is_refused(tmp_path: Path):
    store = _build(tmp_path, _scene())
    app.add_run(store=store, reader="project_parquet", data=str(_predictions(tmp_path)))
    rules = tmp_path / "rules.toml"
    rules.write_text('[rule.too_low]\nscore_min = 0.01\n', encoding="utf-8")
    res = app.match(store=store, rules_file=str(rules))
    assert res.exit_code == 2 and "never saved" in res.problems[0].text


def test_a_run_grows_with_more_recordings(tmp_path: Path):
    store = _build(tmp_path, _scene(H1), _scene(H2))
    t = [NS + i * NS // 2 - 10_000_000 for i in range(3)]
    one = write_saver_folder(tmp_path / "p1", {H1: [(t[0], [pbox(20.0, 0.0, 0.9)])]})
    two = write_saver_folder(tmp_path / "p2", {H2: [(t[0], [pbox(20.0, 0.0, 0.9)])]})
    a = app.add_run(store=store, reader="project_parquet", data=str(one), checkpoint_sha256="c" * 64)
    b = app.add_run(store=store, reader="project_parquet", data=str(two), append="latest", checkpoint_sha256="c" * 64)
    assert b.exit_code == 0 and b.result["status"] == "appended" and b.result["recordings"] == 2
    assert b.result["run_family_id"] == a.result["run_family_id"] and b.result["run_id"] != a.result["run_id"]
    first = app.match(store=store, run=a.result["run_id"], rules=["strict"])
    both = app.match(store=store, run=b.result["run_id"], rules=["strict"])
    assert first.result["recordings"] == 1 and both.result["recordings"] == 2


def test_an_unknown_limit_stays_unknown_and_a_given_one_is_marked(tmp_path: Path):
    store = _build(tmp_path, _scene())
    res = app.add_run(store=store, reader="project_parquet", data=str(_predictions(tmp_path)), limits=["max_boxes=224"])
    assert res.result["limits"]["max_boxes"] == 224 and res.result["limits_source"]["max_boxes"] == "given"
    assert res.result["limits"]["range_x_max_m"] is None and "range_x_max_m" in res.result["unknown_limits"]
    bad = app.add_run(store=store, reader="project_parquet", data=str(_predictions(tmp_path)), limits=["score_min=0.5"])
    assert bad.exit_code == 2  # contradicts the manifest of the files


def test_a_recording_that_failed_is_matched_by_the_next_call(tmp_path: Path, monkeypatch):
    """An incomplete match set has its own id, so it is never taken for the finished one."""
    store = _build(tmp_path, _scene(H1), _scene(H2))
    assert app.add_run(store=store, reader="synthetic", data=store).exit_code == 0
    real, broken = match_run.match_recording, [True]

    def flaky(s, rec):
        if broken[0] and rec == H2:
            raise OSError("disk")
        return real(s, rec)

    monkeypatch.setattr(match_run, "match_recording", flaky)
    first = app.match(store=store)
    assert first.exit_code == 1 and first.result["recordings"] == 1
    assert [p.code for p in first.problems] == ["RECORDING_FAILED"]
    broken[0] = False
    second = app.match(store=store)
    assert second.exit_code == 0 and second.result["status"] == "matched" and second.result["recordings"] == 2
    assert second.result["match_set_id"] != first.result["match_set_id"]
    assert app.match(store=store).result["status"] == "nothing_to_do"


def test_match_in_worker_processes_gives_the_same_match_set(tmp_path: Path):
    a, b = _build(tmp_path / "a", _scene(H1), _scene(H2)), _build(tmp_path / "b", _scene(H1), _scene(H2))
    for s in (a, b):
        assert app.add_run(store=s, reader="synthetic", data=s).exit_code == 0
    one, two = app.match(store=a), app.match(store=b, workers=2)
    assert two.exit_code == 0, two.problems
    assert (one.result["match_set_id"], one.result["results"]) == (two.result["match_set_id"], two.result["results"])
