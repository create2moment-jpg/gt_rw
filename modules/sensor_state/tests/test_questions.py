"""Path facts of boxes, the four questions and the statistics, with values worked out by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import reader_of
from run_sources import NS, pbox, write_saver_folder

import sensor_state
from sensor_state import app
from sensor_state.questions import stats
from sensor_state.questions.ask import ask
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points
from sensor_state.store import open_existing, read_group, read_unit

STEP = NS // 2


def _key(i: int) -> str:
    return f"{i + 1:064x}"


def _drive(i: int, frames: int = 12) -> SceneRecording:
    """Ego drives straight at 10 m/s. Car 1 stands 15 m ahead in our lane, car 2 30 m ahead in our lane, car 3 at (20, 3.5) in the
    next lane (all in car coordinates, so they drive along at ego speed)."""
    out = []
    for f in range(frames):
        labels = [box(1, (15.0, 0.0, 0.75)), box(2, (30.0, 0.0, 0.75)), box(3, (20.0, 3.5, 0.75))]
        out.append(SceneFrame(NS + f * STEP, labels, ego_at(5.0 * f, 0.0, 0.0, 10.0), radar_points([]), lidar_points([])))
    return SceneRecording(key=_key(i), frames=out)


def _pred_folder(path: Path, recs: int, frames: int, *, car2_every: int = 1, score: float = 0.9) -> Path:
    seqs: dict[str, Any] = {}
    for i in range(recs):
        listing = []
        for f in range(frames):
            boxes = [pbox(15.0, 0.0, score, track=1), pbox(20.0, 3.5, score, track=3)]
            if f % car2_every == 0:
                boxes.append(pbox(30.0, 0.0, score, track=2))
            listing.append((NS + f * STEP, boxes))
        seqs[_key(i)] = listing
    return write_saver_folder(path, seqs)


def _store(tmp_path: Path, recs: int, frames: int = 12) -> str:
    store = str(tmp_path / "store")
    assert sensor_state.build(out=store, reader=reader_of(*[_drive(i, frames) for i in range(recs)])).exit_code == 0
    return store


def test_bounds_by_hand():
    # 8 hits, 2 misses, unknown: 1 hit and 1 miss -> 0.80, low 8 / 11, high 9 / 11
    v, lo, hi = stats.bounds_ratio(8, 2, 1, 1)
    assert (v, lo, hi) == (pytest.approx(0.8), pytest.approx(8 / 11), pytest.approx(9 / 11))
    assert stats.bounds_ratio(0, 0, 0, 0) == (None, None, None)  # nothing known: unknown, not 0


def test_episodes_by_hand():
    # one id false in frames 1, 2, 4, 9 at 0.5 s: gaps 0.5, 1.0 bridged, 2.5 not -> 2 episodes (counted in the first frame)
    t = np.array([1, 2, 4, 9], dtype=np.int64) * 500_000_000
    e = stats.count_episodes(np.zeros(4, dtype=np.int64), np.full(4, 5.0), t, 1)
    assert e.per_recording.tolist() == [2.0] and e.false_frames.tolist() == [4.0] and e.longest_s == pytest.approx(1.5)
    # without a track number nothing is an episode (unknown, not one per box)
    n = stats.count_episodes(np.zeros(4, dtype=np.int64), np.full(4, np.nan), t, 1)
    assert n.per_recording.tolist() == [0.0] and n.without_track == 4
    # two recordings and two ids never mix
    m = stats.count_episodes(np.array([0, 1, 0]), np.array([1.0, 1.0, 2.0]), np.zeros(3, dtype=np.int64), 2)
    assert m.per_recording.tolist() == [2.0, 1.0]


def test_the_draws_are_paired_and_fixed():
    a, b = stats.draw_matrix(30, 500, 7), stats.draw_matrix(30, 500, 7)
    assert np.array_equal(a, b) and (a.sum(axis=1) == 30).all()
    assert not np.array_equal(a, stats.draw_matrix(30, 500, 8))
    assert stats.interval(np.array([np.nan] * 10)) is None


def test_prediction_path_equals_the_labels_path(tmp_path: Path):
    store = _store(tmp_path, 1)
    assert app.add_run(store=store, reader="project_parquet", data=str(_pred_folder(tmp_path / "p", 1, 12))).exit_code == 0
    res = app.match(store=store, rules=["strict"])
    assert res.exit_code == 0, res.problems
    loc = open_existing(store)
    ds, mm = read_unit(loc, "dataset")[1], read_unit(loc, "match")[1]  # type: ignore[index]
    motion = {r["object_key"]: r for r in read_group(loc, ds, "object_path").to_pylist()}
    objects = {r["object_key"]: r for r in read_group(loc, ds, "object").to_pylist()}
    path = {r["prediction_key"]: r for r in read_group(loc, mm, "prediction_path").to_pylist()}
    match = [r for r in read_group(loc, mm, "match").to_pylist() if r["result"] == "hit"]
    assert len(match) > 0
    compared = 0
    for r in match:
        label, p = motion[r["object_key"]], path[r["prediction_key"]]
        assert objects[r["object_key"]]["class"] == "PassengerCar"
        if label["path_status"] == "ok" and p["pred_path_status"] == "ok":
            compared += 1
            assert p["pred_path_offset_m"] == pytest.approx(label["path_offset_m"], abs=0.1)
            assert p["pred_road_place"] == label["road_place"] and p["pred_lane_rel"] == label["lane_rel"]
            assert p["pred_in_ego_path"] == label["in_ego_path"]
            assert p["pred_path_beyond_m"] == pytest.approx(label["path_beyond_m"], abs=0.1)
            assert p["pred_path_distance_m"] == pytest.approx(label["path_distance_m"], abs=0.1)
    assert compared >= 10
    # where the label has no path (beyond its end), the box has none either: unknown, not 0
    for r in match:
        if motion[r["object_key"]]["path_status"] != "ok":
            assert path[r["prediction_key"]]["pred_path_offset_m"] is None


def test_the_lead_car_question_by_hand(tmp_path: Path):
    store = _store(tmp_path, 2)
    # car 2 is found in every second frame only; cars 1 and 3 always
    assert app.add_run(store=store, reader="project_parquet", data=str(_pred_folder(tmp_path / "p", 2, 12, car2_every=2))).exit_code == 0
    assert app.match(store=store, rules=["strict"]).exit_code == 0
    loc = open_existing(store)
    ds, mm = read_unit(loc, "dataset")[1], read_unit(loc, "match")[1]  # type: ignore[index]
    motion = {r["object_key"]: r for r in read_group(loc, ds, "object_path").to_pylist()}
    objects = {r["object_key"]: r for r in read_group(loc, ds, "object").to_pylist()}
    hit = miss = unk = ext = 0
    for r in read_group(loc, mm, "match").to_pylist():
        if r["object_key"] is None:
            continue
        o, m = objects[r["object_key"]], motion[r["object_key"]]
        if o["class"] != "PassengerCar":
            continue
        if m["road_place"] is None:
            unk += 1
        elif m["road_place"] == "lane" and m["lane_rel"] == 0 and 0 <= m["path_distance_m"] <= 80:
            hit += r["result"] == "hit"
            miss += r["result"] != "hit"
            ext += m["path_beyond_m"] > 0
    res = ask(store, "q3", rule="strict", draws=200)
    a = res["answers"][0]
    assert a["n_objects"] == hit + miss and a["n_objects"] > 0 and a["n_tracks"] == 2 * 2 and a["n_recordings"] == 2
    assert a["value"] == pytest.approx(hit / (hit + miss)) and 0 < a["value"] < 1
    assert a["n_unknown"] == unk and a["unknown_share"] == pytest.approx(unk / (unk + hit + miss))
    assert a["low"] <= a["value"] <= a["high"] and a["unit"]
    assert a["extended_share"] == pytest.approx(ext / (hit + miss)) and ext > 0  # labels on the path extension are counted and shown
    assert not res["enough_data"] and res["answers"][0]["bootstrap"]["enough_data"] is False
    assert {b["band_m"] for b in a["by_distance_band"]} == {"0-20", "20-40", "40-60", "60-80", "80-inf"}
    assert sum(b["n_objects"] for b in a["by_distance_band"]) == a["n_objects"]
    # the same call twice gives the same answer (fixed seed), and an unknown question or rule is a usage error
    assert ask(store, "q3", rule="strict", draws=200) == res
    with pytest.raises(Exception, match="unknown question"):
        ask(store, "q99")
    with pytest.raises(Exception, match="no rule"):
        ask(store, "q3", rule="nope")


def test_false_boxes_in_our_way_are_episodes_per_hour(tmp_path: Path):
    store = _store(tmp_path, 1)
    seq = []
    for f in range(12):
        boxes = [pbox(15.0, 0.0, 0.9, track=1), pbox(30.0, 0.0, 0.9, track=2), pbox(20.0, 3.5, 0.9, track=3)]
        if f in (1, 2, 4, 9):  # one id, false, in our lane 10 m ahead
            boxes.append(pbox(10.0, 0.0, 0.8, track=77))
        seq.append((NS + f * STEP, boxes))
    write_saver_folder(tmp_path / "p", {_key(0): seq})
    assert app.add_run(store=store, reader="project_parquet", data=str(tmp_path / "p")).exit_code == 0
    assert app.match(store=store, rules=["strict"]).exit_code == 0
    a = ask(store, "q7", rule="strict", draws=200)["answers"][0]
    hours = 12 * 0.5 / 3600.0  # evaluated frames x the median gap between frames
    assert a["hours"] == pytest.approx(hours)
    assert a["episodes"] == 2 and a["false_frames"] == 4 and a["longest_episode_s"] == pytest.approx(1.5)
    assert a["value"] == pytest.approx(2 / hours) and a["n_tracks"] == 1


def test_enough_data_and_a_paired_comparison(tmp_path: Path):
    store = _store(tmp_path, 20)
    assert app.add_run(store=store, reader="project_parquet", data=str(_pred_folder(tmp_path / "pa", 20, 12)), run_name="A").exit_code == 0
    ra = read_unit(open_existing(store), "run")[0]  # type: ignore[index]
    assert app.add_run(store=store, reader="project_parquet", data=str(_pred_folder(tmp_path / "pb", 20, 12, car2_every=2)),
                       run_name="B").exit_code == 0
    rb = read_unit(open_existing(store), "run")[0]  # type: ignore[index]
    ma = app.match(store=store, run=ra, rules=["strict"], path_score_min=0.05).result["match_set_id"]
    mb = app.match(store=store, run=rb, rules=["strict"], path_score_min=0.05).result["match_set_id"]
    assert ma != mb
    res = ask(store, "q3", match_sets=[ma, mb], rule="strict", draws=400)
    c = res["comparison"]
    assert res["enough_data"] and c["enough_data"] and c["n_recordings_paired"] == 20
    assert res["answers"][0]["value"] == pytest.approx(1.0)
    assert c["difference"] > 0 and c["ci"][0] > 0 and c["p_a_better"] == 1.0  # A finds all, B half of car 2, in every recording
    eq = ask(store, "q3", match_sets=[ma, mb], rule="strict", operating_point="equal_false_alarms", draws=200)
    assert eq["comparison"]["operating_point"] == "equal_false_alarms" and eq["comparison"]["difference"] is not None
    # 19 recordings of the same run: not enough data
    few = _store(tmp_path / "x", 3)
    app.add_run(store=few, reader="project_parquet", data=str(_pred_folder(tmp_path / "pc", 3, 12)))
    app.match(store=few, rules=["strict"])
    assert ask(few, "q3", rule="strict", draws=200)["enough_data"] is False
