"""``metrics`` and the fixed questions of ``ask`` are two ways to the same numbers: on random stores the recordings, the hours
(frames x median gap), the failed recordings, the thresholds and the "lead cars in lane" recall must agree."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from question_scenes import STEP, make_store, run_and_match, scene, write_preds
from run_sources import pbox

from sensor_state import app

LEAD_CARS = "class='PassengerCar' AND road_place='lane' AND lane_rel=0 AND path_distance_m BETWEEN 0 AND 80"


def random_store(tmp_path: Path, seed: int) -> str:
    rnd = random.Random(seed)
    n = rnd.randint(2, 4)
    scenes = [scene(i, frames=rnd.randint(6, 14), cars=rnd.choice([(1, 2, 3), (1, 2, 4), (1, 2), (2, 3, 4)])) for i in range(n)]
    store = make_store(tmp_path, scenes)
    per_rec = {}
    at = {1: (15.0, 0.0), 2: (30.0, 0.0), 3: (20.0, 3.5), 4: (45.0, 0.0)}
    for i, s in enumerate(scenes):
        frames = []
        for f in range(len(s.frames)):
            cars = [c for c in (1, 2, 3, 4) if rnd.random() < 0.8]
            boxes = [pbox(*at[c], rnd.choice([0.9, 0.5, 0.2]), track=c) for c in cars]
            if rnd.random() < 0.3:
                boxes.append(pbox(rnd.uniform(5, 40), rnd.choice([0.0, 0.3]), 0.8, track=70 + f))
            frames.append(boxes)
        per_rec[i] = frames
    run_and_match(store, write_preds(tmp_path / "p", per_rec), "A")
    return store


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_lead_cars_recall_recordings_and_thresholds_agree(tmp_path: Path, seed: int):
    store = random_store(tmp_path, seed)
    q = app.ask(store=store, question="q3", draws=100).result
    m = app.metrics(store=store, where=[LEAD_CARS])
    assert m.exit_code in (0, 1), m.problems
    a, b = q["answers"][0], m.result["answers"][0]
    assert b["counts"]["labels"] == a["n_objects"] and b["counts"]["recordings"] == a["n_recordings"]
    assert b["recall"]["value"] == pytest.approx(a["value"]) and b["recall"]["low"] == pytest.approx(a["low"]) and b["recall"]["high"] == pytest.approx(a["high"])
    assert a["n_recordings_failed"] == len([p for p in m.result["runs"][0]["problems"] if p.get("code") == "RECORDING_FAILED"]) == 0
    assert a["threshold"] is None or a["threshold"] == pytest.approx(m.result["operating_point"]["score_limit"])  # same limit for the same rule


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_hours_are_frames_times_the_median_gap(tmp_path: Path, seed: int):
    store = random_store(tmp_path, seed)
    q = app.ask(store=store, question="q7", draws=100).result["answers"][0]
    m = app.metrics(store=store, names=["in_our_way"]).result["answers"][0]
    frames = m["false_boxes"]["frames"]
    assert q["hours"] == pytest.approx(frames * (STEP / 1e9) / 3600.0)
