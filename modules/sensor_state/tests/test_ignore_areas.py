"""Ignore areas count nowhere (DR-48): what is inside, pairs across the edge, old match sets, two runs; the two scores "found" and "right class"; and the
project's own order (taken out before the pairs), which only ``ap-check`` uses."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from contract_check import validate_result
from helpers import reader_of
from metrics_fixtures import case, hand_run
from run_sources import NS, pbox, write_saver_folder

import sensor_state
from sensor_state import app, cli
from sensor_state.core import ignore_areas as ia
from sensor_state.core.errors import AreasDiffer, UsageError
from sensor_state.metrics.engine import compute
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points
from sensor_state.runs import match_run
from sensor_state.store import catalog_entries, open_existing

KEY = "a" * 64


def ok(res: Any) -> dict[str, Any]:
    assert res.exit_code == 0, res.problems
    assert validate_result(cli._envelope(res)) == []
    return res.result


def texts(res: dict[str, Any], level: str = "warning") -> str:
    return " | ".join(m["text"] for m in res["messages"] if m["level"] == level)


# an area of 8 x 4 m around (30, 0): x 26 to 34, y -2 to 2
AREA = box(None, (30.0, 0.0, 0.75), (8.0, 4.0, 1.5), kind="ignore", cls=None, instance="area")
LABELS = [AREA, box(1, (10.0, 0.0, 0.75)), box(2, (30.0, 0.0, 0.75)), box(3, (34.5, 0.0, 0.75)), box(4, (28.0, 1.0, 0.75))]
BOXES = [pbox(10.1, 0.0, 0.9, track=1),    # hit, far from the area
         pbox(30.1, 0.0, 0.9, track=2),    # with the label inside: both count nowhere
         pbox(33.8, 0.0, 0.9, track=3),    # inside, but it belongs to the label outside at 34.5: stays a hit
         pbox(27.0, -1.5, 0.9, track=4),   # inside, of another class: its label is not there
         pbox(31.5, 1.5, 0.1, track=5),    # inside, under the score limit
         pbox(50.0, 0.0, 0.9, track=6)]    # a false box outside
BOXES[3]["class_name"] = "Pedestrian"


def make(tmp: Path, labels: list[Any], boxes: list[dict[str, Any]]) -> str:
    frame = SceneFrame(NS, labels, ego_at(), radar_points([]), lidar_points([]))
    out = str(tmp / "store")
    assert sensor_state.build(out=out, reader=reader_of(SceneRecording(key=KEY, frames=[frame]))).exit_code == 0
    write_saver_folder(tmp / "pred", {KEY: [(NS, boxes)]})
    ok(app.add_run(store=out, data=str(tmp / "pred"), run_name="A", checkpoint_sha256="a" * 64))
    return out


@pytest.fixture
def store(tmp_path: Path) -> str:
    return make(tmp_path, list(LABELS), BOXES)


def answer(store: str, **kw: Any) -> dict[str, Any]:
    return ok(app.metrics(store=store, runs=["A"], **kw))["answers"][0]


def test_inside_is_strict_and_turns_with_the_area():
    def at(x: float, y: float, yaw: float) -> bool:
        return bool(ia.inside(np.array([x]), np.array([y]), np.array([30.0]), np.array([0.0]), np.array([4.0]), np.array([2.0]), np.array([yaw]))[0])

    assert at(31.9, 0.9, 0.0) and not at(32.0, 0.0, 0.0) and not at(30.0, 1.0, 0.0)  # the edge is outside, as in the project
    assert not at(31.9, 0.0, 90.0) and at(30.0, 1.9, 90.0) and not at(30.0, 2.0 + 1e-6, -90.0)
    assert not at(math.nan, 0.0, 0.0) and not at(30.0, 0.0, math.nan)
    none = np.zeros(0)
    assert ia.inside(np.array([1.0]), np.array([1.0]), none, none, none, none, none).tolist() == [False]


def test_what_lies_in_an_area_counts_nowhere_whatever_the_rule_or_score(store):
    m = ok(app.match(store=store))
    assert m["ignore_areas"] == "out"
    assert {rule: got.get("false") for rule, got in m["results"].items()} == dict.fromkeys(m["results"], 1)  # the box at 50 m, under every rule
    assert m["results"]["strict"] == {"false": 1, "hit": 2, "ignored": 4}
    for kw in ({}, {"score": 0.05}, {"distance": 0.5}, {"distance": 1.0}, {"distance": 4.0}, {"any_class": True}):
        c = answer(store, **kw)["counts"]
        assert (c["labels"], c["fp"], c["tp"]) == (2, 1, 1 if kw.get("distance") == 0.5 else 2), kw
    res = ok(app.metrics(store=store, runs=["A"]))
    assert res["runs"][0]["ignore_areas"] == {"left_out": True, "labels": 2, "boxes": 2}
    assert "2 labels and 2 boxes lie in ignore areas and count nowhere" in texts(res, "note")
    assert ok(app.why(store=store, runs=["A"]))["answers"][0]["false"]["total"] == 1


def test_no_mode_but_out_can_answer_for_a_run(store):
    with pytest.raises(UsageError, match="count nowhere"):
        match_run.run_match(store, run_id=None, dataset_version=None, rules={}, matcher="greedy_center_bev", areas="off")


def _as_before(store: str) -> tuple[Path, str]:
    """The newest match set as an earlier version of the tool left it: without the field. Returns the file and its text, to put it back."""
    e = [x for x in catalog_entries(open_existing(store), "match")][-1]
    f = next(p for p in Path(store).rglob("*.json") if e["id"] in p.as_posix() and "ignore_areas" in p.read_text(encoding="utf-8"))
    text = f.read_text(encoding="utf-8")
    doc = json.loads(text)
    del doc["ignore_areas"]
    f.write_text(json.dumps(doc), encoding="utf-8")
    return f, text


def test_a_match_set_from_before_says_so_and_is_not_compared_with_a_new_one(store, tmp_path):
    ok(app.match(store=store))
    ok(app.add_run(store=store, data=str(tmp_path / "pred"), run_name="B", checkpoint_sha256="b" * 64))
    ok(app.match(store=store, run="B"))
    _as_before(store)
    res = ok(app.metrics(store=store, runs=["B"]))
    assert "matched before ignore areas were left out" in texts(res) and res["runs"][0]["ignore_areas"]["left_out"] is False
    both = app.metrics(store=store, runs=["A", "B"])
    assert both.exit_code == AreasDiffer.exit_code and both.problems[0].code == "AREAS_DIFFER" and [m["index"] for m in both.result["match"]] == [1]


def test_of_three_runs_every_one_from_before_is_named(store, tmp_path):
    ok(app.match(store=store))
    for name in "BC":
        ok(app.add_run(store=store, data=str(tmp_path / "pred"), run_name=name, checkpoint_sha256=name.lower() * 64))
        ok(app.match(store=store, run=name))
    _as_before(store)
    for runs, index in (("ABC", [2]), ("CAC", [0, 2])):
        res = app.metrics(store=store, runs=list(runs))
        assert res.problems[0].code == "AREAS_DIFFER" and [m["index"] for m in res.result["match"]] == index
    assert "run A and C were matched before" in res.problems[0].text


def test_two_old_match_sets_with_different_ranges_are_matched_again_not_sent_in_a_circle(store, tmp_path):
    ok(app.match(store=store, evaluation_range=["100"]))
    made = [_as_before(store)]
    ok(app.add_run(store=store, data=str(tmp_path / "pred"), run_name="B", checkpoint_sha256="b" * 64))
    ok(app.match(store=store, run="B", evaluation_range=["40"]))
    made.append(_as_before(store))
    both = app.metrics(store=store, runs=["A", "B"])
    assert both.problems[0].code == "AREAS_DIFFER" and [m["index"] for m in both.result["match"]] == [0, 1]
    for f, text in made:  # matched again
        f.write_text(text, encoding="utf-8")
    ranges = app.metrics(store=store, runs=["A", "B"])
    assert ranges.problems[0].code == "RANGES_DIFFER"
    for m in ranges.result["match"]:
        ok(app.match(store=store, to_compare=m["match_set_id"], evaluation_range=["40"]))
    assert ok(app.metrics(store=store, runs=["A", "B"]))["comparison"] is not None


def test_the_report_and_the_check_ask_for_a_new_match_too(store, tmp_path):
    ok(app.match(store=store))
    ok(app.add_run(store=store, data=str(tmp_path / "pred"), run_name="B", checkpoint_sha256="b" * 64))
    ok(app.match(store=store, run="B"))
    _as_before(store)
    page = app.report(store=store, run="A", baseline="B", no_file=True)
    assert page.exit_code == 0, page.problems
    assert "before ignore areas were left out" in json.dumps(page.result)
    assert app.ap_check(store=store, run="B", areas="off").exit_code == 2


def test_a_box_taken_along_under_another_rule_still_explains_a_miss(tmp_path):
    """The pedestrian box belongs to the car in the area only where the class does not matter; with the class it counts as false, beside a car nobody found."""
    ped = pbox(34.6, 0.0, 0.9, track=1)
    ped["class_name"] = "Pedestrian"
    store = make(tmp_path, [AREA, box(1, (33.5, 0.0, 0.75)), box(2, (36.1, 0.0, 0.75))], [ped])
    ok(app.match(store=store))
    a = answer(store)
    assert (a["detection"]["found"], a["detection"]["wrong_class"]) == (1, 1)
    assert (a["why_missed"]["class"], a["why_missed"]["nothing"]) == (1, 0)
    weak = ok(app.weakspots(store=store, runs=["A"], min_labels=1, min_recordings=1))
    assert weak["kind"] == "weakspots"


def test_a_label_in_an_area_explains_no_false_box(tmp_path):
    ped = pbox(34.6, 0.0, 0.9, track=1)
    ped["class_name"] = "Pedestrian"
    store = make(tmp_path, [AREA, box(1, (33.6, 0.0, 0.75)), box(2, (80.0, 0.0, 0.75))], [ped])
    ok(app.match(store=store))
    false = ok(app.why(store=store, runs=["A"]))["answers"][0]["false"]
    assert false["total"] == 1 and "neighbour_other_class" not in json.dumps([c for c in false["causes"] if c["n"]]), false


def test_the_export_leaves_the_hit_empty_for_what_counts_nowhere(store, tmp_path):
    import duckdb

    ok(app.match(store=store))
    ok(app.export(store=store, out=str(tmp_path / "out"), run="A"))
    f = next((tmp_path / "out").rglob("objects*.parquet"))
    rows = duckdb.connect().execute(f"SELECT match_result, match_hit FROM read_parquet('{f.as_posix()}') WHERE match_result IS NOT NULL").fetchall()
    assert {r for r in rows if r[0] == "ignored"} == {("ignored", None)} and ("hit", True) in rows


# ------------------------------------------------------------------------------------------------------------------ found and right class
def test_found_and_right_class_are_two_scores():
    run = hand_run([
        case(frame=1, label={"class": "Car", "distance": 10.0}, box={"class": "Car", "score": 0.9, "distance": 10.2}),                          # right
        case(frame=2, label={"class": "Car", "distance": 10.0}), case(frame=2, box={"class": "Ped", "score": 0.9, "distance": 11.0}),              # wrong class
        case(frame=3, label={"class": "Car", "distance": 10.0}), case(frame=3, box={"class": "Ped", "score": 0.1, "distance": 10.0}),              # box not shown: missed
        case(frame=4, label={"class": "Car", "distance": 10.0}), case(frame=4, box={"class": "Ped", "score": 0.9, "distance": 15.0}),              # too far: missed, false
        case(frame=5, label={"class": "Car", "distance": 10.0}), case(frame=5, label={"class": "Car", "distance": 11.0}), case(frame=5, box={"class": "Ped", "score": 0.9, "distance": 10.9}),  # one box, one object
    ])
    out = compute("hand", opened=[run], by="class")["answers"][0]
    d = out["detection"]
    assert (d["labels"], d["found"], d["right_class"], d["wrong_class"], d["boxes_on_nothing"]) == (6, 3, 1, 2, 1)
    assert (d["found_share"], d["right_class_share"], d["on_object_share"]) == pytest.approx((0.5, 1 / 3, 0.75))
    by = {g["group"]: g["detection"] for g in out["by"]}
    assert by["Car"]["found"] == 3 and by["Car"]["boxes_on_nothing"] == 0 and by["Ped"]["labels"] == 0 and by["Ped"]["found_share"] is None and by["Ped"]["boxes_on_nothing"] == 1
    assert out["counts"]["tp"] == d["right_class"] and out["counts"]["fp"] == d["wrong_class"] + d["boxes_on_nothing"]  # the two views add up


def test_with_any_class_there_is_no_second_score(store):
    ok(app.match(store=store))
    assert answer(store, any_class=True)["detection"] is None


# ------------------------------------------------------------------------------------------------------------------- the project's way
def test_the_check_copies_the_order_of_the_project(store):
    ok(app.match(store=store))
    before = [e["id"] for e in catalog_entries(open_existing(store), "match")]
    got = {mode: ok(app.ap_check(store=store, run="A", areas=mode)) for mode in ("off", "boxes", "labels", "boxes_and_labels")}
    cars = {m: r["as_project"]["classes"]["PassengerCar"] for m, r in got.items()}
    assert {m: c["labels"] for m, c in cars.items()} == {"off": 4, "boxes": 4, "labels": 2, "boxes_and_labels": 2}
    # the box inside that belongs to the label at 34.5 is gone before the pairs are made: that label is missed. Here it stays found
    assert cars["boxes_and_labels"]["ap"]["2"] < 1 and got["off"]["own"]["classes"]["PassengerCar"]["labels"] == 2
    assert got["off"]["own"] == got["boxes"]["own"] and got["off"]["own"]["match_set_id"] == before[0]
    assert answer(store)["counts"]["labels"] == 2, "the run is still answered by its own match set"
    assert app.ap_check(store=store, run="A", areas="out").exit_code == 2
