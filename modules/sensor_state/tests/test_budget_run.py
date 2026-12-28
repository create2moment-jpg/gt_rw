"""The command ``budget`` on a run: the same counts as ``metrics`` with and without an evaluation range, the sequences behind every class and band, what a wrong
question gets, and the text."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from contract_check import validate_result
from helpers import reader_of
from run_sources import NS, pbox, write_saver_folder
from why_fixtures import fbox, label, why_run

import sensor_state
from sensor_state import app, cli
from sensor_state.core.errors import BudgetMismatch, UsageError
from sensor_state.metrics import budget_run, engine
from sensor_state.metrics import numbers as nb
from sensor_state.metrics.budget_text import render_budget
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points

KEY = "a" * 64
RECS = tuple(f"r{i:02d}" for i in range(22))


def scene(recs: tuple[str, ...] = RECS, **kw: Any) -> Any:
    """Per sequence: a found car, a car with its box 2.5 m off, a hidden car without radar points, a pedestrian under the limit, a box on nothing. Every label
    has a found one of the same track in the next frame. The first two sequences also have a bus, and a bicycle box under the limit."""
    labels, boxes = [], []
    for r in recs:
        labels += [label("a", rec=r, box={"score": 0.9}), label("b", rec=r, x=50.0, y=9.0), label("c", rec=r, x=90.0, vis="hidden_by_traffic", radar=0, radar_moved=0),
                   label("d", rec=r, cls="Pedestrian", x=15.0, y=4.0, box={"score": 0.1})]
        boxes += [fbox("f", rec=r, x=52.5, y=9.0), fbox("g", rec=r, x=30.0, y=30.0)]
    for r in recs[:2]:
        labels.append(label("bus", rec=r, cls="LargeVehicle", x=70.0, y=-9.0))
        boxes.append(fbox("low", rec=r, cls="Bicycle", x=60.0, y=30.0, score=0.1))
    return why_run(labels, boxes, recs=recs, **kw)


def row(res: dict[str, Any], repair: str, cls: str = "all", band: str = "all") -> dict[str, Any]:
    return next(r for r in res["rows"] if (r["repair"], r["class"], r["band"]) == (repair, cls, band))


def told(res: dict[str, Any]) -> str:
    return " | ".join(m["text"] for m in res["messages"])


# ---------------------------------------------------------------------------------------------------------------------- a run
def test_the_repairs_of_a_run_and_the_same_numbers_as_metrics():
    run = scene()
    res = budget_run.compute("why", opened=run)
    want = engine.compute("why", opened=[run], by="class")["answers"][0]
    assert {k: res["today"][k] for k in ("labels", "tp", "fn", "fp")} == {k: want["counts"][k] for k in ("labels", "tp", "fn", "fp")}
    assert (res["today"]["f1"], res["today"]["interval"]) == (want["f1"]["value"], want["interval"]["interval"])
    assert [(row(res, i)["hits_added"], row(res, i)["false_removed"]) for i in ("place", "score", "nothing_near", "never_found")] == [(22, 22), (22, 0), (0, 22), (2, 0)]
    assert row(res, "no_support")["labels_left"] == 44  # the hidden car in both frames, found or not
    assert row(res, "place", "PassengerCar", "40-60")["hits_added"] == 22 and (res["verdict"]["state"], res["verdict"]["largest"]) == ("clear", ["place", "score"])
    assert json.loads(json.dumps(res)) == res


def test_every_class_and_band_draws_from_the_sequences_metrics_draws_from():
    run = scene()
    res = budget_run.compute("why", opened=run)
    for by, place in (("class", lambda g: (g, "all")), ("distance", lambda g: ("all", g))):
        groups = engine.compute("why", opened=[run], by=by, detail=True)["answers"][0]["by"]
        assert len(groups) >= 3
        for g in groups:
            n = g["interval"]["recordings"]
            assert n == (row(res, "place", *place(g["group"]))["sequences"] if n else 0), g["group"]
    assert row(res, "place", "LargeVehicle")["sequences"] == 2
    assert row(res, "place", "Bicycle")["sequences"] == 2  # only a box under the limit: metrics draws from it too


def test_other_counts_than_metrics_give_no_table(monkeypatch):
    honest = budget_run._scene

    def one_box_lost(*a: Any) -> Any:
        s, notes = honest(*a)
        free = np.flatnonzero(s.rows.is_box & ~s.rows.is_label)[0]
        s.rows.box_in[free] = nb.OUT
        return s, notes

    monkeypatch.setattr(budget_run, "_scene", one_box_lost)
    with pytest.raises(BudgetMismatch, match="not those of `metrics`") as e:
        budget_run.compute("why", opened=scene())
    first = e.value.details["differs"][0]
    assert (e.value.exit_code, e.value.code) == (1, "BUDGET_MISMATCH") and first["metrics"]["fp"] == first["budget"]["fp"] + 1


def test_a_selection_and_the_kinds_of_labels():
    run = scene(kinds={r: "auto" for r in RECS[:4]})
    res = budget_run.compute("why", opened=run, where=["class = 'Pedestrian'"])
    assert res["settings"]["label_kind"] == "manual" and "two kinds" in told(res) and res["today"]["sequences"] == 18
    assert (row(res, "score")["hits_added"], row(res, "place")["hits_added"]) == (18, 0)
    few = budget_run.compute("why", opened=run, label_kind="auto")
    assert few["today"]["sequences"] == 4 and few["verdict"]["state"] == "few_sequences" and row(few, "place")["d_f1"] is None and row(few, "place")["hits_added"] == 4


@pytest.mark.parametrize(("ask", "text"), [
    ({"score": 0.01}, "lowest"), ({"distance": 3.0}, "no rule with 3 m"), ({"where": ["camera_visibility = 'visible'"]}, "needs false boxes"),
    ({"runs": ["A", "B"]}, "for one run"), ({"where": ["SELECT 1"]}, "SELECT")])
def test_a_question_that_cannot_be_answered_says_why(ask, text):
    with pytest.raises(UsageError, match=text):
        budget_run.compute("why", opened=scene(RECS[:2]), **ask)


# --------------------------------------------------------------------------------------------------------------------- the sensors
@pytest.mark.parametrize(("current", "own", "reason"), [
    (SimpleNamespace(name="x", lidar=False), SimpleNamespace(name="y", lidar=True), "'y' has a lidar"), (None, None, "not known which sensors"),
    (SimpleNamespace(name="x", lidar=False), None, "")])
def test_who_has_a_lidar_or_no_known_sensors_gets_no_answer_about_support(current, own, reason):
    run: Any = SimpleNamespace(sensor=SimpleNamespace(current=SimpleNamespace(set=current, model=None), own=SimpleNamespace(set=None, model=own)))
    said = budget_run._lidar(run)
    assert reason in said and bool(said) == bool(reason)


# ------------------------------------------------------------------------------------------------------------------------ a store
LABELS = [box(1, (20.0, 0.0, 0.75)), box(2, (39.5, 0.0, 0.75)), box(3, (60.0, 0.0, 0.75)), box(4, (30.0, 8.0, 0.75), cls="Pedestrian")]
BOXES = [pbox(20.2, 0.0, 0.9, track=1), pbox(40.5, 0.0, 0.9, track=2), pbox(38.5, 0.0, 0.8, track=3), pbox(70.0, 0.0, 0.9, track=4)]


def ok(res: Any) -> dict[str, Any]:
    assert res.exit_code == 0, res.problems
    assert validate_result(cli._envelope(res)) == []
    return res.result


@pytest.fixture
def store(tmp_path: Path) -> str:
    frames = [SceneFrame(NS + i * NS // 2, list(LABELS), ego_at(), radar_points([]), lidar_points([])) for i in range(2)]
    out = str(tmp_path / "store")
    assert sensor_state.build(out=out, reader=reader_of(SceneRecording(key=KEY, frames=frames))).exit_code == 0
    write_saver_folder(tmp_path / "pred", {KEY: [(NS, BOXES), (NS + NS // 2, BOXES)]})
    return out


def matched(store: str, **kw: Any) -> str:
    ok(app.add_run(store=store, data=str(Path(store).parent / "pred"), run_name="A", checkpoint_sha256=KEY, **kw))
    ok(app.match(store=store))
    return store


def test_without_a_range_the_warning_of_metrics_and_nothing_is_written(store):
    matched(store)
    before = {p: p.stat().st_mtime_ns for p in Path(store).rglob("*") if p.is_file()}
    res = ok(app.budget(store=store))
    assert (res["today"]["tp"], res["today"]["fn"], res["today"]["fp"]) == (4, 4, 4) and "evaluation range unknown" in told(res)
    assert (row(res, "nothing_near")["false_removed"], row(res, "rest_beside_found")["untouched_false"]) == (2, 2)  # the box at 70 m; the one at 38.5 m is beside a car
    assert {p: p.stat().st_mtime_ns for p in Path(store).rglob("*") if p.is_file()} == before


def test_labels_outside_the_range_take_no_part_but_are_still_there(store):
    matched(store, evaluation_range=["39"])  # the car at 39.5 m is outside, the box at 38.5 m inside
    res = ok(app.budget(store=store))
    assert (res["today"]["tp"], res["today"]["fn"], res["today"]["fp"]) == (2, 2, 2) and "evaluation range unknown" not in told(res)
    assert (row(res, "nothing_near")["false_removed"], row(res, "place")["hits_added"], row(res, "rest_outside")["untouched_false"]) == (0, 0, 2)


def test_any_class_and_four_metres_leave_out_a_repair(store):
    matched(store)
    assert "class" not in {r["repair"] for r in ok(app.budget(store=store, any_class=True))["rows"]}
    assert "place" not in {r["repair"] for r in ok(app.budget(store=store, distance=4.0))["rows"]}


def test_the_command_line(store, capsys, monkeypatch):
    matched(store)
    assert cli.main(["budget", "--store", store, "--run", "A", "--distance", "1", "--where", "x_m > 0"]) == 0
    text = capsys.readouterr().out
    assert "Counts only" in text and "match distance 1 m" in text and "F1 gain" not in text
    assert cli.main(["budget", "--store", store, "--run", "A", "--run", "A"]) == 2
    capsys.readouterr()

    def differs(*_: Any) -> None:
        raise BudgetMismatch("other counts", {"differs": []})

    monkeypatch.setattr(budget_run, "_check", differs)
    assert cli.main(["budget", "--store", store]) == 1
    said = capsys.readouterr()
    assert "BUDGET_MISMATCH" in said.err and "found" not in said.out


# ------------------------------------------------------------------------------------------------------------------------- the text
def test_the_text_has_the_largest_repair_first_and_says_what_the_numbers_are():
    text = render_budget(budget_run.compute("why", opened=scene()))
    assert text.index("boxes in the right place") < text.index("scores high enough") < text.index("no boxes on nothing")
    for part in ("upper limits and do not add up", 'Clearly the two largest repairs of the model: "boxes in the right place" and "scores high enough"', "not which of them is first", "PassengerCar 40-60 m (+22 found, -22 false)"):
        assert part in text


def test_the_text_of_an_open_order_a_wrong_measurement_and_nothing_to_do():
    res = budget_run.compute("why", opened=scene())
    text = render_budget({**res, "verdict": {**res["verdict"], "state": "not_separated", "largest": []}, "ruler_first": ["no_support"]})
    assert "not separated" in text and text.index("Correct the measurement first") < text.index("not separated")
    assert '"scores high enough". The other one is not separated' in render_budget({**res, "verdict": {**res["verdict"], "state": "one_clear", "largest": ["score"]}})
    perfect = render_budget(budget_run.compute("why", opened=why_run([label("a", box={"score": 0.9})])))
    assert "nothing to repair" in perfect and "add up" not in perfect
    assert "Make the selection wider" in render_budget(budget_run.compute("why", opened=scene(RECS[:2]), where=["class = 'Tram'"]))


# ---------------------------------------------------------------------------------------------- what the largest repair really means
def low_scores(own: float = 0.01, elsewhere: float = 0.01, strong_boxes: bool = False) -> Any:
    """20 sequences with 7 cars: 3 found, 4 with only a box 1.8 m off that has the score ``own``; 20 boxes with nothing near. ``strong_boxes``: the 4 cars also
    have a box at 0.9, 3 m off."""
    labels, boxes = [], []
    for r in RECS[:20]:
        labels += [label(f"c{i}", rec=r, x=20.0 * i, solo=True, box={"score": 0.9} if i < 4 else {"score": own, "x": 20.0 * i + 1.8}) for i in range(1, 8)]
        boxes += [fbox(f"e{i}", rec=r, x=5.0 * i, y=40.0, score=elsewhere) for i in range(20)]
        boxes += [fbox(f"s{i}", rec=r, x=20.0 * i, y=3.0, score=0.9) for i in range(4, 8) if strong_boxes]
    return why_run(labels, boxes, recs=RECS[:20], score_min=0.01)


def test_the_score_repair_beside_the_best_lower_limit():
    res = budget_run.compute("why", opened=low_scores())
    r, text = row(res, "score"), render_budget(res)
    assert (r["d_f1"], r["under_half"], r["limit_best"], r["limit_f1"]) == (pytest.approx(0.4), 80, 0.01, pytest.approx(14 / 34)) and res["verdict"]["largest"] == ["score"]
    for part in ("80 of these 80 boxes have less than half the score limit", "does not help: best F1 0.412 at limit 0.01 (today 0.600)", "a lower limit alone does not help",
                 "simply lowering the limit also adds false boxes"):
        assert part in text
    text = render_budget(budget_run.compute("why", opened=low_scores(0.25)))  # 7 hits and no false box at 0.25
    assert "for all boxes: best F1 1.000 at limit 0.25 (today 0.600)" in text and "try the score limit first. 0.25 for all boxes gives +0.400 of the +0.400 without a training" in text


def test_the_best_lower_limit_is_what_metrics_counts_there():
    run = scene()
    r = row(budget_run.compute("why", opened=run), "score")
    f1 = {k / 100: engine.compute("why", opened=[run], score=k / 100)["answers"][0]["f1"]["value"] for k in range(5, 30)}
    assert r["limit_f1"] == pytest.approx(max(f1.values())) and f1[r["limit_best"]] == pytest.approx(r["limit_f1"])
    odd = budget_run.compute("why", opened=low_scores(0.29, 0.285))  # a score on a step belongs to it, one between two steps to the lower one
    assert (row(odd, "score")["limit_best"], row(odd, "score")["limit_f1"]) == (0.29, pytest.approx(1.0))


def test_two_repairs_of_the_same_objects_are_said_to_be_one():
    res = budget_run.compute("why", opened=low_scores(strong_boxes=True))
    assert res["verdict"]["overlap"] == {"labels": 80, "of_labels": 80, "boxes": 0, "of_boxes": 0, "same": True}
    assert "80 of the 80 objects are the same: treat them as one" in render_budget(res)


def test_a_large_rest_is_shown_with_its_reasons_and_a_warning():
    labels, boxes = [], []
    for r in RECS[:20]:
        labels += [label("a", rec=r, solo=True, box={"score": 0.9}), label("b", rec=r, x=60.0, solo=True)]
        boxes += [fbox("p", rec=r, x=63.0), fbox("n", rec=r, x=10.0, y=30.0), *(fbox(f"o{i}", rec=r, x=30.0 + 0.1 * i, cls="Pedestrian") for i in range(3))]
    text = render_budget(budget_run.compute("why", opened=why_run(labels, boxes, recs=RECS[:20])))
    assert "in no line above: 60" in text and "60: a box of another class on an object that is found" in text
    assert 'warning: 60 false boxes are in no repair, more than "no boxes on nothing" removes (20)' in text
