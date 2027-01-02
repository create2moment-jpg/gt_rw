"""The evaluation range (DR-45): what lies outside counts nowhere, the project's order (first the range, then the matching), set afterwards without a GPU,
two runs with different ranges, a range per class, and stores without one."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from contract_check import validate_result
from helpers import reader_of
from run_sources import NS, pbox, write_saver_folder

import sensor_state
from sensor_state import app, cli
from sensor_state.core.errors import UsageError
from sensor_state.core.eval_range import EvalRange, Grid, common
from sensor_state.metrics.rows import open_run
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points
from sensor_state.store import catalog_entries, open_existing, read_unit

KEY = "a" * 64


def ok(res: Any) -> dict[str, Any]:
    assert res.exit_code == 0, res.problems
    assert validate_result(cli._envelope(res)) == []
    return res.result


def files_of(folder: str) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(folder).rglob("*") if p.is_file()}


# cars at 20, 39.5 and 60 m, a pedestrian at 30 m. The model finds the first; near the border its better box is outside of 40 m, the second one inside
LABELS = [box(1, (20.0, 0.0, 0.75)), box(2, (39.5, 0.0, 0.75)), box(3, (60.0, 0.0, 0.75)), box(4, (30.0, 8.0, 0.75), cls="Pedestrian")]
BOXES = [pbox(20.2, 0.0, 0.9, track=1), pbox(40.5, 0.0, 0.9, track=2), pbox(38.5, 0.0, 0.8, track=3), pbox(70.0, 0.0, 0.9, track=4)]


@pytest.fixture
def store(tmp_path: Path) -> str:
    frames = [SceneFrame(NS + i * NS // 2, list(LABELS), ego_at(), radar_points([]), lidar_points([])) for i in range(2)]
    out = str(tmp_path / "store")
    assert sensor_state.build(out=out, reader=reader_of(SceneRecording(key=KEY, frames=frames))).exit_code == 0
    write_saver_folder(tmp_path / "pred", {KEY: [(NS, BOXES), (NS + NS // 2, BOXES)]})
    return out


def add(store: str, name: str = "A", **kw: Any) -> dict[str, Any]:
    return ok(app.add_run(store=store, data=str(Path(store).parent / "pred"), run_name=name, checkpoint_sha256=name.lower() * 64, **kw))


def counts(store: str, runs: tuple[str, ...] = ("A",), i: int = 0) -> tuple[int, int, int]:
    c = ok(app.metrics(store=store, runs=runs))["answers"][i]["counts"]
    return c["labels"], c["tp"], c["fp"]


def texts(res: dict[str, Any], level: str = "warning") -> str:
    return " | ".join(m["text"] for m in res["messages"] if m["level"] == level)


# ------------------------------------------------------------------------------------------------------------------- the value
def test_one_number_or_one_per_class():
    r = EvalRange.parse(["100", "Pedestrian=60", "Bicycle=100"])
    assert r is not None and r.doc() == {"all_m": 100.0, "by_class": {"Pedestrian": 60.0}} and r.words() == "100 m (Pedestrian 60 m)"
    assert EvalRange.parse([]) is None and EvalRange.from_doc(None) is None and EvalRange.from_doc(r.doc()) == r
    cls = np.array(["PassengerCar", "Pedestrian", "Pedestrian", None], dtype=object)
    assert r.inside(np.array([80.0, 80.0, 36.0, 99.0]), np.array([60.0, 0.0, 48.0, 0.0]), cls).tolist() == [False, False, False, True]  # 100 and 60 themselves are outside


@pytest.mark.parametrize("given", [["0"], ["-5"], ["nan"], ["inf"], ["far"], ["Pedestrian=60"], ["100", "80"], ["100", "Pedestrian=x"], ["100", "=5"], [""]])
def test_a_bad_range_is_refused(given):
    with pytest.raises(UsageError, match="evaluation-range"):
        EvalRange.parse(given)


def test_the_common_range_is_the_smaller_one_of_every_class():
    a, b = EvalRange(100, {"Pedestrian": 60}), EvalRange(80, {"Bicycle": 90})
    assert common([a, b]) == EvalRange(80, {"Pedestrian": 60, "Bicycle": 90}) and common([a, None]) == a and common([None, None]) is None


def test_a_damaged_range_in_the_store_is_no_unknown_one():
    for doc in ("100", {"all_m": "far"}, {"all_m": None}, {"all_m": 100, "by_class": 5}, {"all_m": True}):
        with pytest.raises(UsageError):
            EvalRange.from_doc(doc)


# --------------------------------------------------------------------------------------------------------------- one run
def test_a_run_without_a_range_warns_everywhere_and_counts_far_labels_as_missed(store, tmp_path):
    add(store)
    m = ok(app.match(store=store))
    assert m["evaluation_range"] is None and "evaluation range unknown" in m["notes"][0]
    res = ok(app.metrics(store=store, runs=["A"]))
    assert "evaluation range unknown: labels far away count as missed" in texts(res) and "--evaluation-range" in texts(res)
    assert res["runs"][0]["evaluation_range"]["state"] == "unknown" and counts(store) == (8, 4, 4)
    for other in (app.weakspots, app.why):
        assert "evaluation range unknown" in texts(ok(other(store=store, runs=["A"])))
    assert "not known: objects far away count as missed" in ok(app.report(store=store, run="A", no_file=True))["html"]
    out = ok(app.export(store=store, out=str(tmp_path / "x"), run="A"))
    assert any("evaluation range unknown" in n for n in out["notes"]) and "valuation range unknown" in (tmp_path / "x" / "README.txt").read_text(encoding="utf-8")


def test_labels_and_boxes_outside_count_nowhere_and_are_shown(store, tmp_path):
    run = add(store, evaluation_range=["40"])
    assert run["evaluation_range"] == {"all_m": 40.0, "by_class": {}}
    m = ok(app.match(store=store))
    # per frame: the car at 60 m, the boxes at 40.5 and 70 m are outside; the car at 39.5 m is found by the box inside
    assert m["results"]["strict"] == {"hit": 4, "miss": 2, "outside_range": 6} and m["notes"] == []
    assert counts(store) == (6, 4, 0)
    res = ok(app.metrics(store=store, runs=["A"]))
    r = res["runs"][0]["evaluation_range"]
    assert (r["state"], r["text"], r["labels_outside"], r["boxes_outside"]) == ("known", "40 m", 2, 4)
    assert "judged within 40 m" in texts(res, "note") and "range" not in texts(res)
    why = ok(app.why(store=store, runs=["A"]))
    assert why["answers"][0]["misses"]["total"] == 2 and why["answers"][0]["false"]["total"] == 0
    page = ok(app.report(store=store, run="A", no_file=True))
    assert page["data"]["coverage"]["labels_outside_range"] == 2 and page["data"]["coverage"]["boxes_outside_range"] == 4
    assert "within 40 m of the car; 2 objects and 4 boxes outside are not counted" in page["html"]
    out = ok(app.export(store=store, out=str(tmp_path / "x"), run="A"))
    assert out["evaluation_range"]["text"] == "40 m" and "Judged within 40 m" in (tmp_path / "x" / "README.txt").read_text(encoding="utf-8")
    ask = ok(app.ask(store=store, question="q1"))
    assert ask["answers"][0]["outside_range"] == 0 and any("judged within 40 m of the car; 2 labels" in n for n in ask["notes"])  # none of the two is oncoming
    listed = ok(app.list_contents(store=store))
    assert listed["contents"]["models"][0]["imports"][0]["evaluation_range"] == "40 m" == listed["contents"]["matching"][0]["evaluation_range"]


def test_the_range_goes_first_and_the_matching_second_as_in_the_project(store):
    """Filtering the finished pairs instead would leave the car at 39.5 m without its box: the better box outside of the border had taken it."""
    add(store)
    ok(app.match(store=store))
    run = open_run(open_existing(store), None)
    pairs = run.con.execute("SELECT o.x_m, p.pred_x_m FROM match m JOIN objects o USING (object_key) JOIN prediction p USING (prediction_key) WHERE m.rule_id = 'strict'").fetchall()
    assert {round(b, 1) for a, b in pairs if a == 39.5} == {40.5}
    run.con.close()
    ok(app.match(store=store, evaluation_range=["40"]))
    run = open_run(open_existing(store), None)
    pairs = run.con.execute("SELECT o.x_m, p.pred_x_m FROM match m JOIN objects o USING (object_key) JOIN prediction p USING (prediction_key) WHERE m.rule_id = 'strict'").fetchall()
    assert {round(b, 1) for a, b in pairs if a == 39.5} == {38.5}
    run.con.close()


def test_a_range_per_class(store):
    add(store)
    m = ok(app.match(store=store, evaluation_range=["100", "Pedestrian=31"]))
    assert m["results"]["strict"]["outside_range"] == 2  # the pedestrian at (30, 8) is 31.05 m away; the car at 60 m stays
    assert counts(store) == (6, 4, 4)
    res = app.match(store=store, evaluation_range=["100", "Pedestrain=31"])
    assert res.exit_code == 1 and res.problems[0].code == "RANGE_CLASS_UNKNOWN" and "Pedestrain" in res.problems[0].text


# ---------------------------------------------------------------------------------------------------------- set it afterwards
def test_setting_it_afterwards_changes_the_numbers_and_no_file_that_was_there(store):
    run_id = add(store)["run_id"]
    first = ok(app.match(store=store))["match_set_id"]
    before = files_of(store)
    m = ok(app.match(store=store, run="A", evaluation_range=["40"]))
    after = files_of(store)
    assert m["status"] == "matched" and {k: after[k] for k in before} == before
    assert [e["evaluation_range"] for e in catalog_entries(open_existing(store), "evalrange")] == [{"all_m": 40.0, "by_class": {}}]
    unit = read_unit(open_existing(store), "run", run_id)
    assert counts(store) == (6, 4, 0) and unit is not None and unit[1]["evaluation_range"] is None
    assert ok(app.match(store=store, run="A", evaluation_range=["40"]))["status"] == "nothing_to_do" == ok(app.match(store=store, run="A"))["status"]
    assert len(catalog_entries(open_existing(store), "evalrange")) == 1
    old = ok(app.metrics(store=store, runs=[first]))
    assert old["runs"][0]["evaluation_range"]["state"] == "match_again" and "was set after these boxes were matched" in texts(old)


def test_the_entry_wins_over_the_manifest_and_going_back_uses_the_earlier_match_set(store):
    add(store, evaluation_range=["40"])
    first = ok(app.match(store=store))["match_set_id"]
    second = ok(app.match(store=store, evaluation_range=["100"]))
    assert second["match_set_id"] != first and counts(store) == (8, 4, 4)
    back = ok(app.match(store=store, evaluation_range=["40"]))
    assert (back["status"], back["match_set_id"]) == ("nothing_to_do", first) and counts(store) == (6, 4, 0)
    ids = [e["id"] for e in catalog_entries(open_existing(store), "match")]
    assert sorted(ids) == sorted({first, second["match_set_id"]}) and ids[-1] == first


def test_the_range_is_no_part_of_the_run_id_and_an_appended_run_has_it_too(store, tmp_path):
    a = add(store)["run_id"]
    again = add(store, evaluation_range=["40"])
    assert (again["status"], again["run_id"], again["evaluation_range"]) == ("nothing_to_do", a, {"all_m": 40.0, "by_class": {}})
    other = "c" * 64
    write_saver_folder(tmp_path / "more", {other: [(NS, BOXES)]})
    longer = ok(app.add_run(store=store, data=str(tmp_path / "more"), run_name="A", checkpoint_sha256="a" * 64, append="latest"))
    assert longer["appended_from"] == [a] and longer["evaluation_range"] == {"all_m": 40.0, "by_class": {}}


def test_a_results_folder_takes_the_range_along_and_the_base_stays_as_it_is(store, tmp_path):
    run_id = add(store)["run_id"]
    ok(app.match(store=store, evaluation_range=["40"]))
    base = files_of(store)
    mine = str(tmp_path / "mine")
    ok(app.link(base=store, store=mine))
    ok(app.take_run(from_store=store, run="A", store=mine))
    assert counts(mine) == (6, 4, 0) and ok(app.metrics(store=mine))["runs"][0]["evaluation_range"]["state"] == "known"
    assert ok(app.match(store=mine, run=run_id, evaluation_range=["25"]))["status"] == "matched" and counts(mine) == (2, 2, 0)
    assert files_of(store) == base and counts(store) == (6, 4, 0)


def test_a_store_from_before_still_opens_and_keeps_its_match_set(store):
    """Manifests of an older version have no `evaluation_range`; the match set of such a run keeps its id."""
    add(store)
    m = ok(app.match(store=store))
    for kind, rel in (("runs", "run"), ("matches", "match")):
        for f in Path(store, kind).glob("*/manifest.json"):
            doc = json.loads(f.read_text(encoding="utf-8"))
            assert doc.pop("evaluation_range", 0) is None, rel
            f.write_text(json.dumps(doc), encoding="utf-8")
    assert counts(store) == (8, 4, 4)
    assert ok(app.match(store=store)) == {"status": "nothing_to_do", "match_set_id": m["match_set_id"], "run_id": m["run_id"], "dataset_version": m["dataset_version"],
                                          "evaluation_range": None, "notes": m["notes"]}


# ------------------------------------------------------------------------------------------------------------------ two runs
def pair_of_runs(store: str, a: list[str], b: list[str]) -> None:
    """The same boxes twice, as two models with a range of their own."""
    for name, judged in (("A", a), ("B", b)):
        add(store, name, evaluation_range=judged)
        ok(app.match(store=store, run=name))


def match_as_told(store: str, res: Any) -> list[dict[str, Any]]:
    """Run the commands of a refused comparison, word for word."""
    made = []
    for m in res.result["match"]:
        assert f"`{m['command']}`" in res.problems[0].text
        a = cli.parser().parse_args([*shlex.split(m["command"]), "--store", store])
        made.append(ok(app.match(store=a.store, to_compare=a.to_compare, evaluation_range=a.evaluation_range, evaluation_grid=a.evaluation_grid, grid_cuts_boxes=a.grid_cuts_boxes)))
    return made


@pytest.mark.parametrize("wide", [["100"], []])
def test_different_ranges_give_no_comparison_until_both_are_matched_within_the_smaller_one(store, wide):
    """Identical boxes: cutting the finished pairs of A would show it worse (its better box outside had taken the label), so there is no number at all before."""
    pair_of_runs(store, wide, ["40"])
    alone = counts(store)
    ids = [ok(app.metrics(store=store, runs=[r]))["runs"][0]["match_set_id"] for r in "AB"]
    asks = [lambda: app.metrics(store=store, runs=["A", "B"]), lambda: app.why(store=store, runs=["B", "A"]), lambda: app.weakspots(store=store, runs=["A", "B"]),
            lambda: app.ask(store=store, question="q1", match_sets=ids)]
    for ask in asks:
        res = ask()
        assert (res.exit_code, res.problems[0].code) == (2, "RANGES_DIFFER") and set(res.result) == {"range", "range_text", "ranges", "match"}
        assert "different evaluation ranges" in res.problems[0].text and "matched within 40 m" in res.problems[0].text
        assert [m["match_set_id"] for m in res.result["match"]] == [ids[0]]
    page = ok(app.report(store=store, run="A", baseline="B", no_file=True))["data"]["compare"]
    assert "within different evaluation ranges" in page["skipped"] and page["kinds"] == [] and "--to-compare" in page["skipped"]

    made = match_as_told(store, asks[0]())
    assert [m["evaluation_range"]["all_m"] for m in made] == [40.0]
    both = ok(app.metrics(store=store, runs=["A", "B"]))
    assert both["answers"][0]["counts"] == both["answers"][1]["counts"] and both["answers"][0]["ap"] == both["answers"][1]["ap"]
    assert [both["answers"][0]["counts"][k] for k in ("labels", "tp", "fp")] == [6, 4, 0]
    assert all(r["b_minus_a"] == 0 for r in both["comparison"]["rows"] if r.get("b_minus_a") is not None)
    a, b = (r["evaluation_range"] for r in both["runs"])
    assert (a["to_compare"], b["to_compare"], a["text"], b["text"]) == (True, False, "40 m", "40 m") and texts(both) == ""
    assert "for this comparison only" in texts(both, "note")
    for ask in asks[1:]:
        ok(ask())
    # the match set of the comparison never answers for the run
    assert counts(store) == alone and [ok(app.metrics(store=store, runs=[r]))["runs"][0]["match_set_id"] for r in "AB"] == ids
    assert ok(app.metrics(store=store))["runs"][0]["match_set_id"] == ids[1] and ok(app.match(store=store, run="A"))["status"] == "nothing_to_do"
    told = ok(app.list_contents(store=store))["contents"]
    assert sorted(m["to_compare"] for m in told["matching"]) == [False, False, True]
    assert {i["evaluation_range"] for m in told["models"] for i in m["imports"]} == {"40 m", "100 m" if wide else None}


def test_three_different_ranges_give_one_refusal_that_lists_every_run_and_then_one_table(store):
    for name, judged in (("A", ["100"]), ("B", ["40"]), ("C", ["60"]), ("D", ["40"])):
        add(store, name, evaluation_range=judged)
        ok(app.match(store=store, run=name))
    res = app.metrics(store=store, runs=["A", "B", "C"])
    assert (res.exit_code, res.problems[0].code) == (2, "RANGES_DIFFER") and res.result["ranges"] == ["100 m", "40 m", "60 m"]
    text = res.problems[0].text
    assert "(A 100 m, B 40 m, C 60 m)" in text and "all must be matched within 40 m" in text and "Match run A and run C within that" in text
    assert [m["index"] for m in res.result["match"]] == [0, 2]
    # two that agree in front do not hide the third one
    assert [m["index"] for m in app.metrics(store=store, runs=["B", "D", "A"]).result["match"]] == [2]
    match_as_told(store, res)
    three = ok(app.metrics(store=store, runs=["A", "B", "C"]))
    assert [[m[k] for k in ("recall", "fp")] for m in three["many"][0]["models"]] == [[4 / 6, 0]] * 3 and three["many"][0]["ground"]["labels"] == 6
    assert [r["evaluation_range"]["to_compare"] for r in three["runs"]] == [True, False, True] and "run C: judged within 40 m" in texts(three, "note")
    for two_only in (app.why, app.weakspots):
        assert two_only(store=store, runs=["A", "B", "C"]).exit_code == 2


def test_with_ranges_per_class_both_runs_can_need_a_match_set(store):
    pair_of_runs(store, ["100", "Pedestrian=25"], ["40", "Pedestrian=60"])
    res = app.metrics(store=store, runs=["A", "B"])
    assert res.result["range"] == {"all_m": 40.0, "by_class": {"Pedestrian": 25.0}} and [m["index"] for m in res.result["match"]] == [0, 1]
    match_as_told(store, res)
    both = ok(app.metrics(store=store, runs=["A", "B"]))
    assert both["answers"][0]["counts"] == both["answers"][1]["counts"] and both["answers"][0]["counts"]["labels"] == 4


def test_a_match_set_for_comparisons_becomes_the_one_of_the_run_when_its_range_is_set(store, tmp_path):
    pair_of_runs(store, ["100"], ["40"])
    [made] = match_as_told(store, app.metrics(store=store, runs=["A", "B"]))
    assert counts(store) == (8, 4, 4)
    mine = str(tmp_path / "mine")  # another folder takes it along as what it is
    ok(app.link(base=store, store=mine))
    ok(app.take_run(from_store=store, run="A", store=mine))
    assert counts(mine) == (8, 4, 4)
    again = ok(app.match(store=store, run="A", evaluation_range=["40"]))
    assert (again["status"], again["match_set_id"]) == ("nothing_to_do", made["match_set_id"]) and counts(store) == (6, 4, 0)
    ok(app.take_run(from_store=store, run="A", store=mine))
    assert counts(mine) == (6, 4, 0)


def test_to_compare_takes_everything_else_from_the_match_set(store):
    pair_of_runs(store, ["100"], ["40"])
    ident = ok(app.metrics(store=store, runs=["A"]))["runs"][0]["match_set_id"]
    for wrong in ({}, {"evaluation_range": ["40"], "run": "A"}, {"evaluation_range": ["40"], "rules": ["strict"]}):
        assert app.match(store=store, to_compare=ident, **wrong).exit_code == 2
    assert app.match(store=store, to_compare="nope", evaluation_range=["40"]).exit_code == 2


def test_the_page_of_a_run_follows_its_own_range_beside_a_comparison(store):
    pair_of_runs(store, ["40"], ["100"])
    match_as_told(store, app.metrics(store=store, runs=["A", "B"]))
    page = ok(app.report(store=store, run="B", baseline="A", no_file=True))["data"]
    assert page["rules"]["evaluation_range"] == "100 m" and page["metrics"][0]["all"]["labels"] == 8 and page["compare"]["kinds"][0]["common"]["labels"] == 6
    assert any("within 40 m" in n["text"] and "for this comparison only" in n["text"] for n in page["notes"])


# ------------------------------------------------------------------------------------------------- one model in several parts
def _part(store: str, name: str, key: str, **kw: Any) -> dict[str, Any]:
    folder = Path(store).parent / name
    write_saver_folder(folder, {key: [(NS, BOXES)]})
    return ok(app.add_run(store=store, data=str(folder), run_name="A", checkpoint_sha256="a" * 64, append="latest", **kw))


def test_a_range_somebody_set_stays_when_the_run_goes_on(store):
    add(store)
    ok(app.match(store=store, evaluation_range=["40"]))
    longer = _part(store, "more", "c" * 64, evaluation_range=["100"])
    assert longer["evaluation_range"]["all_m"] == 40.0 and "40 m of this model stays, not 100 m" in " ".join(longer["notes"])
    again = _part(store, "more", "c" * 64, evaluation_range=["100"])  # the same part once more
    assert again["status"] == "nothing_to_do" and again["evaluation_range"]["all_m"] == 40.0
    third = _part(store, "third", "d" * 64, evaluation_range=["100"])
    assert third["evaluation_range"]["all_m"] == 40.0 and app.match(store=store).result["evaluation_range"]["all_m"] == 40.0
    assert app.match(store=store, evaluation_range=["100"]).result["evaluation_range"]["all_m"] == 100.0  # `match` is the way to change it


def test_parts_with_different_ranges_are_not_known_until_one_is_set(store):
    add(store, evaluation_range=["100"])
    longer = _part(store, "more", "c" * 64, evaluation_range=["150"])
    assert longer["evaluation_range"] is None and "different ranges (100 m and 150 m)" in " ".join(longer["notes"])
    m = app.match(store=store)
    assert m.result["evaluation_range"] is None and "100 m and 150 m" in m.result["notes"][0] and "Set the evaluation range" in m.result["notes"][0]
    assert "different ranges (100 m and 150 m)" in texts(ok(app.metrics(store=store)))
    assert app.match(store=store, evaluation_range=["100"]).result["evaluation_range"]["all_m"] == 100.0
    assert "different ranges" not in texts(ok(app.metrics(store=store)))


# --------------------------------------------------------------------------------------------------------------- the details
def test_a_box_outside_the_range_is_no_reason_for_a_miss(tmp_path):
    """The car at 39 m has one box near it, 2.5 m away and outside of 40 m: that box counts nowhere, so the car was missed with nothing there."""
    frames = [SceneFrame(NS, [box(1, (39.0, 0.0, 0.75)), box(2, (20.0, 0.0, 0.75))], ego_at(), radar_points([]), lidar_points([]))]
    out = str(tmp_path / "store")
    assert sensor_state.build(out=out, reader=reader_of(SceneRecording(key=KEY, frames=frames))).exit_code == 0
    write_saver_folder(tmp_path / "pred", {KEY: [(NS, [pbox(41.5, 0.0, 0.9, track=1), pbox(20.0, 0.0, 0.9, track=2)])]})
    add(out)
    ok(app.match(store=out))
    reasons = lambda: {k: v for k, v in ok(app.metrics(store=out))["answers"][0]["why_missed"].items() if v}  # noqa: E731
    assert reasons() == {"missed": 1, "position": 1}
    ok(app.match(store=out, evaluation_range=["40"]))
    assert reasons() == {"missed": 1, "nothing": 1}
    causes = ok(app.why(store=out))["answers"][0]["misses"]["causes"]
    assert {c["coarse"] for c in causes if c["n"]} == {"nothing"}
    from sensor_state.metrics import weakspots as W
    run = open_run(open_existing(out), None)
    W._pairs(run, "strict", None, run.lowest_stored)
    pop = W.gather_labels(run, W.build_dims(run, W.cfg.load(None)[0], []), run.lowest_stored, None)
    assert "nothing" in str(vars(pop)) and "position" not in str(vars(pop))
    run.con.close()


def test_a_class_without_a_range_has_the_one_of_its_parent():
    r = EvalRange(100, {"Pedestrian": 60})
    parents = {"Child": "Pedestrian", "Van": "PassengerCar"}
    assert [r.of(c, parents) for c in ("Child", "Pedestrian", "Van", "Bicycle", None)] == [60, 60, 100, 100, 100] and r.of("Child") == 100
    assert r.inside(np.array([80.0]), np.array([0.0]), np.array(["Child"], dtype=object), parents).tolist() == [False]


def test_the_page_says_where_the_range_comes_from(store):
    add(store, evaluation_range=["40"])
    ok(app.match(store=store))
    assert "came with the import" in " ".join(ok(app.report(store=store, no_file=True))["data"]["limits"])
    ok(app.match(store=store, evaluation_range=["50"]))
    page = ok(app.report(store=store, no_file=True))["data"]
    assert "was set for it after the import" in " ".join(page["limits"]) and "as in its own evaluation" not in " ".join(page["limits"])


# ----------------------------------------------------------------------------------------------------------------- the grid
GRID = (-96.0, 192.0, -48.0, 48.0)


@pytest.fixture
def wide(tmp_path: Path) -> str:
    """Cars at y = 47.9, 48.0 and 48.1 m, 20 m apart, each with a box 0.5 m closer to the middle (47.4, 47.5, 47.6), and a box at y = -60 with nothing there."""
    frames = [SceneFrame(NS, [box(i, (20.0 * i, y, 0.75)) for i, y in ((1, 47.9), (2, 48.0), (3, 48.1))], ego_at(), radar_points([]), lidar_points([]))]
    out = str(tmp_path / "store")
    assert sensor_state.build(out=out, reader=reader_of(SceneRecording(key=KEY, frames=frames))).exit_code == 0
    write_saver_folder(tmp_path / "pred", {KEY: [(NS, [*(pbox(20.0 * i, y - 0.5, 0.9, track=i) for i, y in ((1, 47.9), (2, 48.0), (3, 48.1))), pbox(20.0, -60.0, 0.9, track=4)])]})
    return out


def test_labels_beyond_the_grid_count_nowhere_and_boxes_stay_as_in_the_project(wide):
    add(wide, evaluation_range=["100"])
    ok(app.match(store=wide))
    assert counts(wide) == (3, 3, 1) and "grid of the model is not known" in texts(ok(app.metrics(store=wide)), "note")
    m = ok(app.match(store=wide, evaluation_grid=GRID))  # a grid alone: the range stays
    assert m["evaluation_range"] == {"all_m": 100.0, "by_class": {}, "grid": {"x_min": -96.0, "x_max": 192.0, "y_min": -48.0, "y_max": 48.0}}
    # 47.9 is inside, 48.0 is the open border, 48.1 outside: their boxes and the one at -60 are still judged, so all three are false
    assert counts(wide) == (1, 1, 3) and m["results"]["strict"]["outside_range"] == 2
    res = ok(app.metrics(store=wide))
    assert res["runs"][0]["evaluation_range"]["text"] == "100 m, x -96 to 192 m, 48 m to each side" and "a box beyond them still counts" in texts(res, "note")
    assert "not known" not in texts(res, "note")
    again = ok(app.match(store=wide, evaluation_range=["60"]))  # and a range alone keeps the grid
    assert again["evaluation_range"]["all_m"] == 60.0 and again["evaluation_range"]["grid"]["y_max"] == 48.0


def test_a_grid_needs_a_range_and_four_ordered_numbers(wide):
    res = app.add_run(store=wide, data=str(Path(wide).parent / "pred"), run_name="A", checkpoint_sha256="a" * 64, evaluation_grid=GRID)
    assert res.exit_code == 2 and "--evaluation-range METRES" in res.problems[0].text
    add(wide)
    assert app.match(store=wide, evaluation_grid=GRID).exit_code == 2
    for bad in ((1, 1, 0, 1), (0, 1, 5, 4), (0, 1, 2), (float("nan"), 1, 0, 1)):
        assert app.match(store=wide, evaluation_range=["100"], evaluation_grid=bad).exit_code == 2
    assert app.match(store=wide, evaluation_range=["100"], evaluation_grid=GRID, grid_cuts_boxes=True).exit_code == 2
    for doc in (5, {"x_min": 1}, {"x_min": 0, "x_max": "a", "y_min": 0, "y_max": 1}):
        with pytest.raises(UsageError):
            EvalRange.from_doc({"all_m": 100, "by_class": {}, "grid": doc})


def test_a_grid_in_words_as_arguments_and_where_the_range_ends_first():
    r = EvalRange(100, {"Pedestrian": 60}, Grid(*GRID))
    assert r.words() == "100 m (Pedestrian 60 m), x -96 to 192 m, 48 m to each side" and EvalRange.from_doc(r.doc()) == r
    a = cli.parser().parse_args(["match", "--store", "s", *r.arguments()])
    assert EvalRange.parse(a.evaluation_range, Grid(*a.evaluation_grid)) == r
    assert EvalRange(40, {}, Grid(*GRID)).words() == "40 m" and EvalRange(40, {}, Grid(*GRID)).agrees(EvalRange(40)) and not r.agrees(EvalRange(100, {"Pedestrian": 60}))
    assert EvalRange(90, {}, Grid(-96, 192, -16, 48)).words() == "90 m, y -16 to 48 m"


def test_the_common_part_of_two_grids():
    a, b = EvalRange(100, {}, Grid(-96, 192, -48, 48)), EvalRange(100, {}, Grid(-32, 96, -64, 64))
    assert common([a, b]) == EvalRange(100, {}, Grid(-32, 96, -48, 48, boxes=True)) and common([a, EvalRange(100)]) == EvalRange(100, {}, Grid(-96, 100, -48, 48, boxes=True))
    same = common([a, EvalRange(80, {}, Grid(-96, 192, -48, 48))])
    assert same == EvalRange(80, {}, Grid(-80, 80, -48, 48)) and common([a, EvalRange(40, {}, Grid(-32, 96, -64, 64))]) == EvalRange(40, {}, Grid(-32, 40, -40, 40, boxes=True))
    with pytest.raises(UsageError, match="no common part"):
        common([EvalRange(100, {}, Grid(0, 90, -48, 48)), EvalRange(100, {}, Grid(-90, 0, -48, 48))])


def test_two_runs_with_different_grids_are_compared_within_the_common_part(wide):
    """The same boxes; A is asked for the labels beyond 48 m and finds them. Without cutting its boxes too, those right boxes would become false ones."""
    for name, side in (("A", 64.0), ("B", 48.0)):
        add(wide, name, evaluation_range=["100"], evaluation_grid=(-96.0, 192.0, -side, side))
        ok(app.match(store=wide, run=name))
    alone = counts(wide, ("A",)), counts(wide, ("B",))
    assert alone == ((3, 3, 1), (1, 1, 3))
    res = app.metrics(store=wide, runs=["A", "B"])
    assert (res.exit_code, res.problems[0].code) == (2, "RANGES_DIFFER") and [m["index"] for m in res.result["match"]] == [0, 1]
    assert "64 m to each side" in res.problems[0].text and res.result["range"]["grid"]["boxes"] is True
    match_as_told(wide, res)
    both = ok(app.metrics(store=wide, runs=["A", "B"]))
    assert both["answers"][0]["counts"] == both["answers"][1]["counts"]
    assert [both["answers"][0]["counts"][k] for k in ("labels", "tp", "fp")] == [1, 1, 2]  # the boxes at 47.5 and 47.6 lie inside, their labels do not
    assert (counts(wide, ("A",)), counts(wide, ("B",))) == alone


def test_a_part_from_before_the_grid_was_kept_contradicts_nothing_but_another_grid_does(store):
    add(store, evaluation_range=["100"])
    longer = _part(store, "more", "c" * 64, evaluation_range=["100"], evaluation_grid=GRID)
    assert longer["evaluation_range"]["grid"]["y_max"] == 48.0 and not [n for n in longer["notes"] if "range" in n]
    other = _part(store, "third", "d" * 64, evaluation_range=["100"], evaluation_grid=(-96.0, 192.0, -32.0, 32.0))
    assert other["evaluation_range"] is None and "48 m to each side" in " ".join(other["notes"]) and "32 m to each side" in " ".join(other["notes"])
