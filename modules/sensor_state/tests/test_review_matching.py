"""Corrections after the review of matching and questions (M1 to M8): every test has values worked out by hand and fails
without its fix. Scenes: see question_scenes.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from question_scenes import HOUR_12_FRAMES, frames_of, lead_boxes, make_store, run_and_match, scene, write_preds
from run_sources import NS, pbox

from sensor_state import app
from sensor_state.questions.ask import ask, parse_bands
from sensor_state.store import catalog_entries, open_existing, read_unit


# ---------------------------------------------------------------------------------------------------------------------- M1
def test_m1_more_false_alarms_is_not_better(tmp_path: Path):
    store = make_store(tmp_path, [scene(i) for i in range(20)])
    # A: one false id 10 m ahead in frames 1 and 2 of every recording (one episode each): 20 / (240 frames x 0.5 s) = 600 per hour
    a = run_and_match(store, write_preds(tmp_path / "a", frames_of(20, 12, lambda i, f: [*lead_boxes(), *([pbox(10.0, 0.0, 0.8, track=77)] if f in (1, 2) else [])])), "A")
    b = run_and_match(store, write_preds(tmp_path / "b", frames_of(20, 12, lambda i, f: lead_boxes())), "B")
    c = ask(store, "q7", match_sets=[a, b], rule="strict", draws=200)["comparison"]
    assert c["a"] == pytest.approx(600.0) and c["b"] == 0.0 and c["difference"] == pytest.approx(600.0)
    assert c["enough_data"] and c["p_a_better"] == 0.0  # A has MORE false episodes: it is never the better one
    assert ask(store, "q7", match_sets=[b, a], rule="strict", draws=200)["comparison"]["p_a_better"] == 1.0


# ---------------------------------------------------------------------------------------------------------------------- M2
def test_m2_equal_false_alarms_refuses_what_it_cannot_see(tmp_path: Path):
    store = make_store(tmp_path, [scene(0), scene(1)])
    a = write_preds(tmp_path / "a", frames_of(2, 12, lambda i, f: lead_boxes(0.9, (1, 3))))  # finds car 1 only: recall 12 / 24
    b = write_preds(tmp_path / "b", frames_of(2, 12, lambda i, f: [*lead_boxes(0.15, (1, 2, 3)), pbox(10.0, 0.0, 0.2, track=99)]))
    # a path score limit of 0.3 (asked for): the false box at 0.2 has no path facts, so B would look free of false alarms
    ma, mb = run_and_match(store, a, "A", path_score_min=0.3), run_and_match(store, b, "B", path_score_min=0.3)
    with pytest.raises(Exception, match=r"--path-score-min 0\.05"):
        ask(store, "q3", match_sets=[ma, mb], rule="strict", operating_point="equal_false_alarms", draws=200)
    # the default is the lowest stored score: the refusal does not arise in the normal case (DR-32)
    ma, mb = run_and_match(store, a, "A", path_score_min=None), run_and_match(store, b, "B", path_score_min=None)
    assert read_unit(open_existing(store), "match")[1]["path"]["score_min"] == pytest.approx(0.05)  # type: ignore[index]
    assert ask(store, "q3", match_sets=[ma, mb], rule="strict", operating_point="equal_false_alarms", draws=200)["comparison"]["threshold_b_median"]
    # with path facts for every stored box: B needs a threshold of 0.21 (above its false box), where its cars (0.15) are gone
    ma, mb = run_and_match(store, a, "A", path_score_min=0.05), run_and_match(store, b, "B", path_score_min=0.05)
    c = ask(store, "q3", match_sets=[ma, mb], rule="strict", operating_point="equal_false_alarms", draws=200)["comparison"]
    assert c["threshold_b_median"] == pytest.approx(0.21) and 0.4 < c["a"] < 0.7 and c["b"] == 0.0  # A finds car 1 only (labels near the path end are unknown)
    assert c["difference"] == pytest.approx(c["a"]) and c["p_a_better"] == 1.0


def test_m2_path_facts_reach_down_to_the_lowest_class_limit_or_below(tmp_path: Path):
    rules = tmp_path / "rules.toml"
    rules.write_text('[rule.cls]\ndistance_m = 2.0\nsame_class = true\nscore_min = 0.3\nscore_min_by_class = { Pedestrian = 0.1 }\n', encoding="utf-8")
    store = make_store(tmp_path, [scene(0)])
    ped = pbox(10.0, 0.0, 0.2, track=5, cls="Pedestrian", length=0.8, width=0.8)  # a false pedestrian in our lane, counted from 0.1
    ms = run_and_match(store, write_preds(tmp_path / "p", frames_of(1, 12, lambda i, f: [*lead_boxes(), ped])), "A",
                       path_score_min=None, rules=("cls",), rules_file=str(rules))
    assert read_unit(open_existing(store), "match")[1]["path"]["score_min"] == pytest.approx(0.05)  # type: ignore[index]  # the lowest stored score (DR-32)
    a = ask(store, "q7", match_sets=[ms], rule="cls", draws=200)["answers"][0]
    assert a["episodes"] == 1 and a["value"] == pytest.approx(1 / HOUR_12_FRAMES) and a["unknown_share"] == 0.0


# ---------------------------------------------------------------------------------------------------------------------- M3
def test_m3_a_comparison_uses_the_recordings_both_runs_were_evaluated_on(tmp_path: Path):
    store = make_store(tmp_path, [scene(i) for i in range(20)])
    # the same predictions in recordings 0-9; A has also 10-19, evaluated and empty (cars missed). B never saw 10-19
    a = run_and_match(store, write_preds(tmp_path / "a", {**frames_of(10, 12, lambda i, f: lead_boxes()),
                                                          **{i: [[] for _ in range(12)] for i in range(10, 20)}}), "A")
    b = run_and_match(store, write_preds(tmp_path / "b", frames_of(10, 12, lambda i, f: lead_boxes())), "B")
    res = ask(store, "q3", match_sets=[a, b], rule="strict", draws=200)
    c = res["comparison"]
    assert c["n_recordings_paired"] == 10 and c["n_recordings_only_a"] == 10 and c["n_recordings_only_b"] == 0
    own = [x["n_objects"] + x["n_unknown"] for x in res["answers"]]  # labels of the cohort or of unknown membership, per run
    assert c["n_objects_not_in_both"] == own[0] - own[1] > 240  # the lead cars of the 10 recordings only A evaluated (12 frames x 2 cars each, and more unknown ones)
    assert c["a"] == pytest.approx(1.0) and c["b"] == pytest.approx(1.0) and c["difference"] == 0.0 and c["p_a_better"] == 0.5
    assert res["enough_data"] is False and any("left out" in n for n in res["notes"])
    assert res["answers"][0]["value"] == pytest.approx(0.5)  # A alone: 10 of 20 recordings found


# ---------------------------------------------------------------------------------------------------------------------- M4, M6
@pytest.fixture(scope="module")
def equal_alarm_case(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str, str]:
    """20 recordings, cars (car 1 only) in 0-9 and none in 10-19. A finds the car and has one false episode in each of 0-9.
    B finds the car at 0.5 and has, in each of 10-19, a false box at 0.9 with a new id every frame (12 episodes per recording)."""
    tmp_path = tmp_path_factory.mktemp("equal")
    store = make_store(tmp_path, [*[scene(i, cars=(1,)) for i in range(10)], *[scene(i, cars=()) for i in range(10, 20)]])
    a = write_preds(tmp_path / "a", {**{i: [[*lead_boxes(0.9, (1,)), *([pbox(10.0, 0.0, 0.8, track=77)] if f in (1, 2) else [])] for f in range(12)] for i in range(10)},
                                      **{i: [[] for _ in range(12)] for i in range(10, 20)}})
    b = write_preds(tmp_path / "b", {**{i: [lead_boxes(0.5, (1,)) for _ in range(12)] for i in range(10)},
                                     **{i: [[pbox(10.0, 0.0, 0.9, track=100 + f)] for f in range(12)] for i in range(10, 20)}})
    return store, run_and_match(store, a, "A"), run_and_match(store, b, "B")


def test_m4_the_false_alarm_rate_is_over_every_recording(equal_alarm_case: tuple[str, str, str]):
    store, ma, mb = equal_alarm_case
    q7 = ask(store, "q7", match_sets=[ma, mb], rule="strict", draws=200)
    hours = 240 * 0.5 / 3600.0
    assert q7["answers"][0]["value"] == pytest.approx(10 / hours) and q7["answers"][1]["value"] == pytest.approx(120 / hours)  # 300 and 3600 per hour
    res = ask(store, "q3", match_sets=[ma, mb], rule="strict", operating_point="equal_false_alarms", draws=200)
    c = res["comparison"]
    # B makes 12 times the false alarms of A at every threshold up to 0.9: it gets 0.91, where its car (0.5) is gone
    assert c["threshold_b_median"] == pytest.approx(0.91)
    assert c["a"] == pytest.approx(1.0) and c["b"] == 0.0 and c["difference"] == pytest.approx(1.0)
    assert c["n_recordings_paired"] == 10 and c["n_recordings_drawn"] == 20  # cohort recordings count, all 20 are drawn


def test_m6_value_and_interval_of_an_answer_are_at_one_threshold(equal_alarm_case: tuple[str, str, str]):
    store, ma, mb = equal_alarm_case
    res = ask(store, "q3", match_sets=[ma, mb], rule="strict", operating_point="equal_false_alarms", draws=200)
    a, b = res["answers"]
    assert a["threshold"] is None and b["threshold"] == pytest.approx(0.91)  # the answer says which score it is at
    assert b["value"] == 0.0 and tuple(b["bootstrap"]["ci"]) == (0.0, 0.0)  # before: value 0.0 (at 0.91) in an interval at the release threshold (1.0, 1.0)


def test_m6_equal_false_alarms_is_for_recall_questions_of_two_match_sets(equal_alarm_case: tuple[str, str, str]):
    store, ma, mb = equal_alarm_case
    with pytest.raises(Exception, match="equal_false_alarms"):
        ask(store, "q7", match_sets=[ma, mb], rule="strict", operating_point="equal_false_alarms", draws=200)
    with pytest.raises(Exception, match="two match sets"):
        ask(store, "q3", match_sets=[ma], rule="strict", operating_point="equal_false_alarms", draws=200)


# ---------------------------------------------------------------------------------------------------------------------- M5
def test_m5_objects_outside_the_given_bands_are_in_no_band(tmp_path: Path):
    store = make_store(tmp_path, [scene(0, cars=(1, 4))])  # car 1 at 15 m (found), car 4 at 45 m (never predicted)
    ms = run_and_match(store, write_preds(tmp_path / "p", frames_of(1, 12, lambda i, f: lead_boxes(0.9, (1,)))), "A")
    wide = ask(store, "q3", match_sets=[ms], rule="strict", draws=200, bands=parse_bands("0,20,40"))["answers"][0]
    first, mid = wide["by_distance_band"]
    assert first["band_m"] == "0-20" and first["n_objects"] > 0 and first["value"] == 1.0  # car 1, always found
    assert mid["band_m"] == "20-40" and mid["n_objects"] == 0 and mid["value"] is None  # nobody is between 20 and 40 m (car 4 is at 45 m)
    assert wide["n_outside_bands"] == wide["n_objects"] - first["n_objects"] > 0  # the rows of car 4
    narrow = ask(store, "q3", match_sets=[ms], rule="strict", draws=200, bands=parse_bands("20,40"))["answers"][0]
    assert narrow["by_distance_band"][0]["n_objects"] == 0 and narrow["n_outside_bands"] == narrow["n_objects"]
    assert narrow["value"] == wide["value"] and 0.0 < wide["value"] < 1.0  # the overall value does not depend on the bands


# ---------------------------------------------------------------------------------------------------------------------- M7
def test_m7_append_latest_needs_a_named_model(tmp_path: Path):
    store = make_store(tmp_path, [scene(0), scene(1)])
    x = write_preds(tmp_path / "x", frames_of(1, 12, lambda i, f: lead_boxes()))
    y = write_preds(tmp_path / "y", {1: [[] for _ in range(12)]})
    first = app.add_run(store=store, reader="project_parquet", data=str(x), run_name="model X")
    assert first.exit_code == 0
    refused = app.add_run(store=store, reader="project_parquet", data=str(y), run_name="model Y", append="latest")
    assert refused.exit_code == 2 and "--checkpoint-sha256" in refused.problems[0].text
    assert len(catalog_entries(open_existing(store), "run")) == 1  # nothing was written
    # by run id it is allowed, but the unknown model is a problem, a note of the run, and a note of every answer made from it
    by_id = app.add_run(store=store, reader="project_parquet", data=str(y), run_name="model Y", append=first.result["run_id"])
    assert by_id.exit_code == 1 and [p.code for p in by_id.problems] == ["MODEL_UNKNOWN"]
    assert any("same model" in n for n in by_id.result["notes"])
    ms = app.match(store=store, run=by_id.result["run_id"], rules=["strict"]).result["match_set_id"]
    assert any("may mix the predictions of different models" in n for n in ask(store, "q3", match_sets=[ms], rule="strict", draws=200)["notes"])


# ---------------------------------------------------------------------------------------------------------------------- M8
def test_m8_a_recording_without_known_hours_is_out_of_the_numerator_too(tmp_path: Path):
    store = make_store(tmp_path, [scene(0), scene(1)])
    # recording 1 has ONE evaluated frame (no gap, no hours) with 5 false boxes of different ids in our lane
    five = [pbox(10.0 + k * 0.1, 0.0, 0.8, track=50 + k) for k in range(5)]
    ms = run_and_match(store, write_preds(tmp_path / "p", {0: [lead_boxes() for _ in range(12)], 1: [[*lead_boxes(), *five], *([None] * 11)]}), "A")
    a = ask(store, "q7", match_sets=[ms], rule="strict", draws=200)["answers"][0]
    assert a["hours"] == pytest.approx(HOUR_12_FRAMES) and a["n_recordings_unknown_hours"] == 1
    assert a["episodes"] == 0 and a["value"] == 0.0 and a["high"] == 0.0 and a["n_objects"] == 0  # not 5 episodes in 1/600 hour


def test_m8_hours_count_the_gap_between_labelled_frames(tmp_path: Path):
    # frames every 0.1 s, labelled every 5th (2 Hz): 12 labelled frames are 6 s, one false id in two of them is 1 episode
    store = make_store(tmp_path, [scene(0, frames=60, step=NS // 10, labelled_every=5)])
    per_frame: list[list[dict[str, Any]] | None] = [None] * 60
    for f in range(0, 60, 5):
        per_frame[f] = [*lead_boxes(), *([pbox(10.0, 0.0, 0.8, track=7)] if f in (10, 15) else [])]
    ms = run_and_match(store, write_preds(tmp_path / "p", {0: per_frame}, step=NS // 10), "A")
    a = ask(store, "q7", match_sets=[ms], rule="strict", draws=200)["answers"][0]
    assert a["hours"] == pytest.approx(HOUR_12_FRAMES) and a["episodes"] == 1 and a["value"] == pytest.approx(600.0)


# ----------------------------------------------------------------------------------------------------- consistency, random
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_comparison_with_itself_is_zero_and_swapping_flips_the_sign(tmp_path: Path, seed: int):
    rng = np.random.default_rng(seed)
    n_rec, n_frames = 5, 8
    store = make_store(tmp_path, [scene(i, frames=n_frames) for i in range(n_rec)])

    def preds(r: np.random.Generator) -> dict[int, list[list[dict[str, Any]]]]:
        out: dict[int, list[list[dict[str, Any]]]] = {}
        for i in range(n_rec):
            frames = []
            for _ in range(n_frames):
                cars = [c for c in (1, 2, 3) if r.random() < 0.6]
                extra = [pbox(10.0, 0.0, float(r.choice([0.4, 0.9])), track=int(r.integers(70, 73)))] if r.random() < 0.4 else []
                frames.append([*lead_boxes(float(r.choice([0.4, 0.9])), cars), *extra])
            out[i] = frames
        return out

    a = run_and_match(store, write_preds(tmp_path / "a", preds(rng)), "A")
    b = run_and_match(store, write_preds(tmp_path / "b", preds(rng)), "B")
    assert a != b
    for q in ("q3", "q7"):
        same = ask(store, q, match_sets=[a, a], rule="strict", draws=200)["comparison"]
        if same["difference"] is not None:
            assert same["difference"] == 0.0 and same["p_a_better"] == 0.5 and tuple(same["ci"]) == (0.0, 0.0)
        ab = ask(store, q, match_sets=[a, b], rule="strict", draws=200)["comparison"]
        ba = ask(store, q, match_sets=[b, a], rule="strict", draws=200)["comparison"]
        if ab["difference"] is None:
            assert ba["difference"] is None
            continue
        assert ab["difference"] == pytest.approx(-ba["difference"], abs=1e-12) and ab["a"] == pytest.approx(ba["b"])
        assert ab["p_a_better"] == pytest.approx(1.0 - ba["p_a_better"], abs=1e-12)
        assert ab["ci"][0] == pytest.approx(-ba["ci"][1], abs=1e-12) and ab["ci"][1] == pytest.approx(-ba["ci"][0], abs=1e-12)
        assert ab["n_recordings_paired"] == ba["n_recordings_paired"]
