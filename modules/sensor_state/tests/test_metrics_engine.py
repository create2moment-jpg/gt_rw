"""``metrics`` on hand-made tables: the worked example of METRICS.md, the traps found in the older ``ask``, and consistency checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from metrics_fixtures import case, hand_run

from sensor_state.core.errors import UsageError
from sensor_state.metrics.engine import compute
from sensor_state.metrics.render import render_text

L0 = {"road_place": "lane", "lane_rel": 0}


def metrics(*runs, **kw: Any) -> dict[str, Any]:
    return compute("hand", opened=list(runs), **kw)


def example_run(**kw: Any):
    return hand_run([
        case(frame=1, label={**L0, "distance": 38.0}, box={"score": 0.8, **L0, "distance": 41.0}),      # found, box outside
        case(frame=2, label={**L0, "distance": 42.0}, box={"score": 0.7, **L0, "distance": 39.0}),      # label outside, box inside
        case(frame=3, label={**L0, "distance": 20.0}),                                                  # missed
        case(frame=4, box={"score": 0.6, **L0, "distance": 15.0}),                                      # false box
        case(frame=5, box={"score": 0.2, **L0, "distance": 15.0}),                                      # under the limit
        case(frame=6, label={"road_place": None, "lane_rel": None, "distance": 30.0}, box={"score": 0.9, **L0, "distance": 30.0}),  # unknown hit
    ], **kw)


# ------------------------------------------------------------------------------------------------------- worked example
def test_the_worked_example_of_the_design():
    out = metrics(example_run(), names=["my_lane"], where=["distance_m < 40"])
    a = out["answers"][0]
    assert (a["counts"]["tp"], a["counts"]["fn"], a["counts"]["fp"]) == (1, 1, 1)
    assert a["counts"]["unknown_hits"] == 1 and a["counts"]["unknown_misses"] == 0
    for k in ("recall", "precision", "f1"):
        assert a[k] == pytest.approx({"value": 0.5, "low": 0.5, "high": 2 / 3})
    assert a["edge"] == {"found_box_outside": 1, "box_inside_object_outside": 1, "box_inside_object_unknown": 1, "found_box_unknown": 0}
    assert out["operating_point"]["score_limit"] == 0.3 and out["operating_point"]["rule"] == "strict"
    text = render_text(out)
    assert "found, but box outside the selection: 1   box inside, but object outside: 1   (object unknown: 1)" in text
    assert "if unknown counted: 0.500 to 0.667" in text and "no 95 % interval: 1 recordings, 20 needed" in text


def test_the_score_limit_is_an_option_and_below_the_lowest_stored_is_refused():
    run = example_run()
    assert metrics(run)["answers"][0]["counts"]["tp"] == 3  # default 0.3: the pairs of 0.8, 0.7 and 0.9
    out = metrics(run, score=0.75)
    assert out["operating_point"]["score_given"] and out["answers"][0]["counts"]["tp"] == 2  # 0.8 and 0.9; the pair of 0.7 is a miss
    with pytest.raises(UsageError, match="below the lowest score the run stored"):
        metrics(run, score=0.01)
    with pytest.raises(UsageError, match="0 to 1"):
        metrics(run, score=1.5)


def test_per_class_release_limits_are_used_by_default():
    run = hand_run([case(frame=1, label={"class": "Car"}, box={"score": 0.4, "class": "Car"}), case(frame=2, label={"class": "Ped"}, box={"score": 0.4, "class": "Ped"})],
                   by_class={"Car": 0.5, "Ped": 0.3})
    a = metrics(run)["answers"][0]
    assert (a["counts"]["tp"], a["counts"]["fn"]) == (1, 1)


def test_unknown_membership_is_never_dropped_not_on_unknown_stays_unknown():
    run = hand_run([case(frame=1, label={**L0}, box={"score": 0.9, **L0}), case(frame=2, label={"road_place": None, "lane_rel": None}, box={"score": 0.9})])
    a = metrics(run, where=["NOT (road_place = 'lane' AND lane_rel = 0)"])["answers"][0]
    assert a["counts"]["labels"] == 0 and a["counts"]["unknown_hits"] == 1  # the unknown label is not outside, it is unknown
    assert a["unknown"] == {"labels": 1, "false_boxes": 0}


def test_a_box_without_path_facts_is_unknown_not_non_existent():
    run = hand_run([case(frame=1, label={**L0}, box={"score": 0.9, **L0}), case(frame=2, box={"score": 0.5, "no_path": True}),
                    case(frame=3, box={"score": 0.5, **L0})])
    a = metrics(run, names=["my_lane"])["answers"][0]
    assert a["counts"]["fp"] == 1 and a["counts"]["unknown_false"] == 1  # the box without path facts is in the range, not gone
    assert a["precision"]["low"] == pytest.approx(1 / 3) and a["precision"]["value"] == pytest.approx(0.5)
    assert a["false_boxes"]["high"] == 2


def test_below_score_boxes_not_supported_and_ignored_rows_and_unevaluated_frames_count_nowhere():
    run = hand_run([
        case(frame=1, label={}, box={"score": 0.9}),
        case(frame=2, box={"score": 0.1}),                                         # a box under the limit without label: not a miss, not a false box
        case(frame=3, label={}, result="not_supported"),
        case(frame=4, box={"score": 0.9}, result="ignored"),
        case(frame=5, label={}),                                                    # in a frame the run never evaluated
    ], evaluated=[("r1", 1), ("r1", 2), ("r1", 3), ("r1", 4)])
    a = metrics(run)["answers"][0]
    assert (a["counts"]["tp"], a["counts"]["fn"], a["counts"]["fp"]) == (1, 0, 0)


def test_what_only_labels_have_gives_recall_but_no_precision_f1_false_boxes_or_ap():
    run = hand_run([case(frame=1, label={"lidar_points": 9}, box={"score": 0.9}), case(frame=2, label={"lidar_points": 1}),
                    case(frame=3, label={"lidar_points": 9}), case(frame=4, box={"score": 0.9})])
    out = metrics(run, where=["lidar_points > 3"])
    a = out["answers"][0]
    assert (a["counts"]["tp"], a["counts"]["fn"]) == (1, 1) and a["counts"]["fp"] is None
    assert a["recall"]["value"] == pytest.approx(0.5)
    assert a["precision"]["value"] is None and a["f1"]["value"] is None and a["false_boxes"]["value"] is None and not a["ap"]["available"]
    assert any(m["text"] == "precision not defined: a false box has no lidar_points" for m in out["messages"])
    ok = metrics(run, where=["abs(heading_to_path_deg) < 90 OR heading_to_path_deg IS NULL"])["answers"][0]
    assert ok["precision"]["value"] is not None


def test_scene_parts_decide_the_frames_and_an_empty_answer_says_why():
    recs = {"hw": {"meta": {"is_highway": [True]}}, "city": {"meta": {"is_highway": [False]}}}
    cases = [case(rec="hw", frame=f, label={**L0}, box={"score": 0.9, **L0}) for f in (1, 2, 3)] + [case(rec="city", frame=f, label={**L0}) for f in (1, 2)]
    run = hand_run(cases, recordings=recs)
    hw = metrics(run, names=["highway"])["answers"][0]
    assert hw["counts"]["labels"] == 3 and hw["false_boxes"]["frames"] == 3
    mixed = metrics(run, where=["on_highway AND lane_rel = 0"])
    assert mixed["answers"][0]["false_boxes"]["frames"] == 5  # a mixed text does not reduce the frames ...
    assert any("mixes scene and object facts" in m["text"] for m in mixed["messages"])  # ... and the answer says so
    none = metrics(hand_run(cases[3:], recordings=recs), names=["highway"])
    assert none["answers"][0]["counts"]["labels"] == 0
    assert any(m["text"] == "0 labels: 0 of 1 recordings are highway, 0 unknown" for m in none["messages"])


def test_two_kinds_of_labels_are_never_mixed_in_one_number():
    run = hand_run([case(rec="m", label={}, box={"score": 0.9}), case(rec="a", label={}), case(rec="a", frame=2, label={}, box={"score": 0.9})],
                   recordings={"m": {"kind": "manual"}, "a": {"kind": "auto"}})
    answers = metrics(run)["answers"]
    assert [(a["label_kind"], a["counts"]["tp"], a["counts"]["fn"]) for a in answers] == [("auto", 1, 1), ("manual", 1, 0)]
    assert "[auto labels]" in render_text(metrics(run))


# ------------------------------------------------------------------------------------------------------------------ by
def test_by_distance_does_not_clip_objects_outside_the_bands_into_them():
    run = hand_run([case(frame=1, label={"distance": 10.0}, box={"score": 0.9, "distance": 10.0}), case(frame=2, label={"distance": 25.0}),
                    case(frame=3, label={"distance": 55.0}, box={"score": 0.9, "distance": 55.0}), case(frame=4, box={"score": 0.9, "distance": -1.0})])
    groups = {g["group"]: g for g in metrics(run, by="distance", bands=(0.0, 20.0, 40.0))["answers"][0]["by"]}
    assert set(groups) == {"0-20", "20-40", "outside 0-40 m"}
    assert (groups["0-20"]["tp"], groups["20-40"]["fn"], groups["outside 0-40 m"]["tp"]) == (1, 1, 1)
    assert groups["outside 0-40 m"]["fp"] == 1  # the box at -1 m is outside, not in the first band


def test_by_class_by_recording_and_a_label_only_column_and_an_unknown_one():
    run = hand_run([case(rec="r1", label={"class": "Car"}, box={"score": 0.9, "class": "Car"}), case(rec="r2", label={"class": "Ped", "camera_visibility": "full"}),
                    case(rec="r2", frame=2, box={"score": 0.9, "class": "Ped"})])
    by_class = {g["group"]: g for g in metrics(run, by="class")["answers"][0]["by"]}
    assert by_class["Car"]["tp"] == 1 and by_class["Ped"]["fn"] == 1 and by_class["Ped"]["fp"] == 1
    assert {g["group"] for g in metrics(run, by="recording_key")["answers"][0]["by"]} == {"r1", "r2"}
    lab = metrics(run, by="camera_visibility")
    assert all(g["precision"] is None for g in lab["answers"][0]["by"]) and any("boxes have no camera_visibility" in m["text"] for m in lab["messages"])
    with pytest.raises(UsageError, match="closest: class"):
        metrics(run, by="clas")


def test_near_plus_far_is_the_total_with_pairs_across_the_edge():
    run = hand_run([case(frame=1, label={"distance": 38.0}, box={"score": 0.9, "distance": 41.0}), case(frame=2, label={"distance": 41.0}, box={"score": 0.9, "distance": 39.0}),
                    case(frame=3, label={"distance": 10.0}), case(frame=4, label={"distance": 70.0}), case(frame=5, box={"score": 0.8, "distance": 39.0}),
                    case(frame=6, box={"score": 0.8, "distance": 45.0})])
    total = metrics(run)["answers"][0]["counts"]
    near = metrics(run, names=["near"])["answers"][0]["counts"]
    far = metrics(run, where=["NOT (distance_m < 40)"])["answers"][0]["counts"]
    for k in ("tp", "fn", "fp"):
        assert near[k] + far[k] == total[k], k
    assert (total["tp"], total["fn"], total["fp"]) == (2, 2, 2) and (near["tp"], far["tp"]) == (1, 1)


def test_any_class_is_refused_with_a_selection_on_class_or_by_class_and_gives_no_ap():
    run = hand_run([case(label={"class": "Car"}, box={"score": 0.9, "class": "Ped"}, pair_in=["any_class"])], rules=("strict", "any_class"))
    with pytest.raises(UsageError, match="any-class"):
        metrics(run, where=["class = 'Car'"], any_class=True)
    with pytest.raises(UsageError, match="any-class"):
        metrics(run, any_class=True, by="class")
    a = metrics(run, any_class=True)["answers"][0]
    assert a["counts"]["tp"] == 1 and not a["ap"]["available"] and "any-class" in a["ap"]["reason"]
    assert metrics(run)["answers"][0]["counts"]["tp"] == 0  # same class needed otherwise


# --------------------------------------------------------------------------------------------------- why missed, lists, edge
def miss_run():
    return hand_run([
        case(frame=1, label={"class": "Car", "x": 10.0}, box={"score": 0.9, "class": "Truck", "x": 11.0}, pair=False),   # a box of another class 1 m away
        case(frame=2, label={"class": "Car", "x": 10.0}, box={"score": 0.9, "class": "Car", "x": 13.0}, pair=False),     # a box of the class 3 m away
        case(frame=3, label={"class": "Car", "x": 10.0}),                                                                 # nothing near
        case(frame=4, label={"class": "Car", "x": 10.0}, box={"score": 0.1, "class": "Car", "x": 10.0}),                  # a pair under the limit
        case(frame=5, label={"class": "Car", "x": 10.0}, box={"score": 0.9, "class": "Car", "x": 10.0}),                  # found
    ])


def test_why_missed_and_the_lists():
    out = metrics(miss_run(), list_kind="misses")
    a = out["answers"][0]
    assert a["why_missed"] == {"missed": 4, "class": 1, "position": 1, "nothing": 1, "score": 1}
    assert {r["frame_index"]: r["why"] for r in out["list"]["rows"]} == {1: "class", 2: "position", 3: "nothing", 4: "score"}
    assert out["list"]["total"] == 4 and not out["list"]["truncated"]
    assert out["list"]["rows"][0]["recording_key"] == "r1" and out["list"]["rows"][0]["object_key"]
    assert [r["frame_index"] for r in metrics(miss_run(), list_kind="hits")["list"]["rows"]] == [5]
    assert len(metrics(miss_run(), list_kind="false")["list"]["rows"]) == 2  # the two boxes of frames 1 and 2 that stand unpaired
    assert metrics(miss_run(), list_kind="misses", list_limit=2)["list"]["truncated"] is True


def test_the_edge_list_shows_the_three_kinds():
    out = metrics(example_run(), names=["my_lane"], where=["distance_m < 40"], list_kind="edge")
    assert sorted(r["edge"] for r in out["list"]["rows"]) == ["box inside, object outside", "box inside, object unknown", "found, box outside"]


# ---------------------------------------------------------------------------------------------------------------------- AP
def twenty_cars(path_score_min: float | None = None, rules=("strict",)):
    cases = [case(frame=i, label={**L0, "distance": 20.0 + i}, box={"score": 0.9 - i * 0.01, **L0, "distance": 20.0 + i}) for i in range(1, 21)]
    cases += [case(frame=30, box={"score": 0.95, **L0, "distance": 20.0})]
    return hand_run(cases, path_score_min=path_score_min, rules=rules)


def test_ap_is_shown_from_twenty_labels_and_names_what_it_lacks():
    ap = metrics(twenty_cars())["answers"][0]["ap"]
    assert ap["available"] and ap["shown_classes"] == ["PassengerCar"] and ap["distances"] == ["2"] and ap["map"] is not None
    assert ap["scores_from"] == 0.05 and "sensor-state match" in ap["hint"] and ap["missing_distances"] == ["0.5", "1", "4"]
    few = metrics(hand_run([case(label={}, box={"score": 0.9})]))["answers"][0]["ap"]
    assert few["available"] and few["map"] is None and few["hidden_classes"] == ["PassengerCar"]


def test_ap_of_four_distances_and_the_mean_when_the_match_set_has_them_all():
    run = twenty_cars(rules=("near05m", "near1m", "strict", "far4m"))
    ap = metrics(run)["answers"][0]["ap"]
    assert ap["distances"] == ["0.5", "1", "2", "4"] and ap["missing_distances"] == [] and ap["hint"] == ""
    assert ap["map"] == pytest.approx(sum(ap["map_by_distance"].values()) / 4)


def test_ap_with_lane_facts_needs_the_boxes_under_the_limit_to_have_them():
    run = twenty_cars(path_score_min=0.3)  # boxes between 0.05 and 0.3 have no path facts
    ap = metrics(run, names=["my_lane"])["answers"][0]["ap"]
    assert not ap["available"] and "no lane or path facts" in ap["reason"] and "--path-score-min 0.05" in ap["hint"]
    assert metrics(run, names=["near"])["answers"][0]["ap"]["available"]  # distance is a fact every box has
    assert metrics(twenty_cars(path_score_min=0.05), names=["my_lane"])["answers"][0]["ap"]["available"]


# ------------------------------------------------------------------------------------------------------------------ relax
def relax_run():
    rules = ("near05m", "near1m", "strict", "far4m")
    return hand_run([
        case(frame=1, label={**L0}, box={"score": 0.9, **L0}),
        case(frame=2, label={**L0}, box={"score": 0.9, **L0}, pair_in=["near1m", "strict", "far4m"]),
        case(frame=3, label={**L0}, box={"score": 0.9, "road_place": "lane", "lane_rel": 1}, pair_in=["strict", "far4m"]),
        case(frame=4, label={"road_place": None, "lane_rel": None}, box={"score": 0.9, **L0}, pair_in=["far4m"]),
    ], rules=rules)


def test_the_relax_table():
    out = metrics(relax_run(), relax=True)
    rows = out["relax"]["tables"][0]["rows"]
    assert [(r["distance_m"], r["tp"], r["fn"], r["fp"]) for r in rows] == [(0.5, 1, 3, 3), (1.0, 2, 2, 2), (2.0, 3, 1, 1), (4.0, 4, 0, 0)]
    assert [r["new_hits"] for r in rows] == [None, 1, 1, 1]
    assert [(r["new_hits_other_lane"], r["new_hits_lane_unknown"]) for r in rows[1:]] == [(0, 0), (1, 0), (0, 1)]
    assert [r["label_changed_box"] for r in rows[1:]] == [0, 0, 0] and rows[0]["position_error_m"] == pytest.approx(0.5)
    assert "relax: what changes" in render_text(out) and out["relax"]["hint"] == ""


def test_relax_on_an_old_match_set_shows_what_it_has_and_the_command_for_the_rest():
    out = metrics(example_run(), relax=True)
    rows = out["relax"]["tables"][0]["rows"]
    assert [r["available"] for r in rows] == [False, False, True, False] and out["relax"]["missing_distances"] == [0.5, 1.0, 4.0]
    assert out["relax"]["hint"].startswith("sensor-state match --store hand --run run-A")
    with pytest.raises(UsageError, match=r"no rule with 4 m.*distances it has: 2"):
        metrics(example_run(), distance=4.0)


# ------------------------------------------------------------------------------------------------------------- two runs
def pair_of_runs(n: int = 24):
    """24 recordings, one label each. A finds all of them. B finds the even ones and has a false box (0.5) in the odd ones."""
    def build(name: str, b: bool, **kw: Any):
        cases = []
        for i in range(n):
            rec = f"r{i:02d}"
            if not b:
                cases.append(case(rec=rec, label={}, box={"score": 0.9}))
            elif i % 2 == 0:
                cases.append(case(rec=rec, label={}, box={"score": 0.8}))
            else:
                cases += [case(rec=rec, label={}), case(rec=rec, frame=2, box={"score": 0.5} if b else None)]
            if not b and i % 2:
                cases.append(case(rec=rec, frame=2))  # A evaluated the second frame too and has nothing there
        return hand_run(cases, run_name=name, index=0 if not b else 1, **kw)
    return build("A", False), build("B", True)


def test_two_runs_difference_sign_better_and_the_interval_at_the_same_limit():
    a, b = pair_of_runs()
    out = metrics(a, b)
    c = out["comparison"]
    assert c["difference_is"] == "B minus A" and c["common"]["frames"] == 36 and c["common"]["labels"] == 24
    same = c["rows"][0]
    rec = same["difference"]["recall"]
    assert (rec["a"], rec["b"], rec["difference"], rec["better"]) == (1.0, 0.5, -0.5, "a")
    fp = same["difference"]["fp"]
    assert (fp["a"], fp["b"], fp["difference"], fp["better"], fp["higher_is_better"]) == (0, 12, 12, "a", False)  # more false boxes: A better
    assert same["difference"]["precision"]["better"] == "a"
    lo, hi = same["interval"]["interval"]["recall"]
    assert lo <= rec["difference"] <= hi and hi < 0  # the interval is of the same quantity at the same limit
    # a lower number can be better: B with fewer false boxes
    better = metrics(b, a)["comparison"]["rows"][0]["difference"]
    assert better["fp"]["difference"] == -12 and better["fp"]["better"] == "b" and better["recall"]["better"] == "b"


def test_at_equal_false_boxes_the_limit_is_stated_and_value_and_interval_agree():
    a, b = pair_of_runs()
    c = metrics(a, b)["comparison"]
    eq = c["rows"][1]
    assert eq["title"] == "equal false boxes" and eq["b_limit"] > 0.5 and eq["a_limit"] == 0.3  # B's limit rises above its false boxes
    assert eq["b"]["fp"] == 0 and eq["a"]["fp"] == 0 and eq["difference"]["fp"]["better"] == "equal"
    lo, hi = eq["interval"]["interval"]["recall"]
    assert lo <= eq["difference"]["recall"]["difference"] <= hi
    assert eq["note"] == ""  # B stored scores above that limit: it is reached


def test_equal_false_boxes_row_says_when_the_limit_is_not_reached():
    a = hand_run([case(label={}, box={"score": 0.9}), case(frame=2, box={"score": 0.6})], run_name="A")
    b = hand_run([case(label={}, box={"score": 0.9})], run_name="B", index=1)
    row = metrics(a, b)["comparison"]["rows"][1]
    assert row["b_limit"] == 0.05 and "lowest stored score" in row["note"]


def test_a_run_against_itself_has_no_difference_and_swapping_flips_the_sign():
    a, b = pair_of_runs()
    same = metrics(a, pair_of_runs()[0])["comparison"]
    for row in same["rows"]:
        assert all(d["difference"] in (0, 0.0, None) or d["difference"] == pytest.approx(0) for d in row["difference"].values())
        assert all(v == [0.0, 0.0] for v in row["interval"]["interval"].values() if v is not None)
    ab, ba = metrics(a, b)["comparison"]["rows"][0], metrics(b, a)["comparison"]["rows"][0]
    for k in ("recall", "precision", "f1", "fp"):
        assert ab["difference"][k]["difference"] == pytest.approx(-ba["difference"][k]["difference"])


def test_recordings_and_frames_not_evaluated_by_both_runs_are_left_out_and_said():
    cases = [case(rec=r, frame=1, label={}, box={"score": 0.9}) for r in ("r1", "r2", "r3")]
    a = hand_run(cases, run_name="A")
    b = hand_run([*cases[:2], case(rec="r3", frame=1, label={})], run_name="B", index=1, evaluated=[("r1", 1), ("r2", 1)])
    out = metrics(a, b)
    assert out["comparison"]["common"]["frames"] == 2
    assert out["comparison"]["rows"][0]["a"]["counts"]["labels"] == 2 and out["comparison"]["rows"][0]["b"]["counts"]["labels"] == 2
    assert any(m["level"] == "warning" and "did not evaluate the same frames" in m["text"] for m in out["messages"])
    assert [x["counts"]["labels"] for x in out["answers"]] == [2, 2]


def test_runs_are_cut_at_the_higher_of_their_lowest_stored_scores():
    cases = [case(frame=1, label={}, box={"score": 0.9}), case(frame=2, box={"score": 0.1}), case(frame=3, box={"score": 0.35}), case(frame=4, label={}, box={"score": 0.12})]
    a = hand_run(cases, run_name="A", score_min=0.05)
    kept = [{**c, "box": None} if c["box"] is not None and c["box"]["score"] < 0.3 else c for c in cases]  # B never stored boxes under 0.3
    b = hand_run(kept, run_name="B", index=1, score_min=0.3)
    out = metrics(a, b, score=0.3)
    assert out["comparison"]["cut_score"] == 0.3 and out["operating_point"]["cut_score"] == 0.3
    assert any("both are cut at 0.3" in m["text"] for m in out["messages"])
    # at the cut A has the same false boxes as B: the box of 0.1 is gone, and the label of 0.12 is a miss in both
    assert out["answers"][0]["counts"]["fp"] == out["answers"][1]["counts"]["fp"] == 1 and out["answers"][0]["counts"]["fn"] == 1


def test_failed_recordings_and_recordings_of_the_dataset_not_in_the_run_are_mentioned():
    run = hand_run([case(label={}, box={"score": 0.9})], problems=[{"code": "RECORDING_FAILED", "where": "recording abc123", "text": "boom"}],
                   n_extra_recordings=2)
    out = metrics(run)
    texts = [m["text"] for m in out["messages"]]
    assert any(t.startswith("1 recordings failed") and "recording abc123" in t for t in texts)
    assert any("2 of 3 recordings of the dataset version are not in this run" in t for t in texts)
    assert out["runs"][0]["problems"][0]["code"] == "RECORDING_FAILED"


def test_two_runs_of_different_dataset_versions_are_refused():
    a, b = hand_run([case(label={})]), hand_run([case(label={})], run_name="B", index=1)
    b.dataset_version = "other"
    with pytest.raises(UsageError, match="different dataset versions"):
        metrics(a, b)


# ---------------------------------------------------------------------------------------------- complete SELECT, per second
def test_a_complete_select_shows_its_table_and_stands_alone(tmp_path: Path):
    f = tmp_path / "worst.sql"
    f.write_text("-- title: Worst recordings\n-- purpose: where the most labels are missed\n-- read: first rows are the worst\n"
                 "SELECT recording_key, count(*) FILTER (WHERE object_key IS NOT NULL AND NOT hit) AS missed FROM match_v GROUP BY 1 ORDER BY 2 DESC, 1\n", encoding="utf-8")
    run = hand_run([case(rec="a", label={}), case(rec="b", label={}, box={"score": 0.9}), case(rec="a", frame=2, label={})])
    out = metrics(run, files=[f])
    assert out["kind"] == "table" and out["table"]["columns"] == ["recording_key", "missed"] and out["table"]["rows"] == [["a", 2], ["b", 0]]
    assert out["table"]["title"] == "Worst recordings" and out["table"]["read"] == "first rows are the worst"
    assert "Worst recordings" in render_text(out)
    with pytest.raises(UsageError, match="stands alone"):
        metrics(run, files=[f], where=["true"])
    with pytest.raises(UsageError, match="does not exist"):
        metrics(run, files=[tmp_path / "nope.sql"])


def test_facts_per_second_select_frames_and_leave_unknown_seconds_unknown():
    run = hand_run([case(frame=1, label={}, box={"score": 0.9}), case(frame=2, label={}, box={"score": 0.9}), case(frame=3, label={}, box={"score": 0.9}),
                    case(frame=4, label={}, box={"score": 0.9})],
                   frame_scene=[{"frame_key": "r1-f1", "roundabout_in_s": 3.0}, {"frame_key": "r1-f2", "roundabout_in_s": 60.0}, {"frame_key": "r1-f3", "roundabout_in_s": None}])
    a = metrics(run, where=["roundabout_in_s > 0 AND roundabout_in_s <= 10"])["answers"][0]
    # frame 1 inside, frame 2 outside, frame 3 unknown, frame 4 has no row at all: unknown too
    assert a["counts"]["tp"] == 1 and a["counts"]["unknown_hits"] == 2 and a["recall"]["high"] == pytest.approx(3 / 3)


def test_the_text_and_the_dictionary_agree_and_empty_selection_has_no_numbers_invented():
    out = metrics(example_run(), where=["distance_m > 1000"])
    a = out["answers"][0]
    assert a["recall"]["value"] is None and a["counts"]["labels"] == 0 and "0 labels" in render_text(out)
