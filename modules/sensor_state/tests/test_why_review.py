"""``why``: one small test per defect found in the review (camera facts, order of the sensor causes, wrong place and ghost, neighbours that were found,
sums equal to ``metrics`` for one and two runs, flicker, unknown radar)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from metrics_fixtures import real_store
from why_fixtures import fbox, label, why_run

from sensor_state import app
from sensor_state.core.errors import UsageError
from sensor_state.metrics import engine, why
from sensor_state.metrics import why_causes as wc
from sensor_state.metrics import why_config as cfg

HIT = {"score": 0.9}


def _name(key: str) -> str:
    return key.split("-", 2)[2]


def misses(run: Any) -> dict[str, str]:
    out = why.compute("x", opened=[run], kind="misses", list_id="misses", list_limit=10000)
    return {_name(r["object_key"]): r["why"] for r in out["list"]["rows"]}


def falses(run: Any) -> dict[str, str]:
    out = why.compute("x", opened=[run], kind="false", list_id="false", list_limit=10000)
    return {_name(r["prediction_key"]): r["why"] for r in out["list"]["rows"]}


# ---- 1 the cameras of the model
def test_1_camera_facts_as_built_for_every_camera_do_not_tell_what_the_front_camera_sees(tmp_path: Path) -> None:
    """The run's set names its cameras: under it the camera facts are those of the model; the totals of the build are not."""
    st = real_store(tmp_path)
    run = st["match_set_ids"][0]
    app.sensor_sets(action="assign", store=st["store"], run=st["run_ids"][0], set_name="1v5r")
    own = why.compute(st["store"], runs=[run], kind="misses")
    assert not any("camera facts" in m["text"] for m in own["messages"]) and own["sensor_set"]["name"] == "1v5r"
    out = why.compute(st["store"], runs=[run], kind="misses", sensor_set="as-built")
    assert any("camera facts" in m["text"] and "fc1" in m["text"] for m in out["messages"])  # a default build has cameras = [] (all)
    assert "model_cameras" not in out["settings"] and "new model run" in out["border"]


def test_1_model_cameras_in_a_limits_file_points_to_the_sensor_sets(tmp_path: Path) -> None:
    f = tmp_path / "l.toml"
    f.write_text('[limits]\nmodel_cameras = "all"\n', encoding="utf-8")
    with pytest.raises(UsageError, match="sensor set"):
        cfg.load(str(f))


def test_1_an_unknown_camera_view_decides_nothing() -> None:
    run = why_run([label("a", vis="hidden_by_traffic", radar=0, radar_moved=0)])
    got = wc.classify_misses(run, _pairs(run), cfg.LIMITS, cfg.CLASS_FACTS, selection=False, camera_known=False)
    assert got.cause.tolist()[0] == "unknown_inputs"
    got = wc.classify_misses(run, _pairs(run), cfg.LIMITS, cfg.CLASS_FACTS, selection=False, camera_known=True)
    assert got.cause.tolist()[0] == "hidden_from_camera"


def _pairs(run: Any, cut: float = 0.0) -> str:
    from sensor_state.metrics.weakspots import _pairs as make

    make(run, "strict", None, cut)
    return "ws_pairs"


# ---- 2 the evidence of the model comes first
def test_2_a_found_box_with_a_low_score_is_not_outside_the_camera() -> None:
    assert misses(why_run([label("a", vis="outside_view", radar=0, radar_moved=0, box={"score": 0.1})])) == {"a": "score_low"}
    run = why_run([label("a", vis="hidden_by_traffic", radar=0, radar_moved=0)], [fbox("f", x=33.0)])
    assert misses(run) == {"a": "wrong_place_along"}
    assert misses(why_run([label("a", vis="hidden_by_traffic", radar=0, radar_moved=0)])) == {"a": "hidden_from_camera"}


# ---- 3 wrong place before ghost; a ghost needs the same class and a reachable place
def _ghost_scene(**late: Any) -> Any:
    early = label("e", frame=18, track="T", solo=True, box={"score": 0.9, "track": 7})
    return why_run([early], [fbox("g", frame=19, track=7, **late)])


def test_3_a_box_beside_its_missed_object_is_wrong_place_not_ghost() -> None:
    run = why_run([label("m", frame=19, x=30.0, track="T2", solo=True), label("e", frame=18, x=30.0, track="T", solo=True, box={"score": 0.9, "track": 7})], [fbox("g", frame=19, x=32.5, track=7)])
    assert falses(run) == {"g": "wrong_place"}


def test_3_a_ghost_needs_the_same_class_and_a_distance_it_could_have_moved() -> None:
    assert falses(_ghost_scene(x=31.0)) == {"g": "ghost"}
    assert falses(_ghost_scene(x=90.0)) == {"g": "unexplained"}                     # 60 m in half a second: another object with the same track number
    assert falses(_ghost_scene(x=31.0, cls="Pedestrian")) == {"g": "unexplained"}     # another class: the track number was used again


# ---- 4 only a neighbour that was not itself found counts
def test_4_a_box_that_found_its_own_object_is_no_wrong_class_for_another() -> None:
    found = label("p", x=31.0, cls="Pedestrian", box=HIT)
    assert misses(why_run([label("a", x=30.0), found])) == {"a": "never_found_both"}
    # the same box, not found: it is the class confusion
    assert misses(why_run([label("a", x=30.0)], [fbox("f", x=31.0, cls="Pedestrian")])) == {"a": "wrong_class"}


def test_4_a_label_that_was_found_is_no_neighbour_of_another_class_for_a_false_box() -> None:
    assert falses(why_run([label("p", x=31.0, cls="Pedestrian", box=HIT)], [fbox("f", x=30.0)])) == {"f": "unexplained"}
    assert falses(why_run([label("p", x=31.0, cls="Pedestrian")], [fbox("f", x=30.0)])) == {"f": "neighbour_other_class"}


# ---- 5 the sums of metrics
def test_5a_false_boxes_follow_the_label_kind() -> None:
    labels = [label("a", rec="r1", box=HIT), label("b", rec="r2", box=HIT)]
    boxes = [fbox("f1", rec="r1", x=60.0), fbox("f2", rec="r2", x=60.0)]
    run = lambda: why_run(labels, boxes, recs=("r1", "r2"), kinds={"r1": "manual", "r2": "auto"})  # noqa: E731
    got = why.compute("x", opened=[run()], label_kind="manual")["answers"][0]
    m = engine.compute("x", opened=[run()])
    assert got["false"]["total"] == 1 == next(a for a in m["answers"] if a["label_kind"] == "manual")["counts"]["fp"]


def test_5bcd_two_runs_count_the_common_frames_the_limits_of_the_first_run_and_the_common_cut() -> None:
    def make(name: str, index: int, release: float, low: float) -> Any:
        labels = [label("a", box={"score": 0.5}), label("b", frame=24, box={"score": 0.12})]
        boxes = [fbox("f1", frame=22, x=60.0, score=0.5), fbox("f2", frame=30, x=65.0, score=0.5), fbox("f3", frame=26, x=70.0, score=0.1)]
        run = why_run(labels, boxes, name=name, index=index, release_score=release, score_min=low)
        return run

    def pair() -> list[Any]:
        a, b = make("A", 0, 0.3, 0.05), make("B", 1, 0.6, 0.1)
        for r, drop in ((a, set()), (b, {"r1-f30"})):                 # B did not evaluate frame 30
            r.con.execute("UPDATE run_frame SET link_status = 'none' WHERE frame_key = ?", ["r1-f30"]) if drop else None
            r._frames = None
        return [a, b]

    got = why.compute("x", opened=pair())
    m = engine.compute("x", opened=pair())
    for i in (0, 1):
        c = m["answers"][i]["counts"]
        assert got["answers"][i]["misses"]["total"] == c["fn"], i
        assert got["answers"][i]["false"]["total"] == c["fp"], i


def test_5e_a_wider_model_has_no_false_boxes_outside_what_both_support() -> None:
    def make(name: str, index: int, reach: float | None) -> Any:
        run = why_run([label("a", box=HIT)], [fbox("f1", frame=22, x=60.0), fbox("f2", frame=24, x=20.0)], name=name, index=index)
        if reach is not None:
            run.run["limits"]["range_x_max_m"] = reach
        return run

    got = why.compute("x", opened=[make("A", 0, None), make("B", 1, 50.0)])
    m = engine.compute("x", opened=[make("A", 0, None), make("B", 1, 50.0)])
    assert m["answers"][0]["counts"]["fp"] == 1 and got["answers"][0]["false"]["total"] == 1       # the box at 60 m is left out for A
    assert m["answers"][1]["counts"]["fp"] == 1
    assert any("left out" in x["text"] and "1 of A" in x["text"] for x in m["messages"])


# ---- 6 flicker over all stored boxes
def test_6_a_track_with_a_second_stored_frame_below_the_limit_is_no_flicker() -> None:
    run = why_run([], [fbox("g", frame=19, track=7), fbox("h", frame=20, track=7, score=0.1)])
    assert falses(run) == {"g": "unexplained"}
    assert falses(why_run([], [fbox("g", frame=19, track=7)])) == {"g": "flicker"}


# ---- 8 a radar count that is missing is not "none"
def test_8_a_missing_radar_count_is_unknown_not_none() -> None:
    assert misses(why_run([label("a", vis="outside_view", radar=0, radar_moved=None)])) == {"a": "unknown_inputs"}
    assert misses(why_run([label("a", vis="outside_view", radar=0, radar_moved=0)])) == {"a": "outside_camera"}
    assert misses(why_run([label("a", vis="outside_view", radar=None, radar_moved=5)])) == {"a": "never_found_radar"}
    assert misses(why_run([label("a", lidar=0, radar=0, radar_moved=None)])) == {"a": "unknown_inputs"}
    assert misses(why_run([label("a", lidar=0, radar=0, radar_moved=0)])) == {"a": "label_doubtful"}




# ---- 7 one calculation for every class and every slice
def test_7_slices_are_the_same_answers_as_separate_calls(tmp_path: Path) -> None:
    labels = [label("a", box={"score": 0.1}), label("b", frame=24, cls="Pedestrian", x=20.0), label("c", frame=28, x=60.0)]
    boxes = [fbox("f", frame=22, x=70.0, y=20.0, track=3)]
    f = tmp_path / "s.json"
    f.write_text('[{"name": "far", "condition": "distance_m > 40"}]', encoding="utf-8")
    both = why.compute("x", opened=[why_run(labels, boxes)], by_class=True, slices_file=str(f))["slices"]
    assert [s["name"] for s in both] == ["PassengerCar", "Pedestrian", "far"]
    for s in both:
        one = why.compute("x", opened=[why_run(labels, boxes)], where=[s["condition"]])["answers"][0]
        assert s["misses"]["total"] == one["misses"]["total"], s["name"]
        assert [(c["id"], c["n"]) for c in s["misses"]["causes"]] == [(c["id"], c["n"]) for c in one["misses"]["causes"]], s["name"]
        assert (s["false"] or {}).get("total") == (one["false"] or {}).get("total"), s["name"]
    with pytest.raises(why.UsageError, match="one run"):
        why.compute("x", opened=[why_run(labels, boxes), why_run(labels, boxes, name="B", index=1)], by_class=True)
