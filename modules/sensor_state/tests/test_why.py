"""``why``: every missed object and every false box gets ONE cause, in a fixed order. Hand-made scenes (why_fixtures.py), one per cause."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from metrics_fixtures import real_store
from why_fixtures import fbox, label, why_run

import sensor_state
from sensor_state.contract import check, schema
from sensor_state.core.errors import UsageError
from sensor_state.metrics import engine, why
from sensor_state.metrics import why_causes as wc
from sensor_state.metrics import why_config as cfg
from sensor_state.metrics.why_text import render_why

HIT = {"score": 0.9}


def _name(key: str) -> str:
    return key.split("-", 2)[2]


def misses(run: Any, **kw: Any) -> dict[str, str]:
    """name of a label -> cause, for every missed label of the run."""
    out = why.compute("x", opened=[run], list_id="misses", list_limit=10000, **kw)
    return {_name(r["object_key"]): r["why"] for r in out["list"]["rows"]}


def falses(run: Any, **kw: Any) -> dict[str, str]:
    out = why.compute("x", opened=[run], kind="false", list_id="false", list_limit=10000, **kw)
    return {_name(r["prediction_key"]): r["why"] for r in out["list"]["rows"]}


def one(spec: dict[str, Any], boxes: list[dict[str, Any]] = (), extra: list[dict[str, Any]] = ()) -> str:  # type: ignore[assignment]
    return misses(why_run([spec, *extra], list(boxes)))[spec["name"]]


def earlier(track: str, frames: tuple[int, ...] = (18, 19)) -> list[dict[str, Any]]:
    """The same track found in earlier frames (hits), as labels of their own."""
    return [label(f"e{f}", frame=f, track=track, solo=True, box={"score": 0.9, "track": 99}) for f in frames]


# --------------------------------------------------------------------------------------------------------------- one scene per cause
class TestMisses:
    def test_label_doubtful_no_points_although_close_and_in_view(self) -> None:
        assert one(label("a", lidar=0, radar=0, radar_moved=0)) == "label_doubtful"

    def test_no_points_far_away_is_not_doubtful(self) -> None:  # beyond the range of the class, no points is normal
        assert one(label("a", x=90.0, lidar=0, radar=0, radar_moved=0)) == "never_found_camera"

    def test_label_doubtful_implausible_size(self) -> None:
        assert one(label("a", length=12.0)) == "label_doubtful"
        assert one(label("a", cls="Pedestrian", x=10.0, width=3.0)) == "label_doubtful"

    def test_label_doubtful_a_label_for_one_frame_only(self) -> None:
        assert one(label("a", solo=True)) == "label_doubtful"
        assert one(label("a", frame=0, solo=True)) != "label_doubtful"  # a track that starts with the recording is not a blink

    def test_not_measurable_outside_the_camera(self) -> None:
        assert one(label("a", vis="outside_view", radar=1, radar_moved=2)) == "outside_camera"
        assert one(label("a", x=130.0, vis="visible", radar=0, radar_moved=0)) == "outside_camera"  # beyond the camera range

    def test_not_measurable_hidden_from_the_camera(self) -> None:
        assert one(label("a", vis="hidden_by_traffic", radar=0, radar_moved=0)) == "hidden_from_camera"

    def test_radar_points_moved_with_the_object_count(self) -> None:
        assert one(label("a", vis="hidden_by_traffic", radar=0, radar_moved=4)) != "hidden_from_camera"

    def test_just_appeared_first_frames_of_a_track_and_of_a_recording(self) -> None:
        assert one(label("a", age=0.5)) == "just_appeared"
        assert one(label("a", frame=1, age=30.0)) == "just_appeared"
        assert one(label("a", age=2.0)) != "just_appeared"

    def test_score_too_low(self) -> None:
        assert one(label("a", box={"score": 0.1})) == "score_low"

    def test_wrong_class(self) -> None:
        assert one(label("a"), [fbox("f", cls="Pedestrian", x=31.0)]) == "wrong_class"
        assert one(label("a"), [fbox("f", cls="Pedestrian", x=31.0, score=0.1)]) != "wrong_class"  # a box under the limit is not the model's answer

    def test_wrong_place_along_and_across_the_line_of_sight(self) -> None:
        assert one(label("a"), [fbox("f", x=33.0)]) == "wrong_place_along"
        assert one(label("a"), [fbox("f", x=30.0, y=3.0)]) == "wrong_place_across"

    def test_wrong_place_merged_with_the_neighbour(self) -> None:
        near = label("b", x=33.0, box=HIT)  # its box (33, 0) is the nearest box of the class and belongs to b
        assert one(label("a"), extra=[near]) == "merged_with_neighbour"

    def test_a_box_farther_than_the_wider_distance_is_no_place_error(self) -> None:
        assert one(label("a"), [fbox("f", x=36.0)]) != "wrong_place_along"

    @pytest.mark.parametrize(("spec", "cause"), [
        (dict(), "lost_in_view"),
        (dict(vis="hidden_by_traffic", radar=0, radar_moved=0), "lost_hidden"),  # nothing seen NOW: memory, not a sensor limit
        (dict(vis=None, radar=None, radar_moved=None), "lost_unknown_view"),
    ])
    def test_lost_the_same_track_was_found_earlier(self, spec: dict[str, Any], cause: str) -> None:
        lost = label("a", track="T", solo=True, **spec)
        run = why_run([lost, *earlier("T")])
        assert misses(run) == {"a": cause}
        out = why.compute("x", opened=[run], list_id="lost_in_view" if cause == "lost_in_view" else cause)
        assert "0.5 s earlier" in out["list"]["rows"][0]["detail"]

    def test_found_a_long_time_ago_is_not_lost(self) -> None:
        run = why_run([label("a", track="T", solo=True), *earlier("T", (2,))])  # 9 s before: inside the 10 s window
        assert misses(run) == {"a": "lost_in_view"}
        run = why_run([label("a", frame=36, track="T", solo=True), *earlier("T", (2,))])  # 17 s before
        assert misses(run) == {"a": "never_found_both"}

    @pytest.mark.parametrize(("spec", "cause"), [
        (dict(radar=0, radar_moved=0), "never_found_camera"),
        (dict(vis="outside_view"), "never_found_radar"),
        (dict(), "never_found_both"),
        (dict(vis=None, radar=None, radar_moved=None), "unknown_inputs"),
        (dict(radar=None, radar_moved=None), "unknown_inputs"),
        (dict(vis=None), "unknown_inputs"),
    ])
    def test_never_found_split_by_what_the_inputs_saw(self, spec: dict[str, Any], cause: str) -> None:
        assert one(label("a", **spec)) == cause

    def test_the_catalogue_has_sixteen_checks_for_misses_and_nine_for_false_boxes(self) -> None:
        assert set(cfg.MISS_IDS) >= {"label_doubtful", "unknown_inputs"} and len(cfg.MISS_IDS) == 16 and len(cfg.FALSE_IDS) == 9


# ------------------------------------------------------------------------------------------------------------------ the order
class TestOrder:
    def test_label_doubt_comes_before_everything(self) -> None:
        assert one(label("a", solo=True, vis="hidden_by_traffic", radar=0, radar_moved=0, age=0.2)) == "label_doubtful"

    def test_just_appeared_comes_before_not_measurable(self) -> None:
        assert one(label("a", vis="hidden_by_traffic", radar=0, radar_moved=0, age=0.2)) == "just_appeared"

    def test_just_appeared_comes_before_the_score(self) -> None:
        assert one(label("a", age=0.2, box={"score": 0.1})) == "just_appeared"

    def test_the_score_comes_before_the_class_and_the_class_before_the_place(self) -> None:
        assert one(label("a", box={"score": 0.1}), [fbox("f", cls="Pedestrian", x=31.0)]) == "score_low"
        assert one(label("a"), [fbox("f", cls="Pedestrian", x=31.0), fbox("g", x=33.0)]) == "wrong_class"

    def test_a_place_comes_before_lost(self) -> None:
        run = why_run([label("a", track="T", solo=True), *earlier("T")], [fbox("f", x=33.0)])
        assert misses(run)["a"] == "wrong_place_along"

    def test_found_a_moment_ago_is_lost_not_unmeasurable(self) -> None:
        run = why_run([label("a", vis="outside_view", radar=0, radar_moved=0, track="T", solo=True), *earlier("T")])
        assert misses(run) == {"a": "lost_hidden"}

    def test_false_duplicate_comes_before_outside(self) -> None:
        found = label("b", x=150.0, box=HIT)
        assert falses(why_run([found], [fbox("f", x=150.8)])) == {"f": "duplicate"}


# ----------------------------------------------------------------------------------------------------------------- false boxes
class TestFalseBoxes:
    def test_duplicate_of_a_found_object(self) -> None:
        assert falses(why_run([label("b", x=50.0, y=10.0, box=HIT)], [fbox("f", x=50.8, y=10.0)])) == {"f": "duplicate"}

    def test_a_box_of_another_class_on_a_labelled_object(self) -> None:
        run = why_run([label("p", cls="Pedestrian", x=40.0, y=5.0)], [fbox("f", x=40.5, y=5.0)])
        assert falses(run) == {"f": "neighbour_other_class"}

    def test_outside_the_labelled_range(self) -> None:
        assert falses(why_run([], [fbox("f", x=150.0)])) == {"f": "outside_labelled_area"}

    def test_ghost_of_a_track_that_was_right_before(self) -> None:
        labels = [label("d1", frame=10, track="D", solo=True, box={"score": 0.9, "track": 77}), label("d2", frame=11, track="D", solo=True, box={"score": 0.9, "track": 77})]
        assert falses(why_run(labels, [fbox("g", frame=13, x=70.0, y=20.0, track=77)])) == {"g": "ghost"}
        assert falses(why_run(labels, [fbox("g", frame=30, x=70.0, y=20.0, track=77)])) == {"g": "unexplained"}  # 9 s later: no longer a ghost

    def test_old_track_is_not_a_ghost(self) -> None:
        labels = [label("d1", frame=10, track="D", solo=True, box={"score": 0.9, "track": 77})]
        assert falses(why_run(labels, [fbox("g", frame=30, x=70.0, y=20.0, track=77)]))["g"] != "ghost"

    def test_single_frame_flicker(self) -> None:
        assert falses(why_run([], [fbox("f", x=70.0, y=20.0, track=88)])) == {"f": "flicker"}
        assert falses(why_run([], [fbox("f", x=70.0, y=20.0, track=88), fbox("g", frame=21, x=70.0, y=20.0, track=88)])) == {"f": "unexplained", "g": "unexplained"}

    def test_without_points_in_the_box_the_rest_cannot_be_said(self) -> None:
        run = why_run([], [fbox("f", x=70.0, y=20.0)])
        assert falses(run) == {"f": "unexplained"}
        out = why.compute("x", opened=[run])
        assert any("needs points in the box" in m["text"] for m in out["messages"])

    def test_the_place_for_points_in_the_box_real_or_nothing_there(self) -> None:
        """Predicted boxes carry no points today; the order of the checks for boxes that DO carry them is tested on the arrays."""
        n = 3
        base = {"x_m": np.full(n, 0.0), "y_m": np.full(n, 0.0), "hx": np.full(n, np.nan), "hy": np.full(n, np.nan), "wrong_place": np.full(n, -1, dtype=np.int8), "ago_s": np.full(n, np.nan), "track_n": np.full(n, 5.0), "dup": np.full(n, -1, dtype=np.int8), "neighbour": np.full(n, -1, dtype=np.int8),
                "lidar": np.array([5.0, 0.0, np.nan]), "radar": np.array([0.0, 0.0, np.nan])}
        c = wc.Classified("false", np.array(["a", "b", "c"], dtype=object), np.array(["r"] * n, dtype=object), np.array(["f"] * n, dtype=object), np.full(n, np.nan),
                          np.full(n, np.nan), np.array(["PassengerCar"] * n, dtype=object), np.full(n, 40.0), np.full(n, 0.8), np.ones(n, dtype=np.int8),
                          np.array([None] * n, dtype=object), np.empty(n, dtype=object), base)
        assert wc._decide_false(c, cfg.LIMITS).tolist() == ["real_unlabelled", "nothing_there", "unexplained"]


# ------------------------------------------------------------------------------------------------- counting, shares, unknown
def _scene_for_counts() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    labels = [label("a1", x=10.0, box={"score": 0.1}), label("a2", frame=22, x=15.0, box={"score": 0.1}), label("a3", frame=24, x=20.0, vis=None),
              label("c1", frame=26, x=60.0, radar=0, radar_moved=0), label("c2", frame=28, x=65.0, radar=0, radar_moved=0), label("c3", frame=30, x=70.0),
              label("p1", frame=32, cls="Pedestrian", x=20.0, y=4.0, lidar=50, radar=0, radar_moved=0), label("ok", frame=34, x=45.0, box=HIT)]
    return labels, [fbox("f1", frame=22, x=50.0, y=30.0, track=3), fbox("f2", frame=24, x=60.0, y=-30.0)]


class TestCounting:
    def test_every_miss_is_counted_once_and_the_sum_is_the_misses_of_metrics(self) -> None:
        labels, boxes = _scene_for_counts()
        run = why_run(labels, boxes)
        got = why.compute("x", opened=[run])
        m = engine.compute("x", opened=[why_run(labels, boxes)])
        a = m["answers"][0]
        assert got["answers"][0]["misses"]["total"] == a["counts"]["fn"] == 7
        assert sum(c["n"] for c in got["answers"][0]["misses"]["causes"]) == 7
        assert got["answers"][0]["false"]["total"] == a["counts"]["fp"] == 2
        assert sum(c["n"] for c in got["answers"][0]["false"]["causes"]) == 2
        assert sum(g["n"] for g in got["answers"][0]["misses"]["groups"]) == 7
        assert sum(x["n"] for x in got["answers"][0]["misses"]["areas"]) == 7

    def test_with_a_selection_the_sum_follows_metrics_and_unknown_membership_is_apart(self) -> None:
        labels, boxes = _scene_for_counts()
        for where in ("distance_m < 40", "class = 'PassengerCar'", "camera_visibility = 'visible'"):
            got = why.compute("x", opened=[why_run(labels, boxes)], where=[where], kind="misses")["answers"][0]["misses"]
            a = engine.compute("x", opened=[why_run(labels, boxes)], where=[where])["answers"][0]
            assert got["total"] == a["counts"]["fn"], where
            assert got["unknown"] == a["counts"]["unknown_misses"], where
            assert sum(c["n"] for c in got["causes"]) == got["total"]
        got = why.compute("x", opened=[why_run(labels, boxes)], where=["camera_visibility = 'visible'"], kind="misses")["answers"][0]["misses"]
        assert got["unknown"] == 1  # a3 has no camera view: its membership is unknown, so it is in no cause

    def test_a_selection_on_a_fact_boxes_do_not_have_gives_no_false_boxes_and_says_why(self) -> None:
        labels, boxes = _scene_for_counts()
        out = why.compute("x", opened=[why_run(labels, boxes)], where=["camera_visibility = 'visible'"])
        assert out["answers"][0]["false"] is None
        assert any("false boxes not defined" in m["text"] for m in out["messages"])

    def test_the_share_among_all_misses_of_the_same_class_shows_what_is_special(self) -> None:
        labels, boxes = _scene_for_counts()
        out = why.compute("x", opened=[why_run(labels, boxes)], where=["distance_m >= 50"], kind="misses")["answers"][0]["misses"]
        by = {c["id"]: c for c in out["causes"]}
        assert out["total"] == 3 and set(by) == {"never_found_camera", "never_found_both"}
        # all PassengerCar misses: 7 - 1 pedestrian = 6; of them never_found_camera 2, never_found_both 1 (c3), score_low 2, unknown_inputs 1
        assert by["never_found_camera"]["share"] == pytest.approx(2 / 3, abs=1e-3)
        assert by["never_found_camera"]["share_all_same_class"] == pytest.approx(2 / 6, abs=1e-3)
        assert by["never_found_camera"]["ratio"] == pytest.approx(2.0, abs=0.01)

    def test_the_examples_are_at_most_five_and_name_the_object(self) -> None:
        labels = [label(f"m{i}", frame=2 + i, x=20.0, y=10.0 * i) for i in range(9)]
        labels = [{**s, "vis": None} for s in labels]  # unknown inputs for all
        out = why.compute("x", opened=[why_run(labels)], kind="misses")["answers"][0]["misses"]
        c = out["causes"][0]
        assert c["id"] == "unknown_inputs" and c["n"] == 9 and len(c["examples"]) == 5
        assert all(e["object_key"] and e["detail"] for e in c["examples"])

    def test_two_runs_the_change_per_cause(self) -> None:
        a = [label("a", box={"score": 0.1}), label("b", frame=24, vis="outside_view", radar=0, radar_moved=0), label("c", frame=28)]
        b = [label("a", box=HIT), label("b", frame=24, vis="outside_view", radar=0, radar_moved=0), label("c", frame=28)]
        out = why.compute("x", opened=[why_run(a, name="A"), why_run(b, name="B", index=1)], kind="misses")
        rows = {r["id"]: r for r in out["compare"]["misses"]["causes"]}
        assert rows["score_low"] == {**rows["score_low"], "a": 1, "b": 0, "change": -1}
        assert rows["outside_camera"]["change"] == 0 and rows["never_found_both"]["change"] == 0
        assert out["compare"]["misses"]["total_a"] == 3 and out["compare"]["misses"]["total_b"] == 2
        assert [x["misses"]["total"] for x in out["answers"]] == [3, 2]
        assert "change per cause" in render_why(out)

    def test_limits_are_one_table_and_a_file_changes_them(self, tmp_path: Path) -> None:
        f = tmp_path / "limits.toml"
        f.write_text("[limits]\nappear_s = 5.0\n[class.PassengerCar]\ndoubt_range_m = 5\n", encoding="utf-8")
        assert why.compute("x", opened=[why_run([label("a", age=3.0)])], limits_file=str(f), kind="misses")["answers"][0]["misses"]["causes"][0]["id"] == "just_appeared"
        assert misses(why_run([label("a", age=3.0)])) == {"a": "never_found_both"}
        f.write_text("[limits]\nnope = 1\n", encoding="utf-8")
        with pytest.raises(UsageError, match="unknown limit"):
            why.compute("x", opened=[why_run([label("a")])], limits_file=str(f))

    def test_a_list_by_a_coarse_group_and_bad_arguments(self) -> None:
        labels, boxes = _scene_for_counts()
        out = why.compute("x", opened=[why_run(labels, boxes)], list_id="score")
        assert out["list"]["total"] == 2 and {r["why"] for r in out["list"]["rows"]} == {"score_low"}
        with pytest.raises(UsageError, match="--list"):
            why.compute("x", opened=[why_run(labels, boxes)], list_id="nonsense")
        with pytest.raises(UsageError, match="--kind"):
            why.compute("x", opened=[why_run(labels, boxes)], kind="all")
        with pytest.raises(UsageError, match="SELECT"):
            why.compute("x", opened=[why_run(labels, boxes)], where=["SELECT 1"])

    def test_the_table_of_causes_is_complete_and_in_the_docs(self) -> None:
        doc = Path(__file__).resolve().parents[1] / "docs" / "WHY.md"
        if not doc.is_file():
            pytest.skip("docs/ was not copied with the module")
        text = doc.read_text(encoding="utf-8")
        for c in cfg.CAUSES:
            assert f"`{c.id}`" in text, c.id
            assert c.next in text, c.id
        assert all(c.next.startswith(("Maybe", "Build", "Store")) for c in cfg.CAUSES)  # worded as a suggestion
        assert len({c.id for c in cfg.CAUSES}) == len(cfg.CAUSES)


# ------------------------------------------------------------------------------------------------------------------- the command
def test_the_command_on_a_real_store_gives_json_that_fits_the_schema(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    info = real_store(tmp_path, recs=2, frames=6)
    from sensor_state import cli

    rc = cli.main(["why", "--store", info["store"], "--run", "A", "--where", "distance_m < 50", "--json"])
    assert rc == 0
    env = json.loads(capsys.readouterr().out)
    assert not check(env["result"], schema("why"))
    assert "why" in sensor_state.capabilities().result["commands"]
    assert cli.main(["why", "--store", info["store"], "--run", "A"]) == 0
    assert "MISSED OBJECTS" in capsys.readouterr().out
