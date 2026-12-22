"""Every example in ``commands/queries`` runs, on hand-made tables and on a small real store."""

from __future__ import annotations

from pathlib import Path

import pytest
from metrics_fixtures import case, hand_run, real_store

from sensor_state.core.errors import UsageError
from sensor_state.metrics import selection as sel
from sensor_state.metrics.engine import compute
from sensor_state.metrics.rows import Run

QUERIES = Path(__file__).resolve().parents[3] / "commands" / "queries"
FILES = sorted(QUERIES.glob("*.sql"))  # the folder is in the repository root: a copy of the module alone has none
needs_repo = pytest.mark.skipif(not FILES, reason="commands/queries is not next to this module (a copy of the module folder alone)")
LABEL_ONLY = {"hidden_by_traffic", "outside_camera_but_radar"}
COMPLETE = {"worst_recordings", "tracks_lost_after_found"}
FACTS_SELECTS = {"stats_confirmed_by_points", "stats_label_occlusion_vs_computed", "stats_objects_by_class_distance", "stats_points_by_class_distance",
                  "stats_recordings_overview", "stats_unknown_share", "stats_visibility_by_class_distance"}  # complete SELECTs on facts: test_export_command.py runs them


@needs_repo
def test_the_examples_exist_and_each_has_title_purpose_and_a_way_to_read_the_answer():
    names = {f.stem for f in FILES}
    assert names >= {"my_lane_highway", "approaching_roundabout", "approaching_intersection", "oncoming_next_lane", "false_alarms_in_our_way",
                     "pedestrians_near_our_path", "trucks_beside_us", "rain", "night", "hidden_by_traffic", "outside_camera_but_radar",
                     "worst_recordings", "tracks_lost_after_found"}
    for f in FILES:
        s = sel.parse_file(f.read_text(encoding="utf-8"), f.stem, "file")
        assert s.title and s.purpose and s.read, f.name
        assert (s.kind == sel.SELECT) == (f.stem in COMPLETE | FACTS_SELECTS), f.name
    assert (QUERIES / "README.md").is_file()


def hand() -> Run:
    lab = {"road_place": "lane", "lane_rel": 0, "in_ego_path": True, "path_distance_m": 20.0, "heading": 5.0, "camera_visibility": "visible", "distance": 20.0}
    cases = [case(frame=1, label=lab, box={"score": 0.9, **lab}), case(frame=2, label={**lab, "camera_visibility": "hidden_by_traffic", "track": "t1"}),
             case(frame=3, label={**lab, "class": "Pedestrian", "road_place": None, "lane_rel": None}, box={"score": 0.8, "class": "Pedestrian", "in_ego_path": True,
                                                                                                           "path_distance_m": 20.0, "distance": 20.0}),
             case(frame=4, box={"score": 0.7, **lab}), case(frame=5, label={**lab, "class": "LargeVehicle", "lane_rel": 1, "x": 10.0, "track": "t2"})]
    return hand_run(cases, recordings={"r1": {"meta": {"is_highway": [True]}, "is_intersection": "yes", "time_of_day": "Night", "precipitation": "Rain"}},
                    frame_scene=[{"frame_key": f"r1-f{i}", "roundabout_in_s": 5.0} for i in range(1, 6)])


@pytest.mark.parametrize("f", FILES, ids=lambda f: f.stem)
def test_every_example_runs_on_hand_tables(f: Path):
    if f.suffix != ".sql":
        return
    if f.stem in FACTS_SELECTS:  # the hand tables hold few columns; these run on a built store (test_export_command.py)
        return
    out = compute("hand", opened=[hand()], files=[f])
    if f.stem in COMPLETE:
        assert out["kind"] == "table" and out["table"]["columns"]
    else:
        a = out["answers"][0]
        assert a["counts"]["labels"] >= 0 and "recall" in a
        if f.stem in LABEL_ONLY:
            assert a["precision"]["value"] is None and a["counts"]["labels"] == (1 if f.stem == "hidden_by_traffic" else 0)
        else:
            assert a["precision"] is not None


@needs_repo
def test_the_roundabout_example_says_what_it_needs_when_facts_per_second_are_missing():
    run = hand_run([case(label={}, box={"score": 0.9})])
    with pytest.raises(UsageError, match="facts per second"):
        compute("hand", opened=[run], files=[QUERIES / "approaching_roundabout.sql"])


@needs_repo
def test_the_tracks_lost_example_finds_the_lost_track():
    lab = {"track": "t1"}
    run = hand_run([case(frame=1, label=lab, box={"score": 0.9}), case(frame=2, label=lab, box={"score": 0.9}), case(frame=3, label=lab), case(frame=4, label=lab),
                    case(frame=1, rec="r2", label={"track": "u"}), case(frame=2, rec="r2", label={"track": "u"}, box={"score": 0.9})])
    t = compute("hand", opened=[run], files=[QUERIES / "tracks_lost_after_found.sql"])["table"]
    assert t["columns"] == ["recording_key", "track_key", "found_frames", "lost_frames", "first_lost_ns"]
    assert t["rows"] == [["r1", "t1", 2, 2, 3_000_000_000]]


@needs_repo
def test_every_example_runs_on_a_real_store(tmp_path: Path):
    made = real_store(tmp_path)
    for f in FILES:
        if f.suffix != ".sql":
            continue
        out = compute(made["store"], files=[f], runs=[made["match_set_ids"][0]])
        assert out["kind"] in ("metrics", "table"), f.name
