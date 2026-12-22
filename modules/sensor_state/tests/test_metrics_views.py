"""The views ``label_v``, ``box_v`` and ``frame_v``: same column names, scene facts per recording, nothing dropped silently."""

from __future__ import annotations

from metrics_fixtures import case, hand_run

LANE = {"road_place": "lane", "lane_rel": 0, "distance": 20.0}


def scene_of(run, view: str, rec: str) -> dict:
    cols = ["on_highway", "on_ramp", "in_tunnel", "at_intersection", "on_roundabout", "lane_count", "traffic_light"]
    row = run.con.execute(f"SELECT {', '.join(cols)} FROM {view} WHERE recording_key = ? LIMIT 1", [rec]).fetchone()
    return dict(zip(cols, row, strict=True))


def test_scene_facts_are_true_for_only_yes_false_for_only_no_and_unknown_otherwise():
    recordings = {
        "yes": {"meta": {"is_highway": [True, True], "is_ramp": [False], "road_lane_count": [2], "has_traffic_signal": [True]},
                "is_tunnel": "yes", "is_intersection": "no", "is_roundabout": "no"},
        "no": {"meta": {"is_highway": [False], "road_lane_count": [2, 3], "has_traffic_signal": [False]}, "is_tunnel": "no", "is_intersection": "yes",
               "is_roundabout": "yes"},
        "mixed": {"meta": {"is_highway": [True, False], "is_ramp": [None]}, "is_tunnel": "mixed", "is_intersection": "mixed", "is_roundabout": "mixed"},
        "none": {},
    }
    run = hand_run([case(rec=k, label={**LANE}) for k in recordings], recordings=recordings)
    for view in ("label_v", "frame_v"):
        assert scene_of(run, view, "yes") == {"on_highway": True, "on_ramp": False, "in_tunnel": True, "at_intersection": False, "on_roundabout": False,
                                              "lane_count": 2, "traffic_light": True}
        assert scene_of(run, view, "no") == {"on_highway": False, "on_ramp": None, "in_tunnel": False, "at_intersection": True, "on_roundabout": True,
                                             "lane_count": None, "traffic_light": False}  # lane counts that differ: unknown
        assert scene_of(run, view, "mixed") == {k: None for k in ("on_highway", "on_ramp", "in_tunnel", "at_intersection", "on_roundabout", "lane_count", "traffic_light")}
        assert set(scene_of(run, view, "none").values()) == {None}


def test_boxes_see_the_same_scene_facts_as_labels():
    run = hand_run([case(rec="a", label={**LANE}, box={"score": 0.9, **LANE}), case(rec="b", box={"score": 0.9, **LANE})],
                   recordings={"a": {"meta": {"is_highway": [True]}}, "b": {"meta": {"is_highway": [False]}}})
    assert scene_of(run, "box_v", "a")["on_highway"] is True and scene_of(run, "box_v", "b")["on_highway"] is False
    assert scene_of(run, "box_v", "a") == scene_of(run, "label_v", "a")


def test_the_box_view_shows_every_fact_a_box_has_under_the_name_of_the_label():
    run = hand_run([case(label={**LANE, "lidar_points": 3}, box={"score": 0.9, **LANE, "heading": 4.0, "path_distance": 20.0, "in_ego_path": True})])
    label, box = run.views.columns["label_v"], run.views.columns["box_v"]
    shared = {"class", "x_m", "y_m", "distance_m", "bearing_deg", "speed_m_s", "road_place", "lane_rel", "in_ego_path", "path_distance_m",
              "path_beyond_m", "path_status", "heading_to_path_deg", "length_m", "frame_index", "ego_speed_m_s", "time_of_day", "on_highway", "lane_count"}
    assert shared <= set(label) and shared <= set(box)
    assert {"lidar_points", "camera_visibility", "direction", "track_key", "kind"} <= set(label) and not ({"lidar_points", "camera_visibility", "direction",
                                                                                                           "track_key"} & set(box))
    assert "score" in box and "score" not in label
    assert all(label[c] == box[c] for c in shared if c in ("class", "x_m", "lane_rel", "in_ego_path", "heading_to_path_deg", "on_highway", "time_of_day"))
    assert run.con.execute("SELECT heading_to_path_deg, bearing_deg FROM box_v").fetchone() == (4.0, 0.0)


def test_a_box_without_path_facts_stays_in_the_view_with_unknown_values():
    run = hand_run([case(frame=1, box={"score": 0.9, **LANE}), case(frame=2, box={"score": 0.1, "no_path": True, "distance": 9.0})])
    assert run.con.execute("SELECT count(*) FROM box_v").fetchone() == (2,)
    assert run.con.execute("SELECT road_place, lane_rel, in_ego_path FROM box_v WHERE score < 0.5").fetchone() == (None, None, None)


def test_a_match_set_without_heading_of_boxes_gives_unknown_and_says_so():
    run = hand_run([case(label={**LANE, "heading": 3.0}, box={"score": 0.9, **LANE})], heading=False)
    assert run.con.execute("SELECT heading_to_path_deg FROM box_v").fetchone() == (None,)
    assert any("pred_heading_to_path_deg" in n for n in run.notes)
    assert not any("pred_heading_to_path_deg" in n for n in hand_run([case(label={**LANE}, box={"score": 0.9, **LANE})]).notes)


def test_frame_scene_replaces_the_value_of_the_recording_and_adds_its_columns():
    run = hand_run([case(frame=1, label={**LANE}), case(frame=2, label={**LANE}), case(frame=3, label={**LANE})],
                   recordings={"r1": {"meta": {"is_highway": [True]}, "is_roundabout": "no"}},
                   frame_scene=[{"frame_key": "r1-f1", "on_highway": False, "on_roundabout": True, "roundabout_in_s": 4.0},
                                {"frame_key": "r1-f2", "on_highway": None, "roundabout_in_s": None}])
    rows = {r[0]: r[1:] for r in run.con.execute("SELECT frame_index, on_highway, on_roundabout, roundabout_in_s FROM label_v").fetchall()}
    assert rows[1] == (False, True, 4.0)       # per second values win
    assert rows[2] == (None, None, None)       # no value that second: unknown, never false (the recording's value is not used either)
    assert rows[3] == (True, False, None)      # no row for the frame: the value of the recording
    assert {"roundabout_in_s", "roundabout_ago_s", "recording_left_s", "scene_source"} <= set(run.views.columns["frame_v"]) and run.views.has_frame_scene
    box = hand_run([case(frame=1, box={"score": 0.9, **LANE})], frame_scene=[{"frame_key": "r1-f1", "roundabout_in_s": 2.0}])
    assert box.con.execute("SELECT roundabout_in_s FROM box_v").fetchone() == (2.0,)


def test_without_frame_scene_the_columns_of_the_seconds_do_not_exist():
    run = hand_run([case(label={**LANE})])
    assert "roundabout_in_s" not in run.views.columns["label_v"] and not run.views.has_frame_scene
