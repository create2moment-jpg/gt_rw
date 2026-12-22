"""`object_visibility` (experimental) against values calculated by hand. Camera at the car origin looking forward,
1000 x 500 px, f = 500, 4 samples per axis. For a cube of side 2 at x = 20 the samples are x = 19.25 .. 20.75 and
y, z = -.75, -.25, .25, .75."""

from __future__ import annotations

import duckdb
import pytest
from helpers import CUBE, NS, OVR, lidar_scene, object_rows, reader_of, table

import sensor_state
from sensor_state.readers.synthetic import (
    SceneFrame,
    SceneRecording,
    box,
    camera_at,
    ego_at,
    lidar_points,
    radar_points,
)


def run(tmp_path, labels, cams=None, lidar=None, radar=None, overrides=(), **rec):
    frame = SceneFrame(NS, labels, ego_at(), radar, lidar)
    scene = SceneRecording(key="f" * 64, frames=[frame], cameras={"front": camera_at()} if cams is None else cams, **rec)
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(scene),
                             overrides=['build.facts=["object_visibility"]', *OVR, *overrides])
    assert res.exit_code == 0, res.problems
    t = table(tmp_path / "s", "object_visibility")
    return [{c: t[c][i] for c in t} for i in range(len(t["object_key"]))]


def key_of(tmp_path, i):
    return object_rows(tmp_path / "s")[i]["object_key"]


def test_fully_behind_a_truck(tmp_path):
    rows = run(tmp_path, [box(1, (30.0, 0.0, 0.0), CUBE), box(2, (10.0, 0.0, 0.0), (2.0, 6.0, 4.0))])
    car, truck = rows
    assert car["hidden_by_traffic_share"] == 1.0 and car["camera_visibility"] == "hidden_by_traffic"
    assert car["hidden_by_object_key"] == key_of(tmp_path, 1)
    assert truck["hidden_by_traffic_share"] == 0.0 and truck["hidden_by_object_key"] is None
    assert truck["camera_visibility"] == "visible"  # the car behind it does not hide it


def test_half_behind(tmp_path):
    # the truck covers y -3 .. 0: the samples with y -.75 and -.25 are hidden, +.25 and +.75 are not: 8 of 16 columns
    car, _ = run(tmp_path, [box(1, (20.0, 0.0, 0.0), CUBE), box(2, (10.0, -1.5, 0.0), (2.0, 3.0, 4.0))])
    assert car["hidden_by_traffic_share"] == pytest.approx(0.5) and car["camera_visibility"] == "partly_visible"
    assert car["hidden_by_object_key"] is not None


def test_truck_behind_a_car_is_partly_hidden(tmp_path):
    # truck 2 x 6 x 4 at x = 30 behind a 2 x 2 x 2 cube at x = 15: |y| = .75 samples are behind the cube (the ray is at
    # 0.36 m at x = 14), |y| = 2.25 samples pass beside it (1.02 m or more); the height of the truck does not matter: 32 of 64
    truck, cube = run(tmp_path, [box(1, (30.0, 0.0, 0.0), (2.0, 6.0, 4.0)), box(2, (15.0, 0.0, 0.0), CUBE)])
    assert truck["hidden_by_traffic_share"] == pytest.approx(0.5) and truck["camera_visibility"] == "partly_visible"
    assert cube["hidden_by_traffic_share"] == 0.0


def test_two_overlapping_occluders_count_once(tmp_path):
    # A covers y -3 .. 0 (hides y -.75 and -.25: 0.5), B covers y -1.5 .. 0.2 (hides -.75, -.25 and +.25: 0.75).
    # Union 0.75, not 1.25; B covers most
    car, _, _ = run(tmp_path, [box(1, (20.0, 0.0, 0.0), CUBE), box(2, (10.0, -1.5, 0.0), (2.0, 3.0, 4.0)),
                               box(3, (12.0, -0.65, 0.0), (2.0, 1.7, 4.0))])
    assert car["hidden_by_traffic_share"] == pytest.approx(0.75)
    assert car["hidden_by_object_key"] == key_of(tmp_path, 2)
    assert car["camera_visibility"] == "partly_visible"


def test_farther_box_and_ignore_region_do_not_hide(tmp_path):
    car, _, _ = run(tmp_path, [box(1, (20.0, 0.0, 0.0), CUBE), box(2, (40.0, 0.0, 0.0), (2.0, 10.0, 6.0)),
                               box(None, (10.0, 0.0, 0.0), (2.0, 6.0, 4.0), kind="ignore", cls=None, instance="ign")])
    assert car["hidden_by_traffic_share"] == 0.0 and car["hidden_by_object_key"] is None
    assert car["camera_visibility"] == "visible"


def test_outside_view_with_and_without_points(tmp_path):
    # a cube 12 m to the side at 10 m ahead is in no image; lidar points in it confirm it, none does not
    inside = [(10.0, 12.0, 0.0)] * 5
    with_pts, _ = run(tmp_path / "a", [box(1, (10.0, 12.0, 0.0), CUBE), box(2, (30.0, 0.0, 0.0), CUBE)],
                      lidar=lidar_points(inside), radar=radar_points([]))
    assert (with_pts["camera_visibility"], with_pts["confirmed_by_points"]) == ("outside_view", True)
    assert with_pts["hidden_by_traffic_share"] is None  # no camera sees it: does not apply
    without, _ = run(tmp_path / "b", [box(1, (10.0, 12.0, 0.0), CUBE), box(2, (30.0, 0.0, 0.0), CUBE)],
                     lidar=lidar_points([(10.0, 12.0, 0.0)] * 4), radar=radar_points([]))  # 4 < 5
    assert (without["camera_visibility"], without["confirmed_by_points"]) == ("outside_view", False)


def test_radar_moved_points_confirm_and_one_missing_sensor_is_not_unknown(tmp_path):
    tracked = [box(1, (20.0, 0.0, 0.0), CUBE)]
    only_radar = run(tmp_path / "a", tracked, lidar=None, radar=radar_points([(20.0, 0.0, -0.01, 5.0, 20.0, 1, 0.0)] * 3))
    assert only_radar[0]["confirmed_by_points"] is None  # one frame: no speed, so no moved radar count; lidar missing
    only_lidar = run(tmp_path / "b", tracked, lidar=lidar_points([]), radar=None)
    assert only_lidar[0]["confirmed_by_points"] is False  # the one sensor that exists is below its threshold


def test_no_lidar_and_no_radar_is_unknown(tmp_path):
    row = run(tmp_path, [box(1, (20.0, 0.0, 0.0), CUBE)], lidar=None, radar=None)[0]
    assert row["confirmed_by_points"] is None and row["camera_visibility"] == "visible" and row["visibility_status"] == "ok"


def test_no_camera_is_unknown(tmp_path):
    row = run(tmp_path, [box(1, (20.0, 0.0, 0.0), CUBE)], cams={}, lidar=lidar_points([(20.0, 0.0, 0.0)] * 6))[0]
    assert row["visibility_status"] == "no_sensor" and row["camera_visibility"] is None
    assert row["hidden_by_traffic_share"] is None and row["confirmed_by_points"] is True  # points do not need a camera


def test_a_wall_in_front_is_not_a_class_any_more(tmp_path):
    # lidar_scene: 6 of 10 rays stop 5 m in front of the box at 10 m (blocked share 0.6), no labelled box in between.
    # Version 2 has no class "hidden_by_other": "visible" means "not hidden by a LABELLED box"
    scene = lidar_scene()
    scene.cameras = {"front": camera_at()}
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(scene), overrides=['build.facts=["object_visibility"]'])
    assert res.exit_code == 0
    t = table(tmp_path / "s", "object_visibility")
    assert t["camera_visibility"][0] == "visible" and t["hidden_by_traffic_share"][0] == 0.0
    assert table(tmp_path / "s", "object_lidar")["lidar_blocked_share"][0] == pytest.approx(0.6)  # still there for whoever wants it
    assert "hidden_by_other" not in set(t["camera_visibility"])
    # the far box (30 m) is behind the near one for the camera: hidden by a labelled box
    assert t["camera_visibility"][1] == "hidden_by_traffic" and t["hidden_by_traffic_share"][1] == 1.0


def test_fallback_field_of_view_is_recognisable(tmp_path):
    ovr = ['facts.object_camera.fallback_name="fc1"', "facts.object_camera.fallback_h_deg=90.0",
           "facts.object_camera.fallback_v_deg=53.13010235415598",
           'facts.object_visibility.fallback_name="fc1"', "facts.object_visibility.fallback_h_deg=90.0",
           "facts.object_visibility.fallback_v_deg=53.13010235415598"]
    rows = run(tmp_path, [box(1, (30.0, 0.0, 0.0), CUBE), box(2, (10.0, 0.0, 0.0), (2.0, 6.0, 4.0))], cams={}, overrides=ovr)
    assert [r["camera_visibility"] for r in rows] == ["hidden_by_traffic", "visible"]
    assert set(table(tmp_path / "s", "object_camera")["best_camera"]) == {"fov:fc1"}


def test_fallback_needs_opening_angles(tmp_path):
    scene = SceneRecording(key="f" * 64, frames=[SceneFrame(NS, [box(1, (20.0, 0.0, 0.0))], ego_at())])
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(scene),
                             overrides=['build.facts=["object_camera"]', 'facts.object_camera.fallback_name="x"'])
    assert res.exit_code == 1 and any("fallback" in p.text for p in res.problems)


def test_labeller_and_computed_occlusion_side_by_side(tmp_path):
    labels = [box(1, (30.0, 0.0, 0.0), CUBE, occlusion=0.0), box(2, (10.0, 0.0, 0.0), (2.0, 6.0, 4.0), occlusion=0.0)]
    for kind, expect in (("manual", 0.0), ("auto", None)):
        out = tmp_path / kind
        scene = SceneRecording(key="f" * 64, label_kind=kind, cameras={"front": camera_at()},
                               frames=[SceneFrame(NS, labels, ego_at(), radar_points([]), lidar_points([]))])
        sensor_state.build(out=str(out), reader=reader_of(scene), overrides=['build.facts=["object_visibility"]', *OVR])
        obj, vis = table(out, "object"), table(out, "object_visibility")
        assert obj["label_occlusion"][0] == expect  # unknown for automatic labels; never merged into the computed value
        assert vis["hidden_by_traffic_share"][0] == 1.0
        con = duckdb.connect()
        con.register("o", __import__("pyarrow").table(obj))
        con.register("v", __import__("pyarrow").table(vis))
        n = con.sql("SELECT count(*) FROM o JOIN v USING (object_key) WHERE v.hidden_by_traffic_share > 0.8 "
                    "AND o.label_occlusion < 0.2").fetchall()[0][0]
        assert n == (1 if kind == "manual" else 0)  # the labeller says 0.0, the computed value says hidden: they disagree


def test_object_visibility_defaults_do_not_change_other_groups(tmp_path):
    scene = lidar_scene()
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(scene), overrides=['build.facts=["object_visibility"]'])
    assert res.exit_code == 0 and set(table(tmp_path / "s", "object_visibility")["visibility_status"]) == {"no_sensor"}
