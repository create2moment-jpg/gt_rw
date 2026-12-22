"""Fact values against answers calculated by hand (scenes in helpers.py)."""

from __future__ import annotations

import math

import pytest
from helpers import NS, joined, lidar_scene, moving_scene, reader_of, table

import sensor_state
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at, lidar_points, radar_points


def _build(tmp_path, *scenes, **kw):
    res = sensor_state.build(out=str(tmp_path / "store"), reader=reader_of(*scenes), **kw)
    assert res.exit_code == 0, res.problems
    return tmp_path / "store"


def test_moved_radar_points(tmp_path):
    rows = joined(_build(tmp_path, moving_scene()), "object_radar")
    mid = next(r for r in rows if r["frame_key"] == rows[1]["frame_key"] and r["track_key"])
    assert mid["radar_points"] == 2  # as counted today: wrong for a car moving at 10 m/s
    assert mid["radar_points_moved"] == 5  # the 3 old points moved with the car are in the box
    assert mid["radar_scans"] == 2 and mid["radar_sensors"] == 2
    assert mid["radar_newest_age_ms"] == pytest.approx(50.0)
    assert mid["radar_rcs_mean_dbsm"] == pytest.approx(6.0)
    assert mid["radar_snr_mean"] == pytest.approx(25.0)
    assert mid["radar_speed_diff_m_s"] == pytest.approx(1.0)  # median 11 minus expected 10
    assert mid["radar_status"] == "ok"
    first = rows[0]  # radar sample without any point: the count is 0, the rest is unknown
    assert first["radar_points"] == 0 and first["radar_points_moved"] == 0 and first["radar_scans"] == 0
    assert first["radar_newest_age_ms"] is None and first["radar_snr_mean"] is None


def test_radar_speed_difference_only_where_the_unknown_mounting_cannot_matter(tmp_path):
    """Truck at (0, 3.5) driving 25 m/s forward: across the line of sight, the 6 m of unknown radar position are worth
    25 * 3.5 / 3.5 * 6 / 3.5 = 42.9 m/s. Car at (30, 0) at 25 m/s: straight along the line of sight, no error. The
    value of a car 20 m ahead and 1 m to the side at 15 m/s is 15 * 1 / 20.02 * 6 / 20.02 = 0.22 m/s: a value."""
    row = lambda x, y, v: (x, y, 0.0, 5.0, 20.0, 1, v)  # noqa: E731
    frames = []
    for i in range(3):
        pts = [row(0.0, 3.5, 0.0)] * 2 + [row(30.0, 0.0, 25.0)] * 2 + [row(20.0, 1.0, 15.0)] * 2 if i == 1 else []
        labels = [box(1, (-12.5 + 12.5 * i, 3.5, 0.75)), box(2, (17.5 + 12.5 * i, 0.0, 0.75)),
                  box(3, (12.5 + 7.5 * i, 1.0, 0.75))]
        frames.append(SceneFrame(NS + i * NS // 2, labels, ego_at(), radar_points(pts), lidar_points([])))
    store = _build(tmp_path, SceneRecording(key="5" * 64, frames=frames))
    def middle(path):
        rows = joined(path, "object_radar")
        return {r["track_id"]: r for r in rows if r["frame_key"] == rows[3]["frame_key"]}

    mid = middle(store)
    assert mid["1"]["radar_points"] == 2 and mid["1"]["radar_speed_diff_m_s"] is None  # truck: unknown, not 0
    assert mid["2"]["radar_speed_diff_m_s"] == pytest.approx(0.0)  # car ahead: a value
    assert mid["3"]["radar_speed_diff_m_s"] == pytest.approx(15.0 - 300.0 / math.hypot(20.0, 1.0))
    wide = _build(tmp_path / "b", SceneRecording(key="5" * 64, frames=frames), overrides=["facts.object_radar.max_view_error_m_s=1000.0"])
    assert middle(wide)["1"]["radar_speed_diff_m_s"] == pytest.approx(0.0)  # the bound is a parameter


def test_speed_from_track(tmp_path):
    rows = joined(_build(tmp_path, moving_scene()), "object_motion")
    tracked = [r for r in rows if r["track_key"]]
    assert [r["vx_m_s"] for r in tracked] == pytest.approx([10.0, 10.0, 10.0])
    assert all(r["vy_m_s"] == pytest.approx(0.0) for r in tracked)
    assert all(r["speed_m_s"] == pytest.approx(10.0) for r in tracked)
    assert all(r["turn_rate_deg_s"] == pytest.approx(0.0) for r in tracked)
    assert {r["motion_status"] for r in tracked} == {"ok"}


def test_missing_track_gives_no_track_and_unknown_moved_count(tmp_path):
    store = _build(tmp_path, moving_scene())
    odd = next(r for r in joined(store, "object_radar") if r["key_source"] == "instance")
    assert odd["radar_status"] == "no_track"
    assert odd["radar_points"] == 1  # counted, because the radar exists
    assert odd["radar_points_moved"] is None and odd["radar_speed_diff_m_s"] is None
    mot = next(r for r in joined(store, "object_motion") if r["key_source"] == "instance")
    assert mot["motion_status"] == "no_track" and mot["speed_m_s"] is None


def test_missing_sensor_is_unknown_not_zero(tmp_path):
    frame = SceneFrame(NS, [box(1, (10.0, 0.0, 0.75))], ego=None, radar=None, lidar=None)
    store = _build(tmp_path, SceneRecording(key="3" * 64, frames=[frame]))
    radar, lidar, motion = (joined(store, g)[0] for g in ("object_radar", "object_lidar", "object_motion"))
    assert radar["radar_status"] == "no_sensor" and lidar["lidar_status"] == "no_sensor"
    assert all(radar[k] is None for k in ("radar_points", "radar_points_moved", "radar_scans", "radar_sensors"))
    assert all(lidar[k] is None for k in ("lidar_points", "lidar_length_cover", "lidar_blocked_share"))
    assert motion["motion_status"] == "no_sensor"  # a track, but the car's own motion is missing
    fr = table(store, "frame")
    assert fr["ego_speed_m_s"] == [None] and fr["radar_points_total"] == [None] and fr["lidar_offset_ms"] == [None]


def test_lidar_points_cover_and_blocked_share(tmp_path):
    rows = joined(_build(tmp_path, lidar_scene()), "object_lidar")
    near, far = rows
    assert near["lidar_points"] == 4
    assert near["lidar_length_cover"] == pytest.approx(0.5)
    assert near["lidar_blocked_share"] == pytest.approx(0.6)
    assert near["lidar_status"] == "ok"
    assert far["lidar_points"] == 0 and far["lidar_length_cover"] == 0.0  # sensor exists: a count of 0
    assert far["lidar_blocked_share"] is None  # 2 rays are fewer than 5: unknown


def test_default_origin_is_used_when_calibration_is_unknown(tmp_path):
    scene = lidar_scene()
    scene.lidar_origin_m = None
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(scene))
    assert res.exit_code == 0  # origin (1.4, 0, 2.0) from the parameters; no crash, status ok
    assert joined(tmp_path / "s", "object_lidar")[0]["lidar_status"] == "ok"


def test_metadata_value_mixed_unknown(tmp_path):
    a = SceneRecording(
        key="4" * 64,
        fields={"time_of_day": ["Day", "Night"], "precipitation": ["None"], "sky": ["NotSet"], "atmosphere": ["NotSet"],
                "road_type": [], "speed_limit_kmh": [50, 70], "is_tunnel": [False, True], "is_intersection": [True],
                "is_roundabout": [False]},
        extra={"map": {"is_rural": [True]}, "country_code": ["DE"]},
        frames=[SceneFrame(NS, [])],
    )
    b = SceneRecording(key="5" * 64, fields={"speed_limit_kmh": [50, 50]}, frames=[SceneFrame(NS, [])])
    store = _build(tmp_path, a, b)
    t = table(store, "recording")
    ra = {c: t[c][0] for c in t}
    assert ra["time_of_day"] == "mixed" and ra["is_tunnel"] == "mixed"
    assert ra["precipitation"] == "None"  # the word "None" is a value, not unknown
    assert ra["sky"] is None and ra["atmosphere"] is None and ra["road_type"] is None  # NotSet / no value -> unknown
    assert ra["speed_limit_kmh"] is None  # mixed int: unknown
    assert ra["is_intersection"] == "yes" and ra["is_roundabout"] == "no"
    assert '"country_code"' in ra["meta_json"]
    assert t["speed_limit_kmh"][1] == 50 and t["time_of_day"][1] is None
    assert t["is_tunnel"][1] is None  # no value at all: unknown, not "no"


def test_object_and_frame_and_track_tables(tmp_path):
    scene = moving_scene()
    scene.frames[1].labels.append(box(None, (1.0, 1.0, 0.5), kind="ignore", cls=None, instance="ign-0"))
    store = _build(tmp_path, scene)
    objs = table(store, "object")
    assert sorted(set(objs["kind"])) == ["ignore", "object"]
    assert len(objs["object_key"]) == len(set(objs["object_key"])) == 5
    tr = table(store, "track")
    assert tr["track_frames"] == [3] and tr["track_min_distance_m"] == [20.0] and tr["track_class"] == ["PassengerCar"]
    fr = table(store, "frame")
    assert fr["gap_s"] == [None, pytest.approx(0.1), pytest.approx(0.1)]
    assert fr["ego_x_m"] == [0.0, 0.0, 0.0]
    assert fr["radar_points_total"] == [0, 7, 0]
    ob = {c: objs[c][0] for c in objs}
    assert ob["distance_m"] == pytest.approx(20.0) and ob["bearing_deg"] == pytest.approx(0.0)
    ig = next(i for i, k in enumerate(objs["kind"]) if k == "ignore")
    assert objs["track_key"][ig] is None and objs["key_source"][ig] == "instance"


def test_auto_labels_have_unknown_occlusion_and_lights_are_three_state(tmp_path):
    f = SceneFrame(NS, [box(1, (10, 0, 0.75), occlusion=0.0, brake_light="Unsure", turn_left="On", turn_right="Off")])
    auto = SceneRecording(key="6" * 64, label_kind="auto", frames=[f])
    manual = SceneRecording(key="7" * 64, label_kind="manual", frames=[f])
    t = table(_build(tmp_path, auto, manual), "object")
    assert t["label_occlusion"] == [None, 0.0]
    assert t["brake_light"] == [None, None] and t["turn_left"] == ["On", "On"] and t["turn_right"] == ["Off", "Off"]


def test_ego_relative_to_first_frame(tmp_path):
    fr = [SceneFrame(NS, [], ego_at(100.0, 50.0, 0.5)), SceneFrame(2 * NS, [], ego_at(103.0, 50.0, 0.5))]
    t = table(_build(tmp_path, SceneRecording(key="8" * 64, frames=fr)), "frame")
    assert t["ego_x_m"][0] == 0.0 and t["ego_yaw_deg"][0] == pytest.approx(0.0)
    assert t["ego_x_m"][1] == pytest.approx(3.0 * 0.8776, abs=1e-3)  # 3 m along world x, seen in the first car's axes
    assert t["ego_y_m"][1] == pytest.approx(-3.0 * 0.4794, abs=1e-3)
