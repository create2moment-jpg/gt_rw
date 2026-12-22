"""`object_history` against values calculated by hand (card S1.2, DR-28)."""

from __future__ import annotations

import pytest
from helpers import NS, joined, reader_of
from helpers import history_frame as frame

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


def history(tmp_path, frames, **kw):
    rec = SceneRecording(key="c" * 64, frames=frames)
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec), **kw)
    assert res.exit_code == 0, res.problems
    return joined(tmp_path / "s", "object_history")


def test_seen_by_follows_the_point_counts(tmp_path):
    pattern = [("none", "none"), ("hit", "none"), ("none", "hit"), ("none", "none"), ("none", "none"),
               ("hit", "hit"), ("hit", "none"), ("none", "none")]
    rows = history(tmp_path, [frame(i, [box(1, (20.0, 0.0, 0.75))], r, li) for i, (r, li) in enumerate(pattern)])
    assert [r["seen_by"] for r in rows] == ["none", "radar", "lidar", "none", "none", "radar+lidar", "radar", "none"]
    assert [r["track_age_s"] for r in rows] == pytest.approx([0.5 * i for i in range(8)])
    assert [r["track_gap_s"] for r in rows] == [None] + [pytest.approx(0.5)] * 7  # first label: does not apply
    assert {r["history_status"] for r in rows} == {"ok"}
    assert "seen_again" not in rows[0] and "seen_again_s" not in rows[0]  # v3: one stray point decided it


def test_track_with_a_label_gap(tmp_path):
    labelled = {0, 1, 2, 4, 5}  # no label at frame 3: the gap before frame 4 is 1.0 s
    rows = history(tmp_path, [frame(i, [box(1, (20.0, 0.0, 0.75))] if i in labelled else [], "hit", "hit") for i in range(6)])
    assert [r["track_gap_s"] for r in rows] == [None, 0.5, 0.5, 1.0, 0.5]
    assert [r["track_age_s"] for r in rows] == [0.0, 0.5, 1.0, 2.0, 2.5]


def test_one_sensor_missing_makes_seen_by_unknown(tmp_path):
    spec = [("hit", "none"), ("hit", None), ("hit", "none")]  # the lidar sample of the middle frame is missing
    rows = history(tmp_path, [frame(i, [box(1, (20.0, 0.0, 0.75))], r, li) for i, (r, li) in enumerate(spec)])
    mid = rows[1]
    assert mid["seen_by"] is None and mid["history_status"] == "no_sensor"
    assert mid["track_age_s"] == pytest.approx(0.5)  # the track values do not need the sensors
    assert [rows[0]["seen_by"], rows[2]["seen_by"]] == ["radar", "radar"]


def test_object_without_track_has_evidence_but_no_history(tmp_path):
    rows = history(tmp_path, [frame(0, [box(None, (20.0, 0.0, 0.75))], "hit", "hit")])
    r = rows[0]
    assert r["seen_by"] == "radar+lidar" and r["history_status"] == "no_track"
    assert r["track_age_s"] is None and r["track_gap_s"] is None and r["camera_again"] is None


CAM = {"front": camera_at()}
CUBE = (2.0, 2.0, 2.0)


def camera_history(tmp_path, shares, boxes=None, cams=None):
    """A cube at x = 20 (in the front image) hidden by a truck at x = 10 where share is 1, free where it is 0; share 0.75 by a
    truck that covers the cube from y = -3 to y = 0.2 (3 of 4 sample columns)."""
    frames = []
    for i, sh in enumerate(shares):
        labels = [box(1, (20.0, 0.0, 0.0), CUBE)]
        if sh == 1:
            labels.append(box(2, (10.0, 0.0, 0.0), (2.0, 6.0, 4.0)))
        elif sh == 0.75:
            labels.append(box(2, (10.0, -1.4, 0.0), (2.0, 3.2, 4.0)))
        if boxes and i in boxes:
            labels = [boxes[i]]
        frames.append(SceneFrame(NS + i * NS // 2, labels, ego_at(), radar_points([]), lidar_points([])))
    rec = SceneRecording(key="d" * 64, frames=frames, cameras=CAM if cams is None else cams)
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec),
                             overrides=["facts.object_camera.samples_per_axis=4", "facts.object_visibility.samples_per_axis=4", "facts.object_camera_part.samples_per_axis=4"])
    assert res.exit_code == 0, res.problems
    rows = [r for r in joined(tmp_path / "s", "object_history") if r["track_id"] == "1"]
    return rows, [r["hidden_by_traffic_share"] for r in joined(tmp_path / "s", "object_visibility") if r["track_id"] == "1"]


def test_camera_again_after_traffic_hid_it(tmp_path):
    rows, shares = camera_history(tmp_path, [0, 0, 1, 1, 1, 0.75, 0, 0])
    assert shares[:5] == [0.0, 0.0, 1.0, 1.0, 1.0] and shares[5] == 0.75  # the in-between frame changes nothing
    assert [r["camera_again"] for r in rows] == [False] * 6 + [True, True]
    assert [r["camera_again_s"] for r in rows] == [None] * 6 + [0.0, 0.5]
    assert [r["camera_gap_s"] for r in rows] == [None] * 6 + [2.0, 2.0]  # first hidden frame 1.0 s, first visible frame 3.0 s


def test_a_track_that_starts_hidden_has_no_gap(tmp_path):
    rows, _ = camera_history(tmp_path, [1, 1, 1, 0, 0])
    assert [r["camera_again"] for r in rows] == [False] * 5 and {r["camera_gap_s"] for r in rows} == {None}


def test_a_gap_outside_the_view_neither_starts_nor_ends(tmp_path):
    # frames 2 and 3: the cube is 12 m to the side, in no image (outside_image_share 1)
    away = {i: box(1, (10.0, 12.0, 0.0), CUBE) for i in (2, 3)}
    rows, _ = camera_history(tmp_path, [0, 0, 0, 0, 0, 0], boxes=away)
    assert [r["camera_again"] for r in rows] == [False] * 6
    # hidden, out of the view (2 frames, they change nothing), hidden again, free: the gap runs from the first hidden frame
    rows, _ = camera_history(tmp_path / "b", [0, 1, 0, 0, 1, 0], boxes={2: away[2], 3: away[3]})
    assert [r["camera_again"] for r in rows] == [False] * 5 + [True]
    assert rows[5]["camera_gap_s"] == pytest.approx(2.0)  # frame 1 to frame 5


def test_unknown_camera_view_gives_unknown(tmp_path):
    rows, _ = camera_history(tmp_path, [0, 1, 0], cams={})
    assert {r["camera_again"] for r in rows} == {None} and {r["camera_gap_s"] for r in rows} == {None}
    assert [r["seen_by"] for r in rows] == ["none"] * 3  # the sensor evidence does not need a camera


def test_history_pulls_in_its_inputs_and_follows_them(tmp_path):
    rec = SceneRecording(key="c" * 64, frames=[frame(0, [box(1, (20.0, 0.0, 0.75))], "hit", "hit")])
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec), overrides=['build.facts=["object_history"]'])
    assert res.exit_code == 0
    assert {"object_radar", "object_lidar", "object_motion", "object_camera", "object_visibility"} <= set(res.result["recomputed"])
