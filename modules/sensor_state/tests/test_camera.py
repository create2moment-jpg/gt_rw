"""`object_camera` against values calculated by hand (card S1.3). Camera at the car origin, 1000 x 500 px, f = 500:
90 degrees across (|y / x| <= 1 is inside), |z / x| <= 0.5 inside vertically."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import NS, joined, reader_of

import sensor_state
from sensor_state.core.model import CameraCalibration
from sensor_state.facts import _camera
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, camera_at, ego_at


def cameras(tmp_path, labels, cams, overrides=()):
    rec = SceneRecording(key="d" * 64, frames=[SceneFrame(NS, labels, ego_at())], cameras=cams)
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec), overrides=['build.facts=["object_camera"]', *overrides])
    assert res.exit_code == 0, res.problems
    return joined(tmp_path / "s", "object_camera")


FRONT = {"front": camera_at()}


def test_projection_by_hand():
    cam = camera_at()
    pts = np.array([[10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [10.0, -10.0, 0.0], [10.0, 0.0, 5.1], [10.0, 0.0, -4.9],
                    [-10.0, 0.0, 0.0], [0.05, 0.0, 0.0]])
    # centre; 45 degrees left (u = 0: on the edge, inside); 45 degrees right (u = 1000); above the top edge
    # (v = -... outside); just inside at the bottom; behind; in front of the camera but nearer than 0.1 m
    got = _camera.in_image(cam, pts, 0.1)
    assert got.tolist() == [True, True, True, False, True, False, False]


def test_box_in_front_centred(tmp_path):
    r = cameras(tmp_path, [box(1, (10.0, 0.0, 0.0), (2.0, 2.0, 2.0))], FRONT)[0]
    assert (r["camera_status"], r["cameras_in_view"], r["best_camera"], r["outside_image_share"]) == ("ok", 1, "front", 0.0)


def test_box_partly_outside_the_edge(tmp_path):
    # x 9..11, y 8.8..10.8 (centre y 9.8), 4 samples per axis: outside where y > x (u < 0). By hand 6 of 16 pairs
    # (y = 9.55 > 9.25; 10.05 > 9.25, 9.75; 10.55 > 9.25, 9.75, 10.25); the height is inside for every sample
    r = cameras(tmp_path, [box(1, (10.0, 9.8, 0.0), (2.0, 2.0, 2.0))], FRONT, ["facts.object_camera.samples_per_axis=4"])[0]
    assert r["outside_image_share"] == pytest.approx(6 / 16)
    assert r["cameras_in_view"] == 1 and r["best_camera"] == "front"  # the centre (0.98 across) is inside


def test_box_fully_outside_the_side(tmp_path):
    r = cameras(tmp_path, [box(1, (10.0, 12.0, 0.0), (2.0, 2.0, 2.0))], FRONT)[0]
    assert (r["cameras_in_view"], r["best_camera"], r["outside_image_share"]) == (0, None, 1.0)  # no camera: does not apply


def test_box_behind_the_camera(tmp_path):
    r = cameras(tmp_path, [box(1, (-10.0, 0.0, 0.0), (2.0, 2.0, 2.0))], FRONT)[0]
    assert (r["camera_status"], r["cameras_in_view"], r["best_camera"], r["outside_image_share"]) == ("ok", 0, None, 1.0)


def test_box_crossing_the_image_plane(tmp_path):
    # centre at the camera, 2 x 1.2 x 2 m, 4 samples per axis: x = -.75 -.25 (behind) and .25, .75. Only x = .75 can be
    # inside: |y| <= .45 gives |y / x| <= .6 (all 4 y), |z| .25 gives |z / x| = .33 inside, |z| .75 gives 1.0 outside:
    # 4 y * 2 z = 8 of 64 inside. x = .25: |z / x| >= 1 is outside. The centre is not in front of the camera.
    r = cameras(tmp_path, [box(1, (0.0, 0.0, 0.0), (2.0, 1.2, 2.0))], FRONT, ["facts.object_camera.samples_per_axis=4"])[0]
    assert r["outside_image_share"] == pytest.approx(56 / 64) and r["cameras_in_view"] == 0 and r["best_camera"] == "front"


def test_two_cameras_best_and_union(tmp_path):
    cams = {"front": camera_at(), "rear": camera_at(yaw_deg=180.0)}
    rows = cameras(tmp_path, [box(1, (10.0, 0.0, 0.0), (2.0, 2.0, 2.0)), box(2, (-10.0, 0.0, 0.0), (2.0, 2.0, 2.0)),
                              box(3, (0.0, 20.0, 0.0), (2.0, 2.0, 2.0))], cams)
    assert [(r["cameras_in_view"], r["best_camera"], r["outside_image_share"]) for r in rows] == [
        (1, "front", 0.0), (1, "rear", 0.0), (0, None, 1.0)]  # the third is at the side: in no image


def test_camera_choice_by_name(tmp_path):
    cams = {"front": camera_at(), "rear": camera_at(yaw_deg=180.0)}
    rows = cameras(tmp_path, [box(2, (-10.0, 0.0, 0.0), (2.0, 2.0, 2.0))], cams, ['facts.object_camera.cameras=["front"]'])
    assert rows[0]["best_camera"] is None and rows[0]["outside_image_share"] == 1.0  # the rear camera does not count
    none = cameras(tmp_path / "x", [box(2, (-10.0, 0.0, 0.0), (2.0, 2.0, 2.0))], cams, ['facts.object_camera.cameras=["side"]'])
    assert none[0]["camera_status"] == "no_sensor" and none[0]["outside_image_share"] is None


def test_no_calibration_is_unknown_not_outside(tmp_path):
    r = cameras(tmp_path, [box(1, (10.0, 0.0, 0.0))], {})[0]
    assert r["camera_status"] == "no_sensor"
    assert r["cameras_in_view"] is None and r["best_camera"] is None and r["outside_image_share"] is None


def cylinder(model="cylinder", cut_deg=0.0):
    c = camera_at()
    return CameraCalibration((1000, 1000), (300.0, 300.0), (500.0, 500.0), c.rotation, c.translation, model, np.radians(cut_deg))


def test_cylinder_by_hand():
    # u = 500 - 300 * bearing: the edges are at 500/300 rad = 95.5 degrees, so a point a little behind the camera is in
    # the image; v = 500 - 300 * z / horizontal distance: the edge is at z = 1.667 * distance
    pts = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [-0.5, 10.0, 0.0], [-3.0, 10.0, 0.0], [-10.0, 0.0, 0.0],
                    [10.0, 0.0, 16.0], [10.0, 0.0, 17.0], [0.05, 0.0, 0.0]])
    assert _camera.in_image(cylinder(), pts, 0.1).tolist() == [True, True, True, False, False, True, False, False]


def test_deformed_cylinder_equals_the_cylinder_below_the_cut_angle_and_reaches_higher_above():
    low = np.array([[10.0, y, z] for y in (-20.0, 0.0, 20.0) for z in (-3.0, 0.0, 3.0)])  # steepest: 16.7 degrees
    a, b = cylinder(), cylinder("deformed_cylinder", 20.0)
    assert _camera.in_image(a, low, 0.1).tolist() == _camera.in_image(b, low, 0.1).tolist()
    high = np.array([[10.0, 0.0, 20.0]])  # 63.4 degrees up: 300 * 2 = 600 px above the centre in a cylinder
    assert not _camera.in_image(a, high, 0.1)[0] and _camera.in_image(b, high, 0.1)[0]


def test_an_unknown_camera_model_is_refused():
    with pytest.raises(ValueError, match="not supported"):
        _camera.in_image(cylinder("fisheye"), np.zeros((1, 3)), 0.1)


def test_on_a_tie_the_first_camera_name_wins(tmp_path):
    r = cameras(tmp_path, [box(1, (10.0, 0.0, 0.0), (2.0, 2.0, 2.0))], {"b": camera_at(), "a": camera_at()})[0]
    assert (r["best_camera"], r["cameras_in_view"]) == ("a", 2)
