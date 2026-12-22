"""Path, lane and direction of `object_motion` against values calculated by hand (card S1.1)."""

from __future__ import annotations

import math

import pytest
from helpers import NS, STRAIGHT, joined, reader_of
from helpers import lane_scene as scene
from helpers import rows_of_lane as rows_of

import sensor_state
from sensor_state.facts import _path
from sensor_state.readers.synthetic import SceneFrame, SceneRecording, box, ego_at


def test_lane_helpers_by_hand():
    assert [_path.lane_of(o, 3.5) for o in (0.0, 1.75, 1.76, -1.76, 5.25, 5.26, -5.26, 12.0)] == [0, 0, 1, -1, 1, 2, -2, 3]
    assert _path.lane_state(1.4, 3.5, 0.25) == "ego" and _path.lane_state(1.5, 3.5, 0.25) is None
    assert _path.lane_state(2.01, 3.5, 0.25) == "neighbour" and _path.lane_state(5.0, 3.5, 0.25) == "neighbour"
    assert _path.lane_state(5.01, 3.5, 0.25) is None and _path.lane_state(5.51, 3.5, 0.25) == "other"


def test_straight_road_same_oncoming_crossing_standing(tmp_path):
    tracks = {
        1: {i: (15.0 + 5 * i, 3.5, 0.0) for i in range(11)},  # same direction, 15 m ahead, left lane
        2: {i: (45.0 - 5 * i, 3.5, math.pi) for i in range(11)},  # oncoming on the left
        3: {i: (25.0, -10.0 + 2.5 * i, math.pi / 2) for i in range(9)},  # crosses from the right at 5 m/s
        4: {i: (30.0, -3.5, 0.0) for i in range(11)},  # standing in the right lane, behind ego at the end
        5: {i: (-10.0, 0.0, 0.0) for i in range(11)},  # standing behind the start of the path
        6: {i: (70.0, 0.0, 0.0) for i in range(11)},  # standing beyond the end of the path
        None: {2: (30.0, 0.0, 0.0)},  # no track id
    }
    rec, order = scene(STRAIGHT, tracks)
    r = rows_of(tmp_path, rec, order)
    a = r[(2, 1)]
    assert (a["path_offset_m"], a["lane_rel"], a["heading_to_path_deg"], a["direction"], a["path_status"]) == (
        pytest.approx(3.5), 1, pytest.approx(0.0), "same", "ok")
    assert r[(7, 1)]["path_status"] == "ok" and r[(7, 1)]["lane_rel"] == 1  # x = 50: the end of the path itself
    for i in (8, 9, 10):  # 55 m and further: beyond the end, never extrapolated; the speed is still known
        row = r[(i, 1)]
        assert row["path_status"] == "out_of_path" and row["motion_status"] == "ok" and row["speed_m_s"] == pytest.approx(10.0)
        assert all(row[c] is None for c in ("path_offset_m", "lane_rel", "heading_to_path_deg", "direction", "entered_ego_lane"))
    b = r[(3, 2)]
    assert (b["direction"], b["lane_rel"]) == ("oncoming", 1) and abs(b["heading_to_path_deg"]) == pytest.approx(180.0)
    assert r[(10, 2)]["path_status"] == "out_of_path"  # x = -5: before the start
    c = r[(2, 3)]
    assert (c["path_offset_m"], c["lane_rel"], c["direction"]) == (pytest.approx(-5.0), None, "crossing")
    assert (c["road_place"], c["in_ego_path"]) == ("across", False)  # turned against our road: it has no lane of ours
    assert c["heading_to_path_deg"] == pytest.approx(90.0)
    assert r[(4, 3)]["path_offset_m"] == pytest.approx(0.0) and r[(4, 3)]["lane_rel"] is None
    assert r[(4, 3)]["in_ego_path"] is True  # but it stands in our way
    assert (a["road_place"], a["in_ego_path"]) == ("lane", False)
    for i in (0, 5, 10):  # standing: the same value ahead of, beside and behind ego
        s = r[(i, 4)]
        assert (s["path_offset_m"], s["lane_rel"], s["direction"], s["speed_m_s"]) == (
            pytest.approx(-3.5), -1, "standing", pytest.approx(0.0))
    for i in (0, 10):  # behind the start of the path: unknown, but standing needs only the speed
        s = r[(i, 5)]
        assert s["path_status"] == "out_of_path" and s["path_offset_m"] is None and s["direction"] == "standing"
    assert r[(5, 6)]["path_status"] == "out_of_path" and r[(5, 6)]["direction"] == "standing"
    n = r[(2, None)]  # no track: the path values do not need one, direction and entry do
    assert n["path_status"] == "ok" and n["path_offset_m"] == pytest.approx(0.0) and n["lane_rel"] == 0
    assert n["motion_status"] == "no_track" and n["direction"] is None and n["entered_ego_lane"] is None


def test_cut_in_with_jitter_enters_once_and_jitter_never(tmp_path):
    ys = {
        7: [4.0, 3.9, 1.7, 2.0, 1.5, 0.5, 0.4, 0.4],  # moves in; 1.5 to 2.0 is the dead band around the line
        8: [2.1, 1.9, 2.1, 1.9, 2.1, 1.9, 2.1, 1.9],  # jitter on the line only
        9: [0.2, 0.2, 0.2, 4.0, 4.0, 4.0, 4.0, 4.0],  # leaves the ego lane: not an entry
        10: [0.2] * 8,  # always in the ego lane
        11: [8.0, 8.0, 3.0, 3.0, 0.5, 0.5, 0.5, 0.5],  # from the second lane: its last lane before was not the next one
    }
    tracks = {t: {i: (15.0 + 5 * i, y, 0.0) for i, y in enumerate(v)} for t, v in ys.items()}
    rec, order = scene(STRAIGHT, tracks)
    r = rows_of(tmp_path, rec, order)
    assert [r[(i, 7)]["entered_ego_lane"] for i in range(8)] == [False] * 5 + [True] * 3
    assert [r[(i, 7)]["entered_ego_lane_s"] for i in range(8)] == [None] * 5 + [0.0, 0.5, 1.0]
    assert [r[(i, 7)]["lane_rel"] for i in range(8)] == [1, 1, 0, 1, 0, 0, 0, 0]  # 2.0 m is lane 1 (> 1.75)
    for t in (8, 9, 10):
        assert [r[(i, t)]["entered_ego_lane"] for i in range(8)] == [False] * 8
        assert all(r[(i, t)]["entered_ego_lane_s"] is None for i in range(8))
    # 3.0 is the next lane (state neighbour) before 0.5: that is an entry from the next lane at frame 4
    assert [r[(i, 11)]["entered_ego_lane"] for i in range(8)] == [False] * 4 + [True] * 4


def test_curve_offset_and_heading_by_hand(tmp_path):
    # ego drives a left quarter circle of radius 50 around (0, 50), a point every 5 degrees (chord 4.36 m)
    egos = [(50 * math.sin(math.radians(5 * i)), 50 - 50 * math.cos(math.radians(5 * i)), math.radians(5 * i)) for i in range(19)]
    phi = math.radians(45)  # a static object 3.5 m inside the path, radially in from the ego position of frame 9
    inside = (egos[9][0] - 3.5 * math.sin(phi), egos[9][1] + 3.5 * math.cos(phi), phi)
    outside = (egos[9][0] + 3.5 * math.sin(phi), egos[9][1] - 3.5 * math.cos(phi), phi)
    rec, order = scene(egos, {1: {i: inside for i in range(19)}, 2: {i: outside for i in range(19)}})
    r = rows_of(tmp_path, rec, order)
    for key, sign in (((9, 1), 1), ((0, 1), 1), ((9, 2), -1)):  # left of a left turn is the inside
        row = r[key]
        # the chord is 2.5 degrees off the tangent: the nearest point is 3.5 cos 2.5 deg away at best, 3.5 at a vertex
        assert row["path_offset_m"] == pytest.approx(sign * 3.5, abs=0.01)
        assert row["lane_rel"] == sign
        assert abs(row["heading_to_path_deg"]) == pytest.approx(2.5, abs=1e-6)
        assert row["direction"] == "standing"


def test_u_turn_takes_the_part_that_continues_from_ego(tmp_path):
    # out along y = 0 to x = 100, 10 m up, back along y = 10: the two legs are 10 m apart and the object between them
    out = [(5.0 * i, 0.0, 0.0) for i in range(21)] + [(100.0, 5.0, math.pi / 2), (100.0, 10.0, math.pi / 2)]
    back = [(100.0 - 5.0 * k, 10.0, math.pi) for k in range(1, 21)]
    egos = out + back  # frame 10 is at x = 50 outbound (arc 50), frame 32 at x = 50 on the way back (arc 160)
    rec, order = scene(egos, {1: {10: (60.0, 6.0, 0.0), 32: (60.0, 6.0, 0.0)}})
    r = rows_of(tmp_path, rec, order)
    first, second = r[(10, 1)], r[(32, 1)]
    # outbound (heading east): 6 m to the left. Globally the return leg is nearer (4 m) but 100 m of arc away
    assert first["path_offset_m"] == pytest.approx(6.0) and first["lane_rel"] == 2
    # on the way back (heading west) the same point is 4 m to the left of the return leg
    assert second["path_offset_m"] == pytest.approx(4.0) and second["lane_rel"] == 1
    assert abs(second["heading_to_path_deg"]) == pytest.approx(180.0)


def test_ego_standing_gives_no_path(tmp_path):
    rec, order = scene([(0.0, 0.0, 0.0)] * 5, {1: {i: (10.0, 0.0, 0.0) for i in range(5)},
                                                2: {i: (10.0 + i, 0.0, 0.0) for i in range(5)}})
    r = rows_of(tmp_path, rec, order)
    assert {r[(i, 1)]["path_status"] for i in range(5)} == {"out_of_path"}
    assert {r[(i, 1)]["direction"] for i in range(5)} == {"standing"}  # known without a path
    assert {r[(i, 2)]["direction"] for i in range(5)} == {None}  # 2 m/s... moving, but no path: unknown
    assert all(r[(i, 2)]["lane_rel"] is None and r[(i, 2)]["entered_ego_lane"] is None for i in range(5))


def test_missing_ego_samples(tmp_path):
    egos = [None if i == 3 else e for i, e in enumerate(STRAIGHT)]
    rec, order = scene(egos, {1: {i: (35.0, 0.0, 0.0) for i in range(11)}})
    r = rows_of(tmp_path, rec, order)
    assert r[(3, 1)]["path_status"] == "no_sensor" and r[(3, 1)]["motion_status"] == "no_sensor"
    assert r[(3, 1)]["path_offset_m"] is None and r[(3, 1)]["entered_ego_lane"] is None
    others = [r[(i, 1)] for i in range(11) if i != 3]
    assert {o["path_status"] for o in others} == {"ok"} and {o["lane_rel"] for o in others} == {0}
    assert {o["direction"] for o in others} == {"standing"}


def test_ignore_regions_have_no_path_values(tmp_path):
    f = SceneFrame(NS, [box(None, (10.0, 0.0, 0.0), kind="ignore", cls=None, instance="ign")], ego_at())
    sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(SceneRecording(key="a" * 64, frames=[f])))
    row = joined(tmp_path / "s", "object_motion")[0]
    assert row["path_status"] == "no_track" and row["lane_rel"] is None


def test_parameters_change_the_lane(tmp_path):
    rec, order = scene(STRAIGHT, {1: {i: (30.0, 3.0, 0.0) for i in range(11)}})
    wide = rows_of(tmp_path / "a", rec, order, overrides=["facts.object_motion.lane_width_m=7.0"])
    assert wide[(2, 1)]["lane_rel"] == 0  # 3.0 m is inside half of 7 m
    narrow = rows_of(tmp_path / "b", rec, order)
    assert narrow[(2, 1)]["lane_rel"] == 1


def test_only_objects_along_our_road_have_a_lane(tmp_path):
    """A box of 4 x 2 m next to a straight path. The heading decides before the distance does."""
    deg = math.radians
    tracks = {
        1: {2: (20.0, -17.7, deg(-93.0))},  # waits on the crossing road, 5 lane widths away
        2: {2: (20.0, 3.5, deg(29.0))}, 3: {2: (20.0, 3.5, deg(31.0))},  # both sides of along_deg; turned like this a corner reaches into our strip (3.5 - 1.84 m)
        4: {2: (20.0, 3.5, deg(-170.0))},  # oncoming, slightly turned: along our road
        5: {2: (20.0, 10.5, 0.0)}, 6: {2: (20.0, 14.0, 0.0)},  # third lane; fourth: too far for our road
        7: {2: (20.0, -3.5, deg(90.0))},  # across, 2 m of its length reach to 1.5 m: into our strip (1.75 m)
    }
    rec, order = scene(STRAIGHT, tracks)
    r = {t: v for (_, t), v in rows_of(tmp_path, rec, order).items()}
    assert {t: (v["road_place"], v["lane_rel"], v["in_ego_path"]) for t, v in r.items()} == {
        1: ("across", None, False), 2: ("lane", 1, True), 3: ("across", None, True), 4: ("lane", 1, False),
        5: ("lane", 3, False), 6: ("beside", None, False), 7: ("across", None, True)}


def test_a_pedestrian_has_no_lane_but_can_be_in_our_way(tmp_path):
    frames = [SceneFrame(NS + i * 500_000_000, [box(1, (10.0, 1.0, 0.0), (0.6, 0.6, 1.8), cls="Pedestrian"),
                                                box(2, (10.0, -12.0, 0.0), (0.6, 0.6, 1.8), cls="Pedestrian")],
                         ego_at(5.0 * i, 0.0, 0.0)) for i in range(5)]
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(SceneRecording(key="8" * 64, frames=frames)))
    assert res.exit_code == 0, res.problems
    a, b = joined(tmp_path / "s", "object_motion")[:2]
    assert (a["road_place"], a["lane_rel"], a["in_ego_path"]) == ("beside", None, True)
    assert (b["road_place"], b["lane_rel"], b["in_ego_path"]) == ("beside", None, False)
