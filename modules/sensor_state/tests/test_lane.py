"""Path, lane and direction of `object_path` (and the speed of `object_motion`) against values calculated by hand (card S1.1, DR-27)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from helpers import NS, STRAIGHT, by_track, joined, object_rows, reader_of, table
from helpers import lane_scene as scene
from helpers import rows_of_lane as rows_of

import sensor_state
from sensor_state.facts import _path, object_path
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
        6: {i: (80.0, 0.0, 0.0) for i in range(11)},  # standing beyond the end of the path and its extension
        None: {2: (30.0, 0.0, 0.0)},  # no track id
    }
    rec, order = scene(STRAIGHT, tracks)
    r = rows_of(tmp_path, rec, order)
    a = r[(2, 1)]
    assert (a["path_offset_m"], a["lane_rel"], a["heading_to_path_deg"], a["direction"], a["path_status"]) == (
        pytest.approx(3.5), 1, pytest.approx(0.0), "same", "ok")
    assert a["path_beyond_m"] == 0.0 and a["path_distance_m"] == pytest.approx(15.0)  # 25 m - ego at 10 m
    assert r[(7, 1)]["path_status"] == "ok" and r[(7, 1)]["lane_rel"] == 1  # x = 50: the end of the path itself
    assert r[(7, 1)]["path_beyond_m"] == 0.0
    for i, past in ((8, 5.0), (9, 10.0)):  # 55 m and 60 m: on the extension of 15 m; the speed does not change
        row = r[(i, 1)]
        assert row["path_status"] == "ok" and row["motion_status"] == "ok" and row["speed_m_s"] == pytest.approx(10.0)
        assert row["path_beyond_m"] == pytest.approx(past) and row["lane_rel"] == 1 and row["direction"] == "same"
        assert row["entered_ego_lane"] is None  # the extension is not the driven path
    b = r[(3, 2)]
    assert (b["direction"], b["lane_rel"]) == ("oncoming", 1) and abs(b["heading_to_path_deg"]) == pytest.approx(180.0)
    assert r[(10, 2)]["path_status"] == "ok" and r[(10, 2)]["path_beyond_m"] == pytest.approx(5.0)  # x = -5: before the start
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
    for i in (0, 10):  # 10 m before the start of the path: on its extension (15 m)
        s = r[(i, 5)]
        assert s["path_status"] == "ok" and s["path_beyond_m"] == pytest.approx(10.0) and s["lane_rel"] == 0
        assert s["direction"] == "standing"
    assert r[(5, 6)]["path_status"] == "out_of_path" and r[(5, 6)]["direction"] == "standing"  # standing needs only the speed
    assert r[(5, 6)]["path_beyond_m"] is None and r[(5, 6)]["path_distance_m"] is None
    n = r[(2, None)]  # no track: the path values do not need one, direction and entry do
    assert n["path_status"] == "ok" and n["path_offset_m"] == pytest.approx(0.0) and n["lane_rel"] == 0
    assert n["motion_status"] == "no_track" and n["direction"] is None and n["entered_ego_lane"] is None


def test_extension_and_distance_by_hand(tmp_path):
    """STRAIGHT: ego drives x = 0 .. 50 at 10 m/s, so the extension is 1.5 s * 10 m/s = 15 m at both ends."""
    tracks = {1: {8: (55.0, 3.5, 0.0)}, 2: {3: (-10.0, 0.0, 0.0)}, 3: {5: (70.0, 0.0, 0.0)}, 4: {2: (25.0, 0.0, 0.0)},
              5: {8: (45.0, 0.0, 0.0)}, 6: {4: (-20.0, 0.0, 0.0)}}
    rec, order = scene(STRAIGHT, tracks)
    r = {t: v for (_, t), v in rows_of(tmp_path, rec, order).items()}
    assert (r[1]["path_status"], r[1]["lane_rel"], r[1]["path_beyond_m"], r[1]["path_distance_m"]) == (
        "ok", 1, pytest.approx(5.0), pytest.approx(15.0))  # frame 8: ego at x = 40
    assert (r[2]["path_status"], r[2]["lane_rel"], r[2]["path_beyond_m"]) == ("ok", 0, pytest.approx(10.0))
    assert r[2]["path_distance_m"] == pytest.approx(-25.0)  # frame 3: ego at x = 15
    assert r[3]["path_status"] == "out_of_path" and r[3]["path_offset_m"] is None  # 70 m is 5 m beyond the extension
    assert (r[4]["path_distance_m"], r[4]["path_beyond_m"]) == (pytest.approx(15.0), 0.0)  # frame 2: ego at x = 10
    assert r[5]["path_distance_m"] == pytest.approx(5.0)
    assert r[6]["path_status"] == "out_of_path"


def test_distance_includes_the_rest_since_the_last_kept_ego_point(tmp_path):
    # ego positions 0, 0.3, 0.6, 1.0, 1.3 .. : points closer than 0.5 m to the last kept one are dropped, the rest counts
    egos = [(0.3 * i, 0.0, 0.0) for i in range(12)] + [(20.0, 0.0, 0.0)]
    rec, order = scene(egos, {1: {1: (10.0, 0.0, 0.0)}})
    r = rows_of(tmp_path, rec, order)
    assert r[(1, 1)]["path_distance_m"] == pytest.approx(10.0 - 0.3)  # ego at x = 0.3, kept point at 0: rest 0.3 m


def test_curve_distance_along_the_arc(tmp_path):
    egos = [(50 * math.sin(math.radians(5 * i)), 50 - 50 * math.cos(math.radians(5 * i)), math.radians(5 * i)) for i in range(19)]
    phi = math.radians(45)
    inside = (egos[9][0] - 3.5 * math.sin(phi), egos[9][1] + 3.5 * math.cos(phi), phi)
    rec, order = scene(egos, {1: {i: inside for i in range(19)}})
    r = rows_of(tmp_path, rec, order)
    # 9 chords of 2 * 50 * sin(2.5 deg) = 4.3618 m: the box stands 39.26 m of arc ahead of ego at frame 0, 32.88 m ahead in a straight line
    assert r[(0, 1)]["x_m"] == pytest.approx(32.88, abs=0.05)
    assert r[(0, 1)]["path_distance_m"] == pytest.approx(39.26, abs=0.2) and r[(0, 1)]["path_beyond_m"] == 0.0
    assert r[(9, 1)]["path_distance_m"] == pytest.approx(0.0, abs=0.2)
    assert r[(18, 1)]["path_distance_m"] == pytest.approx(-39.26, abs=0.2)


def test_extension_follows_the_curve(tmp_path):
    """A left curve of radius 50 m cut at frame 9: the extension continues the circle for max(12, min(13.1, 8.7)) = 12 m."""
    egos = [(50 * math.sin(math.radians(5 * i)), 50 - 50 * math.cos(math.radians(5 * i)), math.radians(5 * i)) for i in range(10)]

    def on_circle(arc_m, inside_m=3.5):  # arc_m beyond the pose of frame 9, inside_m towards the centre (0, 50)
        a = math.radians(45) + arc_m / 50
        return ((50 - inside_m) * math.sin(a), 50 - (50 - inside_m) * math.cos(a), a)

    rec, order = scene(egos, {1: {9: on_circle(10.0)}, 2: {9: on_circle(13.5)}, 3: {9: on_circle(14.5)}})
    r = {t: v for (_, t), v in rows_of(tmp_path, rec, order).items()}
    assert r[1]["path_status"] == "ok" and r[1]["path_offset_m"] == pytest.approx(3.5, abs=0.01)
    assert r[1]["path_beyond_m"] == pytest.approx(10.0, abs=0.05) and r[1]["lane_rel"] == 1
    assert r[1]["path_distance_m"] == pytest.approx(10.0, abs=0.05)
    assert r[2]["path_status"] == "ok" and r[3]["path_status"] == "out_of_path"  # near end of the 4 m box at 11.5 and 12.5


def test_standing_ego_extends_straight_and_short(tmp_path):
    rec, order = scene([(0.0, 0.0, 0.0)] * 5, {1: {i: (10.0, 0.0, 0.0) for i in range(5)},
                                                2: {i: (14.5, 0.0, 0.0) for i in range(5)},
                                                3: {i: (-8.0, 1.0, 0.0) for i in range(5)},
                                                4: {i: (7.0 + i, 0.0, 0.0) for i in range(5)},  # 2 m/s forward: moving
                                                5: {i: (20.0 + i, 0.0, 0.0) for i in range(5)}})
    r = rows_of(tmp_path, rec, order)
    for i in range(5):
        a, b, c = r[(i, 1)], r[(i, 2)], r[(i, 3)]
        assert (a["path_status"], a["lane_rel"], a["path_beyond_m"], a["path_distance_m"]) == ("ok", 0, pytest.approx(10.0), pytest.approx(10.0))
        assert b["path_status"] == "out_of_path"  # its near end is at 12.5 m, further than the 12 m
        assert (c["path_status"], c["path_beyond_m"], c["lane_rel"]) == ("ok", pytest.approx(8.0), 0)  # the mirrored 12 m behind
        assert a["direction"] == b["direction"] == "standing"  # known without a path
        assert r[(i, 4)]["direction"] == "same" and r[(i, 5)]["direction"] is None  # moving: the path is needed
    assert all(r[(i, 4)]["lane_rel"] == 0 for i in range(5)) and all(r[(i, 5)]["lane_rel"] is None for i in range(5))


def test_extension_off_gives_the_old_behaviour(tmp_path):
    off = [f"facts.object_path.{k}=0" for k in ("extend_time_s", "extend_min_m", "extend_max_m", "extend_turn_deg")]
    rec, order = scene([(0.0, 0.0, 0.0)] * 5, {1: {i: (10.0, 0.0, 0.0) for i in range(5)}})
    r = rows_of(tmp_path, rec, order, overrides=off)
    assert {r[(i, 1)]["path_status"] for i in range(5)} == {"out_of_path"}
    rec, order = scene(STRAIGHT, {1: {8: (55.0, 3.5, 0.0)}})
    assert rows_of(tmp_path / "b", rec, order, overrides=off)[(8, 1)]["path_status"] == "out_of_path"


def test_extension_never_changes_a_row_on_the_driven_path(tmp_path):
    tracks = {t: {i: (15.0 + 5 * i * s, y, yaw) for i in range(11)} for t, (s, y, yaw) in {
        1: (1, 3.5, 0.0), 2: (-1, 3.5, math.pi), 3: (0, -3.5, 0.0), 4: (1, 0.0, 0.3), 5: (2, -9.0, 0.0)}.items()}
    rec, order = scene(STRAIGHT, tracks)
    off = [f"facts.object_path.{k}=0" for k in ("extend_time_s", "extend_min_m", "extend_max_m", "extend_turn_deg")]
    a = rows_of(tmp_path / "on", rec, order)
    b = rows_of(tmp_path / "off", rec, order, overrides=off)
    driven = [k for k, v in a.items() if v["path_beyond_m"] == 0.0]
    assert len(driven) > 20 and any(v["path_beyond_m"] for v in a.values())
    for k in driven:
        assert a[k] == b[k], k
    for k in set(a) - set(driven):
        assert b[k]["path_status"] == "out_of_path" or b[k]["path_beyond_m"] == 0.0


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


def test_pull_out_is_reported_only_when_the_box_is_along_our_road(tmp_path):
    ys = [4.0, 3.5, 2.5, 1.2, 0.4, 0.0, 0.0, 0.0]
    yaw = [math.radians(40.0)] * 5 + [0.0] * 3  # turned across our road while it pulls out, along it afterwards
    cross = [-8.0, -4.0, -1.0, 1.0, 4.0, 8.0, 12.0, 16.0]
    tracks = {1: {i: (12.0 + 4 * i, ys[i], yaw[i]) for i in range(8)},
              2: {i: (12.0 + 4 * i, cross[i], math.pi / 2) for i in range(8)}}
    rec, order = scene(STRAIGHT, tracks)
    r = rows_of(tmp_path, rec, order)
    assert [r[(i, 1)]["road_place"] for i in range(8)] == ["across"] * 5 + ["lane"] * 3
    # the state moved into the ego lane at frame 3 (1.5 s); it is reported once the box lines up
    assert [r[(i, 1)]["entered_ego_lane"] for i in range(8)] == [False] * 5 + [True] * 3
    assert [r[(i, 1)]["entered_ego_lane_s"] for i in range(8)] == [None] * 5 + [1.0, 1.5, 2.0]
    # a car that drives across our road never is a cut-in, although its offset passes through the ego lane
    assert [r[(i, 2)]["entered_ego_lane"] for i in range(8)] == [False] * 8
    assert all(r[(i, 2)]["entered_ego_lane_s"] is None for i in range(8))
    assert {r[(i, 2)]["road_place"] for i in range(8)} == {"across"}


def test_beside_and_across_with_a_known_path_say_false_not_unknown(tmp_path):
    frames = [SceneFrame(NS + i * 500_000_000, [box(1, (10.0, 8.0, 0.0), (0.6, 0.6, 1.8), cls="Pedestrian")],
                         ego_at(5.0 * i, 0.0, 0.0)) for i in range(4)]
    res = sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(SceneRecording(key="7" * 64, frames=frames)))
    assert res.exit_code == 0, res.problems
    rows = joined(tmp_path / "s", "object_path")
    assert {r["road_place"] for r in rows} == {"beside"}
    driven = [r for r in rows if r["path_beyond_m"] == 0.0]
    assert len(driven) >= 2 and len(driven) < 4  # the pedestrian drives off the end of the path: its last frames are on the extension
    assert {r["entered_ego_lane"] for r in driven} == {False} and {r["entered_ego_lane_s"] for r in driven} == {None}
    assert {r["entered_ego_lane"] for r in rows if r["path_beyond_m"] != 0.0} == {None}


def test_standing_has_hysteresis_per_track():
    p = object_path.Params()
    never = _walk_states(p, [0.59, 0.67, 0.58, 0.40, 0.32, 0.61])
    assert never == [True] * 6  # starts moving (>= 0.5) and never falls below 0.3
    flicker = _walk_states(p, [0.0, 0.4, 0.6, 0.8, 0.6, 0.35, 0.25, 0.6])
    assert [not m for m in flicker] == [True, True, True, False, False, False, True, True]  # standing in 0-2 and 6-7
    assert _walk_states(p, [0.4, None, 0.6, 0.8]) == [False, None, False, True]  # no speed: state kept, answer unknown
    assert _walk_states(p, [0.5, 0.3, 0.29]) == [True, True, False] and _walk_states(p, [0.49]) == [False]


def _walk_states(p, speeds):
    """True = moving; a standing state is False (the helper of the fact says moving / standing / unknown)."""
    return [None if m is None else bool(m) for m in object_path._directions(p, speeds)]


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
    row = joined(tmp_path / "s", "object_path")[0]
    assert row["path_status"] == "no_track" and row["lane_rel"] is None


def test_parameters_change_the_lane(tmp_path):
    rec, order = scene(STRAIGHT, {1: {i: (30.0, 3.0, 0.0) for i in range(11)}})
    wide = rows_of(tmp_path / "a", rec, order, overrides=["facts.object_path.lane_width_m=7.0"])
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
    a, b = joined(tmp_path / "s", "object_path")[:2]
    assert (a["road_place"], a["lane_rel"], a["in_ego_path"]) == ("beside", None, True)
    assert (b["road_place"], b["lane_rel"], b["in_ego_path"]) == ("beside", None, False)


def test_the_pure_function_on_the_stored_frame_table_gives_the_stored_values(tmp_path):
    """Predicted boxes get the path values from `_path.path_facts` fed with the stored `frame` table: for a box equal to a
    label the values are those of `object_path` (offsets differ by less than 0.1 m, here: not at all)."""
    egos = [(50 * math.sin(math.radians(5 * i)), 50 - 50 * math.cos(math.radians(5 * i)), math.radians(5 * i)) for i in range(10)]

    def at(arc_m, inside_m):
        a = math.radians(45) + arc_m / 50
        return ((50 - inside_m) * math.sin(a), 50 - (50 - inside_m) * math.cos(a), a)

    tracks = {1: {i: (egos[i][0] + 6.0 * math.cos(egos[i][2]), egos[i][1] + 6.0 * math.sin(egos[i][2]) + 3.5, egos[i][2]) for i in range(10)},
              2: {9: at(8.0, 3.5)}, 3: {9: at(40.0, 0.0)}, 4: {5: at(-30.0, -2.0)}}
    rec, order = scene(egos, tracks)
    rows_of(tmp_path, rec, order)
    store = tmp_path / "s"
    frame, objs, stored = table(store, "frame"), object_rows(store), by_track(store, "object_path")
    pose = {k: i for i, k in enumerate(frame["frame_key"])}
    ego_yaw = np.radians(frame["ego_yaw_deg"])
    at_pose = np.array([pose[o["frame_key"]] for o in objs])
    local = np.array([[o["x_m"], o["y_m"]] for o in objs])
    c, s = np.cos(ego_yaw[at_pose]), np.sin(ego_yaw[at_pose])
    xy = np.stack([frame["ego_x_m"][i] for i in at_pose]), np.stack([frame["ego_y_m"][i] for i in at_pose])
    world = np.stack([xy[0] + c * local[:, 0] - s * local[:, 1], xy[1] + s * local[:, 0] + c * local[:, 1]], axis=1)
    got = _path.path_facts(np.array([frame["ego_x_m"], frame["ego_y_m"]]).T, ego_yaw, np.array(frame["frame_time_ns"]) / 1e9, at_pose,
                           world, ego_yaw[at_pose] + np.radians([o["yaw_deg"] for o in objs]),
                           np.array([[o["length_m"], o["width_m"]] for o in objs]), [o["class"] for o in objs],
                           object_path.Params())
    assert "ok" in got.status and any(b > 0 for b in got.beyond_m[~np.isnan(got.beyond_m)]) and "out_of_path" in got.status
    for j, o in enumerate(objs):
        row = stored[o["object_key"]]
        assert got.status[j] == row["path_status"]
        for name, key in (("offset_m", "path_offset_m"), ("distance_m", "path_distance_m"), ("beyond_m", "path_beyond_m")):
            want = row[key]
            assert (np.isnan(getattr(got, name)[j]) if want is None else getattr(got, name)[j] == pytest.approx(want, abs=0.1))
        assert (got.road_place[j], got.lane_rel[j], got.in_path[j]) == (row["road_place"], row["lane_rel"], row["in_ego_path"])


def test_a_truck_standing_in_front_of_standing_ego_has_our_lane(tmp_path):
    """A 16 m truck: its rear is 8 m ahead, its centre 16 m. What counts is the near end. The next truck is too far."""
    labels = [box(1, (16.0, 0.0, 0.0), (16.0, 2.5, 3.5)), box(2, (34.0, 0.0, 0.0), (16.0, 2.5, 3.5))]
    rec = SceneRecording(key="7" * 64, frames=[SceneFrame(NS + i * 500_000_000, labels, ego_at(0.0, 0.0, 0.0)) for i in range(3)])
    assert sensor_state.build(out=str(tmp_path / "s"), reader=reader_of(rec)).exit_code == 0
    a, b = joined(tmp_path / "s", "object_path")[:2]
    assert (a["path_status"], a["lane_rel"], a["in_ego_path"], a["path_beyond_m"]) == ("ok", 0, True, pytest.approx(16.0))
    assert b["path_status"] == "out_of_path"  # its rear is at 26 m
