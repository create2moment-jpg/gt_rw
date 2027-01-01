"""``gt-quality``: every rule finds the fault that was built in, once, and is silent on right labels; the time of labels against our pose is found in size and sign."""

from __future__ import annotations

import math
from typing import Any

import duckdb
import numpy as np
import pytest
from contract_check import check, schema
from metrics_fixtures import NS, B, F, I, S, _table

from sensor_state.metrics import gt_quality as Q
from sensor_state.metrics import label_rules as R

STEP = 0.4667


def track(name: str, frames: list[int], *, x0: float = 20.0, y0: float = 5.0, v: float = 10.0, brake: float = 0.0, cls: str | list[str] = "PassengerCar", length: Any = 4.5, yaw: Any = 0.0, rec: str = "a") -> list[dict[str, Any]]:
    out = []
    for i, f in enumerate(frames):
        t = f * STEP
        at = x0 + v * t - brake * t * t / 2
        pick = lambda q, i=i: q[i] if isinstance(q, list) else q  # noqa: E731
        out.append({"recording": rec, "frame": f, "time_s": t, "track": name, "cls": pick(cls), "x": at, "y": y0, "length": pick(length), "wx": at, "wy": y0, "wyaw": pick(yaw),
                    "turn": 0.0, "points": 50.0, "hidden": 0.0})
    return out


def judge(rows: list[dict[str, Any]], n: int = 8, **frames: Any) -> dict[str, R.Found]:
    a = R.Labels(**{k: np.array([r[k] for r in rows]) for k in rows[0]})
    full = lambda v: np.full(n, v, float)  # noqa: E731
    fr = R.Frames(**{"recording": np.array(["a"] * n), "frame": np.arange(n), "time_s": np.arange(n) * STEP, "turn": full(0), "lidar_ms": full(0), "pose_ms": full(0), **frames})
    return {k: f for k, (_, f) in R.judge(a, fr).items()}


def fired(found: dict[str, R.Found]) -> dict[str, int]:
    return {k: int(f.fired.sum()) for k, f in found.items() if f.fired.any()}


ALL = list(range(8))


def test_right_labels_fire_nothing():
    got = judge([*track("1", ALL), *track("2", ALL, y0=-5, v=15, brake=4), *track("3", ALL, y0=12, v=0, yaw=[179, -179] * 4), *track("4", ALL, y0=20, v=1, cls="Pedestrian", yaw=[0, 180] * 4)])
    assert fired(got) == {} and got["jump"].checked.sum() == 24 and got["empty"].checked.sum() > 0


@pytest.mark.parametrize("by", [2.0, 3.0, 8.0])
def test_one_wrong_place_is_one_jump(by):
    rows = track("1", ALL)
    rows[4]["wy"] += by
    got = judge([*rows, *track("2", ALL, y0=-5)])
    assert fired(got) == {"jump": 1} and got["jump"].value[got["jump"].fired][0] == pytest.approx(by)


def test_a_frame_in_which_all_jump_is_one_frame_fault():
    tracks = [track(str(i), ALL, y0=6.0 * i) for i in range(5)]
    for t in tracks:
        t[3]["wx"] += 2.0
    assert fired(judge([r for t in tracks for r in t])) == {"frame_fault": 1}
    for t in tracks:
        t[3]["wx"] += 4.0                                        # so far that the frames beside it bend too
    assert fired(judge([r for t in tracks for r in t])) == {"frame_fault": 1}


def test_class_size_and_heading():
    got = judge([*track("1", ALL[:4], cls=["PassengerCar", "PassengerCar", "LargeVehicle", "PassengerCar"]), *track("2", ALL[:4], y0=-5, length=[4.5, 4.5, 6.0, 4.5]),
                 *track("3", ALL[:3], y0=12, yaw=[0, 180, 0])], n=4)
    assert fired(got) == {"class_change": 1, "size_change": 1, "turn_around": 2}
    assert "LargeVehicle, else PassengerCar" in got["class_change"].note.values()


def test_holes_and_broken_tracks():
    got = judge([*track("1", [0, 1, 2, 5, 6, 7]), *track("2", ALL[:4], y0=-5), *track("3", ALL[4:], y0=-5), *track("4", ALL[:4], y0=-15), *track("5", ALL[4:], y0=-25)])
    assert fired(got) == {"hole": 1, "broken": 1} and got["hole"].value[got["hole"].fired][0] == 2
    assert got["jump"].checked.sum() == 10                          # nothing is compared across the hole
    assert fired(judge([*track("1", ALL[:4], y0=-5), *track("2", ALL[4:], y0=-5, cls="LargeVehicle")])) == {}


def test_double_and_empty_boxes():
    people = [*track("3", ALL, y0=20, v=0, cls="Pedestrian"), *track("4", ALL, y0=20.3, v=0, cls="Pedestrian")]
    rows = [*track("1", ALL, v=0), *track("2", ALL[:1], v=0, y0=5.2), *people]
    rows[0]["points"] = 0.0
    rows[1] |= {"points": 0.0, "hidden": 0.9}                    # hidden: no point is expected
    rows[2]["points"] = math.nan                                 # no lidar
    got = judge(rows)
    assert fired(got) == {"double": 1, "empty": 1} and got["empty"].checked.sum() == 7 + 1 + 16 - 1


def test_moments_and_gaps():
    t = np.arange(8) * STEP
    t[5:] += 1.0
    turn, ms = np.zeros(8), np.full(8, 40.0)
    turn[2] = 40.0
    got = judge(track("1", ALL), time_s=t, turn=turn, lidar_ms=ms, pose_ms=np.where(np.arange(8) == 2, 1.0, ms))
    assert {k: v for k, v in fired(got).items() if k != "jump"} == {"frame_gap": 1, "lidar_moment": 1}
    assert got["lidar_moment"].value[2] == pytest.approx(25 * math.radians(1.6))


def town(lag_s: float = 0.0, *, recs: int = 24, side: float = 0.5, pose_ms: float = 0.0, offset: tuple[float, float] = (0.0, 0.0), fixed: bool = False, some: int = 0, seed: int = 1,
         kind: str = "manual", lidar: bool = True) -> duckdb.DuckDBPyConnection:
    """Drives with a stretch straight on and a stretch in curves past parked cars. Labels are ``lag_s`` older than the frame (``some``: only in every n-th recording), the pose sample is ``pose_ms`` younger.
    ``side``: share of the cars on the left; ``offset``: all labels too far forward / left; ``fixed``: placed once in the world."""
    rng = np.random.default_rng(seed)
    n, dt = 40, STEP
    frames, objects, recordings = [], [], []
    for r in range(recs):
        rec, lag = f"r{r}", lag_s if not some or r % some == 0 else 0.0
        recordings.append({"recording_key": rec, "start_ns": 0, "duration_s": n * dt, "n_frames": n, "label_kind": kind, "meta_json": "{}"})
        fine = np.arange(-50, int(n * dt * 1000) + 100) / 1000.0  # every ms
        rate = np.where(fine > 8, 25.0 * np.sin((fine - 8) * 0.9 + r), 0.0)
        speed = 8.0 + 2.0 * np.sin(fine + r)
        head = np.cumsum(np.radians(rate)) / 1000.0 + r
        way = np.cumsum(np.stack([np.cos(head), np.sin(head)], 1) * speed[:, None], 0) / 1000.0
        at = lambda t: round(t * 1000) + 50  # noqa: E731
        cars = []
        for i in range(0, n, 2):
            k = at(i * dt)
            a = head[k] + (1 if rng.uniform() < side else -1) * rng.uniform(0.3, 1.4)
            cars.append(way[k] + rng.uniform(10, 40) * np.array([math.cos(a), math.sin(a)]))
        for f in range(n):
            key, k, old = f"{rec}-{f}", at(f * dt + pose_ms / 1000), at(f * dt - lag)
            pose = {"ego_x_m": float(way[k, 0]), "ego_y_m": float(way[k, 1]), "ego_yaw_deg": math.degrees(head[k]), "ego_yaw_rate_deg_s": float(rate[k]), "ego_speed_m_s": float(speed[k]),
                    "ego_offset_ms": pose_ms, "lidar_offset_ms": 0.0 if lidar else None, "frame_index": f + 3, "frame_time_ns": int(f * dt * NS)}
            frames.append({"frame_key": key, "recording_key": rec, "labelled": True, **pose})
            for c, place in enumerate(cars):
                j = k if fixed else old
                d = place - way[j]
                x, y = float(d @ [math.cos(head[j]), math.sin(head[j])]) + offset[0], float(d @ [-math.sin(head[j]), math.cos(head[j])]) + offset[1]
                if math.hypot(x, y) > 60:
                    continue
                if not fixed:
                    x, y = x + rng.normal(0, 0.05), y + rng.normal(0, 0.05)
                objects.append({"object_key": f"{key}-{c}", "frame_key": key, "recording_key": rec, "track_key": f"{rec}-{c}", "kind": "object", "class": "PassengerCar", "x_m": x, "y_m": y, "length_m": 4.5,
                                "yaw_deg": 0.0 - math.degrees(head[k]), "distance_m": math.hypot(x, y), "lidar_points": 30 if lidar else None, "lidar_blocked_share": 0.0 if lidar else None, "label_kind": kind, "meta_json": "{}", **pose})
    con = duckdb.connect()
    pose_cols = dict.fromkeys(("ego_x_m", "ego_y_m", "ego_yaw_deg", "ego_yaw_rate_deg_s", "ego_speed_m_s", "ego_offset_ms", "lidar_offset_ms"), F) | {"frame_index": I, "frame_time_ns": I}
    _table(con, "recording", {"recording_key": S, "start_ns": I, "duration_s": F, "n_frames": I, "label_kind": S, "meta_json": S}, recordings)
    _table(con, "frame", {"frame_key": S, "recording_key": S, "labelled": B, **pose_cols}, frames)
    _table(con, "objects", {"object_key": S, "frame_key": S, "recording_key": S, "track_key": S, "kind": S, "class": S, "x_m": F, "y_m": F, "length_m": F, "yaw_deg": F, "distance_m": F, "lidar_points": I,
                            "lidar_blocked_share": F, "label_kind": S, "meta_json": S, **pose_cols}, objects)
    from sensor_state.metrics.views import create_fact_views
    create_fact_views(con)
    return con


@pytest.mark.parametrize("lag", [0.05, -0.03])
@pytest.mark.parametrize("more", [{}, {"side": 0.85}, {"offset": (0.3, -0.2), "side": 0.2}, {"pose_ms": 30.0}])
def test_the_time_of_labels_against_our_pose(lag, more):
    got = Q.compute("x", opened=town(lag, **more))["kinds"][0]["label_time"]
    assert got["verdict"] == "time_error" and got["time"]["ms"] == pytest.approx(1000 * lag, abs=3) and got["near"]["ms"] == pytest.approx(got["far"]["ms"], abs=6)
    assert got["by_recording"]["off"] >= 20 and got["parked"] > 100


@pytest.mark.parametrize("more", [{}, {"side": 0.85, "offset": (0.3, 0.3)}, {"pose_ms": 40.0}])
def test_no_time_where_there_is_none(more):
    got = Q.compute("x", opened=town(0.0, **more))["kinds"][0]["label_time"]
    assert got["verdict"] == "none" and abs(got["time"]["ms"]) < 3 and got["by_recording"]["off"] == 0


def test_what_cannot_be_measured_says_so():
    assert Q.compute("x", opened=town(0.05, fixed=True))["kinds"][0]["label_time"]["verdict"] == "fixed"
    assert Q.compute("x", opened=town(0.05, recs=5))["kinds"][0]["label_time"]["verdict"] == "too_few"
    got = Q.compute("x", opened=town(0.05, some=4))["kinds"][0]["label_time"]
    assert got["verdict"] == "some_recordings" and got["by_recording"]["off"] == 6


def test_the_answer_keeps_its_contract_and_its_cases_can_be_opened():
    con = town(0.0, recs=3)
    con.execute("UPDATE objects SET x_m = x_m + 3, lidar_points = 0 WHERE object_key LIKE 'r0-10-%'")
    got = Q.compute("x", opened=con)
    assert not check(got, schema("gt_quality"))
    rules = {r["rule"]: r for r in got["kinds"][0]["rules"]}
    assert rules["frame_fault"]["fired"] == 1 and rules["frame_fault"]["cases"][0]["frame_index"] == 13 and rules["jump"]["fired"] == 0
    assert rules["empty"]["fired"] >= 3 and len(rules["empty"]["cases"]) == Q.PER_RECORDING and rules["empty"]["cases"][0]["recording_key"] == "r0"
    assert sum(b["checked"] for b in rules["jump"]["by_distance"]) == rules["jump"]["checked"]
    assert "suspicions" in Q.render(got)
    none = Q.compute("x", opened=town(0.0, recs=2, lidar=False))["kinds"][0]
    assert {r["rule"]: r["checked"] for r in none["rules"]}["empty"] == 0 and none["moments"]["lidar"]["median_ms"] is None and "not measurable" in Q.render({**got, "kinds": [none]})
