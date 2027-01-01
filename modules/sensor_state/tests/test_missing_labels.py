"""``missing-labels``: a place that several models see and no label explains is found once per object; what a label explains, and what only continues a labelled object, is not."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sensor_state.metrics import missing_labels as M

STEP = 0.4667
CAR = "PassengerCar"


def frames(n: int = 8, *, recordings: int = 1, times: list[float] | None = None, ego: Any = lambda t: (0.0, 0.0, 0.0)) -> M.Frames:
    t = np.array(times if times is not None else [i * STEP for i in range(n)])
    pose = np.array([ego(v) for v in t], dtype=float)
    many = lambda v: np.tile(v, recordings)  # noqa: E731
    return M.Frames(np.repeat(np.arange(recordings), t.size), many(t), many(pose[:, 0]), many(pose[:, 1]), many(pose[:, 2]))


def boxes(*rows: dict[str, Any]) -> M.Boxes:
    base = {"frame": 0, "cls": CAR, "x": 20.0, "y": 0.0, "z": 0.8, "length": 4.5, "width": 1.9, "height": 1.6, "yaw": 0.0, "vx": math.nan, "vy": math.nan, "score": 0.8}
    full = [{**base, **r} for r in rows]
    return M.Boxes(**{k: np.array([r[k] for r in full], dtype=object if k == "cls" else int if k == "frame" else float) for k in base})


def labels(*rows: dict[str, Any]) -> M.Labels:
    base = {"frame": 0, "x": 20.0, "y": 0.0, "length": 4.5, "width": 1.9, "yaw": 0.0, "found": True}
    full = [{**base, **r} for r in rows]
    return M.Labels(**{k: np.array([r[k] for r in full], dtype=int if k == "frame" else bool if k == "found" else float) for k in base})


def tracks(*rows: tuple[int, str, float, float]) -> M.Tracks:
    return M.Tracks(np.array([r[0] for r in rows], int), np.array([r[1] for r in rows], object), np.array([r[2] for r in rows], float), np.array([r[3] for r in rows], float))


def free(box: dict[str, Any], *lab: dict[str, Any]) -> bool:
    return bool(M.free_of_labels(boxes(box), labels(*lab))[0])


# ------------------------------------------------------------------------------------------------ against the labels


def test_an_unlabelled_car_in_a_row_of_labelled_parked_cars_is_free():
    """Parked side by side, 2.5 m from centre to centre: 0.6 m of air between two cars of 1.9 m."""
    row = [{"y": 2.5 * k} for k in (-2, -1, 1, 2)]
    assert free({"y": 0.0}, *row)
    assert not free({"y": 2.5}, *row)                                          # the same box on a labelled car
    assert not free({"y": 0.0}, *row[:2], {"y": 2.5, "found": False}, row[3])  # this model missed the neighbour: the box may be that car in the wrong place


@pytest.mark.parametrize(("label", "why"), [
    ({"x": 21.4}, "the centre is within 1.5 m"),
    ({"x": 20.3, "y": 1.45, "length": 0.6, "width": 0.6}, "another class, a person beside the car, within 1.5 m"),
    ({"x": 27.0, "length": 18.0, "width": 2.5}, "a box on the trailer of a long label whose centre is 7 m away"),
    ({"x": 23.0, "found": False}, "3 m off a label the model missed"),
    ({"x": 23.0, "y": 2.6, "found": False}, "3.97 m off a label the model missed")])
def test_what_a_label_explains_is_not_free(label, why):
    assert not free({"x": 20.0}, label), why


def test_what_a_label_does_not_explain():
    assert free({}, {"x": 24.01, "y": 2.0, "found": False}) and free({}, {"y": 2.0}) and free({}, {"frame": 1}) and free({}, {"y": 2.0, "yaw": math.nan})
    assert M.free_of_labels(boxes({}), labels()).tolist() == [True] and M.free_of_labels(boxes(), labels({})).size == 0


def test_turned_boxes_overlap_as_on_paper():
    """A car of 4 x 2 m at 0, one turned by 90 degrees: its near side is 1 m before its centre, so they touch at 3 m ahead; beside, its half length is 2 m, so at 3 m too."""
    a, b = {"x": 0.0, "length": 4.0, "width": 2.0}, {"length": 4.0, "width": 2.0, "yaw": 90.0}
    assert not free(a, {**b, "x": 2.99, "y": 0.0}) and free(a, {**b, "x": 3.01, "y": 0.0})
    assert not free(a, {**b, "x": 0.0, "y": 2.99}) and free(a, {**b, "x": 0.0, "y": 3.01})
    # turned by 45 degrees the corner nearest to the first car is (2 + 1) / sqrt(2) = 2.121 m before the centre
    assert not free(a, {**b, "yaw": 45.0, "x": 4.11, "y": 0.0}) and free(a, {**b, "yaw": 45.0, "x": 4.13, "y": 0.0})


def test_large_tables_are_cut_into_parts_without_a_difference(monkeypatch):
    rng = np.random.default_rng(3)
    b = boxes(*({"frame": int(f), "x": x, "y": y} for f, x, y in zip(rng.integers(0, 30, 400), rng.uniform(0, 60, 400), rng.uniform(-20, 20, 400), strict=True)))
    n = labels(*({"frame": int(f), "x": x, "y": y, "found": bool(k)} for f, x, y, k in zip(rng.integers(0, 30, 300), rng.uniform(0, 60, 300), rng.uniform(-20, 20, 300), rng.integers(0, 2, 300), strict=True)))
    whole = M.free_of_labels(b, n)
    monkeypatch.setattr(M, "PAIRS_AT_ONCE", 7)
    assert (M.free_of_labels(b, n) == whole).all() and 0 < whole.sum() < 400


# ------------------------------------------------------------------------------------------------ several models


def test_boxes_of_two_models_are_joined_by_class_and_distance():
    a = boxes({"score": 0.9, "vx": 10.0, "vy": 0.0}, {"x": 40.0}, {"x": 60.0}, {"frame": 1})
    b = boxes({"x": 21.0, "score": 0.5, "length": 5.0}, {"x": 42.0}, {"x": 60.0, "cls": "LargeVehicle"}, {"frame": 2})
    got = M.join([a, b])
    assert (got.frame.tolist(), got.cls.tolist(), got.x.tolist(), got.vx.tolist()) == ([0], [CAR], [20.5], [10.0])     # exactly 2 m is too far, as in the match rule
    assert got.boxes.tolist() == [((0, 0), (1, 0))] and got.lead.tolist() == [(0, 0)]
    assert M.join([a, a.take(np.array([], int))]).frame.size == 0 and M.join([boxes({}, {"x": 20.5})]).frame.size == 0  # two boxes of one model are one opinion


def _merge() -> Any:
    for parent in Path(__file__).resolve().parents:
        if (hit := parent / "backend" / "gtdebug_backend" / "result_layers" / "merge.py").is_file():
            spec = importlib.util.spec_from_file_location("workbench_merge", hit)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    pytest.skip("the workbench is not beside this module")


def test_the_joining_rule_is_the_one_of_the_workbench():
    merge = _merge()
    for seed in range(20):
        rng = np.random.default_rng(seed)
        n = 200
        args = (rng.integers(0, 4, n).tolist(), rng.choice(["A", "B"], n).tolist(), rng.choice([0.3, 0.5, 0.7], n).tolist(), (rng.integers(0, 40, n) / 2).tolist(), (rng.integers(-10, 10, n) / 2).tolist(),
                rng.integers(0, 3, n).tolist(), 2.0)
        got = M.clusters(*args)
        assert got == merge.clusters(*args) and len(set(got)) < n


# ------------------------------------------------------------------------------------------------ over time


def drive(place: Any, which: list[int], fr: M.Frames, **more: Any) -> M.Boxes:
    """Boxes of an object whose place in the world at a time is ``place(t)``, as our car sees it in these frames."""
    rows = []
    for f in which:
        wx, wy = place(fr.time_s[f])
        a = math.radians(fr.ego_yaw[f])
        dx, dy = wx - fr.ego_x[f], wy - fr.ego_y[f]
        rows.append({"frame": f, "x": dx * math.cos(a) + dy * math.sin(a), "y": dy * math.cos(a) - dx * math.sin(a), **more})
    return boxes(*rows)


def both(*parts: M.Boxes, off: float = 0.3) -> M.Seen:
    """Seen by two models, the second one a little beside."""
    one = M.Boxes(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in parts[0].__dict__})
    return M.join([one, M.Boxes(**{**one.__dict__, "y": one.y + off})])


def found(seen: M.Seen, fr: M.Frames, *lab: tuple[int, str, float, float]) -> tuple[list[list[int]], int]:
    """(frames of each suspicion, chains that continue a labelled object)."""
    got, goes_on = M.suspicions(seen, M.chains(seen, fr), tracks(*lab), fr)
    return [seen.frame[list(s.rows)].tolist() for s in got], len(goes_on)


OUR_CAR = {"stands": lambda t: (0.0, 0.0, 0.0), "drives": lambda t: (12.0 * t, 0.0, 0.0), "turns": lambda t: (20 * math.sin(0.4 * t), 20 * (1 - math.cos(0.4 * t)), math.degrees(0.4 * t))}
ALL = list(range(8))


@pytest.mark.parametrize("ego", OUR_CAR)
@pytest.mark.parametrize(("place", "speed"), [
    (lambda t: (30.0, 5.0), {}), (lambda t: (10 + 30.0 * t, 3.0), {"vx": 30.0, "vy": 0.0}),
    (lambda t: (30 + 15 * math.sin(0.5 * t), 15 * (1 - math.cos(0.5 * t))), {"vx": 7.5, "vy": 0.0})])
def test_a_standing_a_fast_and_a_turning_object_stay_one_chain(ego, place, speed):
    """30 m/s, and 7.5 m/s in a circle of 15 m (3.75 m/s2 sideways). The speed of the models is over the ground but in car axes, so it turns with our car."""
    fr = frames(ego=OUR_CAR[ego])
    b = drive(place, ALL, fr)
    if speed:
        a = np.radians(fr.ego_yaw[b.frame])
        b = M.Boxes(**{**b.__dict__, "vx": speed["vx"] * np.cos(a), "vy": -speed["vx"] * np.sin(a)})
    assert found(both(b), fr) == ([ALL], 0)


def test_a_fast_object_without_a_speed_from_the_models_is_missed_never_invented():
    fr = frames()
    assert found(both(drive(lambda t: (10 + 30.0 * t, 3.0), ALL, fr)), fr) == ([], 0)
    assert found(both(drive(lambda t: (10 + 6.0 * t, 3.0), ALL, fr)), fr) == ([ALL], 0)        # 2.8 m in the first step, 3.1 m are allowed


def test_two_parked_cars_beside_each_other_stay_two():
    fr = frames(ego=OUR_CAR["drives"])
    one, two = drive(lambda t: (60.0, 5.0), ALL, fr), drive(lambda t: (60.0, 7.5), [0, 1, 2, 4, 5, 6, 7], fr)
    got = found(both(one, two), fr)[0]
    assert sorted(got) == [[0, 1, 2], ALL, [4, 5, 6, 7]]                       # in frame 3 the second one is not taken over by the first


def test_two_frames_do_not_fire_and_a_gap_ends_a_chain():
    fr = frames()
    here = lambda which: both(drive(lambda t: (30.0, 5.0), which, fr))  # noqa: E731
    assert found(here([2, 3]), fr) == ([], 0) and found(here([2, 3, 4]), fr) == ([[2, 3, 4]], 0)
    assert found(here([0, 1, 3, 4, 6, 7]), fr) == ([], 0) and found(here([0, 1, 2, 4, 5, 6]), fr) == ([[0, 1, 2], [4, 5, 6]], 0)
    late = frames(times=[0.0, 0.5, 1.0, 1.71, 2.2, 2.7])                       # 0.71 s: these two are not compared
    assert found(both(drive(lambda t: (30.0, 5.0), list(range(6)), late)), late) == ([[0, 1, 2], [3, 4, 5]], 0)
    two = frames(3, recordings=2)
    assert found(both(drive(lambda t: (30.0, 5.0), list(range(1, 5)), two)), two) == ([], 0)     # the end of one recording and the start of the next


def test_one_model_alone_in_a_frame_is_a_gap():
    fr = frames()
    a = drive(lambda t: (30.0, 5.0), ALL, fr)
    seen = M.join([a, a.take(np.array([0, 1, 2, 4, 5]))])
    assert found(seen, fr) == ([[0, 1, 2]], 0)


def test_without_our_own_pose_there_is_no_chain():
    fr = frames()
    seen = both(drive(lambda t: (30.0, 5.0), ALL, fr))
    x = fr.ego_x.copy()
    x[3] = math.nan
    assert found(seen, M.Frames(fr.recording, fr.time_s, x, fr.ego_y, fr.ego_yaw)) == ([[0, 1, 2], [4, 5, 6, 7]], 0)
    assert found(seen, M.Frames(fr.recording, fr.time_s, np.full(8, math.nan), fr.ego_y, fr.ego_yaw)) == ([], 0)


def test_a_change_of_class_ends_a_chain():
    fr = frames()
    a, b = drive(lambda t: (30.0, 5.0), ALL[:4], fr), drive(lambda t: (30.0, 5.0), ALL[4:], fr, cls="LargeVehicle")
    assert sorted(found(both(a, b), fr)[0]) == [[0, 1, 2, 3], [4, 5, 6, 7]]


# ------------------------------------------------------------------------------------------------ a labelled object that goes on


def moving(t: float) -> tuple[float, float]:
    return 10 + 10.0 * t, 5.0


def at(f: int, track: str = "a", dy: float = 0.0) -> tuple[int, str, float, float]:
    return f, track, moving(f * STEP)[0], 5.0 + dy


def chain_of(which: list[int], *lab: tuple[int, str, float, float]) -> tuple[list[list[int]], int]:
    fr = frames()
    return found(both(drive(moving, which, fr, vx=10.0, vy=0.0), off=0.0), fr, *lab)


def test_a_label_that_ends_where_the_chain_starts_is_continued():
    assert chain_of([3, 4, 5], at(1), at(2)) == ([], 1)
    assert chain_of([3, 4, 5], at(6), at(7)) == ([], 1)                        # or starts where it ends
    assert chain_of([3, 4, 5], at(2, dy=3.0)) == ([], 1) and chain_of([3, 4, 5], at(2, dy=3.2)) == ([[3, 4, 5]], 0)     # 2 + 5 * 0.4667^2 = 3.09 m
    assert chain_of([3, 4, 5], at(1)) == ([[3, 4, 5]], 0)                      # two frames before: not just before


def test_a_neighbour_that_is_labelled_all_the_time_is_not_continued():
    beside = [at(f, "b", 2.5) for f in ALL]
    assert chain_of([3, 4, 5], *beside) == ([[3, 4, 5]], 0)
    assert chain_of([3, 4, 5], *beside, at(2)) == ([], 1)                      # the other one that ends there still is
    assert chain_of([3, 4, 5], at(2), at(4)) == ([[3, 4, 5]], 0)               # labelled while the chain lasts, so it is another object


# ------------------------------------------------------------------------------------------------ which one comes first


def test_the_frame_shown_and_the_order():
    fr = frames(6)
    a = drive(lambda t: (40 - 8 * t, 5.0), list(range(6)), fr, vx=-8.0, vy=0.0)
    seen = M.join([a, a, a.take(np.array([1, 2]))])
    (s,), _ = M.suspicions(seen, M.chains(seen, fr), tracks(), fr)
    assert seen.frame[s.shown] == 2 and s.seen_by == (0, 1, 2) and s.distance_m == pytest.approx(math.hypot(40 - 16 * STEP, 5))     # most models first, then nearest
    some = [M.Suspicion((0,) * n, 0, who, d) for n, who, d in ((5, (0, 1), 9.0), (3, (0, 1, 2), 50.0), (9, (0, 1), 60.0), (9, (0, 1), 20.0))]
    assert sorted(some, key=M.largest_first) == [some[1], some[3], some[2], some[0]]
