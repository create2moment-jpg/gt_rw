"""The arithmetic of ``scenarios`` on plain arrays, with answers worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest

from sensor_state.metrics import missing_labels as M
from sensor_state.metrics import trajectory as tr
from sensor_state.questions import stats


def one(seen: str) -> tr.Followed:
    """An episode written as x (seen) and . (missed), one frame every half second."""
    s = np.array([c == "x" for c in seen])
    return tr.follow(np.zeros(s.size, dtype=int), np.arange(s.size) * 0.5, s, 1)


@pytest.mark.parametrize(("seen", "delay", "after", "missed", "hole_after", "at_end", "hole", "row"), [
    ("xxxx", 0.0, 3, 0, 0, 0, 0, -1), ("x..x", 0.0, 3, 2, 2, 0, 2, 1), ("...xx", 1.5, 1, 0, 0, 0, 3, 0), ("x.x...", 0.0, 5, 4, 3, 3, 3, 3), (".x.", 0.5, 1, 1, 1, 1, 1, 0)])
def test_holes_of_one_episode(seen, delay, after, missed, hole_after, at_end, hole, row):
    f = one(seen)
    assert [x[0] for x in (f.delay_s, f.after, f.missed_after, f.hole_after, f.lost_at_end, f.hole, f.hole_row)] == [delay, after, missed, hole_after, at_end, hole, row]
    assert f.judged[0] == len(seen) and f.seen[0] == seen.count("x")


def test_an_object_never_found_has_no_delay_and_no_hole_behind_a_find():
    f = one("....")
    assert np.isnan(f.delay_s[0]) and (f.after[0], f.missed_after[0], f.hole_after[0], f.lost_at_end[0], f.hole[0], f.hole_row[0]) == (0, 0, 0, 0, 4, 0)


def test_holes_do_not_run_from_one_episode_into_the_next():
    f = tr.follow(np.array([0, 0, 0, 1, 1, 1]), np.array([0, 0.5, 1, 0, 0.5, 1]), np.array([True, True, False, False, True, True]), 2)
    assert f.hole.tolist() == [1, 1] and f.lost_at_end.tolist() == [1, 0] and f.delay_s.tolist() == [0.0, 0.5]


def test_episodes_bridge_a_short_hole_of_the_condition_and_not_a_long_one():
    track = np.array([-1, 3, 3, 3, 3, 5])
    time = np.array([0.0, 0.0, 0.5, 2.0, 4.0, 4.5])  # 1.5 s is bridged, 2 s is not
    assert tr.episodes(track, time).tolist() == [-1, 0, 0, 0, 1, 2]
    assert tr.episodes(np.zeros(0, dtype=int), np.zeros(0)).size == 0


def test_along_and_across_follow_the_travel_and_need_a_direction():
    along, across = tr.along_across(np.array([1.0, 1.0, 1.0]), np.zeros(3), np.array([-5.0, 0.0, 0.5]), np.array([0.0, 5.0, 0.0]))
    assert along[:2] == pytest.approx([-1.0, 0.0]) and across[:2] == pytest.approx([0.0, -1.0]) and np.isnan([along[2], across[2]]).all()


def test_behind_the_turn_is_negative_on_both_sides_and_unknown_when_straight():
    got = tr.behind_turn(np.array([-4.0, 4.0, 4.0, 176.0, 4.0]), np.array([10.0, -10.0, 2.9, -10.0, np.nan]))
    assert got[:2].tolist() == [-4.0, -4.0] and got[3] == 4.0 and np.isnan(got[[2, 4]]).all()


def frames(n: int, recs: int = 1, step: float = 0.5) -> M.Frames:
    return M.Frames(np.repeat(np.arange(recs), n), np.tile(np.arange(n) * step, recs), *(np.zeros(n * recs) for _ in range(3)))


def stay(rows: list[tuple[int, float, float]], where: M.Frames, v: float = np.nan, cls: int = 1) -> tr.Staying:
    f, x, y = (np.array(c) for c in zip(*rows, strict=True))
    return tr.staying(f, np.full(f.size, cls), x.astype(float), y.astype(float), np.full(f.size, v), np.full(f.size, v), where)


def test_a_false_box_that_stays_is_one_chain_and_a_jumping_one_is_none():
    got = stay([(0, 20.0, 0.0), (1, 20.5, 0.0), (2, 20.0, 0.3), (3, 20.0, 0.0), (0, 60.0, 9.0), (1, 75.0, 9.0), (2, 60.0, 20.0)], frames(5))
    assert got.first.tolist() == [0] and got.length_s.tolist() == [1.5] and got.frame.tolist() == [0, 1, 2, 3]
    assert stay([(0, 20.0, 0.0), (1, 20.0, 0.0)], frames(5)).first.size == 0                     # two frames are not enough
    assert stay([(1, 20.0, 0.0), (2, 20.0, 0.0), (3, 20.0, 0.0)], frames(2, recs=2)).first.size == 0  # and it does not go on in the next recording


def test_shared_needs_the_same_class_and_place_in_three_frames():
    row = lambda x, n=4, first=0: [(first + i, x, 0.0) for i in range(n)]  # noqa: E731
    where = frames(8)
    mine = stay([*row(20.0), *row(60.0)], where)
    assert tr.shared(mine, [stay(row(21.0), where)]).tolist() == [True, False]
    assert tr.shared(mine, [stay(row(21.0), where, cls=2)]).tolist() == [False, False]
    assert tr.shared(mine, [stay(row(21.0, first=2), where)]).tolist() == [False, False]          # two frames in common
    assert tr.shared(mine, []).tolist() == [False, False]


def test_the_draws_of_a_median_are_those_of_the_exact_median():
    rng = np.random.default_rng(5)
    rec = np.repeat(np.arange(30), rng.integers(1, 40, 30))
    value = np.abs(rng.normal(0, 0.6, rec.size))
    draws = stats.draw_matrix(30, 200)
    got = tr.median(value, rec, draws, tr.Bins(0.01, 0.0, 4.0))
    exact = [np.median(np.repeat(value, d[rec].astype(int))) for d in draws]
    assert got.value == pytest.approx(np.median(value)) and got.draws is not None and np.abs(got.draws - exact).max() <= 0.0051


def test_values_beyond_the_histogram_and_not_seen_ones():
    rec, draws = np.repeat(np.arange(25), 4), stats.draw_matrix(25, 100)
    far = tr.median(np.tile([0.5, 0.5, 0.5, np.inf], 25), rec, draws, tr.Bins(0.01, 0.0, 4.0))
    assert far.value == 0.5 and not far.over and tr.told(far, None)["interval"] == [0.5, 0.5]
    over = tr.median(np.tile([0.5, np.inf, np.inf, np.inf], 25), rec, draws, tr.Bins(0.01, 0.0, 4.0))
    assert over.value is None and over.over and tr.told(over, far) == {"value": None, "n": 100, "interval": [4.0, 4.0], "over": True, "diff": None, "diff_interval": None}
    assert tr.median(np.full(3, np.nan), rec[:3], draws, tr.Bins(0.01, 0.0, 4.0)).value is None


def test_a_share_and_its_interval():
    rec, draws = np.repeat(np.arange(25), 2), stats.draw_matrix(25)
    half, all_ = (tr.ratio(np.tile(p, 25), np.ones(50), rec, draws) for p in ([1.0, 0.0], [1.0, 1.0]))
    assert tr.told(all_, half) == {"value": 1.0, "n": 50, "interval": [1.0, 1.0], "over": False, "diff": 0.5, "diff_interval": [0.5, 0.5]}
    assert tr.ratio(np.zeros(2), np.zeros(2), rec[:2], draws).value is None  # nothing to divide by: not 0
    few = tr.ratio(np.ones(10), np.ones(10), rec[:10], draws)                # the measure itself exists in 5 recordings only
    assert few.value == 1.0 and few.draws is None
