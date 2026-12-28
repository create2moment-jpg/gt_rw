"""The error budget on arrays (design SS-4): the hand-made scene, the edges of every repair, and real matching again after a repair."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from sensor_state.matching.greedy_center_bev import MATCHER
from sensor_state.matching.port import Boxes, MatchRule
from sensor_state.metrics import budget as bg
from sensor_state.metrics import numbers as nb
from sensor_state.questions import stats

LIMIT = 0.3
TWO_M = MatchRule(2.0, True)
CAR, PED = "PassengerCar", "Pedestrian"


def label(x: float, y: float = 0.0, cls: str | None = CAR, *, frame: int = 0, camera: int = 1, radar: int = 1, who: int = nb.IN) -> dict[str, Any]:
    return {"x": x, "y": y, "cls": cls, "frame": frame, "camera": camera, "radar": radar, "who": who}


def box(x: float, y: float = 0.0, score: float = 0.9, cls: str | None = CAR, *, frame: int = 0, who: int = nb.IN) -> dict[str, Any]:
    return {"x": x, "y": y, "cls": cls, "frame": frame, "score": score, "who": who}


def points(items: Sequence[tuple[int, float, float]] = ()) -> bg.Points:
    return bg.Points(np.array([i[0] for i in items], dtype=np.int64), np.array([i[1] for i in items], dtype=float), np.array([i[2] for i in items], dtype=float))


def regions(items: Sequence[tuple[int, float, float, float, float, float]] = ()) -> bg.Regions:
    c = np.array(items, dtype=float).reshape(-1, 6).T
    return bg.Regions(c[0].astype(np.int64), c[1], c[2], c[3], c[4], c[5])


def match(labels: Sequence[Mapping[str, Any]], boxes: Sequence[Mapping[str, Any]], rule: MatchRule = TWO_M) -> list[tuple[int, int]]:
    """(label, box) of the real matcher, frame by frame, over all scores."""
    ids: dict[Any, int] = {}
    out: list[tuple[int, int]] = []
    by_frame: dict[int, tuple[list[int], list[int]]] = {}
    for side, items in enumerate((labels, boxes)):
        for i, o in enumerate(items):
            by_frame.setdefault(o["frame"], ([], []))[side].append(i)
    for li, bi in by_frame.values():
        lab, pred = [labels[i] for i in li], [boxes[i] for i in bi]
        p = MATCHER.match(Boxes.make([o["x"] for o in lab], [o["y"] for o in lab], class_id=[ids.setdefault(o["cls"], len(ids)) for o in lab], row=li),
                          Boxes.make([o["x"] for o in pred], [o["y"] for o in pred], class_id=[ids.setdefault(o["cls"], len(ids)) for o in pred],
                                     score=[o["score"] for o in pred], row=bi), rule)
        out += list(p.as_set())
    return sorted(out)


def scene(labels: Sequence[Mapping[str, Any]], boxes: Sequence[Mapping[str, Any]], rule: MatchRule = TWO_M, *, others: bg.Points | None = None,
          ignore: bg.Regions | None = None, recording: Mapping[int, int] | None = None, more_selected: Sequence[tuple[int, str, float]] = ()) -> bg.Scene:
    """Match with the real matcher and lay out the rows as ``metrics`` does: one per label, then one per box without a label."""
    partner = dict(match(labels, boxes, rule))
    taken = set(partner.values())
    pairs: list[tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]] = [(o, boxes[partner[i]] if i in partner else None) for i, o in enumerate(labels)]
    pairs += [(None, b) for i, b in enumerate(boxes) if i not in taken]
    n = len(pairs)

    def col(side: int, key: str, default: Any, dtype: Any) -> np.ndarray:
        return np.array([default if p[side] is None else p[side][key] for p in pairs], dtype=dtype)  # type: ignore[index]

    main = [p[0] or p[1] or {} for p in pairs]
    frame = np.array([m["frame"] for m in main], dtype=np.int64)
    rec = frame if recording is None else np.array([recording[int(f)] for f in frame], dtype=np.int64)
    empty = np.full(n, None, dtype=object)
    nan, no = np.full(n, np.nan), np.zeros(n, dtype=bool)
    text = np.full(n, "", dtype=object)
    rows = nb.Rows(rec, text, text, text, np.array([p[0] is not None for p in pairs], dtype=bool), np.array([p[1] is not None for p in pairs], dtype=bool),
                   col(1, "score", np.nan, float), col(0, "who", nb.OUT, np.int8), col(1, "who", nb.OUT, np.int8),
                   np.array([m["cls"] for m in main], dtype=object), np.array([np.hypot(m["x"], m["y"]) for m in main], dtype=float), text,
                   empty, empty, empty, nan, nan, nan, np.full(n, LIMIT), no, no)
    inside = (rows.label_in == nb.IN) | (rows.box_in == nb.IN)
    more = [*zip(*more_selected, strict=True)] or [(), (), ()]
    selected = bg.Selected(np.concatenate([rec[inside], np.array(more[0], dtype=np.int64)]), np.concatenate([rows.cls[inside], np.array(more[1], dtype=object)]),
                           np.concatenate([rows.distance[inside], np.array(more[2], dtype=float)]))
    return bg.Scene(rows, frame, col(0, "x", np.nan, float), col(0, "y", np.nan, float), col(1, "x", np.nan, float), col(1, "y", np.nan, float),
                    col(1, "cls", None, object), col(0, "camera", -1, np.int8), col(0, "radar", -1, np.int8), others or points(), ignore or regions(), selected)


def hand_scene(sequences: int = 1) -> bg.Scene:
    """The scene of the design, once per sequence."""
    labels, boxes, ignore = [], [], []
    for f in range(sequences):
        labels += [label(10.0 * i, frame=f) for i in range(1, 10)] + [label(10, 30, frame=f, camera=0, radar=0), label(20, 30, frame=f)]
        boxes += [box(10.0 * i, frame=f) for i in range(1, 7)]
        boxes += [box(73, 0, 0.8, frame=f), box(80.5, 0, 0.7, PED, frame=f), box(91, 0, 0.2, frame=f), box(11, 0, 0.6, frame=f),
                  box(30, -20, 0.5, frame=f), box(40, -20, 0.5, frame=f), box(50, -20, 0.5, frame=f)]
        ignore.append((f, 50.0, -20.0, 4.0, 2.0, 0.0))
    return scene(labels, boxes, ignore=regions(ignore))


def table(b: bg.Budget, cls: str = bg.ALL, band: str = bg.ALL) -> dict[str, bg.BudgetRow]:
    return {r.repair: r for r in b.rows if (r.cls, r.band) == (cls, band)}


# ------------------------------------------------------------------------------------------------------- the table of the design
def test_the_table_of_the_design():
    b = bg.budget(hand_scene(20), TWO_M)  # the same scene in 20 sequences: 20 times the counts, the same rates
    now = b.today[bg.ALL, bg.ALL]
    assert (now.tp, now.fn, now.fp) == (120, 100, 120)
    assert nb.ratios(now)["f1"]["value"] == pytest.approx(0.5217, abs=5e-5)
    t = table(b)
    expected = {"place": (7, 4, 5, 0.6087, 0.0870), "class": (7, 4, 5, 0.6087, 0.0870), "score": (7, 4, 6, 0.5833, 0.0616), "duplicate": (6, 5, 5, 0.5455, 0.0237),
                "nothing_near": (6, 5, 4, 0.5714, 0.0497), "never_found": (7, 4, 6, 0.5833, 0.0616), "no_support": (6, 4, 6, 0.5455, 0.0237),
                "ignore": (6, 5, 5, 0.5455, 0.0237), "all": (10, 0, 0, 1.0, 0.4783)}
    assert list(t) == [*expected, bg.REST, *bg.REST_REASONS]
    for name, (tp, fn, fp, f1, gain) in expected.items():
        r = t[name]
        assert (r.tp, r.fn, r.fp) == (20 * tp, 20 * fn, 20 * fp), name
        assert (r.f1, r.d_f1) == (pytest.approx(f1, abs=5e-5), pytest.approx(gain, abs=5e-5)), name
    assert sum(t[n].d_f1 or 0 for n in bg.KINDS) == pytest.approx(0.4180, abs=1e-4)
    assert (t["place"].hits_added, t["place"].false_removed, t["no_support"].labels_left, t["all"].hits_added, t["all"].false_removed) == (20, 20, 20, 80, 120)
    assert all(t[n].shared == 0 for n in bg.KINDS)
    assert t["place"].d_recall == pytest.approx(1 / 11) and t["place"].d_precision == pytest.approx(7 / 12 - 6 / 12)
    assert (t["rest"].untouched_false, t["rest"].false_removed, t["rest"].d_f1, t["rest"].reason) == (0, None, None, bg.COUNTS_ONLY)
    assert all(t[n].untouched_false is None for n in expected)
    assert (t["place"].kind, t["ignore"].kind, t["no_support"].kind, t["all"].kind) == ("model", "ruler", "ruler", None)


def test_twenty_sequences_give_an_interval_nineteen_do_not():
    t = table(bg.budget(hand_scene(20), TWO_M))
    p = t["place"]
    assert p.sequences == 20 and p.reason == ""
    assert (p.d_f1_low, p.d_f1_high) == (pytest.approx(p.d_f1), pytest.approx(p.d_f1)) and p.d_f1 == pytest.approx(0.0870, abs=5e-5)
    # place and class gain exactly the same, more than all others: both are in the top two of every draw
    assert {n: t[n].top2_share for n in bg.KINDS} == {n: None if k == "ruler" else float(n in ("place", "class")) for n, k in bg.KINDS.items()}
    assert t["ignore"].d_f1_low is not None and t["no_support"].d_f1_low is not None  # the ruler rows keep gain and interval
    assert t["all"].top2_share is None and t["all"].d_f1_low is not None and t["rest"].d_f1_low is None
    few = table(bg.budget(hand_scene(19), TWO_M))
    rates = ("recall", "precision", "f1", "d_recall", "d_precision", "d_f1", "d_f1_low", "d_f1_high", "top2_share")
    assert all(getattr(r, k) is None for r in few.values() for k in rates)
    p = few["place"]
    assert (p.hits_added, p.false_removed, p.tp, p.fn, p.fp, p.reason) == (19, 19, 133, 76, 95, bg.FEW_SEQUENCES)


def test_a_sequence_with_only_boxes_under_the_limit_still_counts_as_a_sequence():
    # the rows leave such boxes out; ``metrics`` draws from their sequences, so the set comes from outside
    labels, boxes = [label(10, frame=f) for f in range(19)], [box(13 if f % 2 else 10, frame=f) for f in range(19)]
    s = scene(labels, boxes, more_selected=[(19, CAR, 50.0), (20, CAR, 50.0)])
    full = scene(labels, [*boxes, box(50, 0, 0.1, frame=19), box(50, 0, 0.1, frame=20)])
    p, r = table(bg.budget(s, TWO_M))["place"], bg.repairs(full, TWO_M)["place"]
    want = nb.paired_intervals(nb.per_recording(full.rows, None, 21), nb.per_recording(bg._apply(full.rows, r), None, 21))
    assert p.sequences == want["recordings"] == 21 and [p.d_f1_low, p.d_f1_high] == pytest.approx(want["interval"]["f1"], abs=1e-12)
    assert table(bg.budget(scene(labels, boxes), TWO_M))["place"].d_f1 is None
    b, all_rows = bg.budget(s, TWO_M), bg.budget(full, TWO_M)
    assert b == all_rows  # every class and band too: the same sequences, so the same intervals
    assert table(b, band="40-60")["place"].sequences == 2
    with pytest.raises(ValueError, match="selected lacks"):
        bg.budget(dataclasses.replace(s, selected=dataclasses.replace(s.selected, distance=s.selected.distance + 200)), TWO_M)


def test_ruler_first_names_what_outweighs_the_second_model_repair():
    def first(sequences: int, ignored: int, nothing: int) -> tuple[str, ...]:
        """Per sequence: a hit, a misplaced box (the largest model gain), boxes in an ignore region and boxes with nothing near."""
        labels, boxes, areas = [], [], []
        for f in range(sequences):
            labels += [label(10, frame=f), label(20, frame=f)]
            boxes += [box(10, frame=f), box(23, frame=f)]
            boxes += [box(50 + i, 30, frame=f) for i in range(ignored)] + [box(50 + i, -30, frame=f) for i in range(nothing)]
            areas.append((f, 50.0, 30.0, 40.0, 4.0, 0.0))
        return bg.budget(scene(labels, boxes, ignore=regions(areas)), TWO_M).ruler_first

    assert first(20, 2, 1) == ("ignore",)
    assert first(20, 1, 1) == ()  # equal is not larger
    assert first(20, 0, 0) == ()  # no gain, even when the second model gain is 0 too
    assert first(20, 1, 0) == ("ignore",)
    assert first(19, 2, 1) == ()  # below 20 sequences there is no gain to compare


def test_the_interval_is_the_paired_one_of_metrics_and_the_share_counts_draws():
    # 30 sequences: k misplaced boxes in sequence k % 4, and false boxes with nothing near in every third one
    labels, boxes = [], []
    for f in range(30):
        labels += [label(10.0 * i, frame=f) for i in range(1, 8)]
        boxes += [box(10.0 * i + (3 if i <= f % 4 else 0), frame=f) for i in range(1, 6)]
        boxes += [box(20.0 + i, -40, frame=f) for i in range(0, 60 * (f % 3 == 0), 5)]
    s = scene(labels, boxes)
    b = bg.budget(s, TWO_M)
    t, found = table(b), bg.repairs(s, TWO_M)
    today = nb.per_recording(s.rows, None, 30)
    gains = {}
    for name, r in found.items():
        after = nb.per_recording(bg._apply(s.rows, r), None, 30)
        iv = nb.paired_intervals(today, after)["interval"]["f1"]
        assert [t[name].d_f1_low, t[name].d_f1_high] == pytest.approx(iv, abs=1e-12)
        m = stats.draw_matrix(30)
        f1 = [2 * (m @ p["tp"]) / (2 * (m @ p["tp"]) + m @ p["fp"] + m @ p["fn"]) for p in (today, after)]
        gains[name] = f1[1] - f1[0]
    singles = {n: g for n, g in gains.items() if bg.KINDS.get(n) == "model"}
    for name, g in singles.items():
        larger = sum((o > g + 1e-12).astype(int) for n, o in singles.items() if n != name)
        assert t[name].top2_share == pytest.approx(float(((g > 1e-12) & (larger < 2)).mean()))
    assert any(0 < (t[n].top2_share or 0) < 1 for n in singles)  # the case is not trivial


# -------------------------------------------------------------------------------------------------------------- single repairs
def test_two_labels_with_one_box_the_nearer_label_is_repaired():
    s = scene([label(0), label(6)], [box(3.5)])
    r = bg.repairs(s, TWO_M)
    assert r["place"].hit.tolist() == [False, True, False] and r["place"].gone.tolist() == [False, False, True]
    assert r["never_found"].hit.tolist() == [True, False, False]


def test_the_best_box_chooses_first_and_ties_go_as_in_the_matching():
    # both boxes are nearest to the label at 10; the better score takes it, the other one the label at 16
    assert _pairs(scene([label(10), label(16)], [box(12.5, 0, 0.5), box(13, 0, 0.8)])) == {(10.0, 13.0), (16.0, 12.5)}
    # equal scores: smaller x first; equal distances: the label that comes first
    assert _pairs(scene([label(10)], [box(13, 0, 0.8), box(7, 0, 0.8)])) == {(10.0, 7.0)}
    assert _pairs(scene([label(16), label(10)], [box(13)])) == {(16.0, 13.0)}


def _pairs(s: bg.Scene) -> set[tuple[float, float]]:
    pairs = bg.repairs(s, TWO_M)["place"].pairs
    assert pairs is not None
    return set(zip(s.label_x_m[pairs[0]].tolist(), s.box_x_m[pairs[1]].tolist(), strict=True))


def test_limits_place_up_to_and_with_4_m_class_below_the_match_distance():
    assert bg.repairs(scene([label(10)], [box(14)]), TWO_M)["place"].hit.any()
    assert not bg.repairs(scene([label(10)], [box(14.001)]), TWO_M)["place"].hit.any()
    assert not bg.repairs(scene([label(10)], [box(12, cls=PED)]), TWO_M)["class"].hit.any()
    assert bg.repairs(scene([label(10)], [box(11.999, cls=PED)]), TWO_M)["class"].hit.any()
    assert not bg.repairs(scene([label(10)], [box(10, 0, 0.29, PED)]), TWO_M)["class"].hit.any()  # under the score limit: no free box


def test_a_hit_that_moves_to_another_band_leaves_the_band_of_the_box():
    b = bg.budget(scene([label(38, frame=f) for f in range(20)], [box(41, frame=f) for f in range(20)]), TWO_M)
    near, far = table(b, band="20-40")["place"], table(b, band="40-60")["place"]
    assert (near.hits_added, near.false_removed, near.tp, near.fn, near.fp) == (20, 0, 20, 0, 0)
    assert (far.hits_added, far.false_removed, far.tp, far.fn, far.fp) == (0, 20, 0, 0, 0)
    assert (far.d_f1, far.reason) == (None, bg.NO_LABELS)


def test_the_class_repair_takes_the_false_box_from_the_class_of_the_box():
    b = bg.budget(hand_scene(), TWO_M)
    car, ped = table(b, cls=CAR)["class"], table(b, cls=PED)["class"]
    assert (car.hits_added, car.false_removed, ped.hits_added, ped.false_removed, ped.fp) == (1, 0, 0, 1, 0)
    assert table(b, PED, "80-inf")["class"].false_removed == 1


def test_a_label_outside_the_range_is_something_near():
    alone, beside = scene([label(10)], [box(99)]), scene([label(10)], [box(99)], others=points([(0, 102.0, 0.0)]))
    assert table(bg.budget(alone, TWO_M))["nothing_near"].false_removed == 1
    t = table(bg.budget(beside, TWO_M))
    assert (t["nothing_near"].false_removed, t["rest"].untouched_false, t["all"].fp) == (0, 1, 1)
    other_frame = scene([label(10)], [box(99)], others=points([(1, 99.0, 0.0)]))
    assert table(bg.budget(other_frame, TWO_M))["nothing_near"].false_removed == 1


def test_the_ignore_region_turns_with_its_heading():
    boxes = [box(50, 3), box(53, 0)]
    for yaw, inside in ((0.0, [False, True]), (90.0, [True, False]), (45.0, [False, False])):
        s = scene([], boxes, ignore=regions([(0, 50, 0, 8, 2, yaw)]))
        assert bg.repairs(s, TWO_M)["ignore"].gone.tolist() == inside


def test_unknown_facts_repair_nothing():
    labels = [label(10, camera=0, radar=-1), label(20, camera=-1, radar=0), label(30, camera=1, radar=0)]
    t = table(bg.budget(scene(labels, []), TWO_M))
    assert (t["no_support"].labels_left, t["never_found"].hits_added) == (0, 3)
    t = table(bg.budget(scene(labels[:2], []), TWO_M))  # no label with both facts: empty, never 0
    assert (t["no_support"].labels_left, t["no_support"].d_f1, t["no_support"].reason) == (None, None, bg.FACTS_UNKNOWN)
    said = dataclasses.replace(scene([label(10, camera=0, radar=0)], []), support_unknown="lidar is not counted")
    assert (table(bg.budget(said, TWO_M))["no_support"].labels_left, table(bg.budget(said, TWO_M))["no_support"].reason) == (None, "lidar is not counted")
    assert (table(bg.budget(said, TWO_M))["never_found"].hits_added, table(bg.budget(said, TWO_M))["all"].labels_left) == (1, 0)
    lost = scene([label(10)], [box(np.nan)])  # a box without a place: nobody can say that nothing is near
    assert (table(bg.budget(lost, TWO_M))["nothing_near"].false_removed, table(bg.budget(lost, TWO_M))["rest"].untouched_false) == (0, 1)
    unnamed = bg.repairs(scene([label(10, cls=None)], [box(13)]), TWO_M)
    assert not unnamed["place"].hit.any() and not unnamed["class"].hit.any()


def test_a_found_label_without_support_leaves_with_its_box():
    labels = [o for f in range(20) for o in (label(10, camera=0, radar=0, frame=f), label(20, frame=f), label(60, frame=f))]
    r = table(bg.budget(scene(labels, [box(x, frame=f) for f in range(20) for x in (10, 20)]), TWO_M))["no_support"]
    assert (r.tp, r.fn, r.fp, r.labels_left, r.hits_added) == (20, 20, 0, 20, 0)
    assert r.d_f1 == pytest.approx(2 / 3 - 4 / 5)  # a found label leaves: the gain is negative


def test_shared_counts_what_two_repairs_take():
    # the label has a box of its class 3 m away and one of another class 1 m away; the first is a duplicate of the hit at 14 too
    t = table(bg.budget(scene([label(10), label(14)], [box(14), box(13, 0, 0.6), box(11, 0, 0.6, PED)]), TWO_M))
    assert {n: r.shared for n, r in t.items() if r.shared} == {"place": 2, "class": 1, "duplicate": 1}
    assert t["all"].shared is None and (t["all"].tp, t["all"].fn, t["all"].fp) == (2, 0, 0)


def test_rows_that_do_not_exist_under_a_rule():
    s = [label(10)], [box(13), box(10.5, cls=PED)]
    four, any_class = MatchRule(4.0, True), MatchRule(2.0, False)
    assert "place" not in bg.repairs(scene(*s, four), four) and "class" in bg.repairs(scene(*s, four), four)
    assert "class" not in bg.repairs(scene(*s, any_class), any_class) and "place" in bg.repairs(scene(*s, any_class), any_class)
    # any class: a duplicate is judged by the class of the hit BOX, not of its label
    dup = scene([label(10)], [box(10, cls=PED), box(11, 0, 0.5, PED), box(9, 0, 0.5)], any_class)
    assert bg.repairs(dup, any_class)["duplicate"].gone.tolist() == [False, True, False]


# ------------------------------------------------------------------------------------------------------- selection and empty cases
def random_frames(n: int, seed: int, length: float = 100) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Frames of ``length`` m x 16 m, three classes, boxes near labels (0 to about 5 m off, sometimes the wrong class) and boxes anywhere."""
    rng = np.random.default_rng(seed)
    classes = [CAR, PED, "Bicycle"]
    labels, boxes = [], []
    for f in range(n):
        for _ in range(int(rng.integers(1, 9))):
            lab = label(float(rng.uniform(0, length)), float(rng.uniform(-8, 8)), classes[int(rng.integers(3))], frame=f, camera=int(rng.integers(-1, 2)),
                        radar=int(rng.integers(-1, 2)), who=int(rng.choice([1, 1, 1, 0, -1])))
            labels.append(lab)
            if rng.random() < 0.8:
                dx, dy = rng.normal(0, 1.6, 2)
                boxes.append(box(lab["x"] + dx, lab["y"] + dy, float(rng.uniform(0.05, 1)), lab["cls"] if rng.random() < 0.8 else classes[int(rng.integers(3))],
                                 frame=f, who=int(rng.choice([1, 1, 1, 0, -1]))))
        boxes += [box(float(rng.uniform(0, length)), float(rng.uniform(-8, 8)), float(rng.uniform(0.05, 1)), classes[int(rng.integers(3))], frame=f)
                  for _ in range(int(rng.integers(0, 5)))]
    return labels, boxes


def test_today_is_what_metrics_counts_everywhere():
    labels, boxes = random_frames(200, 5)
    s = scene(labels, boxes, recording={f: f // 8 for f in range(200)})
    rows = s.rows
    b = bg.budget(s, TWO_M)
    band = bg.band_names(rows.distance, bg.DEFAULT_BANDS)
    assert len(b.today) == 1 + 3 + len(set(band)) + len({*zip(rows.cls, band, strict=True)})
    for (cls, bnd), c in b.today.items():
        cell = rows.take(((rows.cls == cls) | (cls == bg.ALL)) & ((band == bnd) | (bnd == bg.ALL)))
        want = nb.count(cell)
        assert c.as_dict() == want.as_dict()
        r = table(b, cls, bnd)["place"]
        per = nb.per_recording(cell, None, 25)
        assert r.sequences == int(per["selected"].sum())
        assert (r.d_f1_low is None) == (r.sequences < stats.MIN_RECORDINGS)
    # class rows, band rows and cells each add up to the whole run
    for name in bg.KINDS:
        whole = table(b)[name]
        for keep in (lambda r: r.cls != "all" and r.band == "all", lambda r: r.cls == "all" and r.band != "all", lambda r: "all" not in (r.cls, r.band)):
            part = [r for r in b.rows if r.repair == name and keep(r)]
            for field in ("hits_added", "false_removed", "labels_left", "shared", "tp", "fn", "fp"):
                assert sum(getattr(r, field) for r in part) == getattr(whole, field), (name, field)
    assert table(b)["all"].fp == table(b)["rest"].untouched_false and table(b)["all"].fn == 0


def test_the_selection_is_applied_after_the_repair():
    # the label is outside the selection, its misplaced box inside: the false box goes, no hit is added; an unknown label is in no value
    t = table(bg.budget(scene([label(10, who=nb.OUT), label(30, who=nb.UNKNOWN), label(50)], [box(13), box(33)]), TWO_M))["place"]
    assert (t.hits_added, t.false_removed, t.tp, t.fn, t.fp) == (0, 2, 0, 1, 0)


@pytest.mark.parametrize("others", [points(), points([(0, 120.0, 0.0)])], ids=["empty", "all outside the range"])
def test_nothing_to_count_is_said_and_never_zero(others: bg.Points):
    b = bg.budget(scene([], [], others=others), TWO_M)
    assert list(b.today) == [(bg.ALL, bg.ALL)] and len(b.rows) == len(bg.KINDS) + 2 + len(bg.REST_REASONS)
    for r in b.rows:
        assert r.sequences == 0 and r.f1 is None and r.d_f1 is None and r.top2_share is None and r.reason
        assert not r.hits_added and not r.false_removed


def test_one_class_gives_the_same_numbers_as_the_whole_run():
    b = bg.budget(scene([label(10), label(20)], [box(13)]), TWO_M)
    for name, r in table(b, cls=CAR).items():
        assert dataclasses.replace(r, cls=bg.ALL) == table(b)[name]
    assert table(b)["class"].hits_added == 0


def test_arrays_that_do_not_fit_are_refused():
    s = hand_scene()
    with pytest.raises(ValueError, match="differ in length"):
        dataclasses.replace(s, box_x_m=s.box_x_m[:-1])
    with pytest.raises(ValueError, match="negative"):
        dataclasses.replace(s, frame=s.frame - 1)


def test_the_same_input_gives_the_same_table():
    labels, boxes = random_frames(60, 9)
    s = scene(labels, boxes)
    assert bg.budget(s, TWO_M) == bg.budget(s, TWO_M)


# ---------------------------------------------------------------------------------------------------------------- matching again
def _hits_by_frame(labels: Sequence[Mapping[str, Any]], boxes: Sequence[Mapping[str, Any]], rule: MatchRule) -> np.ndarray:
    out = np.zeros(1 + max(o["frame"] for o in labels), dtype=int)
    for lab, b in match(labels, boxes, rule):
        out[labels[lab]["frame"]] += boxes[b]["score"] >= LIMIT
    return out


def test_why_the_class_repair_can_differ_from_matching_again():
    # the pedestrian box repairs the car at 10, the only free one; renamed and matched again it takes the nearer car at 11.5 from its own box
    labels, boxes = [label(10), label(11.5)], [box(10.9, 0, 0.9, PED), box(12.5, 0, 0.8)]
    assert table(bg.budget(scene(labels, boxes), TWO_M))["class"].tp == 2
    assert match(labels, [{**boxes[0], "cls": CAR}, boxes[1]]) == [(1, 0)]


@pytest.mark.parametrize("distance", [1.0, 2.0])
def test_matching_again_after_a_repair(distance: float):
    """``place`` and every repair that only takes something away: the same hits in every frame. ``class``: a renamed box can take the label of a
    neighbour (the design says so), so a few frames differ; there the table means "this object counts as found"."""
    rule = MatchRule(distance, True)
    labels, boxes = random_frames(1500, 11, 25)
    s = scene(labels, boxes, rule)
    n = 1500
    hit_today = np.bincount(s.frame[nb.hits(s.rows)], minlength=n)
    at = {(b["frame"], b["x"], b["y"]): i for i, b in enumerate(boxes)}
    box_of_row = [at.get(k, -1) for k in zip(s.frame.tolist(), s.box_x_m.tolist(), s.box_y_m.tolist(), strict=True)]
    found = bg.repairs(s, rule)
    for name in ("place", "class"):
        pairs = found[name].pairs
        assert pairs is not None and pairs[0].size > 100
        again, wanted = [dict(b) for b in boxes], {}
        for lab, free in zip(*(p.tolist() for p in pairs), strict=True):
            again[box_of_row[free]].update({"x": labels[lab]["x"], "y": labels[lab]["y"]} if name == "place" else {"cls": labels[lab]["cls"]})
            wanted[box_of_row[free]] = lab
        expected = hit_today + np.bincount(s.frame[pairs[0]], minlength=n)
        differ = np.flatnonzero(_hits_by_frame(labels, again, rule) != expected)
        repaired = np.unique(s.frame[pairs[0]])
        assert set(differ) <= set(repaired)
        if name == "place":
            assert differ.size == 0
        else:
            print(f"class, {distance:g} m: {differ.size} of {repaired.size} frames differ")
            assert differ.size <= 0.01 * repaired.size
            # every difference has the one known reason: a renamed box took another label than the one it repairs
            elsewhere = {labels[lab]["frame"] for lab, b in match(labels, again, rule) if wanted.get(b, lab) != lab}
            assert set(differ) <= elsewhere
    for name in ("duplicate", "nothing_near", "no_support"):
        r = found[name]
        dropped = {box_of_row[i] for i in np.flatnonzero(r.gone | r.leave)}
        left = [o for i, o in enumerate(labels) if not r.leave[i]]
        expected = hit_today - np.bincount(s.frame[r.leave & nb.hits(s.rows)], minlength=n)
        got = _hits_by_frame(left, [b for i, b in enumerate(boxes) if i not in dropped], rule)
        assert np.array_equal(got, expected[:got.size]) and not expected[got.size:].any(), name


@pytest.mark.parametrize(("shares", "state", "largest"), [
    ((1.0, 0.96, 0.04), "clear", ["place", "class"]), ((0.97, 0.6, 0.43), "one_clear", ["place"]), ((0.9, 0.6, 0.5), "not_separated", []), ((1.0, 1.0, 1.0), "not_separated", []),
    ((1.0, None, None), "clear", ["place"]), ((None, None, None), "nothing", [])])
def test_the_two_largest_are_named_only_when_the_draws_agree(shares, state, largest):
    rows = tuple(bg.BudgetRow(name, "model", bg.ALL, bg.ALL, 30, d_f1=0.0 if s is None else 0.05 - 0.01 * i, top2_share=s or 0.0)
                 for i, (name, s) in enumerate(zip(("place", "class", "score"), shares, strict=True)))
    today = {(bg.ALL, bg.ALL): nb.Counts(5, 3, 2, 0, 0, 0, True, 0, 0, 0, 0)}
    said = bg.verdict(bg.Budget(today, rows))
    assert (said.state, list(said.largest)) == (state, largest)


# ------------------------------------------------------------------------------------------------- is a lower score limit the repair?
def below(items: Sequence[tuple[float, int, int]]) -> bg.Below:
    c = np.array(items, dtype=float).reshape(-1, 3).T
    return bg.Below(c[0], c[1].astype(np.int64), c[2].astype(np.int64))


def low_scores(scores: Sequence[float], elsewhere: Sequence[float]) -> bg.Scene:
    """20 sequences: 7 cars, 3 of them found, the others with only a box 1.8 m off that has one of the ``scores``; boxes with nothing near ``elsewhere``."""
    labels = [label(20.0 * i, frame=f) for f in range(20) for i in range(1, 8)]
    boxes = [box(20.0 * i, frame=f) for f in range(20) for i in range(1, 4)] + [box(20.0 * (4 + i) + 1.8, 0, s, frame=f) for f in range(20) for i, s in enumerate(scores)]
    boxes += [box(5.0 * i, 40, s, frame=f) for f in range(20) for i, s in enumerate(elsewhere)]
    s = scene(labels, boxes)
    steps = sorted({*scores, *elsewhere})
    return dataclasses.replace(s, below=below([(t, 20 * scores.count(t), 20 * list(elsewhere).count(t)) for t in steps]))


def test_a_score_repair_that_no_limit_can_make():
    # per sequence: 3 hits, 4 misses, F1 6/10. At limit 0.01: 7 hits and 20 false boxes, F1 14/34
    r = table(bg.budget(low_scores([0.01] * 4, [0.01] * 20), TWO_M))["score"]
    assert (r.d_f1, r.top2_share, r.hits_added, r.under_half) == (pytest.approx(0.4), 1.0, 80, 80)
    assert (r.limit_best, r.limit_f1) == (0.01, pytest.approx(14 / 34))


def test_the_best_lower_limit_is_between_the_steps_that_only_add_false_boxes():
    # at 0.25: 6 hits, 1 false, 1 miss: 12/14; at 0.2 also the last car, 7 hits, 5 false: 14/19; at 0.05 20 more false boxes
    s = low_scores([0.25, 0.25, 0.25, 0.2], [0.25] + [0.2] * 4 + [0.05] * 15)
    b = bg.budget(s, TWO_M)
    r = table(b)["score"]
    assert (r.limit_best, r.limit_f1, r.under_half) == (0.25, pytest.approx(12 / 14), 0)
    for limit, f1 in ((0.25, 12 / 14), (0.2, 14 / 19), (0.05, 14 / 34)):
        assert nb.ratios(nb.count(s.rows, limit))["f1"]["value"] == pytest.approx(f1)  # what ``metrics --score`` counts
    assert all(x.limit_f1 is None for x in b.rows if (x.repair, x.cls, x.band) != ("score", bg.ALL, bg.ALL))
    assert below([(0.1, 0, 0), (0.2, 0, 0)]).best(b.today[bg.ALL, bg.ALL]) == (0.2, pytest.approx(0.6))  # equal: the higher limit
    assert below([]).best(b.today[bg.ALL, bg.ALL]) is None


# --------------------------------------------------------------------------------------------------- the same objects in two repairs
def test_two_repairs_of_the_same_objects_are_told_apart_from_two_errors():
    # per sequence: 3 hits; 4 cars with a weak box on them and a strong one 3 m off, so both repairs bring in the same 4 cars
    labels, boxes = [], []
    for f in range(20):
        labels += [label(20.0 * i, frame=f) for i in range(1, 8)]
        boxes += [box(20.0 * i, 0, 0.9 if i < 4 else 0.1, frame=f) for i in range(1, 8)] + [box(20.0 * i, 3, 0.9, frame=f) for i in range(4, 8)]
    # the strong box is outside the 2 m of the matching, so the weak one is the label's own
    b = bg.budget(scene(labels, boxes), TWO_M)
    said = bg.verdict(b)
    assert (said.state, said.largest) == ("clear", ("place", "score")) and said.overlap == bg.Overlap(80, 80, 0, 0) and b.overlaps["place", "score"].same
    t = table(b)
    assert (t["place"].d_f1, t["score"].d_f1) == (pytest.approx(1 - 6 / 14), pytest.approx(14 / 18 - 6 / 14))
    # half of the smaller one is not "the same"
    assert not bg.Overlap(40, 80, 0, 0).same and bg.Overlap(0, 0, 41, 80).same and b.overlaps["place", "duplicate"] == bg.Overlap(0, 0, 0, 0)


# ----------------------------------------------------------------------------------------------------------------- what is left over
def test_every_false_box_that_no_repair_takes_has_its_reason():
    boxes = [box(10), box(10.5, 0, 0.8, PED), box(12.5, 0, 0.8), box(53, 0, 0.8, PED), box(100, 0, 0.8), box(np.nan, 0, 0.8), box(200, 0, 0.8)]
    s = scene([label(10), label(50)], boxes, others=points([(0, 102.0, 0.0)]))
    t = table(bg.budget(s, TWO_M))
    # found car at 10: a pedestrian box on it, a car box 2.5 m from its box; missed car at 50: a pedestrian box 3 m off; a label that is not judged at 102
    assert {n: t[n].untouched_false for n in bg.REST_REASONS} == {"rest_other_class": 1, "rest_outside": 1, "rest_beside_found": 1, "rest_beside_missed": 1, "rest_no_place": 1}
    assert (t["rest"].untouched_false, t["nothing_near"].false_removed) == (5, 1)


def test_the_reasons_add_up_in_every_place_and_a_large_rest_is_said():
    b = bg.budget(scene(*random_frames(200, 5)), TWO_M)
    for place in {(r.cls, r.band) for r in b.rows}:
        t = table(b, *place)
        assert sum(t[n].untouched_false or 0 for n in bg.REST_REASONS) == t["rest"].untouched_false
    def large(extra: int) -> bool:
        """Per sequence: a box in the wrong place, two on nothing (the second repair removes 2), and ``extra`` pedestrian boxes on a found car."""
        labels = [label(x, frame=f) for f in range(20) for x in (10, 30)]
        boxes = [o for f in range(20) for o in (box(10, frame=f), box(33, frame=f), box(60, frame=f), box(70, frame=f), *(box(10, 0.1 * i, 0.5, PED, frame=f) for i in range(extra)))]
        said = bg.verdict(bg.budget(scene(labels, boxes), TWO_M))
        assert set(said.largest) == {"place", "nothing_near"}
        return said.rest_large
    assert large(3) and not large(1)


def test_a_few_boxes_no_repair_takes_are_no_warning_when_the_second_repair_removes_none():
    def large(f_other: int) -> bool:
        """Per sequence a car found too weak (removes no false box) and three boxes on nothing; ``f_other`` sequences have a pedestrian box on a found car."""
        labels = [label(x, frame=f) for f in range(20) for x in (10, 30)]
        boxes = [o for f in range(20) for o in (box(10, frame=f), box(30, 0, 0.1, frame=f), box(60, frame=f), box(70, frame=f), box(80, frame=f))]
        return bg.verdict(bg.budget(scene(labels, boxes + [box(10, 0.1, 0.5, PED, frame=f) for f in range(f_other)]), TWO_M)).rest_large
    assert not large(1) and large(10)  # 1 of 61 false boxes, 10 of 70


# --------------------------------------------------------------------------------------------------------- as many pairs as there can be
def test_a_box_gives_way_when_that_repairs_one_label_more():
    # the best box is nearest to the car at 0 and could take the one at 6; the other box reaches only the car at 0
    s = scene([label(0), label(6)], [box(2.8, 0, 0.9), box(-3, 0, 0.5)])
    assert _pairs(s) == {(6.0, 2.8), (0.0, -3.0)} and bg.repairs(s, TWO_M)["never_found"].hit.sum() == 0


def test_the_pairs_are_as_many_as_trying_everything_finds():
    rng = np.random.default_rng(3)
    better = 0
    for _ in range(300):
        n, m = rng.integers(1, 6, 2)
        edges = [(b, lab) for b in range(n) for lab in range(m) if rng.random() < 0.4]
        if not edges:
            continue
        d = rng.random(len(edges))
        b, lab = (np.array(c, dtype=np.int64) for c in zip(*edges, strict=True))
        got = bg._pair(b, lab, d, bg.Points(np.zeros(n, dtype=np.int64), np.arange(n) * 1.0, np.zeros(n)), rng.random(n))
        assert len(set(got[0].tolist())) == len(set(got[1].tolist())) == got[0].size and {*zip(got[1].tolist(), got[0].tolist(), strict=True)} <= {*edges}

        def most(i: int, used: frozenset[int], edges: list[tuple[int, int]] = edges, n: int = int(n)) -> int:
            return 0 if i == n else max([most(i + 1, used), *(1 + most(i + 1, used | {x}) for a, x in edges if a == i and x not in used)])

        assert got[0].size == most(0, frozenset())
        better += 1
    assert better > 250


# ------------------------------------------------------------------------------------------------------------- the measurement first, clearly
def test_the_measurement_comes_first_only_when_the_draws_agree():
    def first(with_region: int) -> tuple[tuple[str, ...], float]:
        """30 sequences with a hit, a box in the wrong place (the largest gain) and a box on nothing (the second). Two of ``with_region``: many boxes in an ignore region."""
        labels, boxes, areas = [], [], []
        for f in range(30):
            labels += [label(10, frame=f), label(20, frame=f)]
            boxes += [box(10, frame=f), box(23, frame=f), box(50, -30, frame=f)]
            if f < with_region:
                boxes += [box(50 + i, 30, frame=f) for i in range(60 // with_region)]
                areas.append((f, 65.0, 30.0, 80.0, 4.0, 0.0))
        b = bg.budget(scene(labels, boxes, ignore=regions(areas)), TWO_M)
        assert (table(b)["ignore"].d_f1 or 0) > (table(b)["nothing_near"].d_f1 or 0)
        return b.ruler_first, table(b)["ignore"].over_second_share or 0.0

    assert first(30) == (("ignore",), 1.0)
    names, share = first(1)  # all in one sequence: 60 boxes against 30, but a third of the draws does not have it
    assert names == () and 0.5 < share < 0.7
