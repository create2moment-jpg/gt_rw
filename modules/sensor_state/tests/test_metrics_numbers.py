"""The numbers of ``metrics``: hand values of METRICS.md (worked example, AP 0.444, shares of flipped hits ...) and random consistency."""

from __future__ import annotations

import numpy as np
import pytest
from metrics_fixtures import make_rows

from sensor_state.metrics import numbers as nb

IN, OUT, UNK = nb.IN, nb.OUT, nb.UNKNOWN


def worked_example() -> nb.Rows:
    """METRICS.md section 2: my_lane and distance < 40, score limit 0.3."""
    return make_rows([
        {"label": True, "box": 0.8, "l_in": IN, "b_in": OUT},   # 1: found, box outside
        {"label": True, "box": 0.7, "l_in": OUT, "b_in": IN},   # 2: label outside, box inside: nothing
        {"label": True, "box": None, "l_in": IN},                # 3: missed
        {"label": False, "box": 0.6, "b_in": IN},                # 4: false box
        {"label": False, "box": 0.2, "b_in": IN},                # 5: under the limit: nothing (a false box in AP)
        {"label": True, "box": 0.9, "l_in": UNK, "b_in": IN},    # 6: unknown hit
    ])


def test_worked_example_counts_ranges_and_edge_line():
    rows = worked_example()
    c = nb.count(rows)
    assert (c.tp, c.fn, c.fp, c.hu, c.mu, c.fu) == (1, 1, 1, 1, 0, 0)
    r = nb.ratios(c)
    for k in ("recall", "precision", "f1"):
        assert r[k]["value"] == pytest.approx(0.5)
        assert r[k]["low"] == pytest.approx(0.5)
        assert r[k]["high"] == pytest.approx(2 / 3)
    e = c.edge()
    assert (e["found_box_outside"], e["box_inside_object_outside"], e["box_inside_object_unknown"]) == (1, 1, 1)


def test_the_result_column_is_not_used_a_pair_is_a_hit_by_its_score():
    rows = worked_example()
    # at limit 0.75 the 0.7 pair is no hit (nothing changes: label outside), the 0.8 pair still is
    assert nb.count(rows, 0.75).tp == 1
    # at 0.85 the pair of label 1 is under the limit: a miss, so FN = 2 and the box is not a false box (it is paired);
    c = nb.count(rows, 0.85)
    assert (c.tp, c.fn, c.fp, c.hu) == (0, 2, 0, 1)  # the false box 0.6 is under 0.85 too
    assert nb.count(rows, 0.95).hu == 0  # the unknown hit goes under the limit: now an unknown miss
    assert nb.count(rows, 0.95).mu == 1


def test_nothing_defined_gives_none_never_zero():
    c = nb.count(make_rows([{"label": False, "box": 0.9, "b_in": OUT}]))
    r = nb.ratios(c)
    assert r["recall"]["value"] is None and r["precision"]["value"] is None and r["f1"]["value"] is None
    assert nb.false_boxes(c, 10)["per_100_frames"] == 0.0
    assert nb.false_boxes(c, None)["per_100_frames"] is None


def test_label_only_selection_has_no_precision_f1_or_false_boxes():
    rows = worked_example()
    c = nb.count(rows, box_defined=False)
    r = nb.ratios(c)
    assert (c.tp, c.fn) == (1, 1) and c.fp == 0
    assert r["recall"]["value"] == pytest.approx(0.5)
    assert r["precision"]["value"] is None and r["f1"]["value"] is None
    assert nb.false_boxes(c, 5)["value"] is None and c.edge()["found_box_outside"] is None
    assert c.as_dict()["fp"] is None


def test_unknown_misses_and_unknown_false_boxes_widen_the_lower_end():
    rows = make_rows([
        {"label": True, "box": 0.9}, {"label": True, "box": None},                        # TP 1, FN 1
        {"label": True, "box": None, "l_in": UNK},                                         # unknown miss
        {"label": False, "box": 0.9, "b_in": UNK}, {"label": False, "box": 0.8},           # unknown false box, false box
    ])
    c = nb.count(rows)
    r = nb.ratios(c)
    assert (c.tp, c.fn, c.fp, c.mu, c.fu) == (1, 1, 1, 1, 1)
    assert r["recall"]["low"] == pytest.approx(1 / 3) and r["recall"]["high"] == pytest.approx(0.5)
    assert r["precision"]["low"] == pytest.approx(1 / 3) and r["precision"]["high"] == pytest.approx(0.5)
    assert r["f1"]["low"] == pytest.approx(2 / (2 + 1 + 1 + 1 + 1))
    assert nb.false_boxes(c, 4)["high"] == 2


# --------------------------------------------------------------------------------------------------------------------- AP
def test_ap_hand_values():
    # 4 labels, 2 hits, no false box: precision 1 up to recall 0.5, so 40 of the 90 recall points give (1 - 0.1) / 0.9
    assert nb.average_precision(np.array([0.9, 0.8]), np.array([True, True]), 4) == pytest.approx(40 / 90)
    # one label, found after one false box: precision falls linearly from 0 to 0.5 over recall 0..1 -> 0.20 (METRICS.md)
    assert nb.average_precision(np.array([0.9, 0.8]), np.array([False, True]), 1) == pytest.approx(0.2)
    assert nb.average_precision(np.array([0.9, 0.8, 0.7]), np.array([True, True, True]), 3) == pytest.approx(1.0)
    assert nb.average_precision(np.array([0.9]), np.array([False]), 3) == 0.0  # no true positive
    assert nb.average_precision(np.zeros(0), np.zeros(0, dtype=bool), 3) == 0.0
    assert nb.average_precision(np.array([0.9]), np.array([True]), 0) is None  # no labels: n/a


def test_ap_equal_scores_follow_the_tie_order_and_do_not_depend_on_the_input_order():
    s, t = np.array([0.8, 0.8, 0.5]), np.array([True, False, True])
    true_first = nb.average_precision(s, t, 2, ["a", "b", "c"])
    false_first = nb.average_precision(s, t, 2, ["b", "a", "c"])
    assert true_first is not None and false_first is not None and true_first > false_first
    assert true_first == nb.average_precision(s, t, 2)  # without keys: the order given
    perm = np.array([2, 1, 0])
    assert nb.average_precision(s[perm], t[perm], 2, np.array(["a", "b", "c"])[perm]) == true_first


def test_ap_of_a_class_is_hidden_below_twenty_labels_and_map_names_the_shown_classes():
    specs = [{"cls": "Car", "label": True, "box": 0.9 - i * 0.01} for i in range(20)]
    specs += [{"cls": "Ped", "label": True, "box": 0.9 - i * 0.01} for i in range(19)]
    specs += [{"cls": "Bike", "label": False, "box": 0.5}]  # a false box of a class without labels
    per = {d: nb.ap_by_class(make_rows(specs)) for d in (0.5, 1.0, 2.0, 4.0)}
    assert per[2.0]["Car"]["ap"] == pytest.approx(1.0) and per[2.0]["Ped"]["ap"] is None
    s = nb.ap_summary(per)
    assert s["shown_classes"] == ["Car"] and s["hidden_classes"] == ["Bike", "Ped"] and s["map"] == pytest.approx(1.0)
    assert s["false_boxes_without_labels"] == {"Bike": 1}
    assert nb.ap_by_class(make_rows(specs[:19]))["Car"]["ap"] is None  # 19 labels
    assert nb.ap_by_class(make_rows(specs[:20]))["Car"]["ap"] is not None  # 20 labels


def test_ap_uses_pairs_with_label_inside_and_boxes_without_label_inside_only():
    base = [{"label": True, "box": 0.9}] * 20
    rows = make_rows([*base, {"label": True, "box": 0.95, "l_in": OUT, "b_in": IN},       # label outside: not a detection
                      {"label": False, "box": 0.97, "b_in": OUT},                          # false box outside: no
                      {"label": True, "box": 0.96, "l_in": UNK, "b_in": IN},               # unknown: no
                      {"label": False, "box": 0.99, "b_in": IN}])                          # false box inside: counts, first
    a = nb.ap_by_class(rows)["A"]
    assert a["labels"] == 20 and a["false_boxes"] == 1
    top_fp = nb.average_precision(np.array([0.99, *[0.9] * 20]), np.array([False, *[True] * 20]), 20, [f"{i:03d}" for i in range(21)])
    assert a["ap"] == pytest.approx(top_fp)


def test_ap_summary_names_the_distances_it_has():
    rows = make_rows([{"label": True, "box": 0.9}] * 20)
    s = nb.ap_summary({2.0: nb.ap_by_class(rows), 4.0: nb.ap_by_class(rows)})
    assert s["distances"] == ["2", "4"] and s["missing_distances"] == ["0.5", "1"]


# ----------------------------------------------------------------------------------------------------------- errors and why
def test_flipped_share_shows_what_the_median_hides():
    yaw = [2.0] * 27 + [175.0, 178.0]  # 29 trucks, two flipped
    rows = make_rows([{"label": True, "box": 0.9, "yaw": y, "pos": 0.5, "vel": 0.2} for y in yaw] + [{"label": True, "box": 0.9, "yaw": 90.0}])
    e = nb.errors(rows)
    assert e["heading_deg"]["median"] == pytest.approx(2.0)
    assert e["n_flipped"] == 2 and e["flipped_share"] == pytest.approx(2 / 30) and e["sideways_share"] == pytest.approx(1 / 30)
    assert e["position_m"]["median"] == pytest.approx(0.5)
    assert nb.errors(make_rows([{"label": True, "box": None}]))["position_m"]["median"] is None


def test_errors_are_of_hits_of_labels_inside_only():
    rows = make_rows([{"label": True, "box": 0.9, "pos": 1.0}, {"label": True, "box": 0.1, "pos": 9.0},
                      {"label": True, "box": 0.9, "pos": 8.0, "l_in": OUT}, {"label": True, "box": 0.9, "pos": 7.0, "l_in": UNK}])
    assert nb.errors(rows)["hits"] == 1 and nb.errors(rows)["position_m"]["median"] == pytest.approx(1.0)


def test_why_missed_counts_each_miss_once_in_the_order_score_class_position_nothing():
    rows = make_rows([
        {"label": True, "box": 0.1},                                                   # pair under the limit: score
        {"label": True, "box": 0.1, "near_class": True, "near_pos": True},             # still score
        {"label": True, "box": None, "near_class": True, "near_pos": True},            # class before position
        {"label": True, "box": None, "near_pos": True},                                # position
        {"label": True, "box": None},                                                  # nothing
        {"label": True, "box": 0.9},                                                   # found: not a miss
        {"label": True, "box": None, "l_in": OUT, "near_pos": True},                   # outside the selection: not counted
    ])
    w = nb.why_missed(rows)
    assert w == {"missed": 5, "score": 2, "class": 1, "position": 1, "nothing": 1}
    assert w["score"] + w["class"] + w["position"] + w["nothing"] == w["missed"] == nb.count(rows).fn


def test_below_score_boxes_without_label_are_not_misses_and_not_false_boxes():
    c = nb.count(make_rows([{"label": False, "box": 0.1}, {"label": False, "box": 0.29}]))
    assert (c.tp, c.fn, c.fp) == (0, 0, 0)


# ------------------------------------------------------------------------------------------------------ cut, limits, equal FP
def test_cut_removes_boxes_under_it_and_makes_their_pairs_misses():
    rows = make_rows([{"label": True, "box": 0.15}, {"label": False, "box": 0.12}, {"label": False, "box": 0.4}, {"label": True, "box": 0.5}])
    cut = nb.apply_cut(rows, 0.2)
    assert cut.n == 3 and cut.is_box.tolist() == [False, True, True]
    assert np.isnan(cut.score[0]) and cut.prediction_key[0] == ""
    c = nb.count(cut, 0.2)
    assert (c.tp, c.fn, c.fp) == (1, 1, 1)


def test_limit_per_class_is_never_below_the_floor():
    lim = nb.limit_for(np.array(["Car", "Ped", None, "Truck"], dtype=object), 0.3, {"Car": 0.5, "Ped": 0.1}, 0.2)
    assert lim.tolist() == [0.5, 0.2, 0.3, 0.3]


def test_equal_false_boxes_limit():
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    t2, ok2 = nb.equal_false_boxes_limit(s, 2, 0.05)  # just above 0.7 (the third box must go): the two boxes 0.9 and 0.8 stay
    assert ok2 and 0.7 < t2 < 0.7 + 1e-9 and (s >= t2).sum() == 2
    assert nb.equal_false_boxes_limit(s, 0, 0.05)[0] > 0.9
    assert nb.equal_false_boxes_limit(s, 5, 0.05) == (0.05, False)  # B already has few enough at its lowest stored score
    t, ok = nb.equal_false_boxes_limit(np.array([0.8, 0.8, 0.8, 0.5]), 2, 0.05)  # a tie cannot be split
    assert ok and t > 0.8 and (np.array([0.8, 0.8, 0.8, 0.5]) >= t).sum() == 0
    assert nb.equal_false_boxes_limit(np.zeros(0), 0, 0.3) == (0.3, False)


def test_shifted_scores_give_the_same_f1_at_equal_false_boxes():
    # model A and model B find the same objects, B's scores are all 0.2 lower: at one fixed limit B looks worse
    sa = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35])
    lab = np.array([1, 0, 1, 1, 0, 1, 1, 0], dtype=bool)

    def rows_of(s: np.ndarray) -> nb.Rows:
        return make_rows([{"label": bool(t), "box": float(x)} for x, t in zip(s, lab, strict=True)] + [{"label": True, "box": None}] * 2)

    ra, rb = rows_of(sa), rows_of(sa - 0.2)
    fixed = nb.ratios(nb.count(rb, 0.3))["f1"]["value"]
    fp_a = nb.count(ra, 0.3).fp
    t, _ = nb.equal_false_boxes_limit(nb.false_box_scores(rb), fp_a, 0.05)
    equal = nb.ratios(nb.count(rb, t))["f1"]["value"]
    assert nb.ratios(nb.count(ra, 0.3))["f1"]["value"] == pytest.approx(equal)
    assert fixed is not None and equal is not None and fixed < equal


# ------------------------------------------------------------------------------------------------------------ relax, intervals
def test_relax_row_counts_new_hits_by_lane_and_changed_boxes():
    prev = make_rows([{"label": True, "box": 0.9, "pkey": "p-a"}, {"label": True, "box": None}, {"label": True, "box": None}, {"label": True, "box": None}], 0.3)
    now = make_rows([{"label": True, "box": 0.9, "pkey": "p-b", "pos": 1.0, "l_lane": "lane0", "b_lane": "lane0"},     # same label as before, other box
                     {"label": True, "box": 0.8, "pkey": "p-c", "pos": 3.0, "l_lane": "lane0", "b_lane": "lane1"},     # new hit, other lane
                     {"label": True, "box": 0.8, "pkey": "p-d", "pos": 3.0, "l_lane": None, "b_lane": "lane0"},        # new hit, lane unknown
                     {"label": True, "box": None}], 0.3)
    now = now.replace(object_key=prev.object_key)  # the same labels
    row = nb.relax_row(now, prev)
    assert (row["tp"], row["fn"]) == (3, 1)
    assert (row["new_hits"], row["new_hits_other_lane"], row["new_hits_lane_unknown"], row["label_changed_box"]) == (2, 1, 1, 1)
    assert row["position_error_m"] == pytest.approx(3.0)
    assert nb.relax_row(now, None)["new_hits"] is None


def test_interval_needs_twenty_recordings_and_holds_the_value():
    specs = []
    for r in range(25):
        specs += [{"rec": r, "label": True, "box": 0.9}, {"rec": r, "label": True, "box": None if r % 2 else 0.9}]
    rows = make_rows(specs)
    per = nb.per_recording(rows, None, 25)
    out = nb.intervals(per)
    lo, hi = out["interval"]["recall"]
    value = nb.ratios(nb.count(rows))["recall"]["value"]
    assert out["recordings"] == 25 and lo <= value <= hi and lo < hi
    few = nb.intervals(nb.per_recording(rows.take(rows.recording < 5), None, 25))
    assert few["interval"] is None and few["recordings"] == 5 and few["needed"] == 20


def test_paired_interval_is_zero_for_the_same_run_and_flips_its_sign_when_swapped():
    rng = np.random.default_rng(7)
    specs = [{"rec": r, "label": True, "box": float(rng.uniform(0.1, 1.0)) if rng.random() > 0.3 else None} for r in range(30) for _ in range(4)]
    a = nb.per_recording(make_rows(specs), None, 30)
    same = nb.paired_intervals(a, a)["interval"]
    assert all(v == [0.0, 0.0] for k, v in same.items() if v is not None)
    b = nb.per_recording(make_rows(specs, limit=0.6), None, 30)
    ab, ba = nb.paired_intervals(a, b)["interval"], nb.paired_intervals(b, a)["interval"]
    assert ab["recall"][0] == pytest.approx(-ba["recall"][1]) and ab["recall"][1] == pytest.approx(-ba["recall"][0])


# --------------------------------------------------------------------------------------------------- random consistency
def random_rows(seed: int, n: int = 400) -> nb.Rows:
    rng = np.random.default_rng(seed)
    kind = rng.integers(0, 3, n)  # 0 pair, 1 label only, 2 box only
    dist_l = rng.uniform(0, 80, n)
    dist_b = np.clip(dist_l + rng.normal(0, 3, n), 0, None)
    specs = []
    for i in range(n):
        score = float(rng.uniform(0.05, 1.0))
        specs.append({"label": kind[i] != 2, "box": None if kind[i] == 1 else score, "dist": float(dist_l[i] if kind[i] != 2 else dist_b[i]),
                      "rec": int(rng.integers(0, 5)), "pos": float(rng.uniform(0, 2)), "yaw": float(rng.uniform(0, 180))})
    return make_rows(specs)


@pytest.mark.parametrize("seed", range(5))
def test_near_plus_far_is_the_total_also_with_pairs_across_the_edge(seed: int):
    rng = np.random.default_rng(seed)
    n = 400
    rows = random_rows(seed, n)
    ld = rng.uniform(0, 80, n)
    bd = np.where(rows.is_label & rows.is_box, ld + rng.normal(0, 12, n), rng.uniform(0, 80, n))  # pairs cross the 40 m edge often
    near_l, near_b = (ld < 40).astype(np.int8), (bd < 40).astype(np.int8)
    total = nb.count(rows, 0.3)
    parts = []
    for side in (1, 0):
        r = rows.replace(label_in=np.where(rows.is_label, np.where(near_l == side, IN, OUT), OUT).astype(np.int8),
                         box_in=np.where(rows.is_box, np.where(near_b == side, IN, OUT), OUT).astype(np.int8))
        parts.append(nb.count(r, 0.3))
    for k in ("tp", "fn", "fp"):
        assert sum(getattr(p, k) for p in parts) == getattr(total, k), k
    crossing = sum(p.found_box_outside for p in parts)
    assert crossing > 0  # the test does cross the edge


@pytest.mark.parametrize("seed", range(3))
def test_counts_add_up_with_unknown_too(seed: int):
    rows = random_rows(seed)
    rng = np.random.default_rng(seed + 100)
    li = np.where(rows.is_label, rng.integers(-1, 2, rows.n), OUT).astype(np.int8)
    bi = np.where(rows.is_box, rng.integers(-1, 2, rows.n), OUT).astype(np.int8)
    rows = rows.replace(label_in=li, box_in=bi)
    c = nb.count(rows, 0.3)
    labels = rows.is_label
    assert c.tp + c.fn == int((labels & (li == IN)).sum()) and c.hu + c.mu == int((labels & (li == UNK)).sum())
    false_boxes = ~labels & rows.is_box & (rows.score >= 0.3)
    assert c.fp == int((false_boxes & (bi == IN)).sum()) and c.fu == int((false_boxes & (bi == UNK)).sum())
    r = nb.ratios(c)
    for k in ("recall", "precision", "f1"):
        v = r[k]
        if v["value"] is not None:
            assert v["low"] is not None and v["high"] is not None
            assert v["low"] - 1e-12 <= v["value"] <= v["high"] + 1e-12
