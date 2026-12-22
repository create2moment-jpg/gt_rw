"""Matcher port, greedy_center_bev, rules and the result and error rules of the core, with values calculated by hand."""

from __future__ import annotations

import numpy as np
import pytest

from sensor_state.matching import classify
from sensor_state.matching.contract import check_matcher
from sensor_state.matching.greedy_center_bev import GreedyCenterBev
from sensor_state.matching.port import Boxes, MatchRule, tie_order
from sensor_state.matching.rules import RuleError, default_rules, parse_rules, rules_fingerprint

M = GreedyCenterBev()


def test_the_built_in_matcher_passes_the_whole_contract():
    check_matcher(M)


def test_by_hand_two_labels_three_predictions():
    # labels A (0,0), B (3,0); predictions p0 score .9 at (1.0,0), p1 .8 at (1.2,0), p2 .7 at (3.5,0)
    # p0 takes A (1.0 < 2); p1: A is taken, B is 1.8 away (< 2) -> B; p2: nothing free -> false
    lab = Boxes.make([0.0, 3.0], [0.0, 0.0])
    pred = Boxes.make([1.0, 1.2, 3.5], [0.0, 0.0, 0.0], score=[0.9, 0.8, 0.7])
    p = M.match(lab, pred, MatchRule(2.0, True))
    assert p.as_set() == {(0, 0), (1, 1)}
    assert dict(zip(p.prediction_row.tolist(), p.distance_m.tolist(), strict=True)) == {0: pytest.approx(1.0), 1: pytest.approx(1.8)}


def test_tie_order_is_score_then_x_then_y_then_row():
    pred = Boxes.make([5.0, 1.0, 1.0, 9.0], [0.0, 2.0, -2.0, 0.0], score=[0.5, 0.5, 0.5, 0.9], row=[3, 2, 1, 0])
    assert pred.row[tie_order(pred)].tolist() == [0, 1, 2, 3]


def test_nan_distance_never_pairs():
    lab = Boxes.make([np.nan], [0.0])
    assert M.match(lab, Boxes.make([0.0], [0.0], score=[0.9]), MatchRule()).n == 0


def test_rules_parse_check_and_fingerprint():
    rules = default_rules()
    assert set(rules) == {"strict", "low_score", "near05m", "near1m", "far4m", "any_class"}
    assert rules["strict"].limit(0.05, "PassengerCar") == 0.3 and rules["low_score"].limit(0.05, None) == 0.05
    assert rules["strict"].limit(0.5, None) == 0.5, "a limit below what the run stored cannot be met: the run's minimum"
    assert rules["strict"].pairing_key() == (rules["any_class"].pairing_key()[0], 2.0, True)
    again = rules_fingerprint(parse_rules("[rule.a]\ndistance_m = 3\n"))
    assert again == rules_fingerprint(parse_rules("[rule.a]\ndistance_m = 3.0\n")) != rules_fingerprint(default_rules())
    per_class = parse_rules('[rule.r]\nscore_min = 0.2\n[rule.r.score_min_by_class]\nPedestrian = 0.5\n')["r"]
    assert per_class.limit(0.05, "Pedestrian") == 0.5 and per_class.limit(0.05, "PassengerCar") == 0.2
    for text in ("[rule", "x = 1", "[rule.a]\ndistance_m = 0", "[rule.a]\nscore_min = 2", "[rule.a]\ncolour = 1"):
        with pytest.raises(RuleError):
            parse_rules(text)


def test_results_of_labels_and_predictions_by_hand():
    # 4 labels; label 3 is outside the supported range. Predictions: 0 (score .9) pairs label 0, 1 (.2) pairs label 1,
    # 2 (.8) is alone, 3 (.1) is alone, 4 is outside the range. Limit 0.3.
    score = np.array([0.9, 0.2, 0.8, 0.1, 0.7])
    limit = np.full(5, 0.3)
    code, partner = classify.classify_labels(4, np.array([True, True, True, False]), np.array([0, 1]), np.array([0, 1]), score, limit)
    assert [classify.RESULT_NAMES[c] for c in code] == ["hit", "below_score", "miss", "not_supported"]
    assert partner.tolist() == [0, 1, -1, -1]
    pcode = classify.classify_predictions(5, np.array([True, True, True, True, False]), np.array([0, 1]), np.array([], dtype=int),
                                          score, limit)
    assert [classify.RESULT_NAMES[c] for c in pcode] == ["paired", "paired", "false", "below_score", "not_supported"]
    absorbed = classify.classify_predictions(3, np.ones(3, bool), np.array([], dtype=int), np.array([0, 2]),
                                             np.array([0.9, 0.9, 0.1]), np.full(3, 0.3))
    assert [classify.RESULT_NAMES[c] for c in absorbed] == ["ignored", "false", "below_score"]


def test_errors_have_a_sign():
    lab = {"x": np.array([10.0, 10.0, 10.0]), "y": np.array([0.0, 0.0, 0.0]), "length": np.array([4.0, 4.0, 4.0]),
           "yaw_deg": np.array([170.0, 0.0, 10.0]), "vx": np.array([10.0, np.nan, 0.0]), "vy": np.array([0.0, 0.0, 0.0])}
    prd = {"x": np.array([11.0, 9.0, 10.0]), "y": np.array([0.5, 0.0, 0.0]), "length": np.array([4.5, 4.0, 3.0]),
           "yaw_deg": np.array([-170.0, 180.0, 20.0]), "vx": np.array([-10.0, 5.0, 0.0]), "vy": np.array([0.0, 0.0, 0.0])}
    e = classify.pair_errors(lab, prd)
    assert e["vx_error_m_s"][0] == -20.0 and e["speed_error_m_s"][0] == 0.0  # label +10, prediction -10
    assert e["yaw_error_deg"].tolist() == [20.0, -180.0, 10.0]  # 170 -> -170 is +20; 0 -> 180 is -180 (range [-180, 180))
    assert e["x_error_m"].tolist() == [1.0, -1.0, 0.0] and e["length_error_m"].tolist() == [0.5, 0.0, -1.0]
    assert np.isnan(e["vx_error_m_s"][1]) and np.isnan(e["speed_error_m_s"][1]), "an unknown side makes the error unknown"
