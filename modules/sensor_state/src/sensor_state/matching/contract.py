"""Shared contract tests of the matcher port: ``check_matcher(matcher)`` raises AssertionError naming the first rule a
matcher breaks. Any package can import it (no test library needed); ``tests/matcher_contract.py`` runs it under pytest.

The cases hold for every matcher that pairs by centre distance on the ground and may be given a rule with a distance
limit; a matcher that uses another similarity states which cases do not apply by passing ``skip``.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np

from sensor_state.matching.port import Boxes, Matcher, MatchRule, Pairs

CASES = ("empty", "exact", "strict_limit", "highest_score_first", "nearest_free", "classes", "ignore_regions",
         "no_own_filter", "rows", "ties", "input_unchanged", "random_invariants", "deterministic")


def _pairs(m: Matcher, lab: Boxes, pred: Boxes, rule: MatchRule | None = None) -> Pairs:
    return m.match(lab, pred, rule or MatchRule(2.0, True))


def check_matcher(matcher: Matcher, skip: Collection[str] = ()) -> None:
    assert matcher.name and matcher.version, "a matcher has a name and a version"
    for case in CASES:
        if case not in skip:
            globals()[f"_case_{case}"](matcher)


def _case_empty(m: Matcher) -> None:
    some = Boxes.make([1.0], [0.0], score=[0.9])
    none = Boxes.make([], [])
    for lab, pred in ((none, some), (some, none), (none, none)):
        p = _pairs(m, lab, pred)
        assert p.n == 0 and len(p.absorbed) == 0, "no boxes on one side: no pairs"


def _case_exact(m: Matcher) -> None:
    p = _pairs(m, Boxes.make([10.0], [1.0]), Boxes.make([10.0], [1.0], score=[0.5]))
    assert p.as_set() == {(0, 0)} and abs(float(p.distance_m[0])) < 1e-12, "a box on its label is a pair at distance 0"


def _case_strict_limit(m: Matcher) -> None:
    lab = Boxes.make([0.0], [0.0])
    assert _pairs(m, lab, Boxes.make([2.0], [0.0], score=[0.5])).n == 0, "distance equal to the limit is no pair (strict <)"
    assert _pairs(m, lab, Boxes.make([1.999], [0.0], score=[0.5])).n == 1, "just inside the limit is a pair"


def _case_highest_score_first(m: Matcher) -> None:
    lab = Boxes.make([0.0], [0.0])
    pred = Boxes.make([0.5, 0.1], [0.0, 0.0], score=[0.9, 0.5])  # the nearer one has the lower score
    assert _pairs(m, lab, pred).as_set() == {(0, 0)}, "the highest score takes the label, even when another is nearer"


def _case_nearest_free(m: Matcher) -> None:
    lab = Boxes.make([0.0, 1.0], [0.0, 0.0])
    pred = Boxes.make([0.1, 0.4], [0.0, 0.0], score=[0.9, 0.8])
    assert _pairs(m, lab, pred).as_set() == {(0, 0), (1, 1)}, "the second prediction takes the nearest label that is still free"


def _case_classes(m: Matcher) -> None:
    lab = Boxes.make([0.0], [0.0], class_id=[1])
    pred = Boxes.make([0.1], [0.0], class_id=[2], score=[0.9])
    assert _pairs(m, lab, pred, MatchRule(2.0, True)).n == 0, "different classes do not pair when the rule says same class"
    assert _pairs(m, lab, pred, MatchRule(2.0, False)).n == 1, "different classes pair when the rule does not ask for it"
    two = Boxes.make([0.0, 0.5], [0.0, 0.0], class_id=[1, 2])
    p = _pairs(m, two, Boxes.make([0.2], [0.0], class_id=[2], score=[0.9]))
    assert p.as_set() == {(1, 0)}, "per class: the nearer label of another class does not take part"


def _case_ignore_regions(m: Matcher) -> None:
    lab = Boxes.make([0.0], [0.0], ignore=[True])
    p = _pairs(m, lab, Boxes.make([0.1], [0.0], score=[0.9]))
    assert p.n == 0, "an ignore region is never a label of a pair"
    assert set(p.absorbed.tolist()) <= {0}, "absorbed rows are rows of the predictions"


def _case_no_own_filter(m: Matcher) -> None:
    far = Boxes.make([500.0], [0.0])
    assert _pairs(m, far, Boxes.make([500.5], [0.0], score=[1e-9])).n == 1, "no filtering by range or score of its own"


def _case_rows(m: Matcher) -> None:
    lab = Boxes.make([0.0, 5.0], [0.0, 0.0], row=[7, 3])
    pred = Boxes.make([5.1, 0.1], [0.0, 0.0], score=[0.9, 0.8], row=[11, 4])
    assert _pairs(m, lab, pred).as_set() == {(3, 11), (7, 4)}, "answers are row numbers of the input, not positions"


def _case_ties(m: Matcher) -> None:
    lab = Boxes.make([0.0], [0.0])
    pred = Boxes.make([1.0, -1.0], [0.0, 0.0], score=[0.7, 0.7], row=[0, 1])
    assert _pairs(m, lab, pred).as_set() == {(0, 1)}, "equal scores: the smaller x goes first (documented tie rule)"
    lab = Boxes.make([1.0], [0.0])
    pred = Boxes.make([1.0, 1.0], [1.5, -1.5], score=[0.7, 0.7], row=[0, 1])
    assert _pairs(m, lab, pred).as_set() == {(0, 1)}, "equal scores and x: the smaller y goes first"
    labs = Boxes.make([1.0, -1.0], [0.0, 0.0], row=[5, 2])
    p = _pairs(m, labs, Boxes.make([0.0], [0.0], score=[0.9]))
    assert p.as_set() == {(2, 0)}, "equal distances: the label with the smaller row"


def _case_input_unchanged(m: Matcher) -> None:
    rng = np.random.default_rng(1)
    lab = Boxes.make(rng.uniform(0, 20, 8), rng.uniform(-5, 5, 8))
    pred = Boxes.make(rng.uniform(0, 20, 12), rng.uniform(-5, 5, 12), score=rng.uniform(0, 1, 12))
    before = [getattr(b, n).copy() for b in (lab, pred) for n in ("x_m", "y_m", "score", "row", "ignore", "class_id")]
    _pairs(m, lab, pred)
    after = [getattr(b, n) for b in (lab, pred) for n in ("x_m", "y_m", "score", "row", "ignore", "class_id")]
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(before, after, strict=True)), "the input is not changed"


def _case_random_invariants(m: Matcher) -> None:
    rng = np.random.default_rng(2)
    for _ in range(200):
        nl, npred = int(rng.integers(0, 12)), int(rng.integers(0, 30))
        lab = Boxes.make(rng.uniform(0, 30, nl), rng.uniform(-6, 6, nl), class_id=rng.integers(0, 3, nl))
        pred = Boxes.make(rng.uniform(0, 30, npred), rng.uniform(-6, 6, npred), class_id=rng.integers(0, 3, npred),
                          score=rng.uniform(0, 1, npred))
        rule = MatchRule(float(rng.choice([1.0, 2.0, 4.0])), bool(rng.integers(0, 2)))
        p = _pairs(m, lab, pred, rule)
        assert len(set(p.label_row.tolist())) == p.n and len(set(p.prediction_row.tolist())) == p.n, "a box is in one pair at most"
        for li, pi, d in zip(p.label_row.tolist(), p.prediction_row.tolist(), p.distance_m.tolist(), strict=True):
            real = float(np.hypot(lab.x_m[li] - pred.x_m[pi], lab.y_m[li] - pred.y_m[pi]))
            assert abs(real - d) < 1e-9 and d < rule.distance_m, "the distance of a pair is its centre distance, inside the limit"
            assert not rule.same_class or lab.class_id[li] == pred.class_id[pi], "same class when the rule says so"


def _case_deterministic(m: Matcher) -> None:
    rng = np.random.default_rng(3)
    lab = Boxes.make(rng.uniform(0, 20, 6), rng.uniform(-3, 3, 6))
    pred = Boxes.make(rng.uniform(0, 20, 15), rng.uniform(-3, 3, 15), score=np.round(rng.uniform(0, 1, 15), 1))
    a, b = _pairs(m, lab, pred), _pairs(m, lab, pred)
    assert a.as_set() == b.as_set() and np.array_equal(a.distance_m, b.distance_m), "the same input gives the same pairs"
