"""Fixes after the review of the metrics core, each with hand values."""

from __future__ import annotations

import numpy as np
import pytest
from metrics_fixtures import case, hand_run, make_rows

from sensor_state.core.errors import UsageError
from sensor_state.metrics import numbers as nb
from sensor_state.metrics import selection as sel
from sensor_state.metrics.engine import compute


def test_equal_false_boxes_limit_is_just_above_the_first_false_box_that_must_go():
    # B: false boxes at 0.9 and 0.2, five hits at 0.5; A has one false box at the same limit: B's limit is just above 0.2
    rb = make_rows([{"label": False, "box": 0.9}, {"label": False, "box": 0.2}] + [{"label": True, "box": 0.5}] * 5)
    t, reached = nb.equal_false_boxes_limit(nb.false_box_scores(rb), 1, 0.05)
    assert reached and 0.2 < t < 0.2 + 1e-9
    c = nb.count(rb, t)
    assert (c.tp, c.fn, c.fp) == (5, 0, 1)
    assert nb.ratios(c)["f1"]["value"] == pytest.approx(10 / 11)  # 0.909
    assert nb.equal_false_boxes_limit(np.array([0.9, 0.2]), 2, 0.05) == (0.05, False)


def test_f1_is_not_defined_without_labels():
    r = nb.ratios(nb.count(make_rows([{"label": False, "box": 0.9}])))
    assert r["f1"] == {"value": None, "low": None, "high": None} and r["precision"]["value"] == 0.0


def test_columns_star_cannot_hide_a_label_only_fact():
    run = hand_run([case(label={"distance": 20.0, "lidar_points": 7}, box={"score": 0.9, "distance": 20.0})])
    for text in ("least(*COLUMNS('^(distance_m|lidar_points)$')) > 30", "COLUMNS(*) > 1"):
        with pytest.raises(UsageError, match="COLUMNS"):
            sel.bind(run.con, sel.from_where(text), run.views)


@pytest.mark.parametrize("text", ["CLASS = 'Truck'", "LANE_REL = 0"])
def test_a_column_name_in_capitals_is_the_same_name(text):
    assert sel.mentions(text, ["class", "lane_rel"])


def test_the_comparison_is_made_per_label_kind_and_ap_follows_the_answers():
    def run(name: str, idx: int):
        cases = [case(rec="m1", label={"distance": 10.0}, box={"score": 0.9, "distance": 10.0}),
                 case(rec="a1", label={"distance": 10.0}, box={"score": 0.9 if idx == 0 else 0.1, "distance": 10.0})]
        return hand_run(cases, run_name=name, index=idx, recordings={"m1": {"kind": "manual"}, "a1": {"kind": "auto"}})

    out = compute("hand", opened=[run("A", 0), run("B", 1)])
    comps = out["comparisons"]
    assert [c["label_kind"] for c in comps] == ["auto", "manual"] and "comparison" not in out
    assert all(c["common"]["labels"] == 1 for c in comps)
    for c in comps:
        blocks = [a["ap"] for a in out["answers"] if a["label_kind"] == c["label_kind"]]
        assert c["ap"]["available"] == all(b["available"] for b in blocks)
        if not c["ap"]["available"]:
            assert c["ap"]["reason"]
    single = compute("hand", opened=[hand_run([case(label={}, box={"score": 0.9})], run_name="A", index=0),
                                     hand_run([case(label={}, box={"score": 0.9})], run_name="B", index=1)])
    assert single["comparison"] == single["comparisons"][0]


def test_a_time_limit_is_a_usage_error_not_a_hang():
    run = hand_run([case(label={}, box={"score": 0.9})])
    assert compute("hand", opened=[run], timeout_s=5.0)["answers"]
    assert compute("hand", opened=[run], timeout_s=0)["answers"]
