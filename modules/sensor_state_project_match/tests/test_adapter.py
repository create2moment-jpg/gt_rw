"""The adapter against the shared matcher contract. With a stand-in function (the rule of the project's function written out
here) it always runs; with the project's real function it runs only where that function can be loaded."""

from __future__ import annotations

import numpy as np
import pytest
from sensor_state.matching.contract import check_matcher

from sensor_state_project_match import ENV, MATCHER, PLUGIN_API, ProjectDetectionMetric, Unavailable


def stand_in(distances, sortind, pred_scores, pred_box_ids, gt_box_ids, dist_threshold):
    """The documented rule of the project's function: greedy, nearest free label, strict limit."""
    taken, pred_ids, gt_ids, conf = [], [], [], []
    for ind in sortind:
        best, best_d = -1, np.inf
        for g in range(distances.shape[0]):
            if g not in taken and distances[g, ind] < best_d:
                best, best_d = g, distances[g, ind]
        if best != -1 and best_d < dist_threshold:
            taken.append(best)
            pred_ids.append(pred_box_ids[ind])
            gt_ids.append(gt_box_ids[best])
            conf.append(pred_scores[ind])
    return [], [], pred_ids, gt_ids, conf


def test_the_adapter_with_a_stand_in_function_meets_the_contract():
    check_matcher(ProjectDetectionMetric(stand_in))


def test_it_is_off_without_the_function(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    m = ProjectDetectionMetric()
    assert "set " + ENV in (m.available() or "")
    with pytest.raises(Unavailable):
        from sensor_state.matching.port import Boxes, MatchRule

        m.match(Boxes.make([1.0], [0.0], score=[0.9]), Boxes.make([1.0], [0.0], score=[0.9]), MatchRule())
    monkeypatch.setenv(ENV, "no such thing")
    assert "must look like" in (m.available() or "")
    monkeypatch.setenv(ENV, "a_module_that_does_not_exist:f")
    assert "cannot be loaded" in (ProjectDetectionMetric().available() or "")
    assert PLUGIN_API == (1, 1)


def test_the_project_function_itself_meets_the_contract():
    reason = MATCHER.available()
    if reason is not None:
        pytest.skip(f"the project's function is not available here: {reason}")
    check_matcher(MATCHER)
