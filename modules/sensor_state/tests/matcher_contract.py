"""Shared contract tests of the matcher port, under pytest. A matcher package imports ``check_matcher`` from
``sensor_state.matching.contract`` and calls it in its own test; this file runs it for the matchers of this package."""

from __future__ import annotations

import pytest

from sensor_state.matching.contract import CASES, check_matcher
from sensor_state.matching.greedy_center_bev import MATCHER


@pytest.mark.parametrize("case", CASES)
def test_greedy_center_bev_passes_each_contract_case(case):
    check_matcher(MATCHER, skip=[c for c in CASES if c != case])
