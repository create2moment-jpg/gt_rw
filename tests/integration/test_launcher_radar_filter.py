"""The launcher's radar point filter parameter (the reference integration's launch catalog) accepts and canonicalises rules.

Moved from tests/backend/test_radar_point_filter.py (it reads ``gtwb_integ_ref.launch_commands``; the product export has no
integrations/ folder); unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[2]
for p in (WS / "backend", WS / "integrations"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
sys.dont_write_bytecode = True


def test_launcher_check_returns_the_canonical_rules_and_refuses_bad_ones(tmp_path):
    from gtdebug_backend import launcher as L
    from gtdebug_backend.store import BadRequest
    from gtwb_integ_ref import launch_commands as LC

    p = next(x for c in LC.CATALOG for x in c.params if x.name == "EVAL_RADAR_FILTER")
    lc = L.Launcher.__new__(L.Launcher)
    assert lc.check_value(p, " static_weak ") == "is_static == 1 & rcs < -15"
    assert lc.check_value(p, "") == ""
    with pytest.raises(BadRequest, match="unknown field"):
        lc.check_value(p, "rsc < 1")
