"""What the reference integration (``integrations/gtwb_integ_ref``) declares through its ``source_kinds`` data module.

The product tests (tests/backend) use a neutral stand-in (``helpers.standin_source_kinds``); the real names are pinned here
so a rename in the integration fails in this suite, which is not part of the product export.
"""
from __future__ import annotations

import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for p in (WS / "backend", WS / "integrations"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
sys.dont_write_bytecode = True

from gtdebug_backend.plugins.source_props import source_props  # noqa: E402
from gtdebug_backend.resources import sources as S  # noqa: E402


def test_the_integration_declares_the_source_properties_the_core_reads():
    props = source_props()
    assert props.sensor_timing_key == "loomy"
    assert props.regenerable_kinds == frozenset({"loomy_direct"})
    assert props.preprocessed_ego_kind == "loomy"


def test_the_integration_adds_its_runtime_source_kind():
    """Moved from tests/backend/test_resources.py::test_illegal_paths_and_remote_stub (the 'model environment' hint)."""
    assert "model environment" in " ".join(S.make_source("l", {"kind": "loomy_runtime"}).needs())
