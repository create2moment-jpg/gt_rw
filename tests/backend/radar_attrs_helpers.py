"""Fixture runs of the radar attribute tests: procedural runs with planted vegetation / spray false positives and a debug tensor
(tools/synth/radar_attrs_synth.py). Shared fixture cache, READ-ONLY; ``private_copy`` before changing one."""
from __future__ import annotations

import os

import helpers
from helpers import fixture_runs

TAG = "radar_attrs_v2"


def _build(data: str) -> None:
    import radar_attrs_synth as RS
    RS.generate(os.path.join(data, "ra"), seed=1, n_seq=6, n_frames=40)
    RS.generate(os.path.join(data, "ra_nodebug"), seed=1, n_seq=6, n_frames=40, debug=False)
    RS.generate(os.path.join(data, "ra_nogt"), seed=1, n_seq=6, n_frames=40, gt=False)
    RS.generate(os.path.join(data, "ra_two"), seed=2, n_seq=2, n_frames=40)


def radar_runs() -> str:
    """runs dir with ra (6 sequences, debug), ra_nodebug, ra_nogt, ra_two (2 sequences)."""
    return fixture_runs({}, extra=_build, tag=TAG)


def planted(run) -> dict:
    return run.manifest["synthetic"]["radar_attrs"]


WS = helpers.WS
