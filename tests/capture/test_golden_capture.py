"""Golden tests: the real capture CLI end to end with the stand-in model (see golden_capture.py).

Goldens (tests/capture/golden/*.json) hold the normalised boundary trace of each scenario, no float bundles. On a
purposeful change of the traces regenerate them:  python tests/capture/golden_capture.py --update-goldens
and review the diff of tests/capture/golden/.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden_capture as G  # noqa: E402

WS = G.WS
REGEN = "python tests/capture/golden_capture.py --update-goldens"


def _bundle_diff():
    spec = importlib.util.spec_from_file_location("bundle_diff_golden", WS / "tools" / "dev" / "bundle_diff.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runs():
    """Every scenario once, side by side; a second run of one scenario; one with a perturbed score."""
    base = WS / "artifacts" / "golden_test" / uuid.uuid4().hex[:8]
    first = G.run_many([s.name for s in G.SCENARIOS], base / "a", workers=6)
    again = G.run_scenario(G.BY_NAME["loomy_b1_full"], base / "b")
    sc = dataclasses.replace(G.BY_NAME["loomy_b1_full"], env={"GTDEBUG_FAKE_PERTURB": "1"})
    perturbed = G.run_scenario(sc, base / "c")
    yield {"first": first, "again": again, "perturbed": perturbed}
    shutil.rmtree(base, ignore_errors=True)


@pytest.mark.parametrize("name", [s.name for s in G.SCENARIOS])
def test_trace_matches_golden(runs, name):
    gold = G.golden_path(name)
    assert gold.is_file(), f"no golden for {name}: {REGEN}"
    got = json.loads((runs["first"][name] / "result.json").read_text(encoding="utf-8"))
    want = json.loads(gold.read_text(encoding="utf-8"))
    assert got == want, f"trace of {name} differs from {gold.name} (regenerate on purpose: {REGEN})"


def test_expected_exits(runs):
    codes = {
        n: json.loads((d / "result.json").read_text(encoding="utf-8"))["exit"]["code"] for n, d in runs["first"].items()
    }
    assert codes["ctrl_c"] == "interrupted"
    assert codes["radar_filter_error"] == 1
    assert all(c == 0 for n, c in codes.items() if n not in ("ctrl_c", "radar_filter_error")), codes


def test_two_runs_identical(runs):
    diffs = _bundle_diff().diff_bundles(runs["first"]["loomy_b1_full"] / "bundle", runs["again"] / "bundle")
    assert diffs == []


def test_changed_score_is_detected(runs):
    diffs = _bundle_diff().diff_bundles(runs["first"]["loomy_b1_full"] / "bundle", runs["perturbed"] / "bundle")
    assert diffs, "bundle_diff did not see the perturbed score"
