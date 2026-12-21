"""The explain fixture runs shared by test_explain.py (not exported: it reads knowledge/ and docs/) and by the tests that
only need the runs (test_explain_population.py, test_evidence_stores.py)."""
from helpers import fixture_runs

_runs: dict = {}


X_ARGS = dict(seed=21, variant="b", n_seq=2, n_frames=16, images=False, quiet=True, profile="explain", sensors=True,
              explain=True)
X_NOGT_ARGS = dict(seed=22, variant="b", n_seq=1, n_frames=12, images=False, quiet=True, profile="explain", no_gt=True,
                   explain=True)


def explain_runs() -> dict:
    """runs/x (explain profile, sensors, GT; seed of synthetic_explain), runs/x_nogt (explain, no GT); shared fixture
    cache (READ-ONLY)."""
    if not _runs:
        _runs["runs_dir"] = fixture_runs({"x": X_ARGS, "x_nogt": X_NOGT_ARGS})
    return _runs
