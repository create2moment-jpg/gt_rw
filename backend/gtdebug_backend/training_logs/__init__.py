"""Training-log parsing and loss-balancing analyses (stdlib only).

    from gtdebug_backend.training_logs import load_log, discover_logs, analyze

- ``parser``    Lightning CSV (``metrics.csv``, also several ``version_N``), generic CSV and JSONL ->
                one per-step table plus a classification of every column (sub-losses, log-sigmas, LR,
                grad norm, NaN counters).
- the UW constants per sub-loss (type constant c, task weight, normalised post-UW weight) come from the
                integration plugin (``[provides.data] training_profiles``, ``integ_ref/training_profiles.py``).
- ``analysis``  effective weights, contribution shares, equilibrium check, correlations, spikes /
                plateaus / divergence, clipping, LR schedule vs epoch length (F-04), alerts.

Design and derivations: ``docs/research/loss_balancing_study.md``.
"""
from .analysis import analyze  # noqa: F401
from .parser import TrainingLog, discover_logs, load_log  # noqa: F401
