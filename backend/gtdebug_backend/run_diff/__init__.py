"""Where do these two runs differ most? Ranks the shared frames of two runs by how much their detections differ, without ground truth.

Self-contained feature package (setting ``run_diff.enabled``, default off). ``ext/run_diff.py`` -> this package -> ``matching`` (the
workbench's greedy centre-distance matcher, reused with run A's detections in the role of the "ground truth"), ``analysis``
(thresholds), ``jobs.core``, ``resources.persist``, ``guard``, ``stages``, ``settings.registry``.

Modules: ``settings`` (the declaration), ``diff`` (one frame, pure), ``job`` (the background job: one unit per common sequence, the merge).
It shows how much the two runs differ, never which one is better.
"""
from __future__ import annotations

NAME = "run_diff"
