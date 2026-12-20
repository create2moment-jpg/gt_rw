"""Reference-point distribution: where do the queries sit in the ego frame, per slot group, per sequence and over the run?

Self-contained feature package. One-way dependencies: ``ext/refpoints.py`` -> this package -> ``jobs.core`` / ``jobs.kinds``
(the background job and the run signature), ``profile`` (the slot-kind codes), ``resources.persist`` (the content key),
``guard`` (cancel checkpoints), ``store`` (errors), ``settings.registry``. Nothing outside ``ext/refpoints.py`` (and the settings /
extension registries) imports it. numpy is used in ``aggregate`` only, which the job imports lazily (when a frame is aggregated or a document is merged). tests/backend/test_refpoints_isolation.py
enforces all of this.

Modules: ``settings`` (declarations), ``aggregate`` (the pure numpy aggregation of one frame / chunk and the merge),
``job`` (the background job over a run, the cheap status check, the document slicing of the route).
"""
from __future__ import annotations

NAME = "refpoints"
