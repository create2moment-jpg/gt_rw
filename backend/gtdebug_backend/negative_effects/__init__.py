"""Negative-effect report (MI-T-06, W37 item 6): does a variant B hurt anything that baseline A got right?

Self-contained feature package. One-way dependencies: ``ext/negative_effects.py`` -> this package -> ``analysis`` (the TP / FP /
FN matching the rest of the workbench uses), ``store``, ``fov``, ``jobs.core``, ``resources.persist``, ``guard``, ``stages``,
``settings.registry``. Nothing outside ``ext/negative_effects.py`` (and the settings / extension registries) imports it, and
numpy is loaded only when a report is merged. tests/backend/test_negative_effects_isolation.py enforces all of this.

Modules: ``settings`` (declarations), ``scan`` (one sequence of two runs: per-cell GT counts, new misses / hits, first
detection per GT track, false positives), ``stats`` (paired sequence bootstrap), ``report`` (merge into the document and the
verdict), ``job`` (the background job over two runs, the comparability checks).
"""
from __future__ import annotations

NAME = "negative_effects"
