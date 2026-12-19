"""Radar attribute analysis (W40, MI-T-03): which radar fields separate water spray and vegetation from real objects?

Self-contained feature package. One-way dependencies: ``ext/radar_attrs.py`` -> this package -> ``sensors/*``,
``analysis``, ``matching``, ``jobs.core``, ``studies.stats``, ``resources.persist``, ``parallel``, ``guard``. Nothing outside
``ext/radar_attrs.py`` imports it, it imports no ``aeb`` module (an AEB selection arrives as a plain item list), and numpy is
loaded only by the compute modules (``features``, ``separability``, ``job``): importing the package or its ``settings`` costs
nothing. tests/backend/test_radar_attrs_isolation.py enforces all of this.

Modules: ``settings`` (declarations), ``groups`` (TP / FP / FN / background labelling), ``features`` (per-box and per-point
rows of one sequence), ``separability`` (AUROC / KS per attribute and range bin, bootstrap), ``presets`` (provisional
vegetation / spray hypotheses), ``job`` (the background job over a run), ``track`` (time series of one track).
Everything here describes what the radar fields look like; nothing is a classifier (hypotheses are labelled as such).
"""
from __future__ import annotations

NAME = "radar_attrs"
