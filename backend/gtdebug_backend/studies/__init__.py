"""Studies engine (no AI): a registry of deterministic analyses over workbench runs.

    from gtdebug_backend.studies import catalogue, run_studies, REGISTRY

Hand-written studies live in s_*.py (one module per category group); parametrised templates (metric x dimension x
filter breakdowns, layer quantities, sampling map groups, comparison breakdowns) are generated from tables in
breakdown.py, s_layers.py and s_sampling.py. Every study declares `requires`; unsupported data gives
status "skipped" with a reason. See features/insights_and_ai.md.
"""
from __future__ import annotations

from . import s_attention, s_compare_data, s_errors, s_layers, s_queries, s_sampling, s_scores, s_sensors, s_temporal  # noqa: F401
from .breakdown import register_breakdowns, register_compare_breakdowns
from .context import RunContext
from .core import CATEGORIES, CATEGORY_IDS, LEVELS, REGISTRY, REQUIREMENTS, SEVERITIES, Skip, Study, finding, rank_findings
from .runner import REGISTRY_VERSION, ResultCache, applicability, catalogue, content_key, run_one, run_studies, select

TEMPLATE_COUNTS = {
    "breakdown": register_breakdowns(),
    "compare_breakdown": register_compare_breakdowns(),
    "layer": s_layers.register_layer_templates(),
    "sampling": s_sampling.register_sampling_templates(),
}

__all__ = ["CATEGORIES", "CATEGORY_IDS", "LEVELS", "REGISTRY", "REGISTRY_VERSION", "REQUIREMENTS", "SEVERITIES",
           "ResultCache", "RunContext", "Skip", "Study", "TEMPLATE_COUNTS", "applicability", "catalogue",
           "content_key", "finding", "rank_findings", "run_one", "run_studies", "select"]
