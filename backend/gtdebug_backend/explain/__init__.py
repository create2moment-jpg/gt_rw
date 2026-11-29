"""Explainable sparse detection: FP backtrace and head internals (docs/architecture/EXPLAIN_DESIGN.md section 3).

Modules: common (frame access, capability flags), funnel, matching, contrib, dn, factors, findings, trace, internals.
Served by ext/explain.py under /api/x/explain/.
"""
from .trace import build_trace, pick_detection  # noqa: F401
