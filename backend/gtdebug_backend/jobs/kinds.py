"""Job kinds of the sequence-wide results (W32 item 3), by contribution (P1.4).

The kernel keeps the generic helpers (``jobs.core``: ``Spec``, ``Unit``, ``chunk_frames``, ``frame_units``,
``run_signature``); every domain kind lives next to its package and lists itself in a ``JOB_KINDS`` list:

    det3d_jobs.py  summary, tracks, signatures, fp_clusters, studies
    aeb/job.py     aeb, aeb_screen

``jobs/registry.py`` collects them from its static provider list. This module is the compatibility surface of the old
single file: the helpers are re-exported and the kind classes (``SummarySpec``, ``AebSpec`` ...) resolve through the
registry on first access. New code imports from the owning module. There are no kernel kinds yet (:data:`JOB_KINDS`).
"""
from __future__ import annotations

from typing import Any

from .core import CHUNK_FRAMES, RUN_SIG_TTL_S, Spec, chunk_frames, frame_units, run_signature

JOB_KINDS: list[type[Spec]] = []

__all__ = ["CHUNK_FRAMES", "JOB_KINDS", "RUN_SIG_TTL_S", "chunk_frames", "frame_units", "run_signature"]


def __getattr__(name: str) -> Any:
    """``kinds.SummarySpec``, ``kinds.P_AEB`` ...: the name as defined by a provider module (loaded on first use)."""
    if name.startswith("_"):
        raise AttributeError(name)
    from . import registry
    for mod in registry.provider_modules():
        if hasattr(mod, name):
            return getattr(mod, name)
    broken = registry.errors()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}"
                         + (f" (job kind providers not loaded: {broken})" if broken else ""))
