"""Input quality of an AEB run: where the data comes from and how good the timing / ego inputs are. Python stdlib only.

The surrogate's TTC staging and persistence need regular, reasonably dense frames and an absolute ego speed. A raw-recording
(scene / sequence runner) capture at 15 Hz has both; a Loomy run is preprocessed (relative ego, possibly subsampled, e.g. 2 Hz).
So a sequence whose median frame spacing exceeds ``COARSE_DT_S`` is flagged "coarse (timing approximate)", and the report
keeps it out of the headline false-activations-per-hour (it is counted in a separate row) unless ``include_coarse`` is set.
"""
from __future__ import annotations

import itertools
import statistics
from collections.abc import Iterable, Mapping
from typing import Any

COARSE_DT_S = 0.25                  # median frame spacing above this: TTC staging and persistence are approximate
COARSE_WARNING = "coarse frame rate: TTC staging and persistence are approximate"


def median_dt(t: list[float]) -> float:
    """Median spacing (s) of strictly increasing times; 0.0 for fewer than two frames."""
    return statistics.median(b - a for a, b in itertools.pairwise(t)) if len(t) > 1 else 0.0


def is_coarse(dt_s: float | None) -> bool:
    return dt_s is not None and dt_s > COARSE_DT_S


def data_source(manifest: Mapping[str, Any]) -> str:
    """``scene`` for a capture of a raw recording (the manifest carries its scene provenance), else ``loomy``."""
    src = manifest.get("source")
    return "scene" if isinstance(src, Mapping) and isinstance(src.get("data"), Mapping) else "loomy"


def run_quality(manifest: Mapping[str, Any], rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The few input-quality fields of one run from its sequence rows (``ego_sources``, ``median_dt_s``, ``has_radar``, ``coarse``)."""
    rows = list(rows)
    ds = data_source(manifest)
    ego: dict[str, int] = {}
    for r in rows:
        for k, n in (r.get("ego_sources") or {}).items():
            ego[k] = ego.get(k, 0) + int(n)
    dts = [float(r["median_dt_s"]) for r in rows if r.get("median_dt_s")]
    n_coarse = sum(1 for r in rows if r.get("coarse"))
    warn: list[str] = []
    if n_coarse:
        warn.append(f"{n_coarse} of {len(rows)} sequence(s) have a median frame spacing > {COARSE_DT_S:g} s ({COARSE_WARNING}); "
                    "they are reported separately and not in the headline false-activation rate")
    if ds == "loomy" and ego and not ego.get("ego_motion"):
        warn.append("Loomy run with relative ego only (" + ", ".join(sorted(ego)) + "): the ego speed is derived from frame-to-frame motion")
    return {"data_source": ds, "ego_sources": dict(sorted(ego.items())), "median_dt_s": round(statistics.median(dts), 4) if dts else None,
            "coarse_sequences": n_coarse, "radar_points": any(bool(r.get("has_radar")) for r in rows), "warnings": warn}
