"""Setting declarations of the reference-point distribution (named in a manifest, builtin_plugins/*.toml). Stdlib only."""
from __future__ import annotations

OWNER = "backend/gtdebug_backend/refpoints (reference-point distribution)"
_G = "advanced"


def _s(key: str, typ: str, default, label: str, desc: str, **kw) -> dict:
    return {"key": key, "type": typ, "default": default, "label": label, "description": desc, "group": _G, "owner": OWNER, **kw}


SETTINGS: list[dict] = [
    _s("refpoints.enabled", "bool", True, "Reference-point distribution",
       "Switch for the Ref points tab and its routes (/api/x/refpoints). Off: the routes answer 404 and the tab says so; "
       "nothing else changes.", apply="reload"),
    _s("refpoints.bin_m", "float", 1.0, "Bird's-eye bin size", "Edge of a cell of the bird's-eye histogram of the reference "
       "points, and bin width of the x / y / range histograms (the percentiles are interpolated inside a bin).",
       min=0.25, max=10.0, unit="m"),
    _s("refpoints.max_frames", "int", 4000, "Frame cap", "Most frames aggregated for one run. A bigger run is sampled with a "
       "fixed stride per sequence (every n-th frame; the result says so). 0 = no cap.", min=0, max=10000000, unit="frames", locked=True),
    _s("refpoints.max_bev_entries", "int", 3_000_000, "Stored heatmap cells", "Most occupied bird's-eye cells kept in the stored result "
       "over all sequences and groups. Sequences beyond it keep their histograms and stats but no per-sequence heatmap (the result says "
       "so); the whole-run heatmap is always kept.", min=1000, max=100_000_000, locked=True),
]
