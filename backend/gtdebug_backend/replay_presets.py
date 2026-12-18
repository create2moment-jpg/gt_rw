"""Which head-only re-run presets (``27_head_replay.sh``) fit a run: filtered by the run's sensor groups (W38 B4).

``drop_lidar`` on a run without a lidar input fails only when the model is built on the GPU box; Run Control asks
here when the form is built and refuses the same choice again when the command is started. The table and the
grouping mirror ``gtdebug_live.head_replay`` (``PRESET_NEEDS``, ``model_groups``); a test pins them equal, because
the backend does not import the model-side adapters. Python stdlib only.
"""
from __future__ import annotations

from typing import Any

# preset -> sensor group it needs (presets without an entry run on every model)
PRESET_NEEDS = {"drop_camera": "camera", "drop_lidar": "lidar", "drop_radar": "radar", "radar_off": "radar"}


def model_groups(model: dict | None) -> set[str] | None:
    """Sensor groups (camera | lidar | radar) from ``manifest.model.feature_maps``; None = the run lists none."""
    fms = [f for f in (model or {}).get("feature_maps") or [] if isinstance(f, dict)]
    if not fms:
        return None
    out: set[str] = set()
    for f in fms:
        sensor, kind, fid = (str(f.get(k, "")).lower() for k in ("sensor", "kind", "id"))
        if kind == "camera":
            out.add("camera")
        elif "radar" in sensor or "radar" in fid:
            out.add("radar")
        elif "lidar" in sensor or kind == "bev":
            out.add("lidar")
    return out


def has_radar_slots(model: dict | None) -> bool | None:
    """True when ``manifest.model.slot_groups`` has a radar group (``kind`` or ``id`` radar) with ``count`` > 0; None
    when the run lists no sensor feature maps (an old run: nothing is known, nothing is refused). A run with a radar BEV
    map but no radar slot group (the GT config: ``use_radar_queries`` is off) has NO radar queries to switch off."""
    if model_groups(model) is None:
        return None
    for g in (model or {}).get("slot_groups") or []:
        if isinstance(g, dict) and "radar" in (str(g.get("kind", "")).lower(), str(g.get("id", "")).lower()):
            try:
                if int(g.get("count", 0)) > 0:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def problem(preset: str, model: dict | None) -> str | None:
    """Why ``preset`` cannot run on a run with this model (None = it can, or the run does not say)."""
    name = (preset or "none").strip().lower()
    need = PRESET_NEEDS.get(name)
    groups = model_groups(model)
    if need is None or groups is None:
        return None
    if need not in groups:
        return f"needs a {need} input; this run has: {', '.join(sorted(groups)) or 'no sensor feature maps'}"
    if name == "radar_off" and not has_radar_slots(model):
        return ("needs radar query slots (manifest slot_groups); this run has a radar input but none, so there is "
                "nothing to switch off: use drop_radar (the whole radar path, features)")
    return None


def for_run(model: dict | None, presets: tuple[str, ...]) -> dict[str, Any]:
    """``{"groups": [...] | None, "presets": {name: {"ok": bool, "reason": str}}}`` for the form."""
    groups = model_groups(model)
    out = {}
    for name in presets:
        why = problem(name, model)
        out[name] = {"ok": why is None, "reason": why or ""}
        if why is None and name == "drop_radar" and has_radar_slots(model) is False and groups is not None:
            out[name]["note"] = "this run has no radar queries: drop_radar removes the whole radar path"
    return {"groups": sorted(groups) if groups is not None else None, "presets": out}
