"""Model profile: the one place that turns a manifest (schema 1.0.x or 1.1.x) into slot groups, capabilities
and notes (schemas/README.md, "Schema 1.1", decision 0002).

Everything else in the backend asks the profile (via `Run`) instead of assuming "896 learned then 256 memory".

1.0 defaults (field missing):
- slot_groups: learned [0, num_learned_queries), then memory [num_learned, +num_memory_tokens) (omitted when 0)
- capabilities: temporal_memory = memory slots > 0, memory_size = memory slot count, cross_attn_weights = False,
  num_sampling_points = 1, radar_queries = a radar slot group exists (False for 1.0), camera_heads = False,
  subclasses = False, self_attention = "q.layer.attn_topk_idx exists in a frame" (resolved by a probe)
- config_name: model.config_name, else source.config_name; task_id: model.task_id, else source.task_id, else
  "sparse_detection"; head_type: model.head_type, else "sparse_fusion"; notes: []
Every defaulted field is listed in `defaults_applied`.
"""
from __future__ import annotations

from typing import Any, Callable

from .fov import normalize_ranges

SLOT_KINDS = ("learned", "memory", "radar", "other")
SLOT_KIND_CODES = {"learned": 0, "memory": 1, "radar": 2, "other": 3}   # q.slot_type codes
CODE_SLOT_KINDS = {v: k for k, v in SLOT_KIND_CODES.items()}
DEFAULT_TASK_ID = "sparse_detection"
DEFAULT_HEAD_TYPE = "sparse_fusion"
BOOL_CAPS = ("temporal_memory", "cross_attn_weights", "radar_queries", "camera_heads", "subclasses",
             "self_attention")
INT_CAPS = ("memory_size", "num_sampling_points")
CAPABILITY_KEYS = ("temporal_memory", "memory_size", "cross_attn_weights", "num_sampling_points", "radar_queries",
                   "camera_heads", "subclasses", "self_attention")
NOTE_LEVELS = ("info", "warning", "critical")


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _n(model: dict, key: str) -> int:
    v = model.get(key)
    return v if _is_int(v) and v >= 0 else 0


def default_slot_groups(model: dict) -> list[dict]:
    nl, nm = _n(model, "num_learned_queries"), _n(model, "num_memory_tokens")
    groups = [{"id": "learned", "kind": "learned", "start": 0, "count": nl}]
    if nm > 0:
        groups.append({"id": "memory", "kind": "memory", "start": nl, "count": nm})
    return groups


def profile_problems(model: Any) -> list[str]:
    """Schema-1.1 problems of manifest.model ('path: problem' strings); [] when valid or absent (1.0)."""
    p: list[str] = []
    if not isinstance(model, dict):
        return p
    groups = model.get("slot_groups")
    if groups is not None:
        if not isinstance(groups, list) or not groups:
            p.append("model.slot_groups: expected non-empty list")
        else:
            pos, ids, n_mem = 0, set(), 0
            sums = {k: 0 for k in SLOT_KINDS}
            for i, g in enumerate(groups):
                if not isinstance(g, dict):
                    p.append(f"model.slot_groups[{i}]: expected object")
                    continue
                kind, start, count = g.get("kind"), g.get("start"), g.get("count")
                gid = g.get("id", kind)
                if not isinstance(gid, str) or not gid:
                    p.append(f"model.slot_groups[{i}].id: expected non-empty string")
                elif gid in ids:
                    p.append(f"model.slot_groups[{i}].id: duplicate {gid!r}")
                ids.add(gid)
                if kind not in SLOT_KINDS:
                    p.append(f"model.slot_groups[{i}].kind: expected one of {list(SLOT_KINDS)}, got {kind!r}")
                if not _is_int(start) or not _is_int(count) or count < 0:
                    p.append(f"model.slot_groups[{i}]: start/count must be integers (count >= 0)")
                    continue
                if start != pos:
                    p.append(f"model.slot_groups[{i}].start: expected {pos} (groups are contiguous, ordered, "
                             f"from 0), got {start}")
                pos = start + count
                if kind in sums:
                    sums[kind] += count
                n_mem += kind == "memory"
            if n_mem > 1:
                p.append("model.slot_groups: at most one memory group is supported")
            nl, nm = model.get("num_learned_queries"), model.get("num_memory_tokens")
            if _is_int(nl) and sums["learned"] != nl:
                p.append(f"model.slot_groups: learned slots {sums['learned']} != num_learned_queries {nl}")
            if _is_int(nm) and sums["memory"] != nm:
                p.append(f"model.slot_groups: memory slots {sums['memory']} != num_memory_tokens {nm}")
    caps = model.get("capabilities")
    if caps is not None:
        if not isinstance(caps, dict):
            p.append("model.capabilities: expected object")
        else:
            for k in BOOL_CAPS:
                if k in caps and not isinstance(caps[k], bool):
                    p.append(f"model.capabilities.{k}: expected boolean")
            for k in INT_CAPS:
                if k in caps and (not _is_int(caps[k]) or caps[k] < 0):
                    p.append(f"model.capabilities.{k}: expected non-negative integer")
            if _is_int(caps.get("num_sampling_points")) and caps["num_sampling_points"] < 1:
                p.append("model.capabilities.num_sampling_points: expected >= 1")
    notes = model.get("notes")
    if notes is not None:
        if not isinstance(notes, list) or not all(isinstance(n, dict) and isinstance(n.get("text"), str)
                                                  for n in notes):
            p.append("model.notes: expected list of objects with string text")
    for k in ("config_name", "task_id", "head_type"):
        if model.get(k) is not None and not isinstance(model.get(k), str):
            p.append(f"model.{k}: expected string")
    if not p:  # cross-field consistency (only on a structurally valid model)
        prof = model_profile({"model": model})
        mem = prof["memory_group"]
        c = prof["capabilities"]
        mem_count = mem["count"] if mem else 0
        if c["memory_size"] != mem_count:
            p.append(f"model.capabilities.memory_size: {c['memory_size']} != memory slot count {mem_count}")
        if c["temporal_memory"] and mem_count == 0:
            p.append("model.capabilities.temporal_memory: true but the model has no memory slots")
        if not c["temporal_memory"] and mem_count > 0:
            p.append("model.capabilities.temporal_memory: false but the model has memory slots")
    return p


def _range_pair(raw: Any) -> list[list[float]] | None:
    """``[[x_min, x_max], [y_min, y_max]]`` of a manifest radar_detection_range, else None."""
    try:
        (x0, x1), (y0, y1) = raw
        v = [[float(x0), float(x1)], [float(y0), float(y1)]]
    except (TypeError, ValueError):
        return None
    return v if all(abs(a) < 1e6 for p in v for a in p) else None


def _sector_cameras(raw: Any) -> dict[str, list[str]]:
    """``{sector: [camera ids]}`` of a manifest fov_sector_cameras (the capture's explicit mapping), else ``{}``."""
    if not isinstance(raw, dict):
        return {}
    return {str(k): [str(c) for c in v] for k, v in raw.items() if isinstance(v, (list, tuple))}


def model_profile(manifest: dict, self_attention_probe: Callable[[], bool] | None = None) -> dict:
    """Resolved profile of a (validated) manifest; 1.0 bundles get the spec defaults.

    `self_attention_probe()` answers "does q.layer.attn_topk_idx exist in a frame"; without a probe a missing
    `capabilities.self_attention` stays None (unresolved).
    """
    model = manifest.get("model") or {}
    source = manifest.get("source") or {}
    defaults: list[str] = []
    if model.get("slot_groups") is None:
        groups = default_slot_groups(model)
        defaults.append("slot_groups")
    else:
        groups = [{"id": g.get("id", g.get("kind")), "kind": g.get("kind"), "start": int(g["start"]),
                   "count": int(g["count"])} for g in model["slot_groups"]]
    mem_groups = [g for g in groups if g["kind"] == "memory"]
    memory = dict(mem_groups[0]) if mem_groups else None
    caps_in = model.get("capabilities") or {}
    caps: dict[str, Any] = {}

    def cap(key, default):
        if key in caps_in and caps_in[key] is not None:
            caps[key] = caps_in[key]
        else:
            caps[key] = default() if callable(default) else default
            defaults.append("capabilities." + key)

    mem_count = memory["count"] if memory else 0
    cap("temporal_memory", mem_count > 0)
    cap("memory_size", mem_count)
    cap("cross_attn_weights", False)
    cap("num_sampling_points", 1)
    cap("radar_queries", any(g["kind"] == "radar" and g["count"] > 0 for g in groups))
    cap("camera_heads", False)
    cap("subclasses", False)
    cap("self_attention", (lambda: bool(self_attention_probe())) if self_attention_probe else None)
    config_name = model.get("config_name") or source.get("config_name")
    if not model.get("config_name"):
        defaults.append("config_name")
    task_id = model.get("task_id") or source.get("task_id")
    if not task_id:
        task_id = DEFAULT_TASK_ID
    if not model.get("task_id"):
        defaults.append("task_id")  # from source.task_id or DEFAULT_TASK_ID
    head_type = model.get("head_type")
    if not head_type:
        head_type = DEFAULT_HEAD_TYPE
        defaults.append("head_type")
    notes = model.get("notes")
    if notes is None:
        notes = []
        defaults.append("notes")
    unavailable = []
    if not caps["temporal_memory"]:
        unavailable += ["tracks", "lineage", "temporal_carryover"]
    if caps["self_attention"] is False:
        unavailable.append("self_attention")
    if not caps["cross_attn_weights"]:
        unavailable.append("xattn_w")
    return {
        "schema_version": manifest.get("schema_version"),
        "config_name": config_name,
        "task_id": task_id,
        "head_type": head_type,
        "profile": source.get("profile"),
        "num_slots": sum(g["count"] for g in groups),
        "num_layers": model.get("num_layers"),
        "embed_dim": model.get("embed_dim"),
        "num_classes": len(model.get("classes") or []),
        "camera_ids": [c.get("id") for c in model.get("cameras") or [] if isinstance(c, dict)],
        "feature_map_ids": [f.get("id") for f in model.get("feature_maps") or [] if isinstance(f, dict)],
        "slot_groups": groups,
        "memory_group": memory,
        # schema 1.5 (optional): the reference's per-sector metrics (fov.py), the GT stream and the radar range
        "fov_metric_ranges_deg": {k: list(v) for k, v in normalize_ranges(model.get("fov_metric_ranges_deg")).items()},
        "fov_sector_cameras": _sector_cameras(model.get("fov_sector_cameras")),
        "label_stream": model.get("label_stream") if isinstance(model.get("label_stream"), str) else None,
        "radar_detection_range": _range_pair(model.get("radar_detection_range")),
        "capabilities": caps,
        "unavailable": unavailable,
        "notes": notes,
        "unsupported_tasks": source.get("unsupported_tasks") or [],
        "defaults_applied": defaults,
    }


class SlotMap:
    """Fast slot -> group lookups for a resolved profile."""

    def __init__(self, profile: dict):
        self.groups = profile["slot_groups"]
        self.num_slots = profile["num_slots"]
        mem = profile["memory_group"]
        temporal = bool(profile["capabilities"]["temporal_memory"])
        self.temporal = temporal and mem is not None and mem["count"] > 0
        self.memory_start = mem["start"] if mem else self.num_slots
        self.memory_size = mem["count"] if mem else 0
        self._bounds = [(g["start"], g["start"] + g["count"], g) for g in self.groups]

    def group(self, slot: int) -> dict | None:
        for a, b, g in self._bounds:
            if a <= slot < b:
                return g
        return None

    def kind(self, slot: int) -> str:
        g = self.group(slot)
        return g["kind"] if g else "other"

    def is_memory(self, slot: int) -> bool:
        return self.memory_start <= slot < self.memory_start + self.memory_size

    def memory_slot(self, j: int) -> int:
        return self.memory_start + j
