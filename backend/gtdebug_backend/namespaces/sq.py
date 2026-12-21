"""``sq``: sparse-query model state: slots, layers, memory, denoising, explain tensors (plugin ``family.sparse_query``)."""
from __future__ import annotations

import weakref
from typing import Any

from ..api.bundle import Namespace, is_int
from ..api.errors import NotFound, SchemaError
from ..profile import CODE_SLOT_KINDS, SlotMap, model_profile, profile_problems


def check_manifest(m: dict[str, Any]) -> list[str]:
    model = m["model"]
    p = [f"model.{k}: expected positive integer" for k in ("num_learned_queries", "num_layers")
         if not is_int(model.get(k)) or model[k] <= 0]
    if not is_int(model.get("num_memory_tokens")) or model["num_memory_tokens"] < 0:
        p.append("model.num_memory_tokens: expected non-negative integer (0 = no temporal memory)")
    fms = m["model"].get("feature_maps", [])
    if not isinstance(fms, list) or not all(isinstance(f, dict) and isinstance(f.get("id"), str) for f in fms):
        p.append("model.feature_maps: expected list of objects with string id")
    return p


def check_relations(m: dict[str, Any]) -> list[str]:
    return profile_problems(m["model"])      # schema 1.1: slot groups, capabilities


def check_frame(run: Any, fr: dict[str, Any]) -> list[str]:
    p: list[str] = []
    view: SparseView = run.view("sq")
    n_slots = view.slots.num_slots
    dets = fr.get("detections")
    for i, d in enumerate(dets if isinstance(dets, list) else ()):
        if not isinstance(d, dict):
            continue
        if "query" not in d:
            p.append(f"detections[{i}].query: missing")
        elif not is_int(d["query"]) or not 0 <= d["query"] < n_slots:
            p.append(f"detections[{i}].query: expected integer in [0, {n_slots})")
        if len(p) > 40:
            break
    mss = fr.get("memory_selected_slots")
    if mss is not None:
        caps = view.profile["capabilities"]
        size = caps["memory_size"] if caps["temporal_memory"] else 0
        if not isinstance(mss, list) or len(mss) != size:
            p.append(f"memory_selected_slots: expected list of {size} integers (capabilities.memory_size"
                     + ("" if size else "; null or [] without temporal memory") + ")")
        elif not all(is_int(s) and 0 <= s < n_slots for s in mss):
            p.append(f"memory_selected_slots: values must be integers in [0, {n_slots})")
    return p


def prepare_frame(fr: dict[str, Any]) -> None:
    fr.setdefault("dn", None)


class SparseView:
    """``run.view("sq")``: the slot layout and capabilities of an open run (``profile.py`` is their only source)."""

    def __init__(self, run: Any):
        self._run: Any = weakref.proxy(run)      # the run owns the view; a cycle would keep a closed run in memory
        self.profile = model_profile(run.manifest)
        self.slots = SlotMap(self.profile)
        self._resolved: dict[str, Any] | None = None

    def resolved_profile(self) -> dict[str, Any]:
        """The profile with ``self_attention`` resolved by probing the first frame with tensors (GET .../profile)."""
        if self._resolved is None:
            self._resolved = model_profile(self._run.manifest, self._probe_self_attention)
        return self._resolved

    def _probe_self_attention(self) -> bool:
        for seq, idxs in self._run.seq_frames.items():
            for index in idxs[:3]:
                try:
                    return "q.layer.attn_topk_idx" in self._run.idx(seq, index)["tensors"]
                except (NotFound, SchemaError):
                    continue
        return False

    def slot_kind(self, slot: int, slot_type_code: int | None = None) -> str:
        """learned | memory | radar | other, from q.slot_type when captured, else from the slot groups."""
        if slot_type_code is not None and slot_type_code in CODE_SLOT_KINDS:
            return CODE_SLOT_KINDS[slot_type_code]
        return self.slots.kind(slot)

    def selected_inverse(self, seq: str, index: int) -> dict[int, int] | None:
        """slot -> memory position j of a frame's memory_selected_slots (None if absent / not temporal); uncached."""
        mss = self._run.frame(seq, index).get("memory_selected_slots")
        if mss is None or not self.slots.temporal:
            return None
        inv: dict[int, int] = {}
        for j, s in enumerate(mss):
            inv.setdefault(s, j)
        return inv


NAMESPACE = Namespace(
    id="sq", version="1.0.0", check_manifest=check_manifest, check_relations=check_relations, check_frame=check_frame,
    prepare_frame=prepare_frame, view=SparseView,
    owns={"manifest": ("model.num_learned_queries", "model.num_memory_tokens", "model.num_layers", "model.embed_dim",
                       "model.feature_maps", "model.slot_groups", "model.capabilities", "model.head_type", "model.attn_topk",
                       "model.miss_tolerance", "model.explain", "model.patches"),
          "frame": ("detections.query", "memory_selected_slots", "dn", "aux_detections"),
          "tensors": ("q.*", "post.*", "mem.*", "trk.*", "m.*", "dn.*", "x.*", "p.*", "fm.*")})
