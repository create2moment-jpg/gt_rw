"""Real-model engine of the live what-if server (GPU machine). Torch and the reference stack are imported lazily;
the planning / odometry / state helpers at the top are stdlib and unit-tested with fakes (tests/live).

How it works (reuses the capture adapter, nothing is forked):

1. Model: built exactly like ``run_capture`` (``build_config`` -> ``build_inference_module`` -> ``load_weights``,
   ``eval()``, autocast per ``config.trainer.precision``), isolation via ``gtdebug_capture.safety.apply_isolation``.
2. Cache (session open): the full model runs once per frame from the sequence start (temporal state) up to the last
   frame of the session range (``run_capture.iterate_batches`` / ``transfer``); a pre-hook on ``FusionHead`` keeps
   the ``FusionHeadInput`` and a clone of the incoming memory state for every frame of the range (the same cache the
   attribution replay uses, ``explain/runtime.py``). GT via ``run_capture.extract_gt``.
3. Replay: ``FusionHead(input, cloned memory)`` with the permanent read-only ``CaptureHooks`` (level standard)
   collecting per-layer scores/boxes (``hooks._on_fusion_head``) and the memory selection, plus *temporary*
   intervention hooks that exist only for the replay (``LiveHooks``):
     - scale/drop a feature map or sensor group: forward hook on every layer's ``_cross_attn`` subtracting
       ``(1 - scale) · c_m`` with the exact per-map contributions of ``explain/contrib.py``;
       a single drop on one slot (or global) goes through ``explain.attrib._Interventions`` itself (cross-check);
     - clear memory / reset memory slot: content of the memory slots zeroed in a pre-hook on the decoder
       (= a fresh learned query: learned queries have zero content, ``fusion_head.py:926``), as ``no_prev_query``;
     - move reference point / inject query: pre-hooks on ``_position_rescaler`` (sampling location and box
       regression anchor, ``fusion_head.py:991,1018``) and, for learned slots, on ``_query_embedder``
       (positional encoding, ``:921-924``); injection replaces the lowest-score learned slot;
     - block self-attention between slot pairs: boolean ``attn_mask`` pre-hook on ``_hybrid_attn`` (layout as
       ``attrib._Interventions._sattn_pre``);
     - ego motion / Δt (``ego_motion`` modes, ``dt_override``; ``ego.py``): only the head input ``rel_odometry``
       (``relative_ego_poses`` = curr_T_last, ``relative_ego_pose_timestamps_s``; ``relative_ego_poses_curr_to_prev``
       kept as its inverse) of the focus frame (or every replayed frame, scope ``all``) is replaced by the documented
       formula ``ego.apply``; it feeds ``_temporal_alignment`` / ``TemporalPrediction`` (``fusion_head.py:1243-1332,
       1528-1585``). The encoders never re-run; a no-op mode leaves the input object untouched. The recorded
       rel_odometry of every frame is kept from the caching pass (session ``ego``: focus readout + strip);
     - stride k: sequential head replay over the range with the output memory of frame t fed into t+k and the
       relative ego poses / timestamps of the skipped frames composed (needs the memory-chain check, VALIDATION.md L4).
4. Guard: ``WeightGuard`` (param fingerprint) after every replay; no optimizer exists; never ``.backward()``.

Not possible head-only (clear error): calibration perturbation (sensor features are computed by the encoders).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any

from . import ego as EGO
from . import protocol as P
from . import timing as T

REL_SOURCE = "rel_odometry of the head input (as the model received it)"
MODEL_UNSUPPORTED = {
    "calib_perturb": "a calibration change alters the encoder features (camera/lidar/radar backbones run before the "
                     "head); the live server replays the fusion head only from cached FusionHeadInput. Re-capture "
                     "with a calibration override instead.",
}
MODEL_NOTES = [
    "memory size / boost changes recompute the memory keep post-hoc from the final scores (the model's memory "
    "manager has a static token count; later frames of a sequential replay still use the model's own selection)",
    "move_ref on memory and radar slots moves the sampling location and box anchor only; their positional encoding "
    "comes from the memory / radar proposal and is kept",
]


# ------------------------------------------------------------------------------------------------ pure helpers
def normalise_xyz(xyz: Sequence[float], det_min: Sequence[float], det_range: Sequence[float]) -> list[float]:
    """Metric ego point -> the normalised [0, 1] reference-point space (inverse of ``PositionRescaler``)."""
    return [(float(xyz[i]) - float(det_min[i])) / float(det_range[i]) for i in range(3)]


def perturbation_matrix(translation: Sequence[float], yaw_deg: float) -> list[list[float]]:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    t = list(translation) + [0.0] * (3 - len(translation))
    return [[c, -s, 0.0, t[0]], [s, c, 0.0, t[1]], [0.0, 0.0, 1.0, t[2]], [0.0, 0.0, 0.0, 1.0]]


def effective_rel(recorded: tuple[list, float] | None, plan_ego: dict | None) -> tuple[tuple[list, float] | None, bool]:
    """(rel_odometry the head gets as (pose, dt), changed?) for a frame whose recorded rel_odometry is ``recorded``
    and whose plan carries ``plan_ego = {"ego": ego_motion | None, "dt": dt_override | None}`` (``ego.apply``)."""
    if plan_ego is None or recorded is None:
        return recorded, False
    pose, dt = EGO.apply(recorded[0], recorded[1], plan_ego.get("ego"), plan_ego.get("dt"))
    changed = not (EGO.same(pose, EGO.as4(recorded[0])) and dt == recorded[1])
    return (pose, dt), changed


def ego_readouts(recorded: tuple[list, float] | None, applied: tuple[list, float] | None, frame: int) -> dict | None:
    if recorded is None:
        return None
    out = {"frame": frame, "recorded": EGO.readout(recorded[0], recorded[1], source=REL_SOURCE), "applied": None}
    if applied is not None:
        out["applied"] = EGO.readout(applied[0], applied[1], source="intervened rel_odometry")
    return out


def session_ego(cache_ego: dict, seq: str, focus: int, half: int = 200) -> dict | None:
    """Session readout from the rel_odometry recorded during the caching pass ({(seq, k): (pose, dt)})."""
    ks = sorted(k for s, k in cache_ego if s == seq)
    if not ks:
        return None
    win = [k for k in ks if abs(k - focus) <= half]
    rows = []
    for k in win:
        pose, dt = cache_ego[(seq, k)]
        ro = EGO.readout(pose, dt, source=REL_SOURCE, first=(k == 0))
        rows.append(EGO.strip_row(k, ro))
    f = cache_ego.get((seq, focus))
    focus_ro = EGO.readout(f[0], f[1], source=REL_SOURCE, first=(focus == 0)) if f else None
    if focus_ro is not None:
        focus_ro["index"], focus_ro["prev"] = focus, (focus - 1 if focus > 0 else None)
    return {"focus": focus_ro, "strip": rows, "has_motion": any(not r["identity"] for r in rows if not r["first"]),
            "window": [win[0], win[-1]] if win else None, "sequence_frames": None,
            "engine_source": "model server caching pass (rel_odometry per frame)"}


def compose_rel_poses(rels: Sequence[Sequence[Sequence[float]]]) -> list[list[float]]:
    """Relative pose last -> current over several steps: ``rels`` in time order (each maps frame t-1 -> t), result
    maps the first frame's predecessor -> the last frame: ``R_n · ... · R_1``."""
    from gtdebug_capture.convert import matmul4

    out = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for r in rels:
        out = matmul4(r, out)
    return out


def stride_rel(cache_ego: dict, seq: str, prev: int, frame: int) -> tuple[list, float] | None:
    """(pose, dt) from replayed frame ``prev`` to ``frame`` over the skipped frames: R_frame · ... · R_prev+1 and the
    summed Δt (recorded rel_odometry of the caching pass)."""
    steps = [cache_ego[(seq, g)] for g in range(prev + 1, frame + 1) if (seq, g) in cache_ego]
    if not steps:
        return None
    return compose_rel_poses([s[0] for s in steps]), float(sum(s[1] for s in steps))


def replay_frames(frames: Sequence[int], focus: int, stride: int, need_sequence: bool) -> list[int]:
    """Frames replayed for the focus frame: just [focus], or every ``stride``-th frame of the range up to it."""
    if not need_sequence and stride == 1:
        return [focus]
    avail = set(frames)
    out = []
    f = focus
    while f in avail:
        out.append(f)
        f -= stride
    return out[::-1]


def needs_sequence(norm: Sequence[dict]) -> bool:
    """True when interventions on earlier frames change the focus frame's memory input."""
    return any(n["scope"] == "all" and n["op"] in ("scale_input", "calib_perturb", "ego_motion", "dt_override")
               for n in norm) or any(n["op"] == "stride" and n["value"] > 1 for n in norm)


def plan_replay(norm: Sequence[dict], info: dict, *, is_focus: bool, base_scores: Sequence[float],
                num_query: int, learned_start: int) -> dict:
    """What the replay hooks must do for one frame (pure; unit-tested)."""
    plan: dict[str, Any] = {"scale": [], "zero_slots": set(), "zero_all_memory": False, "moves": {},
                            "embed_moves": {}, "blocked": [], "ego": None, "records": [], "cleared": set(),
                            "disabled": set()}
    mem = set(range(info["memory_start"], info["memory_start"] + info["memory_size"]))
    used: set[int] = set()
    learned = P.learned_slots(info)
    for n in norm:
        if n["scope"] == "focus" and not is_focus:
            continue
        op = n["op"]
        if op == "scale_input":
            plan["scale"].append({"slots": n["slots"], "maps": list(n["maps"]), "scale": float(n["scale"])})
        elif op == "clear_memory":
            plan["zero_all_memory"] = True
            plan["cleared"] |= mem
        elif op == "reset_memory_slot":
            plan["zero_slots"] |= set(n["slots"])
            plan["cleared"] |= set(n["slots"])
        elif op == "move_ref":
            s = n["slot"]
            plan["moves"][s] = list(n["xyz"])
            used.add(s)
            if learned_start <= s < learned_start + num_query:
                plan["embed_moves"][s - learned_start] = list(n["xyz"])
            plan["records"].append({"op": "move_ref", "slot": s, "xyz": n["xyz"], "kind": P.slot_kind(info, s)})
        elif op == "inject_query":
            cands = sorted((s for s in learned if s not in used and s not in plan["moves"]),
                           key=lambda s: (float(base_scores[s]), s))
            if not cands:
                raise P.UnsupportedIntervention("inject_query", "no free learned slot left to replace")
            s = cands[0]
            used.add(s)
            plan["moves"][s] = list(n["xyz"])
            plan["embed_moves"][s - learned_start] = list(n["xyz"])
            plan["records"].append({"op": "inject_query", "slot": s, "xyz": n["xyz"],
                                    "replaced_score": round(float(base_scores[s]), 5),
                                    "note": "replaced the lowest-score learned slot"})
        elif op == "block_attention":
            for a, b in n["pairs"]:
                plan["blocked"].append((a, b))
                if n["symmetric"]:
                    plan["blocked"].append((b, a))
        elif op == "disable_slots":
            plan["disabled"] |= set(n["slots"])
            plan["records"].append({"op": "disable_slots", "slots_off": len(n["slots"]),
                                    "group": n.get("group"), "keep": n.get("keep")})
        elif op in ("ego_motion", "dt_override"):
            e = plan["ego"] or {"ego": None, "dt": None}
            e["ego" if op == "ego_motion" else "dt"] = n
            plan["ego"] = e
    return plan


def apply_disabled(st: dict, disabled: set[int]) -> None:
    """disable_slots: the switched-off slots leave the output (score 0 in every layer, not active, no detection)."""
    if not disabled:
        return
    for i in disabled:
        st["scores"][i] = 0.0
        for row in st["layer_scores"]:
            row[i] = 0.0
        st["active"][i] = False
    st["disabled"] = sorted(disabled)


def state_from_raw(raw: dict, gt: list[dict], cleared: set[int] | None = None) -> dict:
    """Engine state (protocol module) from a ``CaptureHooks.pop_frame()`` of a replay."""
    def tl(x):
        return x.tolist() if hasattr(x, "tolist") else [tl(v) for v in x] if isinstance(x, (list, tuple)) else x

    ls = tl(raw["layer_score"])
    lc = tl(raw["layer_center"])
    tid = tl(raw.get("track_id")) or [-1] * len(ls[-1])
    cleared = cleared or set()
    return {"scores": list(ls[-1]), "layer_scores": ls, "centers": lc[-1], "layer_centers": lc,
            "sizes": tl(raw["layer_size"])[-1], "yaws": tl(raw["layer_yaw"])[-1], "cls": tl(raw["layer_cls"])[-1],
            "active": [int(t) >= 0 and i not in cleared for i, t in enumerate(tid)],
            "gt": [{"id": g["id"], "cls": g["cls"], "center": g["center"], "size": g.get("size"), "yaw": g.get("yaw"),
                    "ignore": bool(g.get("ignore"))} for g in gt],
            "memory_selected": tl(raw.get("memory_selected_slots"))}


# ------------------------------------------------------------------------------------------------ torch glue
class LiveHooks:
    """Temporary replay hooks for one combined intervention plan on a B = 1 replay (removed in ``__exit__``)."""

    def __init__(self, fh: Any, plan: dict, *, num_slots: int) -> None:
        self.fh = fh
        self.plan = plan
        self.n = num_slots
        self.handles: list[Any] = []

    def __enter__(self) -> LiveHooks:
        fh, p = self.fh, self.plan
        dec = fh._transformer_decoder
        num_layers = len(dec._layers) - dec._drop_last_decoder_layers
        if p["moves"]:
            self.handles.append(fh._position_rescaler.register_forward_pre_hook(self._rescaler_pre))
        if p["embed_moves"]:
            self.handles.append(fh._query_embedder.register_forward_pre_hook(self._embed_pre))
        if p["zero_slots"] or p["zero_all_memory"]:
            self.handles.append(dec.register_forward_pre_hook(self._decoder_pre, with_kwargs=True))
        for i in range(num_layers):
            layer = dec._layers[i]
            if p["scale"]:
                self.handles.append(layer._cross_attn.register_forward_hook(self._xattn_hook, with_kwargs=True))
            if p["blocked"] or p["disabled"]:
                self.handles.append(layer._hybrid_attn.register_forward_pre_hook(self._sattn_pre, with_kwargs=True))
        manager = getattr(fh, "_memory_manager", None)
        if p["disabled"] and manager is not None:
            self.handles.append(manager.register_forward_pre_hook(self._memory_pre, with_kwargs=True))
        return self

    def __exit__(self, *exc: Any) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def _norm(self, xyz):
        import torch

        r = self.fh._position_rescaler
        lo = r._det_range_min.reshape(-1).tolist()
        rg = r._det_range.reshape(-1).tolist()
        return torch.tensor(normalise_xyz(xyz, lo, rg))

    def _rescaler_pre(self, module: Any, args: tuple):
        x = args[0].clone()
        off = x.shape[1] - self.n
        for s, xyz in self.plan["moves"].items():
            x[:, off + s] = self._norm(xyz).to(x.device, x.dtype)
        return (x, *args[1:])

    def _embed_pre(self, module: Any, args: tuple):
        x = args[0]
        if x.shape[1] != int(self.fh._num_query):  # only the learned-query call (DN / radar calls untouched)
            return None
        x = x.clone()
        for q, xyz in self.plan["embed_moves"].items():
            x[:, q] = self._norm(xyz).to(x.device, x.dtype)
        return (x, *args[1:])

    def _decoder_pre(self, module: Any, args: tuple, kwargs: dict):
        q = kwargs["query"].clone()
        off = q.shape[1] - self.n
        if self.plan["zero_all_memory"]:
            q[:, off + self.n - int(self.fh._num_memory_tokens):] = 0
        for s in self.plan["zero_slots"]:
            q[:, off + s] = 0
        return args, dict(kwargs, query=q)

    def _memory_pre(self, module: Any, args: tuple, kwargs: dict):
        """A switched-off slot is never carried into the next frame: it ranks behind every other slot. The picked slots
        come best first, so that "keep the first N memory slots" is the N best ones."""
        import torch

        scores = kwargs["scores"].clone()
        off = scores.shape[1] - self.n
        dead = [off + d for d in sorted(self.plan["disabled"])]
        scores[:, dead] = -1.0
        new = dict(kwargs, scores=scores)
        if kwargs.get("selection_indices") is not None:    # running tracks first, as the head ranks them itself
            running = kwargs["track_indices"] >= 0
            running[:, :scores.shape[1] - int(module._num_tokens)] = False
            ranked = scores + running * kwargs["scores"].max()
            ranked[:, dead] = -1.0
            new["selection_indices"] = torch.topk(ranked, k=int(module._num_tokens), dim=-1).indices
        return args, new

    def _xattn_hook(self, module: Any, args: tuple, kwargs: dict, output: Any):
        import torch
        from gtdebug_capture.explain.contrib import contribution_vectors, per_map_reductions, sample_maps

        query = args[0] if args else kwargs["query"]
        B, L, C = query.shape
        off = L - self.n
        with torch.no_grad():
            sm = sample_maps(module, query, kwargs["query_pos"], kwargs["reference_points"], kwargs["inputs"])
            parts, _ = per_map_reductions(module, sm, kwargs["inputs"], B, L, C)
            c, _bias = contribution_vectors(module, parts)  # [B, M, L, C] float32
        new = output[0].clone()
        for it in self.plan["scale"]:
            d = c[:, it["maps"]].sum(1) * (1.0 - it["scale"])  # [B, L, C]
            if it["slots"] is None:
                new = new - d.to(new.dtype)
            else:
                idx = [off + s for s in it["slots"]]
                new[:, idx] = new[:, idx] - d[:, idx].to(new.dtype)
        return (new, *output[1:])

    def _sattn_pre(self, module: Any, args: tuple, kwargs: dict):
        import torch

        q = args[0]
        key = kwargs.get("key", args[1] if len(args) > 1 else q)
        B, tq = q.shape[0], q.shape[1]
        tk = key.shape[1]
        h = int(self.fh._hybrid_attn_num_heads)
        off = tq - self.n
        mask = torch.zeros(B * h, tq, tk, dtype=torch.bool, device=q.device)
        for a, b in self.plan["blocked"]:
            mask[:, off + a, off + b] = True  # keys [current slots | older memory frames]: current block only
        for d in self.plan["disabled"]:       # fewer queries: no slot attends to d, d attends only to itself
            mask[:, off:off + self.n, off + d] = True
            mask[:, off + d, :] = True
            mask[:, off + d, off + d] = False
        old = kwargs.get("attn_mask")
        if old is not None:
            mask = mask | old.bool()
        return args, dict(kwargs, attn_mask=mask)


def _single_attrib_row(plan: dict) -> dict | None:
    """The plan as one ``attrib._Interventions`` row when it is exactly one drop on one slot / globally."""
    if (plan["moves"] or plan["blocked"] or plan["zero_slots"] or plan["zero_all_memory"] or plan["ego"] is not None
            or plan["disabled"]):
        return None
    if len(plan["scale"]) != 1 or plan["scale"][0]["scale"] != 0.0:
        return None
    it = plan["scale"][0]
    if it["slots"] is not None and len(it["slots"]) != 1:
        return None
    spec = {"name": "live", "maps": it["maps"], "no_self_attn": False, "no_memory_input": False,
            "no_prev_query": False, "global": it["slots"] is None, "memory_only": False}
    return {"slot": None if it["slots"] is None else it["slots"][0], "spec": spec}


def _noop_plan(plan: dict) -> bool:
    """True when the plan installs no replay hook (a plain head forward)."""
    return not (plan["scale"] or plan["moves"] or plan["blocked"] or plan["zero_slots"] or plan["zero_all_memory"]
                or plan["ego"] is not None or plan["embed_moves"] or plan["disabled"])


class _RowCapture:
    """Per-row capture of a batched replay. ``CaptureHooks`` record batch row ``hooks.b`` only, so during a B-row
    forward its permanent hooks are suspended and two temporary forward hooks (fusion head, memory manager) call
    the same ``CaptureHooks`` methods once per row into per-row buffers; ``raws()`` = ``pop_frame()`` per row.
    The memory-manager hook is added only when the capture registered one (same fields as a B = 1 replay)."""

    def __init__(self, hooks: Any, fh: Any, k: int) -> None:
        self.hooks, self.fh, self.k = hooks, fh, k
        self.bufs: list[dict] = [{} for _ in range(k)]
        self.handles: list[Any] = []
        self._susp: Any = None

    def __enter__(self) -> _RowCapture:
        self._susp = self.hooks.suspended()
        self._susp.__enter__()
        self.handles.append(self.fh.register_forward_hook(self._on_fh))
        mm = getattr(self.fh, "_memory_manager", None)
        has_mm = any(str(getattr(h, "path", "")).endswith("_memory_manager")
                     for h in getattr(self.hooks, "hook_points", []))
        if mm is not None and has_mm:
            self.handles.append(mm.register_forward_hook(self._on_mm, with_kwargs=True))
        return self

    def __exit__(self, *exc: Any) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self._susp.__exit__(*exc)

    def _each(self, fn: Any, *a: Any) -> None:
        b0, buf0 = self.hooks.b, self.hooks._buf
        try:
            for r in range(self.k):
                self.hooks.b, self.hooks._buf = r, self.bufs[r]
                fn(*a)
        finally:
            self.hooks.b, self.hooks._buf = b0, buf0

    def _on_fh(self, module: Any, args: tuple, output: Any) -> None:
        self._each(self.hooks._on_fusion_head, module, args, output)

    def _on_mm(self, module: Any, args: tuple, kwargs: dict, output: Any) -> None:
        self._each(self.hooks._on_memory_manager, module, args, kwargs, output)

    def raws(self) -> list[dict]:
        buf0 = self.hooks._buf
        out = []
        try:
            for b in self.bufs:
                self.hooks._buf = b
                out.append(self.hooks.pop_frame())
        finally:
            self.hooks._buf = buf0
        return out


class FrameCache:
    """Cached head inputs per (seq, frame) of the model server's data (filled by running the full model)."""

    def __init__(self, engine: ModelEngine) -> None:
        self.e = engine
        # plain dict (cache_device cpu / cuda), or the W29 TieredHeadCache (GPU -> pinned host -> disk, "auto")
        self.frames: MutableMapping[tuple[str, int], dict] = engine.tier if engine.tier is not None else {}
        self.chain_ok: dict[str, bool] = {}
        self.ego: dict[tuple[str, int], tuple[list, float]] = {}  # recorded rel_odometry (pose, dt) of every frame

    def ensure(self, seq: str, frames: Sequence[int]) -> None:
        missing = [f for f in frames if (seq, f) not in self.frames]
        if missing:
            self.e.fill(seq, set(frames), max(frames))


class _Ctx:
    def __init__(self, spec: dict, info: dict, unsupported: dict, notes: list, ego: dict | None = None):
        self.spec, self.info, self.unsupported, self.notes = spec, info, unsupported, notes
        self.ego = ego


class ModelEngine:
    """``evaluate`` = head-only replay with ``LiveHooks``; see the module docstring."""

    name = "model"

    def __init__(self, *, run_id: str, module: Any, head: Any, hooks: Any, args: Any, config: Any,
                 info: dict | None = None, guard: Any = None, autocast: Any = None, device: Any = None,
                 cache_device: str = "cpu", batches=None, tier: Any = None, hw: dict | None = None,
                 sync: Any = None) -> None:
        self.run_id = run_id
        self.tier = tier                 # TieredHeadCache (cache_device "auto") or None
        self.hw = dict(hw or {})         # hardware plan (hwprofile.plan) for describe() / batch / timeouts
        self.sync = sync                 # torch.cuda.synchronize of the device (None on CPU)
        self.replay_batch_plan = int(self.hw.get("replay_batch", 1) or 1)
        self.replay_batch_cap: int | None = None
        self.gpu_stats: dict[str, Any] = {"oom_retries": 0, "oom_failures": 0, "stuck": 0}
        self.batched_ok: bool | None = None   # batched ablation replay: None = not probed yet (W31)
        self.unhealthy: str | None = None
        self.module, self.head, self.hooks, self.args, self.config = module, head, hooks, args, config
        self.fh = head._fusion_head
        self.info = info
        self.guard = guard
        self.autocast = autocast
        self.device = device
        self.cache_device = cache_device
        self.batches = batches  # callable(seq_name) -> iterator of (seq_name, idx, batch) (tests / CLI)
        self.cache = FrameCache(self)
        self.seq_names: dict[str, str] = {}
        self.extra_notes: list[str] = []   # run-specific warnings (e.g. the run was captured with another radar k)

    def describe(self) -> dict:
        return {"engine": self.name, "run": self.run_id, "unsupported": MODEL_UNSUPPORTED, "notes": MODEL_NOTES,
                "guard": "parameter fingerprint after every replay (gtdebug_capture.explain.attrib)",
                "hardware": self.guard_status()}

    # ---- GPU guard (W29 / memory + hang guard) ---------------------------------------------------------------
    @property
    def replay_batch(self) -> int:
        """Effective replay batch: the hardware plan, lowered by a guard cap (never raised above the plan)."""
        b = self.replay_batch_plan
        return max(1, min(b, self.replay_batch_cap) if self.replay_batch_cap else b)

    def guard_status(self) -> dict:
        return {"plan": {k: v for k, v in self.hw.items() if k != "reasons"}, "reasons": self.hw.get("reasons", {}),
                "replay_batch": self.replay_batch, "replay_batch_cap": self.replay_batch_cap,
                "cache_device": self.cache_device, "cache": self.tier.status() if self.tier is not None else
                {"entries": len(self.cache.frames)}, "gpu": dict(self.gpu_stats), "unhealthy": self.unhealthy}

    def guard_control(self, body: dict) -> dict:
        """POST /v1/guard: {replay_batch_cap: int | null, release_vram: bool} (from the workbench guard)."""
        out: dict[str, Any] = {}
        if "replay_batch_cap" in body:
            v = body["replay_batch_cap"]
            self.replay_batch_cap = None if v is None else max(1, int(v))
            out["replay_batch"] = self.replay_batch
        if body.get("release_vram"):
            out["released_mb"] = round(self._release_vram() / 2**20, 1)
        return {**out, "status": self.guard_status()}

    def _release_vram(self) -> int:
        n = self.tier.release_gpu() if self.tier is not None else 0
        with contextlib.suppress(Exception):
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return n

    def _guarded(self, run: Any, *, batched: bool = False) -> Any:
        """Run one replay under the GPU guards: CUDA OOM -> release cached VRAM, retry (batch halving down to 1)
        -> clean 503; a replay whose GPU work does not finish within cuda_sync_timeout_s marks the engine unhealthy."""
        from .sessions import SessionError
        from .vram_tier import ReplayOOM, ReplayStuck, oom_retry, sync_with_timeout

        if self.unhealthy:
            raise SessionError(f"model engine unhealthy: {self.unhealthy}; restart the model server", 503,
                               "engine_unhealthy")
        try:
            fn = run if batched else (lambda _b: run())   # batched: run(b) replays b rows per forward
            out = oom_retry(fn, self.replay_batch, on_oom=self._release_vram, stats=self.gpu_stats)
            if self.sync is not None:
                sync_with_timeout(self.sync, float(self.hw.get("cuda_sync_timeout_s", 30)))
            return out
        except ReplayOOM as e:
            self.gpu_stats["oom_failures"] += 1
            raise SessionError(str(e), 503, "gpu_out_of_memory") from e
        except ReplayStuck as e:
            self.gpu_stats["stuck"] += 1
            self.unhealthy = str(e)
            raise SessionError(f"{e}; the engine is marked unhealthy", 503, "engine_unhealthy") from e

    def unsupported(self, seq: str) -> dict:
        u = dict(MODEL_UNSUPPORTED)
        if self.cache.chain_ok.get(seq) is False:
            u["stride"] = ("the head's output memory of frame t does not equal its input memory at t+1 for this "
                           "model (memory propagated outside the fusion head), so a sequential head replay at "
                           "another stride is not exact")
        return u

    def open(self, spec: dict) -> _Ctx:
        from .sessions import SessionError

        if spec["run"] != self.run_id:
            raise SessionError(f"the model server holds run {self.run_id!r}, not {spec['run']!r}", 404, "not_found")
        self.cache.ensure(spec["seq"], spec["frames"])
        missing = [f for f in spec["frames"] if (spec["seq"], f) not in self.cache.frames]
        if missing:
            raise SessionError(f"frames {missing[:5]} of {spec['seq']!r} not available on the model server", 404,
                               "not_found")
        return _Ctx(spec, self.info, self.unsupported(spec["seq"]), [*MODEL_NOTES, *self.extra_notes],
                    session_ego(self.cache.ego, spec["seq"], spec["focus"]))

    # ---- caching pass (full model) --------------------------------------------------------------------------
    def fill(self, seq: str, wanted: set[int], last: int) -> None:
        """Run the model from the sequence start to ``last``; keep head inputs of ``wanted`` frames."""
        import torch
        from gtdebug_capture.explain.dn import tree_clone
        from gtdebug_capture.integ_ref.batch import ReferenceBatch

        adapter = ReferenceBatch()

        buf: dict[str, Any] = {}

        def fh_pre(module: Any, args: tuple) -> None:
            buf["inp"] = args[0]
            buf["mem"] = tree_clone(args[1]) if args[1] is not None else None

        def fh_post(module: Any, args: tuple, output: Any) -> None:
            buf["mem_out"] = output[2]

        h1 = self.fh.register_forward_pre_hook(fh_pre)
        h2 = self.fh.register_forward_hook(fh_post)
        prev_out = None
        chain = []
        try:
            with torch.no_grad(), self.autocast:
                for k, (_name, _src, batch) in enumerate(self.batches(seq)):
                    if k > last:
                        break
                    batch = adapter.to_device(self.module, batch, self.device)
                    self.hooks.reset_frame()
                    self.module.predict_step(batch, k)
                    self.hooks.pop_frame()
                    if prev_out is not None and buf.get("mem") is not None:
                        chain.append(_same_state(prev_out, buf["mem"]))
                    if getattr(buf.get("inp"), "rel_odometry", None) is not None:
                        self.cache.ego[(seq, k)] = (_rel_list(buf["inp"]), _rel_dt(buf["inp"]))
                    prev_out = tree_clone(buf["mem_out"]) if buf.get("mem_out") is not None else None
                    if k in wanted:
                        gt, ts = adapter.ground_truth(batch)
                        self.cache.frames[(seq, k)] = {
                            "inp": _to(buf["inp"], self.cache_device), "mem": _to(buf["mem"], self.cache_device),
                            "gt": gt, "ts": ts}
                    self.guard.check(f"caching frame {k}")
        finally:
            h1.remove()
            h2.remove()
        self.cache.chain_ok[seq] = all(chain) if chain else True

    # ---- replay --------------------------------------------------------------------------------------------
    def _replay(self, cached: dict, plan: dict, memory: Any = None, rel_override: Any = None) -> tuple[dict, Any]:
        import torch
        from gtdebug_capture.explain.attrib import _Interventions
        from gtdebug_capture.explain.dn import tree_clone

        gt = T.GpuTimer.for_device(self.device)
        with gt.span("gpu_h2d", "head input"):
            inp = _to(cached["inp"], self.device)
        if hasattr(inp, "_replace"):
            inp = inp._replace(gt=None)  # no DN branch in a live replay
        # rel_override: (pose, dt) composed over a stride step; plan["ego"]: ego_motion / dt_override (ego.apply)
        rel = rel_override
        if plan["ego"] is not None:
            if getattr(inp, "rel_odometry", None) is None:
                raise P.UnsupportedIntervention("ego_motion", "this frame's head input has no rel_odometry")
            base = rel if rel is not None else (_rel_list(inp), _rel_dt(inp))
            new, changed = effective_rel(base, plan["ego"])
            if changed:
                rel = new
        if rel is not None:  # only the relative odometry of the head input changes, never the encoders' features
            inp = inp._replace(rel_odometry=_rel_from(inp, rel[0], rel[1]))
        row = _single_attrib_row(plan)
        n = int(self.info["num_slots"])

        def run() -> Any:
            with gt.span("gpu_h2d", "memory state"):
                mem = tree_clone(memory if memory is not None else _to(cached["mem"], self.device))
            self.hooks.reset_frame()
            with torch.no_grad(), self.autocast, gt.span("gpu_compute", "head replay B=1"):
                if row is not None:  # exactly the attribution replay of the capture (reused, not re-implemented)
                    with _Interventions(self.fh, [row], num_slots=n):
                        return self.fh(inp, mem)
                with LiveHooks(self.fh, plan, num_slots=n):
                    return self.fh(inp, mem)

        out = self._guarded(run)
        with gt.span("gpu_d2h", "captured outputs"):
            raw = self.hooks.pop_frame()
        gt.flush()
        guard = self.guard.check("replay")
        return {"raw": raw, "guard": guard}, out[2]

    def evaluate(self, ctx: _Ctx, frame: int, norm: list, params: dict) -> dict:
        import time

        seq = ctx.spec["seq"]
        t0 = time.perf_counter()
        stride = int(params.get("stride", 1))
        frames = replay_frames(ctx.spec["frames"], frame, stride, needs_sequence(norm))
        base = self._base_scores(seq, frame)
        memory = None
        seqrows = []
        res = None
        plan = None
        rec_focus = app_focus = None
        mem_in = None
        for k, f in enumerate(frames):
            cached = self.cache.frames[(seq, f)]
            if self.tier is not None and k + 1 < len(frames):   # overlap the next frame's host -> GPU copy
                self.tier.prefetch((seq, frames[k + 1]), protect=(seq, f))
            rel = None
            if k > 0 and stride > 1:
                rel = stride_rel(self.cache.ego, seq, frames[k - 1], f)
            recorded = rel if rel is not None else self.cache.ego.get((seq, f))
            plan = plan_replay(norm, self.info, is_focus=(f == frame), base_scores=base,
                               num_query=int(self.fh._num_query), learned_start=self._learned_start())
            if f == frame:
                rec_focus = recorded
                if plan["ego"] is not None:
                    app_focus, _ch = effective_rel(recorded, plan["ego"])
                mem_in = memory if k > 0 else cached.get("mem")
            res, memory = self._replay(cached, plan, memory if k > 0 else None, rel)
            if f != frame:
                seqrows.append({"index": f, "replayed": True})
        if plan is None or res is None:   # replay_frames always contains the focus frame
            raise RuntimeError(f"frame {frame} was not replayed")
        st = state_from_raw(res["raw"], self.cache.frames[(seq, frame)]["gt"], plan["cleared"])
        apply_disabled(st, plan["disabled"])
        st["records"] = plan["records"]
        st["guard"] = res["guard"]
        st["sequence"] = seqrows
        st["notes"] = [f"head-only replay of {len(frames)} frame(s) in {1000 * (time.perf_counter() - t0):.0f} ms"]
        st["ego"] = ego_readouts(rec_focus, app_focus, frame)
        if app_focus is not None and rec_focus is not None:
            pts = _memory_points(mem_in, int(self.info["memory_size"]))
            if pts is not None:
                st["memory_shift"] = dict(EGO.memory_shift(pts[0], pts[1], rec_focus[0], rec_focus[1], app_focus[0],
                                                           app_focus[1], slot0=int(self.info["memory_start"])),
                                          frame=frame, order="largest shift first (memory state of the last frame)")
            st["notes"].append("ego motion / Δt: only rel_odometry of the head input was replaced "
                               f"({P.describe(plan['ego']['ego']) if plan['ego'] and plan['ego']['ego'] else 'Δt only'})")
        return st

    def _base_scores(self, seq: str, frame: int) -> list[float]:
        base = self.cache.frames[(seq, frame)].get("base_scores")
        if base is None:
            r, _ = self._replay(self.cache.frames[(seq, frame)], plan_replay([], self.info, is_focus=True,
                                base_scores=[0.0] * self.info["num_slots"], num_query=int(self.fh._num_query),
                                learned_start=self._learned_start()))
            ls = r["raw"]["layer_score"][-1]
            base = [float(v) for v in (ls.tolist() if hasattr(ls, "tolist") else ls)]
            self.cache.frames[(seq, frame)]["base_scores"] = base
        return base

    # ---- batched ablation replay (W31) -----------------------------------------------------------------------
    def evaluate_many(self, ctx: _Ctx, frame: int, norms: list, params_list: list) -> list[dict]:
        """Several what-if variants of one frame (the live sweep). Variants that are one attribution row each (a
        dropped feature map / sensor group on one slot or globally, or no hook at all) and need no sequence replay
        run as the rows of batched head forwards: ``replay_batch`` rows per forward (inputs expanded along the
        batch axis, the memory state copied per row; rows are independent), CUDA OOM halves the batch
        (``vram_tier.oom_retry`` via ``_guarded``). The first batched replay of the engine carries an un-ablated probe
        row that must reproduce the B = 1 base scores (as the capture's attribution, ``explain.attrib``), else
        batching is switched off. Every other variant, and all of them when batching is off, go through
        :meth:`evaluate`. The states equal the sequential ones (tests/live/test_batched_replay.py)."""
        import time

        seq = ctx.spec["seq"]
        out: list[dict | None] = [None] * len(norms)
        base = self._base_scores(seq, frame)
        rows, idx, plans = [], [], []
        for k, (norm, prm) in enumerate(zip(norms, params_list, strict=True)):
            if needs_sequence(norm) or int(prm.get("stride", 1)) != 1:
                continue
            plan = plan_replay(norm, self.info, is_focus=True, base_scores=base, num_query=int(self.fh._num_query),
                               learned_start=self._learned_start())
            row = _single_attrib_row(plan)
            if row is None and _noop_plan(plan):
                row = {"slot": None, "spec": None}
            if row is None:
                continue
            rows.append(row)
            idx.append(k)
            plans.append(plan)
        if len(rows) >= 2 and self.replay_batch > 1 and self.batched_ok is not False:
            t0 = time.perf_counter()
            res = self._replay_rows(self.cache.frames[(seq, frame)], rows, base)
            if res is not None:
                raws, guard, sizes = res
                ms = 1000 * (time.perf_counter() - t0)
                gt = self.cache.frames[(seq, frame)]["gt"]
                rec = self.cache.ego.get((seq, frame))
                shape = "/".join(str(x) for x in sizes)
                for k, raw, plan in zip(idx, raws, plans, strict=True):
                    st = state_from_raw(raw, gt, plan["cleared"])
                    st["records"] = plan["records"]
                    st["guard"] = guard
                    st["sequence"] = []
                    st["notes"] = [f"head-only replay of 1 frame(s) in {ms:.0f} ms (batched: {len(rows)} variants "
                                   f"in {len(sizes)} forward(s) of {shape} rows)"]
                    st["ego"] = ego_readouts(rec, None, frame)
                    out[k] = st
        return [o if o is not None else self.evaluate(ctx, frame, norms[k], params_list[k]) for k, o in enumerate(out)]

    def _replay_rows(self, cached: dict, rows: list[dict], base: list[float]) -> tuple[list, Any, list] | None:
        """(raw per row, weight-guard result, rows per forward) of a batched replay, or None when the probe row does
        not reproduce the B = 1 baseline (batching then stays off for this engine)."""
        probe = self.batched_ok is None
        run_rows = [{"slot": None, "spec": None}, *rows] if probe else rows
        sizes: list[int] = []

        def run(b: int) -> list:
            sizes.clear()
            raws: list = []
            step = max(1, int(b))
            for i in range(0, len(run_rows), step):
                chunk = run_rows[i:i + step]
                sizes.append(len(chunk))
                raws.extend(self._rows_forward(cached, chunk))
            return raws

        raws = self._guarded(run, batched=True)
        guard = self.guard.check("replay (batched)")
        if probe:
            ls = raws[0]["layer_score"][-1]
            got = [float(v) for v in (ls.tolist() if hasattr(ls, "tolist") else ls)]
            diff = max((abs(a - b) for a, b in zip(got, base, strict=False)), default=0.0)
            self.gpu_stats["batched_probe_max_abs"] = diff
            self.batched_ok = diff <= 1e-3
            if not self.batched_ok:
                self.gpu_stats["batched_fallback"] = f"probe row differs from the B=1 baseline by {diff:g}"
                return None
            raws = raws[1:]
            sizes[0] -= 1
        self.gpu_stats["batched_replays"] = self.gpu_stats.get("batched_replays", 0) + 1
        return raws, guard, sizes

    def _rows_forward(self, cached: dict, rows: list[dict]) -> list[dict]:
        """One head forward with ``len(rows)`` batch rows (row r = attribution row ``rows[r]``) -> raw per row."""
        import torch
        from gtdebug_capture.explain.attrib import _Interventions, tree_expand
        from gtdebug_capture.explain.dn import tree_clone

        k = len(rows)
        gt = T.GpuTimer.for_device(self.device)
        with gt.span("gpu_h2d", f"head input x{k}"):
            inp = _to(cached["inp"], self.device)
            if hasattr(inp, "_replace"):
                inp = inp._replace(gt=None)
            mem = _to(cached["mem"], self.device)
            inp_k = tree_expand(inp, k)
            mem_k = tree_expand(tree_clone(mem), k, copy_tensors=True) if mem is not None else None
        n = int(self.info["num_slots"])
        with (torch.no_grad(), self.autocast, _RowCapture(self.hooks, self.fh, k) as cap,
              _Interventions(self.fh, rows, num_slots=n), gt.span("gpu_compute", f"head replay B={k}")):
            self.fh(inp_k, mem_k)
        if self.sync is not None:
            self.sync()
        with gt.span("gpu_d2h", f"captured outputs x{k}"):
            raws = cap.raws()
        gt.flush()
        return raws

    def _learned_start(self) -> int:
        for g in self.info["slot_groups"]:
            if g["kind"] == "learned":
                return int(g["start"])
        return 0


def _same_state(a: Any, b: Any) -> bool:
    from gtdebug_capture.explain.runtime import _state_fp

    return _state_fp(a) == _state_fp(b)


def _to(x: Any, device: Any) -> Any:
    """Move every tensor of a pytree to ``device`` (NamedTuples / dataclasses / containers)."""
    import dataclasses

    import torch

    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*(_to(v, device) for v in x))
    if isinstance(x, (list, tuple)):
        return type(x)(_to(v, device) for v in x)
    if isinstance(x, dict):
        return {k: _to(v, device) for k, v in x.items()}
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return dataclasses.replace(x, **{f.name: _to(getattr(x, f.name), device) for f in dataclasses.fields(x) if f.init})
    return x


def _rel_list(inp: Any) -> list:
    return inp.rel_odometry.relative_ego_poses[0].double().cpu().tolist()


def _rel_dt(inp: Any) -> float:
    return float(inp.rel_odometry.relative_ego_pose_timestamps_s.reshape(-1)[0])


def _rel_from(inp: Any, pose: list, dt: float) -> Any:
    """The head input's rel_odometry with ``relative_ego_poses`` = pose (B = 1), the timestamps = dt and, when the
    container has it, ``relative_ego_poses_curr_to_prev`` = inv(pose) (``RelativeEgoMotionData.create``)."""
    import dataclasses

    import torch

    ro = inp.rel_odometry
    ref = ro.relative_ego_poses
    p = torch.tensor(EGO.as4(pose), dtype=ref.dtype, device=ref.device).reshape(1, 4, 4).expand_as(ref).clone()
    t = torch.full_like(ro.relative_ego_pose_timestamps_s, float(dt))
    kw = {"relative_ego_poses": p, "relative_ego_pose_timestamps_s": t}
    inv = getattr(ro, "relative_ego_poses_curr_to_prev", None)
    if inv is not None:
        kw["relative_ego_poses_curr_to_prev"] = torch.tensor(EGO.inv_rigid(EGO.as4(pose)), dtype=inv.dtype,
                                                             device=inv.device).reshape(1, 4, 4).expand_as(inv).clone()
    return ro._replace(**kw) if hasattr(ro, "_replace") else dataclasses.replace(ro, **kw)


def _memory_points(mem: Any, n: int) -> tuple[list, list | None] | None:
    """Last-frame reference points / velocities of the first ``n`` memory tokens (memory_state, B = 1)."""
    rp = getattr(mem, "reference_points", None) if mem is not None else None
    if rp is None:
        return None
    pts = rp[0, :n].double().cpu().tolist()
    v = getattr(mem, "velocities", None)
    return pts, (v[0, :n].double().cpu().tolist() if v is not None else None)


def _hardware_setup(args: Any, device: Any, run_dir: Any) -> tuple[dict, Any, Any]:
    """(hardware plan, TieredHeadCache or None, cuda synchronize or None) for build_engine."""
    import torch

    from .hwprofile import plan
    hw: dict[str, Any]
    try:
        hw = plan()
    except Exception as e:   # detection must never stop the model server
        hw = {"error": f"{type(e).__name__}: {e}", "replay_batch": 1, "vram_budget_bytes": 0, "host_budget_bytes": 0,
              "min_free_vram_bytes": 1536 * 2**20, "cuda_sync_timeout_s": 30.0}
    cuda = device.type == "cuda" and torch.cuda.is_available()
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else None
    tier = None
    if getattr(args, "cache_device", "cpu") == "auto":
        from .vram_tier import TieredHeadCache, TorchOps
        disk = os.path.join(str(run_dir), "head_cache") if run_dir else None
        tier = TieredHeadCache(TorchOps(device), vram_budget_bytes=int(hw.get("vram_budget_bytes", 0)) if cuda else 0,
                               host_budget_bytes=max(int(hw.get("host_budget_bytes", 0)), 2 * 2**30),
                               min_free_vram_bytes=int(hw.get("min_free_vram_bytes", 0)), disk_dir=disk, pinned=cuda)
    return hw, tier, sync


def build_engine(args: Any) -> tuple[ModelEngine, dict]:
    """Load the model like ``run_capture.main`` and return (engine, layout info). GPU machine only."""
    import torch
    from gtdebug_capture import run_capture as rc
    from gtdebug_capture import safety
    from gtdebug_capture.hooks import CaptureHooks, find_sparse_heads
    from gtdebug_capture.integ_ref.batch import ReferenceBatch
    from gtdebug_capture.integ_ref.runtime import ReferenceRuntime

    from .safety import WeightGuard

    layout = safety.resolve_layout()
    run_dir = args.output_root_path
    safety.apply_isolation(run_dir, reference=layout.reference, workspace_root=layout.output_root)
    runtime = ReferenceRuntime()
    config, notes = runtime.build_config(args, run_dir, layout.reference)
    module, sd_tasks, backend = runtime.build(config)
    if args.checkpoint:
        runtime.load_weights(module, args.checkpoint, args.allow_partial_checkpoint)
    device = torch.device(args.device)
    module.to(device)
    module.eval()
    heads = {tid: (path, head) for tid, path, head in find_sparse_heads(backend.model)}
    tid = (args.task or [next(iter(heads))])[0]
    path, head = heads[tid]
    hooks = CaptureHooks(backend.model, level="standard", head=head, head_path=path)
    hooks.register()
    autocast, precision = runtime.autocast(config, args.device, args.no_autocast)
    hw, tier, sync = _hardware_setup(args, device, run_dir)
    want = getattr(args, "precision_mode", "auto")
    if not args.no_autocast and str(args.device).startswith("cuda") and want != "config":
        from .hwprofile import autocast_for, clamp_precision
        if want == "auto":   # the config's precision, lowered to what the GPU supports (bf16 -> fp16 -> fp32)
            eff, why = clamp_precision(str(precision), hw.get("compute_cap"))
        else:
            eff, why = want, f"--live-precision {want}"
        autocast = autocast_for(eff, args.device)
        hw.setdefault("reasons", {})["autocast"] = why
        hw["autocast"] = eff
    guard = WeightGuard(head)
    seq_ids: dict[str, str] = {}
    taken: set[str] = set()

    def batches(seq: str):
        for name, idx, batch in rc.iterate_batches(config, args):
            sid = seq_ids.setdefault(name, rc.sanitize_seq_id(name, taken))
            if sid == seq:
                yield name, idx, batch

    eng = ModelEngine(run_id=args.run_id or args.config_name, module=module, head=head, hooks=hooks, args=args,
                      config=config, guard=guard, autocast=autocast, device=device, cache_device=args.cache_device,
                      batches=batches, tier=tier, hw=hw, sync=sync)
    # Limitation: no resolver ties the served run id to a directory here, so the run is looked up under
    # <output root>/artifacts/runs/<run id> (where captures write); a run kept elsewhere gets no warning.
    man = Path(layout.output_root) / "artifacts" / "runs" / str(args.run_id or "") / "manifest.json"
    if args.run_id and man.is_file():   # the model built above runs with the model default k (no radar knob here)
        from gtdebug_capture import radar_frames as rf
        with contextlib.suppress(OSError, ValueError):
            note = rf.what_if_note(json.loads(man.read_text(encoding="utf-8")))
            if note:
                eng.extra_notes.append(note)
                print(f"WARNING: {note}", file=sys.stderr)
    # model info from one warm-up frame (same fields as the capture manifest)
    first_seq = None
    raw: dict = {}
    for name, _idx, batch in rc.iterate_batches(config, args):
        first_seq = name
        with torch.no_grad(), autocast:
            hooks.reset_frame()
            module.predict_step(ReferenceBatch().to_device(module, batch, device), 0)
            raw = hooks.pop_frame()
        break
    if first_seq is None:
        raise SystemExit("no data frames")
    eng.info = engine_info(config, args, tid, sd_tasks[tid], hooks, raw, head)
    return eng, {"task_id": tid, "notes": notes}


def engine_info(config: Any, args: Any, tid: Any, sd_task: Any, hooks: Any, raw: dict, head: Any) -> dict:
    """Model info (protocol.model_info) from one captured frame: the What-if model server and head_replay."""
    from gtdebug_capture import run_capture as rc
    from gtdebug_capture.explain.contrib import map_groups
    from gtdebug_capture.profiles import load_profiles, match_profile

    _profile, pnotes = match_profile(args.config_name, load_profiles(args.profiles))
    mf = rc.model_fields(config, args, tid, sd_task, hooks, raw, pnotes)
    groups = map_groups(mf["feature_maps"])
    gname = {}
    for g, idxs in groups.items():
        for i in idxs:
            gname[i] = "camera" if g == "camera_all" else g
    caps = mf.get("capabilities", {})
    mem_group = next((g for g in mf["slot_groups"] if g["kind"] == "memory"), None)
    tc = rc.task_config(config, tid)
    return P.model_info(
        num_slots=int(raw["num_slots"]), num_layers=int(mf["num_layers"]), classes=mf["classes"],
        feature_maps=[{"id": f["id"], "group": gname.get(i, "other")} for i, f in enumerate(mf["feature_maps"])],
        slot_groups=mf["slot_groups"], memory_start=mem_group["start"] if mem_group else int(raw["num_slots"]),
        memory_size=mem_group["count"] if mem_group else 0, temporal=bool(caps.get("temporal_memory")),
        self_attention=True, score_threshold=float(getattr(tc, "eval_objectness_threshold", 0.3) or 0.3),
        top_k=int(getattr(head._fusion_head, "_max_num_detections", 0) or 0) or None, bev_range=mf["bev_range"])
