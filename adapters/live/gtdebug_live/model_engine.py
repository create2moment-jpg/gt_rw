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
     - ego-pose perturbation: ``rel_odometry.relative_ego_poses`` of the focus frame left-multiplied by the
       perturbation (memory propagation, ``_temporal_alignment``, ``fusion_head.py:1249-1303``);
     - stride k: sequential head replay over the range with the output memory of frame t fed into t+k and the
       relative ego poses / timestamps of the skipped frames composed (needs the memory-chain check, VALIDATION.md L4).
4. Guard: ``WeightGuard`` (param fingerprint) after every replay; no optimizer exists; never ``.backward()``.

Not possible head-only (clear error): calibration perturbation (sensor features are computed by the encoders).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from . import protocol as P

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


def compose_rel_poses(rels: Sequence[Sequence[Sequence[float]]]) -> list[list[float]]:
    """Relative pose last -> current over several steps: ``rels`` in time order (each maps frame t-1 -> t), result
    maps the first frame's predecessor -> the last frame: ``R_n · ... · R_1``."""
    from gtdebug_capture.convert import matmul4

    out = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for r in rels:
        out = matmul4(r, out)
    return out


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
    return any(n["scope"] == "all" and n["op"] in ("scale_input", "calib_perturb") for n in norm) or \
        any(n["op"] == "stride" and n["value"] > 1 for n in norm)


def plan_replay(norm: Sequence[dict], info: dict, *, is_focus: bool, base_scores: Sequence[float],
                num_query: int, learned_start: int) -> dict:
    """What the replay hooks must do for one frame (pure; unit-tested)."""
    plan: dict[str, Any] = {"scale": [], "zero_slots": set(), "zero_all_memory": False, "moves": {},
                            "embed_moves": {}, "blocked": [], "ego": None, "records": [], "cleared": set()}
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
        elif op == "ego_perturb":
            plan["ego"] = perturbation_matrix(n["translation"], n["yaw_deg"])
    return plan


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

    def __enter__(self) -> "LiveHooks":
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
            if p["blocked"]:
                self.handles.append(layer._hybrid_attn.register_forward_pre_hook(self._sattn_pre, with_kwargs=True))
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
        old = kwargs.get("attn_mask")
        if old is not None:
            mask = mask | old.bool()
        return args, dict(kwargs, attn_mask=mask)


def _single_attrib_row(plan: dict) -> dict | None:
    """The plan as one ``attrib._Interventions`` row when it is exactly one drop on one slot / globally."""
    if plan["moves"] or plan["blocked"] or plan["zero_slots"] or plan["zero_all_memory"] or plan["ego"] is not None:
        return None
    if len(plan["scale"]) != 1 or plan["scale"][0]["scale"] != 0.0:
        return None
    it = plan["scale"][0]
    if it["slots"] is not None and len(it["slots"]) != 1:
        return None
    spec = {"name": "live", "maps": it["maps"], "no_self_attn": False, "no_memory_input": False,
            "no_prev_query": False, "global": it["slots"] is None, "memory_only": False}
    return {"slot": None if it["slots"] is None else it["slots"][0], "spec": spec}


class FrameCache:
    """Cached head inputs per (seq, frame) of the model server's data (filled by running the full model)."""

    def __init__(self, engine: "ModelEngine") -> None:
        self.e = engine
        self.frames: dict[tuple[str, int], dict] = {}
        self.chain_ok: dict[str, bool] = {}

    def ensure(self, seq: str, frames: Sequence[int]) -> None:
        missing = [f for f in frames if (seq, f) not in self.frames]
        if missing:
            self.e.fill(seq, set(frames), max(frames))


class _Ctx:
    def __init__(self, spec: dict, info: dict, unsupported: dict, notes: list):
        self.spec, self.info, self.unsupported, self.notes = spec, info, unsupported, notes


class ModelEngine:
    """``evaluate`` = head-only replay with ``LiveHooks``; see the module docstring."""

    name = "model"

    def __init__(self, *, run_id: str, module: Any, head: Any, hooks: Any, args: Any, config: Any,
                 info: dict | None = None, guard: Any = None, autocast: Any = None, device: Any = None,
                 cache_device: str = "cpu", batches=None) -> None:
        self.run_id = run_id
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

    def describe(self) -> dict:
        return {"engine": self.name, "run": self.run_id, "unsupported": MODEL_UNSUPPORTED, "notes": MODEL_NOTES,
                "guard": "parameter fingerprint after every replay (gtdebug_capture.explain.attrib)"}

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
        return _Ctx(spec, self.info, self.unsupported(spec["seq"]), list(MODEL_NOTES))

    # ---- caching pass (full model) --------------------------------------------------------------------------
    def fill(self, seq: str, wanted: set[int], last: int) -> None:
        """Run the model from the sequence start to ``last``; keep head inputs of ``wanted`` frames."""
        import torch

        from gtdebug_capture.explain.dn import tree_clone
        from gtdebug_capture.run_capture import extract_gt, transfer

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
                    batch = transfer(self.module, batch, self.device)
                    self.hooks.reset_frame()
                    self.module.predict_step(batch, k)
                    self.hooks.pop_frame()
                    if prev_out is not None and buf.get("mem") is not None:
                        chain.append(_same_state(prev_out, buf["mem"]))
                    prev_out = tree_clone(buf["mem_out"]) if buf.get("mem_out") is not None else None
                    if k in wanted:
                        gt, ts = extract_gt(batch)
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

        inp = _to(cached["inp"], self.device)
        if hasattr(inp, "_replace"):
            inp = inp._replace(gt=None)  # no DN branch in a live replay
        rel = rel_override
        if plan["ego"] is not None:
            rel = _perturb_rel(rel if rel is not None else inp.rel_odometry, plan["ego"])
        if rel is not None:
            inp = inp._replace(rel_odometry=rel)
        mem = tree_clone(memory if memory is not None else _to(cached["mem"], self.device))
        self.hooks.reset_frame()
        row = _single_attrib_row(plan)
        n = int(self.info["num_slots"])
        with torch.no_grad(), self.autocast:
            if row is not None:  # exactly the attribution replay of the capture (reused, not re-implemented)
                with _Interventions(self.fh, [row], num_slots=n):
                    out = self.fh(inp, mem)
            else:
                with LiveHooks(self.fh, plan, num_slots=n):
                    out = self.fh(inp, mem)
        raw = self.hooks.pop_frame()
        guard = self.guard.check("replay")
        return {"raw": raw, "guard": guard}, out[2]

    def evaluate(self, ctx: _Ctx, frame: int, norm: list, params: dict) -> dict:
        import time

        seq = ctx.spec["seq"]
        t0 = time.perf_counter()
        stride = int(params.get("stride", 1))
        frames = replay_frames(ctx.spec["frames"], frame, stride, needs_sequence(norm))
        base = self.cache.frames[(seq, frame)].get("base_scores")
        if base is None:
            r, _ = self._replay(self.cache.frames[(seq, frame)], plan_replay([], self.info, is_focus=True,
                                base_scores=[0.0] * self.info["num_slots"], num_query=int(self.fh._num_query),
                                learned_start=self._learned_start()))
            base = [float(v) for v in r["raw"]["layer_score"][-1].tolist()]
            self.cache.frames[(seq, frame)]["base_scores"] = base
        memory = None
        seqrows = []
        res = None
        plan = None
        for k, f in enumerate(frames):
            cached = self.cache.frames[(seq, f)]
            rel = None
            if k > 0 and stride > 1:
                rels = [_rel_list(self.cache.frames[(seq, g)]["inp"]) for g in range(frames[k - 1] + 1, f + 1)
                        if (seq, g) in self.cache.frames]
                rel = _rel_from(cached["inp"], compose_rel_poses(rels), sum(_rel_dt(self.cache.frames[(seq, g)]["inp"])
                                for g in range(frames[k - 1] + 1, f + 1) if (seq, g) in self.cache.frames))
            plan = plan_replay(norm, self.info, is_focus=(f == frame), base_scores=base,
                               num_query=int(self.fh._num_query), learned_start=self._learned_start())
            res, memory = self._replay(cached, plan, memory if k > 0 else None, rel)
            if f != frame:
                seqrows.append({"index": f, "replayed": True})
        st = state_from_raw(res["raw"], self.cache.frames[(seq, frame)]["gt"], plan["cleared"])
        st["records"] = plan["records"]
        st["guard"] = res["guard"]
        st["sequence"] = seqrows
        st["notes"] = [f"head-only replay of {len(frames)} frame(s) in {1000 * (time.perf_counter() - t0):.0f} ms"]
        return st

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
    import dataclasses

    import torch

    ro = inp.rel_odometry
    p = torch.tensor(pose, dtype=ro.relative_ego_poses.dtype, device=ro.relative_ego_poses.device)[None]
    t = torch.full_like(ro.relative_ego_pose_timestamps_s, dt)
    kw = {"relative_ego_poses": p, "relative_ego_pose_timestamps_s": t}
    return ro._replace(**kw) if hasattr(ro, "_replace") else dataclasses.replace(ro, **kw)


def _perturb_rel(ro: Any, m: list) -> Any:
    import dataclasses

    import torch

    T = torch.tensor(m, dtype=ro.relative_ego_poses.dtype, device=ro.relative_ego_poses.device)
    p = T @ ro.relative_ego_poses
    return ro._replace(relative_ego_poses=p) if hasattr(ro, "_replace") else dataclasses.replace(ro, relative_ego_poses=p)


def build_engine(args: Any) -> tuple[ModelEngine, dict]:
    """Load the model like ``run_capture.main`` and return (engine, layout info). GPU machine only."""
    import torch

    from gtdebug_capture import run_capture as rc
    from gtdebug_capture import safety
    from gtdebug_capture.hooks import CaptureHooks, find_sparse_heads
    from gtdebug_capture.profiles import load_profiles, match_profile

    from .safety import WeightGuard

    layout = safety.resolve_layout()
    run_dir = args.output_root_path
    safety.apply_isolation(run_dir, reference=layout.reference, workspace_root=layout.output_root)
    config, notes = rc.build_config(args, run_dir, layout.reference)
    module, sd_tasks, backend = rc.build_inference_module(config)
    if args.checkpoint:
        rc.load_weights(module, args.checkpoint, args.allow_partial_checkpoint)
    device = torch.device(args.device)
    module.to(device)
    module.eval()
    heads = {tid: (path, head) for tid, path, head in find_sparse_heads(backend.model)}
    tid = (args.task or [next(iter(heads))])[0]
    path, head = heads[tid]
    hooks = CaptureHooks(backend.model, level="standard", head=head, head_path=path)
    hooks.register()
    autocast, _precision = rc.autocast_context(config, args.device, args.no_autocast)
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
                      batches=batches)
    # model info from one warm-up frame (same fields as the capture manifest)
    first_seq = None
    for name, idx, batch in rc.iterate_batches(config, args):
        first_seq = name
        with torch.no_grad(), autocast:
            hooks.reset_frame()
            module.predict_step(rc.transfer(module, batch, device), 0)
            raw = hooks.pop_frame()
        break
    if first_seq is None:
        raise SystemExit("no data frames")
    _profile, pnotes = match_profile(args.config_name, load_profiles(args.profiles))
    mf = rc.model_fields(config, args, tid, sd_tasks[tid], hooks, raw, pnotes)
    from gtdebug_capture.explain.contrib import map_groups

    groups = map_groups(mf["feature_maps"])
    gname = {}
    for g, idxs in groups.items():
        for i in idxs:
            gname[i] = "camera" if g == "camera_all" else g
    caps = mf.get("capabilities", {})
    mem_group = next((g for g in mf["slot_groups"] if g["kind"] == "memory"), None)
    tc = rc.task_config(config, tid)
    eng.info = P.model_info(
        num_slots=int(raw["num_slots"]), num_layers=int(mf["num_layers"]), classes=mf["classes"],
        feature_maps=[{"id": f["id"], "group": gname.get(i, "other")} for i, f in enumerate(mf["feature_maps"])],
        slot_groups=mf["slot_groups"], memory_start=mem_group["start"] if mem_group else int(raw["num_slots"]),
        memory_size=mem_group["count"] if mem_group else 0, temporal=bool(caps.get("temporal_memory")),
        self_attention=True, score_threshold=float(getattr(tc, "eval_objectness_threshold", 0.3) or 0.3),
        top_k=int(getattr(head._fusion_head, "_max_num_detections", 0) or 0) or None, bev_range=mf["bev_range"])
    return eng, {"task_id": tid, "notes": notes}
