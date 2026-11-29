"""Explain capture runtime (GPU machine): registers the read-only explain hooks on one SparseDetectionHead through
``CaptureHooks.add_explain_hook`` (suspension-aware) and finishes every frame into schema-1.3 tensors.

Hook points (paths relative to the head; SD = .../multimodal/tasks/sparse_detection):

==========================================================  =====================================  =========
path                                                        purpose                                flag
==========================================================  =====================================  =========
``(head)`` pre-hook (kwargs)                                ``temporal_state.is_first_frame``       matching
``_data_hook`` forward                                      ``SparseDetectionGT`` (``SD/head.py:723-744``) matching/dn
``_fusion_head`` pre-hook                                   cached ``FusionHeadInput`` + memory clone dn/attrib
``_fusion_head`` forward                                    ``FusionHeadOutput`` and new memory     all
``_fusion_head._track_id_manager`` pre/forward              TrackIdManager in/out (cloned in)       topk
``_fusion_head._memory_manager`` forward (kwargs)           memory scores / selection               topk
``..._layers[i]._cross_attn`` forward (kwargs)              exact contributions (``contrib.py``)    contrib
``..._layers[i]._cross_attn._output_proj`` pre-hook         actual projection input (check)         contrib
``..._layers[i]._hybrid_attn`` forward                      self-attn delta, attention for rollout  contrib/attrib
==========================================================  =====================================  =========

All hooks return None. Re-computations inside hooks and all replays run under ``hooks.suspended()``.
"""

from __future__ import annotations

from typing import Any

from . import ExplainFlags, filter_tensors
from .attrib import ablation_specs, assert_unchanged, changed_entries, param_fingerprint, select_slots


class ExplainCapture:
    def __init__(self, hooks: Any, flags: ExplainFlags, *, task: Any = None, task_config: Any = None,
                 device: Any = None, verify_loss: bool = False) -> None:
        self.hooks = hooks
        self.verify_loss = verify_loss  # equivalence: also run the full loss forward and compare its assignment
        self.flags = flags
        self.task = task
        self.tc = task_config
        self.device = device
        self.b = hooks.b
        self._buf: dict[str, Any] = {}
        self._loss = None
        self.produced: set[str] = set()
        self.manifest_extra: dict[str, Any] = {}
        self.notes: list[str] = []

    # ---------------------------------------------------------------------------------------------- register
    def register(self) -> None:
        from .dn import tree_clone

        h, f = self.hooks, self.flags
        head = h.head
        fh = h.fusion_head
        self.fh = fh
        need_cache = f.dn or f.attrib
        need_gt = f.matching or f.dn

        if need_gt and head._data_hook is not None:
            def head_pre(module: Any, args: tuple, kwargs: dict) -> None:
                ts = kwargs.get("temporal_state", args[2] if len(args) > 2 else None)
                iff = getattr(ts, "is_first_frame", None) if ts is not None else None
                self._buf["is_first_frame"] = iff.clone() if iff is not None else None

            h.add_explain_hook(head, "(head)", head_pre, "SD/head.py:527-605", pre=True, with_kwargs=True)

            def on_data(module: Any, args: tuple, output: Any) -> None:
                self._buf["sd_gt"] = output.gt

            h.add_explain_hook(head._data_hook, "_data_hook", on_data, "SD/head.py:704-745")

        def fh_pre(module: Any, args: tuple) -> None:
            if need_cache:
                self._buf["fh_input"] = args[0]
                self._buf["mem_pre"] = tree_clone(args[1]) if args[1] is not None else None

        def fh_post(module: Any, args: tuple, output: Any) -> None:
            self._buf["fho"] = output[0]
            self._buf["mem_new"] = output[2]

        h.add_explain_hook(fh, "_fusion_head", fh_pre, "SD/fusion_head.py:879-904", pre=True)
        h.add_explain_hook(fh, "_fusion_head", fh_post, "SD/fusion_head.py:1144-1166")

        if f.topk and fh.memory_manager is not None:
            tim = fh._track_id_manager

            def tim_pre(module: Any, args: tuple) -> None:  # inputs are modified in place by the manager
                self._buf["tim_prev_ids"] = args[1].clone()
                self._buf["tim_prev_misses"] = args[2].clone()

            def tim_post(module: Any, args: tuple, output: Any) -> None:
                self._buf["tim_post_ids"] = output[0].clone()
                self._buf["tim_post_misses"] = output[1].clone()

            h.add_explain_hook(tim, "_fusion_head._track_id_manager", tim_pre, "track_id_manager.py:58-101", pre=True)
            h.add_explain_hook(tim, "_fusion_head._track_id_manager", tim_post, "track_id_manager.py:58-101")

            def on_mm(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
                self._buf["mm_kwargs"] = {"scores": kwargs["scores"], "track_indices": kwargs["track_indices"],
                                          "selection_indices": kwargs.get("selection_indices")}

            h.add_explain_hook(fh._memory_manager, "_fusion_head._memory_manager", on_mm,
                               "memory_manager.py:416-496", with_kwargs=True)

        dec = fh._transformer_decoder
        num_layers = len(dec._layers) - dec._drop_last_decoder_layers
        for i in range(num_layers):
            layer = dec._layers[i]
            base = f"_fusion_head._transformer_decoder._layers.{i}"
            if f.contrib:
                h.add_explain_hook(layer._cross_attn._output_proj, f"{base}._cross_attn._output_proj",
                                   self._make_proj_pre(i), "deformable_cross_attention.py:612", pre=True)
                h.add_explain_hook(layer._cross_attn, f"{base}._cross_attn", self._make_xattn(i),
                                   "deformable_cross_attention.py:553-614", with_kwargs=True)
            if f.contrib or f.attrib:
                h.add_explain_hook(layer._hybrid_attn, f"{base}._hybrid_attn", self._make_sattn(i),
                                   "transformer.py:163-179")

    def _make_proj_pre(self, layer: int):
        def hook(module: Any, args: tuple) -> None:
            self._buf.setdefault("proj_in", {})[layer] = args[0].detach()

        return hook

    def _make_xattn(self, layer: int):
        def hook(module: Any, args: tuple, kwargs: dict, output: Any) -> None:
            from .contrib import layer_explain

            query = args[0] if args else kwargs["query"]
            proj_in = self._buf.get("proj_in", {}).pop(layer, None)
            n = self._buf.get("num_slots_hint")
            with self.hooks.suspended():
                res = layer_explain(module, query, kwargs["query_pos"], kwargs["reference_points"], kwargs["inputs"],
                                    output, proj_in, b=self.b, num_slots=n)
            self._buf.setdefault("contrib", {})[layer] = res

        return hook

    def _make_sattn(self, layer: int):
        def hook(module: Any, args: tuple, output: Any) -> None:
            from .contrib import self_attn_delta

            if self.flags.contrib:
                self._buf.setdefault("sattn", {})[layer] = self_attn_delta(args, output, b=self.b)
            if self.flags.attrib and len(output) > 1 and output[1] is not None:
                self._buf.setdefault("attn", {})[layer] = output[1][self.b].detach().float()

        return hook

    # ---------------------------------------------------------------------------------------------- per frame
    def reset_frame(self) -> None:
        self._buf = {}

    def _loss_module(self) -> Any:
        if self._loss is None:
            from .matching import build_loss

            self._loss = build_loss(self.task, self.device)
        return self._loss

    def finish_frame(self, raw: dict, frame: dict) -> tuple[dict, dict]:
        """Explain tensors (filtered by flags) and checks for the frame just captured."""
        import torch

        f, buf = self.flags, self._buf
        fho = buf.get("fho")
        tensors: dict[str, tuple] = {}
        checks: dict[str, Any] = {}
        if fho is None:
            return {}, {"explain": "fusion head output not captured"}
        n = int(raw["num_slots"])
        head = self.hooks.head
        fh = self.fh

        if f.logits or f.topk:
            from .scoring import compute_scoring

            tim_io = None
            if "tim_prev_ids" in buf:
                tim_io = {"prev_ids": buf["tim_prev_ids"], "prev_misses": buf["tim_prev_misses"],
                          "post_ids": buf["tim_post_ids"], "post_misses": buf["tim_post_misses"]}
            thr = getattr(self.tc, "eval_objectness_threshold", None) if self.tc is not None else None
            t, c = compute_scoring(fh, head._decoder, fho, b=self.b, score_threshold=thr,
                                   mm_kwargs=buf.get("mm_kwargs"), memory_selected=raw.get("memory_selected_slots"),
                                   tim_io=tim_io, want_logits=f.logits, want_topk=f.topk)
            tensors.update(t)
            checks.update(c)

        if f.contrib and buf.get("contrib"):
            layers = [buf["contrib"][k] for k in sorted(buf["contrib"])]
            for key, name in (("contrib", "q.layer.contrib"), ("contrib_norm", "q.layer.contrib_norm"),
                              ("contrib_bias", "q.layer.contrib_bias"), ("xattn_delta", "q.layer.xattn_delta"),
                              ("sample_oob", "q.layer.sample_oob"), ("sample_feat_stats", "q.layer.sample_feat_stats")):
                st = torch.stack([x[key][-n:] for x in layers])
                dtype = {"sample_oob": "u8", "sample_feat_stats": "f16"}.get(key, "f32")
                tensors[name] = (dtype, st.float().numpy() if dtype != "u8" else st.numpy())
            if buf.get("sattn"):
                tensors["q.layer.sattn_delta"] = ("f32", torch.stack(
                    [buf["sattn"][k][-n:] for k in sorted(buf["sattn"])]).float().numpy())
            worst = {}
            for x in layers:
                for k, v in x["checks"].items():
                    if isinstance(v, float):
                        worst[k] = max(worst.get(k, 0.0), v)
            checks["contrib"] = worst
            checks["contrib_num_maps"] = layers[0]["checks"]["num_maps"]

        if f.matching:
            sd_gt = buf.get("sd_gt")
            if sd_gt is None:
                checks["matching"] = "no SparseDetectionGT in the model inputs (data hook gt is None)"
            else:
                from .matching import compute_matching

                t, man, c = compute_matching(self._loss_module(), fho, sd_gt, buf.get("is_first_frame"),
                                             frame.get("gt") or [], b=self.b, budget=f.cost_budget,
                                             sparse_r=f.sparse_r)
                tensors.update(t)
                checks.update(c)
                self.manifest_extra["matching"] = man
                if self.verify_loss:
                    from .matching import loss_forward_assignment

                    ref = loss_forward_assignment(self._loss_module(), fho, sd_gt, buf.get("is_first_frame"),
                                                  b=self.b)
                    checks["matching_equals_loss_forward"] = (ref == t["m.assign"][1]) if isinstance(ref, list) \
                        else ref

        guard_needed = f.dn or f.attrib
        if guard_needed:
            before = param_fingerprint(head)
            mem_before = _state_fp(buf.get("mem_new"))

        if f.dn:
            sd_gt = buf.get("sd_gt")
            enabled = bool(getattr(head._params.fusion_head_params.denoising_params, "enabled", False))
            if sd_gt is None or buf.get("fh_input") is None:
                checks["dn"] = "no GT / no cached fusion-head input"
            elif not enabled:
                checks["dn"] = "denoising disabled in this model's config (DN never trained); skipped"
            else:
                from .dn import dn_replay

                t, c = dn_replay(fh, buf["fh_input"], buf.get("mem_pre"), sd_gt.fusion, self.hooks,
                                 seed=f.dn_seed, b=self.b, main_last_logits=fho.box_logits[-1])
                tensors.update(t)
                checks.update(c)

        if f.attrib and buf.get("fh_input") is not None:
            from .attrib import run_attribution

            sel = select_slots(frame.get("detections") or [], frame.get("gt") or [], score_thr=f.score_thr,
                               dist_thr=f.dist_thr, max_fp=f.top_fp, max_tp=f.top_tp)
            num_mem = int(raw.get("num_memory", 0))
            specs = self._specs(num_mem)
            mem_slots = set(range(n - num_mem, n))
            attn = [buf["attn"][k] for k in sorted(buf.get("attn", {}))] or None
            t, c = run_attribution(fh, self.hooks, buf["fh_input"], buf.get("mem_pre"),
                                   slots=[s for s, _ in sel], specs=specs, memory_slots=mem_slots, num_slots=n,
                                   chunk=f.chunk, main_fho=fho, attn_layers=attn)
            tensors.update(t)
            checks.update(c)
            checks["attrib_status"] = [st for _, st in sel]
            if attn is None:
                checks["attrib_rollout"] = "no self-attention weights (tracer inactive: use --attention hooks)"

        if guard_needed:
            assert_unchanged(before, param_fingerprint(head), "head parameters/buffers")
            mem_after = _state_fp(buf.get("mem_new"))
            checks["memory_state_unchanged"] = not changed_entries(mem_before, mem_after)
            checks["grads_written"] = _grads(head)
            if checks["grads_written"]:
                raise RuntimeError(f"explain wrote parameter gradients: {checks['grads_written'][:5]}")
            checks["head_module_state"] = str(head.module_state)

        tensors = filter_tensors(tensors, f)
        self.produced.update(k for k in tensors)
        return tensors, checks

    def _specs(self, num_memory: int) -> list[dict]:
        if "ablate" not in self.manifest_extra:
            specs = ablation_specs(self.hooks.meta.feature_maps, has_memory=num_memory > 0, self_attention=True)
            self.manifest_extra["ablate"] = specs
        return self.manifest_extra["ablate"]

    # ---------------------------------------------------------------------------------------------- manifest
    def manifest_fields(self, capabilities: dict) -> dict:
        """``manifest.model`` additions: capability flags (true only when the tensors were produced) and the
        ``explain`` block (flags, cost terms, ablation names, thresholds)."""
        caps = dict(capabilities)
        prefix = {"logits": "q.layer.logits", "topk": "post.", "matching": "m.", "dn": "dn.",
                  "contrib": "q.layer.contrib", "attrib": "x."}
        for flag, pre in prefix.items():
            caps[f"explain_{flag}"] = bool(getattr(self.flags, flag)) and any(p.startswith(pre) for p in self.produced)
        explain: dict[str, Any] = {"flags": self.flags.as_dict()}
        if "matching" in self.manifest_extra:
            explain["matching"] = self.manifest_extra["matching"]
        if "ablate" in self.manifest_extra:
            explain["attrib"] = {"ablate_names": [s["name"] for s in self.manifest_extra["ablate"]],
                                 "ablations": self.manifest_extra["ablate"]}
        fh = self.fh
        explain["tracker"] = {k: getattr(getattr(fh, "_track_id_manager", None), a, None) for k, a in
                              (("high", "_high_score_threshold"), ("low", "_low_score_threshold"),
                               ("miss_tolerance", "_miss_tolerance"))}
        explain["prioritise_tracks"] = bool(getattr(fh, "_prioritise_tracks", False))
        explain["decision_codes"] = {"none": 0, "birth": 1, "continue": 2, "miss": 3, "kill": 4}
        out = {"capabilities": caps, "explain": explain}
        if self.tc is not None and getattr(self.tc, "eval_objectness_threshold", None) is not None:
            out["score_threshold"] = float(self.tc.eval_objectness_threshold)
        return out


def _state_fp(state: Any) -> dict:
    import dataclasses

    import torch

    if state is None:
        return {}
    items = {}
    names = [f.name for f in dataclasses.fields(state)] if dataclasses.is_dataclass(state) else \
        list(getattr(state, "_fields", []))
    for name in names:
        v = getattr(state, name)
        if isinstance(v, torch.Tensor):
            vd = v.detach().double()
            items[name] = (float(vd.sum()), float(vd.abs().sum()))
    return items


def _grads(module: Any) -> list[str]:
    from .attrib import grads_written

    return grads_written(module)
