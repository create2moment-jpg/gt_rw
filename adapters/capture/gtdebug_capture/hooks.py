"""Read-only forward hooks on the reference GT model (GPU machine only; torch imported lazily).

Every hook returns ``None`` (never replaces a module output), detaches what it reads and moves the small
per-frame results to CPU. No graph is retained (the capture loop runs under ``torch.inference_mode()``).
No monkeypatching: only ``nn.Module.register_forward_hook`` (``with_kwargs=True`` where the reference passes
keyword arguments).

Hook points (paths relative to the single ``SparseDetectionHead`` found in the model; file:line in
xtorch_usecases/src/xtorch_usecases/multimodal/tasks/sparse_detection/ unless stated):

=====================================================  ==================================  ==========  ==========
attribute path                                         class                               source      level
=====================================================  ==================================  ==========  ==========
``_data_hook``                                         MultiModalDataHook                  head.py:704-745        minimal (+fm maps: full)
``_fusion_head``                                       FusionHead                          fusion_head.py:879-1166 minimal/standard
``_fusion_head._memory_manager``                       MemoryManager                       memory_manager.py:416-496 minimal
``_fusion_head._position_rescaler``                    PositionRescaler                    fusion_head.py:97-100,991 standard
``_fusion_head._transformer_decoder``                  TransformerDecoder                  transformer.py:271-320 full
``..._transformer_decoder._layers[i]._hybrid_attn``    MultiheadAttentionWithSkipConnection transformer.py:163-179 detailed (tracer active)
``..._layers[i]._cross_attn``                          MultiModalAndLevelDeformableAttention deformable_cross_attention.py:553-614 minimal (layer 0: camera calib)
``..._layers[i]._cross_attn._position_predictor``      PositionPredictor                   deformable_cross_attention.py:185-200 detailed
``..._layers[i]._cross_attn._position_projector``      PositionProjector                   deformable_cross_attention.py:307-361 detailed (V3)
``..._layers[i]._cross_attn._reducer`` (pre-hook)      ReduceConv1x1                       deformable_cross_attention.py:606-610 detailed
``_decoder``                                           InferenceBoxDecoder                 fusion_head.py:571-592 minimal
``..._layers[i]._cross_attn._attention_predictor``     AttentionPredictor                  deformable_cross_attention.py:383-466 detailed (compute_weights only)
``_camera_heads[k]``                                   FocalHead                           head.py:403-419, camera_head.py:40-56 minimal (camera heads only)
=====================================================  ==================================  ==========  ==========

Config-agnostic (decision 0002): one ``CaptureHooks`` per selected ``SparseDetectionHead`` (``find_sparse_heads``
maps heads to task ids through ``TemporalMultiTaskModel.task_heads``, ``xtorch/nn/models/temporal_multi_task.py:48-53,
90-93``). Per-point tensors keep the point axis when P > 1 (schema 1.1 rank rules): sample points ``[Lq, P, 3]``,
sensor norms ``[Lq, P, M]``, cross-attention weights ``[Lq, P, M]``; P = 1 gives the 1.0 shapes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

LEVELS = ("minimal", "standard", "detailed", "full")


def level_rank(level: str) -> int:
    if level not in LEVELS:
        raise ValueError(f"unknown capture level {level!r}; choose from {LEVELS}")
    return LEVELS.index(level)


@dataclass
class HookPoint:
    path: str
    cls: str
    source: str
    level: str
    with_kwargs: bool = False


@dataclass
class FrameMeta:
    """Static-per-run information discovered by the hooks (cameras, feature maps)."""

    cameras: list[dict] = field(default_factory=list)  # [{"id","model","image_size":[W,H],"sensor"}]
    feature_maps: list[dict] = field(default_factory=list)  # [{"id","sensor","kind","stride"}]
    camera_types: list[str] = field(default_factory=list)  # sensor value per camera backbone output (head order)
    radar_proposals: dict = field(default_factory=dict)  # {"num_queries", "score_threshold", "heatmap_hw"} (W38 B7)


def find_sparse_heads(model: Any) -> list[tuple[str, str, Any]]:
    """``[(task_id, module_path, head)]`` for every ``SparseDetectionHead`` in the model, in model order.

    Task ids come from ``model.task_heads`` (ModuleDict keyed by ``task.identifier()``, e.g. ``sparse_detection``,
    ``sparse_detection_camera_only``); heads not reachable that way use the last component of their module path.
    """
    from xtorch_usecases.multimodal.tasks.sparse_detection.head import SparseDetectionHead

    names = {id(m): n for n, m in model.named_modules()}
    by_obj: dict[int, str] = {}
    th = getattr(model, "task_heads", None)
    if th is not None:
        for tid, head in th.items():
            by_obj.setdefault(id(head), str(tid))
    out = []
    for n, m in model.named_modules():
        if isinstance(m, SparseDetectionHead):
            out.append((by_obj.get(id(m), n.rsplit(".", 1)[-1] or "sparse_detection"), names.get(id(m), n), m))
    return out


def all_task_heads(model: Any) -> list[tuple[str, str]]:
    """``[(task_id, head class name)]`` from ``model.task_heads`` (empty if the model has no task dict)."""
    th = getattr(model, "task_heads", None)
    return [(str(t), type(h).__name__) for t, h in th.items()] if th is not None else []


def _stride_number(stride: Any) -> int | None:
    m = re.findall(r"\d+", str(getattr(stride, "name", stride)))
    return int(m[-1]) if m else None


def _first(t: Any, b: int = 0) -> float:
    """Scalar of batch element ``b`` for tensors of shape [B, ...] with a single element per sample."""
    return float(t.reshape(t.shape[0], -1)[b, 0])


class CaptureHooks:
    """Registers read-only forward hooks and collects per-frame captures.

    Usage::

        hooks = CaptureHooks(model, level="detailed")
        hooks.register()
        for batch in data:
            hooks.reset_frame()
            out = run_model(batch)
            raw = hooks.pop_frame()      # dict of CPU numpy arrays / python values
        hooks.remove()
    """

    def __init__(
        self,
        model: Any,
        level: str = "standard",
        *,
        attn_topk: int = 8,
        fm_max_hw: tuple[int, int] = (192, 384),
        batch_index: int = 0,
        head: Any = None,
        head_path: str | None = None,
        aux_topk: int = 10,
        aux_min_score: float = 0.3,
    ) -> None:
        self.model = model
        self._given_head = head
        self._given_head_path = head_path
        self.aux_topk = aux_topk
        self.aux_min_score = aux_min_score
        self.level = level
        self.rank = level_rank(level)
        self.attn_topk = attn_topk
        self.fm_max_hw = fm_max_hw
        self.b = batch_index
        # batched capture (run_capture --batch B): the hooks run once per active batch slot, each into its own
        # buffer (self.b / self._buf switched per slot); None = one element (self.b) as before
        self._slots: list[int] | None = None
        self._bufs: dict[int, dict[str, Any]] = {}
        self._handles: list[Any] = []
        self.hook_points: list[HookPoint] = []
        self.meta = FrameMeta()
        self._buf: dict[str, Any] = {}
        self.head = None
        self.num_layers = 0
        self.cross_attn_weights = False
        self.num_points = 1
        self._suspended = False

    # ------------------------------------------------------------------------------------------------------------
    # registration
    # ------------------------------------------------------------------------------------------------------------
    def _resolve(self):
        if self._given_head is not None:
            self.head = self._given_head
            self.head_path = self._given_head_path or type(self.head).__name__
            return self.head
        heads = find_sparse_heads(self.model)
        if len(heads) != 1:
            raise RuntimeError(f"pass head=...: found {len(heads)} SparseDetectionHeads {[t for t, _, _ in heads]}")
        _, self.head_path, self.head = heads[0]
        return self.head

    def _add(
        self, module: Any, path: str, hook: Any, source: str, level: str, *, with_kwargs: bool = False,
        pre: bool = False,
    ) -> None:
        if level_rank(level) > self.rank:
            return
        self._register(module, path, hook, source, level, with_kwargs=with_kwargs, pre=pre)

    def _register(self, module: Any, path: str, hook: Any, source: str, level: str, *, with_kwargs: bool,
                  pre: bool) -> None:
        guarded = self._guard(hook)
        if pre:  # read-only forward PRE-hook: returns None, so the input is not replaced
            handle = module.register_forward_pre_hook(guarded, with_kwargs=with_kwargs)
        elif with_kwargs:
            handle = module.register_forward_hook(guarded, with_kwargs=True)
        else:
            handle = module.register_forward_hook(guarded)
        self._handles.append(handle)
        self.hook_points.append(HookPoint(f"{self.head_path}.{path}", type(module).__name__, source, level, with_kwargs))

    def add_explain_hook(self, module: Any, path: str, hook: Any, source: str, *, with_kwargs: bool = False,
                         pre: bool = False) -> None:
        """Register a read-only explain hook (schema 1.3) independent of the capture level; suspension-aware."""
        self._register(module, path, hook, source, "explain", with_kwargs=with_kwargs, pre=pre)

    def _guard(self, hook: Any):
        """Wrap a hook so that it is a no-op while :meth:`suspended` is active (explain replays / recomputation)."""

        def guarded(*a: Any) -> None:
            if self._suspended:
                return None
            if self._slots is None:
                hook(*a)
                return None  # capture hooks never replace inputs or outputs
            keep_b, keep_buf = self.b, self._buf
            try:
                for b in self._slots:   # one pass per batch slot, each into the slot's own buffer
                    self.b, self._buf = b, self._bufs.setdefault(b, {})
                    hook(*a)
            finally:
                self.b, self._buf = keep_b, keep_buf
            return None

        return guarded

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    def suspended(self):
        """Context manager: all hooks of this object are no-ops inside (used when explain code re-runs reference
        submodules or the fusion head, so the capture buffers are not overwritten)."""
        import contextlib

        @contextlib.contextmanager
        def _ctx():
            prev, self._suspended = self._suspended, True
            try:
                yield self
            finally:
                self._suspended = prev

        return _ctx()

    def register(self) -> list[HookPoint]:
        from xtorch.nn.blocks.reduce_conv import ReduceConv1x1
        from xtorch_usecases.multimodal.tasks.sparse_detection.deformable_cross_attention import (
            MultiModalAndLevelDeformableAttention,
            PositionPredictor,
            PositionProjector,
        )
        from xtorch_usecases.multimodal.tasks.sparse_detection.fusion_head import (
            FusionHead,
            InferenceBoxDecoder,
            PositionRescaler,
        )
        from xtorch_usecases.multimodal.tasks.sparse_detection.head import MultiModalDataHook
        from xtorch_usecases.multimodal.tasks.sparse_detection.memory_manager import MemoryManager
        from xtorch_usecases.multimodal.tasks.sparse_detection.transformer import TransformerDecoder

        if self._handles:
            raise RuntimeError("hooks already registered")
        head = self._resolve()
        fh = head._fusion_head
        assert isinstance(fh, FusionHead), type(fh)
        self.fusion_head = fh

        data_hook = head._data_hook
        if isinstance(data_hook, MultiModalDataHook):
            self._add(data_hook, "_data_hook", self._on_data_hook, "head.py:704-745", "minimal")
        self._add(fh, "_fusion_head", self._on_fusion_head, "fusion_head.py:879-1166", "minimal")
        radar_head = getattr(head, "_radar_head", None)
        if radar_head is not None and getattr(head, "_use_radar_queries", False):
            # the proposals before the reference parks the weak ones at the origin (radar_proposals.py)
            self._add(radar_head, "_radar_head", self._on_radar_head, "head.py:241-319,451-473", "standard")
        if fh.memory_manager is not None:
            mm = fh._memory_manager
            assert isinstance(mm, MemoryManager)
            self._add(mm, "_fusion_head._memory_manager", self._on_memory_manager, "memory_manager.py:416-496",
                      "minimal", with_kwargs=True)
        assert isinstance(fh._position_rescaler, PositionRescaler)
        self._add(fh._position_rescaler, "_fusion_head._position_rescaler", self._on_rescaler,
                  "fusion_head.py:97-100,991", "standard")
        dec = fh._transformer_decoder
        assert isinstance(dec, TransformerDecoder)
        self._add(dec, "_fusion_head._transformer_decoder", self._on_decoder_stack, "transformer.py:271-320", "full")

        num_layers = len(dec._layers) - dec._drop_last_decoder_layers
        self.num_layers = num_layers
        for i in range(num_layers):
            layer = dec._layers[i]
            base = f"_fusion_head._transformer_decoder._layers.{i}"
            self._add(layer._hybrid_attn, f"{base}._hybrid_attn", self._make_attn_hook(i), "transformer.py:163-179",
                      "detailed")
            ca = layer._cross_attn
            assert isinstance(ca, MultiModalAndLevelDeformableAttention)
            if i == 0:
                self._add(ca, f"{base}._cross_attn", self._on_cross_attn_l0, "deformable_cross_attention.py:553-614",
                          "minimal", with_kwargs=True)
            assert isinstance(ca._position_predictor, PositionPredictor)
            self._add(ca._position_predictor, f"{base}._cross_attn._position_predictor", self._make_pos_hook(i),
                      "deformable_cross_attention.py:185-200", "detailed")
            assert isinstance(ca._position_projector, PositionProjector)
            self._add(ca._position_projector, f"{base}._cross_attn._position_projector", self._make_grid_hook(i),
                      "deformable_cross_attention.py:307-361", "detailed")
            if not ca._compute_weights:
                assert isinstance(ca._reducer, ReduceConv1x1)
                self._add(ca._reducer, f"{base}._cross_attn._reducer", self._make_reducer_hook(i, ca._num_pts),
                          "deformable_cross_attention.py:606-610", "detailed", pre=True)
            else:
                # weighted sum (deformable_cross_attention.py:603-605, 640): the reducer is not called, so no
                # sensor_norm; the head-averaged weights are captured instead (q.layer.xattn_w)
                self._add(ca._attention_predictor, f"{base}._cross_attn._attention_predictor",
                          self._make_xattn_hook(i, ca._num_pts), "deformable_cross_attention.py:383-466,640",
                          "detailed")
        self.cross_attn_weights = bool(dec._layers[0]._cross_attn._compute_weights) if num_layers else False
        self.num_points = int(dec._layers[0]._cross_attn._num_pts) if num_layers else 1
        for k, cam_head in enumerate(getattr(head, "_camera_heads", ()) or ()):
            self._add(cam_head, f"_camera_heads.{k}", self._make_camera_head_hook(k), "head.py:403-419",
                      "minimal")
        decoder = head._decoder
        assert isinstance(decoder, InferenceBoxDecoder)
        self._add(decoder, "_decoder", self._on_box_decoder, "fusion_head.py:571-592", "minimal", with_kwargs=True)
        return self.hook_points

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "CaptureHooks":
        self.register()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()

    # ------------------------------------------------------------------------------------------------------------
    # per-frame buffer
    # ------------------------------------------------------------------------------------------------------------
    def set_slots(self, slots: list[int] | None) -> None:
        """Batched capture: capture the batch elements ``slots`` (each popped with ``pop_frame(b)``); None = the
        single element ``self.b`` (batch size 1)."""
        self._slots = list(slots) if slots is not None else None
        self._bufs = {}

    def reset_frame(self) -> None:
        self._buf = {}
        self._bufs = {}

    def pop_frame(self, b: int | None = None) -> dict[str, Any]:
        """Return everything captured since :meth:`reset_frame` as CPU numpy / python values, and clear. With
        :meth:`set_slots`, ``b`` names the batch slot."""
        if self._slots is not None:
            if b is None:
                raise ValueError("batched capture: pop_frame(b) needs the batch slot")
            if b not in self._bufs:
                raise RuntimeError(f"batched capture: no hook output for batch slot {b} (slots {self._slots})")
            buf = self._bufs.pop(b)
        else:
            buf, self._buf = self._buf, {}
        n = buf.get("num_slots")
        out: dict[str, Any] = {}
        for key, value in buf.items():
            if isinstance(value, dict) and value and all(isinstance(k, int) for k in value):
                layers = [value[k] for k in sorted(value)]
                out[key] = [self._np(v, n) for v in layers]
            else:
                out[key] = self._np(value, None)
        return out

    @staticmethod
    def _np(v: Any, n: int | None) -> Any:
        try:
            import torch
        except ImportError:  # pragma: no cover
            return v
        if isinstance(v, torch.Tensor):
            if n is not None and v.dim() >= 1 and v.shape[0] > n:
                v = v[-n:]  # drop prepended DN queries (layout [DN | Q | TR], fusion_head.py:975-976)
            return v.numpy()
        if isinstance(v, dict):
            return {k: CaptureHooks._np(x, None) for k, x in v.items()}
        return v

    def _cpu(self, t: Any, dtype: Any = None) -> Any:
        t = t.detach()
        if dtype is not None:
            t = t.to(dtype)
        return t.to("cpu")

    # ------------------------------------------------------------------------------------------------------------
    # hooks (all return None)
    # ------------------------------------------------------------------------------------------------------------
    def _on_data_hook(self, module: Any, args: tuple, output: Any) -> None:
        import torch

        from xtorch_usecases.multimodal.tasks.sparse_detection.definitions import CameraOrder

        b = self.b
        backbone_outputs = args[0] if args else {}
        cam_keys = [k for k in CameraOrder.camera_ordered_ids
                    if k in backbone_outputs and k in module._camera_data_keys]
        rel = output.rel_odometry
        if rel is not None:
            self._buf["rel_ego_pose"] = self._cpu(rel.relative_ego_poses[b], torch.float64)
            self._buf["rel_dt_s"] = float(rel.relative_ego_pose_timestamps_s.reshape(-1)[b])

        fms: list[dict] = []
        tensors: list[Any] = []
        cams = output.camera_backbone_outputs or ()
        strides = list(self.head._params.camera_strides)
        self.meta.camera_types = [str(getattr(k, "value", k)) for k in cam_keys[:len(cams)]]
        for key, stride, cbo in zip(cam_keys, strides, cams):
            sensor = str(getattr(key, "value", key))
            for idx, feat in enumerate(cbo.image_features[stride]):
                cam_id = f"{sensor}_{idx}"
                s = _stride_number(stride)
                fms.append({"id": f"{cam_id}_s{s}", "sensor": cam_id, "kind": "camera", "stride": s})
                tensors.append(feat)
        if output.radar_backbone_output is not None:
            fms.append({"id": "radar", "sensor": "radar", "kind": "bev", "stride": None})
            tensors.append(output.radar_backbone_output)
        lbo = output.lidar_backbone_output
        if lbo is not None:
            for name in lbo._fields:  # same order as head.py:515 (non-None fields)
                fmap = getattr(lbo, name)
                if fmap is None:
                    continue
                s = _stride_number(name)
                fms.append({"id": f"lidar_s{s}", "sensor": "lidar", "kind": "bev", "stride": s})
                tensors.append(fmap)
        self.meta.feature_maps = fms
        if self.rank >= level_rank("full"):
            self._buf["fm"] = {fm["id"]: self._norm_map_u8(t[b]) for fm, t in zip(fms, tensors)}

    def _norm_map_u8(self, feat: Any) -> Any:
        """Channel-L2-norm map [H, W], average-pooled to fit fm_max_hw, min-max scaled to uint8 (on CPU)."""
        import torch
        import torch.nn.functional as F

        if feat.dim() == 4:  # [N_cam, C, H, W] stacks are not expected here; take first
            feat = feat[0]
        norm = feat.detach().float().norm(dim=0)  # [H, W]
        h, w = norm.shape[-2:]
        k = max(1, math.ceil(max(h / self.fm_max_hw[0], w / self.fm_max_hw[1])))
        if k > 1:
            norm = F.avg_pool2d(norm[None, None], kernel_size=k, stride=k, ceil_mode=True)[0, 0]
        lo, hi = norm.min(), norm.max()
        scaled = (norm - lo) / (hi - lo).clamp(min=1e-12) * 255.0
        return scaled.round().clamp(0, 255).to(torch.uint8).cpu()

    def _on_fusion_head(self, module: Any, args: tuple, output: Any) -> None:
        import torch

        from xtorch_usecases.multimodal.common.data.dyo_label_utils import DyoLabelClasses

        b = self.b
        fho = output[0]
        track = fho.track_indices[b]
        n = int(track.shape[-1])
        self._buf["num_slots"] = n
        self._buf["num_memory"] = int(module._num_memory_tokens)
        # [radar R | learned Q | memory TR] (fusion_head.py:842-844, 1327-1332); R is the runtime count
        self._buf["num_learned"] = int(module._num_query)
        self._buf["num_radar"] = n - int(module._num_query) - int(module._num_memory_tokens)
        self._buf["track_id"] = self._cpu(track, torch.int32)
        self._buf["batch_size"] = int(fho.track_indices.shape[0])
        if self.rank < level_rank("standard"):
            return
        logits = torch.stack([t[b] for t in fho.box_logits]).detach().float()  # [L, N, K]
        num_parent = int(module._num_parent_classes)
        max_logit, cls = logits[..., :num_parent].max(dim=-1)
        if module._predict_subclasses:  # mirror fusion_head.py:148-158
            for parent_idx, child_indices in DyoLabelClasses.get_parent_to_subclass_indices_offset_removed():
                c0, c1 = min(child_indices), max(child_indices) + 1
                best = logits[..., c0:c1].argmax(dim=-1) + c0
                cls = torch.where(cls == parent_idx, best, cls)
        else:
            max_logit, cls = logits.max(dim=-1)
        cls = DyoLabelClasses.revert_label_class_offset_removal(cls)  # raw label ids, as the decoder (:258-259)
        ori = torch.stack([t[b] for t in fho.box_orientation]).detach().float()  # (sin, cos)
        self._buf["layer_score"] = self._cpu(max_logit.sigmoid())
        self._buf["layer_cls"] = self._cpu(cls, torch.int64)
        self._buf["layer_center"] = self._cpu(torch.stack([t[b] for t in fho.box_position]).float())
        self._buf["layer_size"] = self._cpu(torch.stack([t[b] for t in fho.box_dimension]).float().exp())
        self._buf["layer_yaw"] = self._cpu(torch.atan2(ori[..., 0], ori[..., 1]))

    def _on_radar_head(self, module: Any, args: tuple, output: Any) -> None:
        """Radar heatmap proposals per radar query slot (radar_proposals.py): score and centre before parking, which
        slots the reference parks. Reads the decoded peaks only; nothing is replaced."""
        import torch

        from . import radar_proposals as RP

        dec = RP.decoding_of(output)
        if dec is None:   # training output: no decoded peaks
            return
        head, b = self.head, self.b
        assert head is not None, "register() resolves the head before any hook runs"
        num_q = int(head._num_radar_queries)
        thr = float(head._radar_query_score_threshold)
        scores = dec.objectness[b].detach().float().reshape(-1).cpu().tolist()
        centers = dec.center[b].detach().float().cpu().tolist()
        sel = RP.select(scores, centers, num_q, thr)
        self._buf["prop_score"] = torch.tensor(sel["score"], dtype=torch.float32)
        self._buf["prop_center"] = torch.tensor(sel["center"], dtype=torch.float32)
        self._buf["prop_parked"] = torch.tensor(sel["parked"], dtype=torch.uint8)
        # the range the rescaler keeps the reference points in: the fusion head's own buffers
        # (FusionHeadParams.detection_range, fusion_head.py:724-730), else the head's detection range
        fh = getattr(head, "_fusion_head", None)
        lo, hi = getattr(fh, "_det_range_min", None), getattr(fh, "_det_range_max", None)
        rng = getattr(head, "_detection_range", None)
        if lo is not None and hi is not None:
            self._buf["ref_bounds"] = [float(v) for v in lo.detach().cpu().tolist()] + \
                [float(v) for v in hi.detach().cpu().tolist()]
        elif rng is not None and hasattr(rng, "as_tuple"):
            self._buf["ref_bounds"] = [float(v) for v in rng.as_tuple()]
        heat = RP.heatmap_of(output)
        hw = None
        if heat is not None and self.rank >= level_rank("full"):
            hm = heat[b].detach().float()[0]
            hw = [int(hm.shape[0]), int(hm.shape[1])]
            self._buf["prop_heatmap"] = self._cpu(hm, torch.float16)
        self.meta.radar_proposals = {"num_queries": num_q, "score_threshold": thr, "heatmap_hw": hw}

    def _on_memory_manager(self, module: Any, args: tuple, kwargs: dict, output: Any) -> None:
        import torch

        from xtorch_usecases.multimodal.tasks.sparse_detection.memory_manager import (
            reorder_topk_indices_keep_slots,
            topk_gather,
        )

        b = self.b
        scores = kwargs["scores"]
        sel = kwargs.get("selection_indices")
        k = int(module._num_tokens)
        # Recompute the selection exactly as memory_manager.py:462-469 (not exposed by the reference).
        if sel is None and scores.shape[1] > k:
            sel = torch.topk(scores, k=k, dim=1).indices
            if module._reorder_topk:
                sel = reorder_topk_indices_keep_slots(sel, scores.shape[-1] - k)
        if sel is None:  # num_preds <= num_tokens: identity
            sel = torch.arange(scores.shape[1], device=scores.device)[None].expand(scores.shape[0], -1)
        gathered = topk_gather(kwargs["reference_points"], sel, 3)
        verified = bool(torch.equal(gathered[b], output.reference_points[b, :k]))
        self._buf["memory_selected_slots"] = self._cpu(sel[b], torch.int32)
        self._buf["memory_selection_verified"] = verified
        self._buf["num_misses"] = self._cpu(kwargs["num_misses"][b], torch.int32)
        self._buf["max_track_id"] = int(kwargs["max_track_id"][b])

    def _on_rescaler(self, module: Any, args: tuple, output: Any) -> None:
        self._buf["ref_point"] = self._cpu(output[self.b].float())

    def _on_decoder_stack(self, module: Any, args: tuple, output: Any) -> None:
        import torch

        self._buf["embedding"] = {i: self._cpu(q[self.b], torch.float16) for i, q in enumerate(output[0])}

    def _make_attn_hook(self, layer: int):
        def hook(module: Any, args: tuple, output: Any) -> None:
            attn = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if attn is None:  # need_weights=is_tracer_active() was False (transformer.py:174)
                return
            w = attn[self.b].detach().float()  # [Lq, Lk], head-averaged (sliced_multihead_attention.py:470-473)
            kk = min(self.attn_topk, w.shape[-1])
            vals, idx = w.topk(kk, dim=-1)
            self._buf.setdefault("attn_topk_w", {})[layer] = self._cpu(vals)
            self._buf.setdefault("attn_topk_idx", {})[layer] = self._cpu(idx)
            self._buf.setdefault("attn_num_keys", {})[layer] = int(w.shape[-1])

        return hook

    def _on_cross_attn_l0(self, module: Any, args: tuple, kwargs: dict, output: Any) -> None:
        inputs = kwargs.get("inputs", args[3] if len(args) > 3 else None)
        b = self.b
        cams: list[dict] = []
        if inputs is not None and inputs.camera_inputs:
            ids = [fm["sensor"] for fm in self.meta.feature_maps if fm["kind"] == "camera"]
            for i, ci in enumerate(inputs.camera_inputs):
                e, k = ci.extrinsics, ci.intrinsics
                R = [[_first(e.r_xx, b), _first(e.r_xy, b), _first(e.r_xz, b)],
                     [_first(e.r_yx, b), _first(e.r_yy, b), _first(e.r_yz, b)],
                     [_first(e.r_zx, b), _first(e.r_zy, b), _first(e.r_zz, b)]]
                t = [_first(e.t_x, b), _first(e.t_y, b), _first(e.t_z, b)]
                size = ci.camera_model.image_size
                if hasattr(size, "width"):
                    wh = [int(size.width), int(size.height)]
                else:  # pragma: no cover - tensor/tuple (H, W)
                    wh = [int(size[-1]), int(size[-2])]
                cams.append({
                    "id": ids[i] if i < len(ids) else f"camera_{i}",
                    "model": "cylindrical" if type(ci.camera_model).__name__ == "CylindricalCameraModel"
                    else type(ci.camera_model).__name__,
                    "image_size": wh,
                    "intrinsics": {"fu": _first(k.fu, b), "fv": _first(k.fv, b), "u0": _first(k.u0, b), "v0": _first(k.v0, b)},
                    "R": R,
                    "t": t,
                })
        self._buf["cameras"] = cams
        self.meta.cameras = [{"id": c["id"], "model": c["model"], "image_size": c["image_size"]} for c in cams]
        if inputs is not None and inputs.lidar_input is not None:
            self._buf["lidar_detection_range"] = list(inputs.lidar_input.detection_range.as_tuple())

    def _make_pos_hook(self, layer: int):
        def hook(module: Any, args: tuple, output: Any) -> None:
            p = int(module._num_pts)
            pts = output[self.b, 0].detach().float().reshape(-1, p, 3)  # [L_q, P, 3] (P inner, :196-200)
            if p == 1:
                pts = pts[:, 0]  # 1.0 layout [L_q, 3]
            self._buf.setdefault("sample_point", {})[layer] = self._cpu(pts)

        return hook

    def _make_grid_hook(self, layer: int):
        def hook(module: Any, args: tuple, output: Any) -> None:
            import torch

            # The data hook (runs first in head.forward) has already listed the camera feature maps of this frame;
            # PositionProjector returns cameras first, then radar, then lidar (deformable_cross_attention.py:333-359).
            n_cam = sum(1 for fm in self.meta.feature_maps if fm["kind"] == "camera")
            grids = [g[self.b, 0].detach().float() for g in output[:n_cam]]  # each [L_q*P, 2]
            if grids:
                self._buf.setdefault("grid_cam_norm", {})[layer] = self._cpu(torch.stack(grids, dim=1))

        return hook

    def _make_reducer_hook(self, layer: int, num_pts: int):
        def hook(module: Any, args: tuple) -> None:  # forward pre-hook on the reducer input
            x = args[0]
            if not hasattr(x, "shape") or x.dim() != 4:
                return
            c = int(module._num_channels)
            m_total = int(module._num_tensors)
            lq = x.shape[-1]
            # [B, P*M*C, 1, L] with channel index p*M*C + m*C + c (deformable_cross_attention.py:601-608,
            # reduce_conv.py in_ch = tensor_idx*C + out_ch)
            norms = x[self.b, :, 0, :].detach().float().reshape(m_total, c, lq).norm(dim=1)  # [P*M, L]
            norms = norms.reshape(num_pts, m_total // num_pts, lq).permute(2, 0, 1)  # [L, P, M] (p-major)
            if num_pts == 1:
                norms = norms[:, 0]  # 1.0 layout [L, M]
            self._buf.setdefault("sensor_norm", {})[layer] = self._cpu(norms)

        return hook

    def _make_xattn_hook(self, layer: int, num_pts: int):
        def hook(module: Any, args: tuple, output: Any) -> None:
            # [B, L_q, P*M, H]; the weight at index k multiplies the sampled feature k = p*M + m (features are
            # reshaped point-major, deformable_cross_attention.py:601-604, 645-649), so k is decoded p-major too.
            w = output[self.b].detach().float().mean(dim=-1)  # head average -> [L_q, P*M]
            lq, k = w.shape
            w = w.reshape(lq, num_pts, k // num_pts)
            if num_pts == 1:
                w = w[:, 0]
            self._buf.setdefault("xattn_w", {})[layer] = self._cpu(w)

        return hook

    def _make_camera_head_hook(self, k: int):
        def hook(module: Any, args: tuple, output: Any) -> None:
            # FocalHeadOutput: class_logits [B,N,H,W,K], centerness_logits [B,N,H,W,1], bboxes [B,N,H,W,4]
            # normalized (cx, cy, w, h) (camera_head.py:40-56). Score = sigmoid(max class) * sigmoid(centerness)
            # (an approximation; display only). Top aux_topk per view above aux_min_score.
            cls_logits = output.class_logits[self.b].detach().float()
            ctr = output.centerness_logits[self.b].detach().float()[..., 0].sigmoid()
            best, cls = cls_logits.sigmoid().max(dim=-1)
            score = (best * ctr).flatten(1)  # [N, H*W]
            boxes = output.bboxes[self.b].detach().float().flatten(1, 2)  # [N, H*W, 4]
            kk = min(self.aux_topk, score.shape[1])
            vals, idx = score.topk(kk, dim=1)
            cls = cls.flatten(1)
            sensor = self.meta.camera_types[k] if k < len(self.meta.camera_types) else f"camera_head_{k}"
            out = []
            for v in range(score.shape[0]):
                for s, i in zip(vals[v].tolist(), idx[v].tolist()):
                    if s < self.aux_min_score:
                        continue
                    out.append({"head": "camera_focal", "camera_id": f"{sensor}_{v}", "cls": int(cls[v, i]),
                                "score": float(s), "cxcywh_norm": [float(x) for x in boxes[v, i].tolist()]})
            self._buf.setdefault("aux_camera", []).extend(out)

        return hook

    def _on_box_decoder(self, module: Any, args: tuple, kwargs: dict, output: Any) -> None:
        import torch

        from xtorch_usecases.multimodal.tasks.sparse_detection.fusion_head import (
            _compute_scores_indices_labels_keep_slot,
        )

        layer_index = kwargs.get("layer_index", -1)
        fho = args[0] if args else kwargs["x"]
        if layer_index not in (-1, len(fho.box_logits) - 1):
            return
        b = self.b
        # The decoder does not return the slot indices; recompute them with the same function (fusion_head.py:215).
        _, ids, _ = _compute_scores_indices_labels_keep_slot(
            fho.box_logits[layer_index],
            module._max_num_detections,
            reorder_topk=module._reorder_topk,
            num_memory_tokens=module._num_memory_tokens,
            predict_subclasses=module._predict_subclasses,
        )
        box3d = getattr(output, "box3d", output)
        centers = box3d.center
        gathered = torch.gather(fho.box_position[layer_index], 1, ids.unsqueeze(-1).expand(-1, -1, 3))
        det = {
            "query": self._cpu(ids[b], torch.int64),
            "query_verified": bool(torch.equal(gathered[b], centers[b])),
            "score": self._cpu(box3d.objectness[b, :, 0].float()),
            "cls": self._cpu(box3d.labels[b, :, 0], torch.int64),
            "center": self._cpu(centers[b].float()),
            "size": self._cpu(box3d.dimension[b].float()),
            "quaternion": self._cpu(box3d.quaternion[b].float()),
        }
        if hasattr(output, "velocity_xy"):
            det["velocity"] = self._cpu(output.velocity_xy[b].float())
            det["track_id"] = self._cpu(output.track_id[b, :, 0], torch.int64)
        self._buf["detections"] = det
