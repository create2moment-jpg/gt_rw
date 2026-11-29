"""DN (query denoising) replay (schema 1.3 §2.4).

How DN runs in the model: ``SparseDetectionHead.forward`` passes ``inputs.gt.fusion`` to the fusion head only when
``denoising_params.enabled and self.training`` (``SD/head.py:552-555``); ``FusionHead.forward`` then calls
``QueryDenoising`` (``SD/fusion_head.py:950-976``; ``SD/denoising.py:121-199``), runs the decoder on
``[DN | clean | memory]`` with the DN attention mask and splits the DN predictions off (``:1023-1075``).

Replay used here (deviation from "training-mode forward", see EXPLAIN_DESIGN §2.4): the cached ``FusionHeadInput``
of the frame is re-fed to ``FusionHead`` **in eval mode** with ``gt`` set to the frame's ``DenseFusionGT``. Inside
``FusionHead`` the DN branch depends only on ``inputs.gt is not None``; eval mode is exactly "training-mode forward
with dropout disabled", and additionally keeps BatchNorm statistics (``FFNN(norm="bn")``, ``SD/transformer.py:79-86``)
and modality dropout (``SD/head.py:829-1004``) untouched, and the head is never switched to train(). No grad, no
optimizer; the cached memory state is cloned first (``TrackIdManager`` writes ``max_track_id`` in place,
``track_id_manager.py:94``) and the replay's new memory state is discarded. All capture hooks are suspended; one
temporary read-only hook on ``_query_denoiser`` reads the noisy reference points (only the centre is noised,
``denoising.py:276-296``: size/yaw/label are not part of a DN query, so ``dn.noisy_size``/``dn.noisy_yaw`` of the
design are not emitted). The noise uses the global RNG (``torch.rand_like``, :291), so the replay runs in
``torch.random.fork_rng`` with a fixed seed (reproducible, and the caller's RNG state is unchanged).

Layout facts used for bookkeeping (B = 1): ``label_targets`` = GT labels repeated G times (group-major,
``denoising.py:229-242``), relabelled to ``background_id = num_classes`` when the displacement exceeds the
threshold (:301-304, "negative" DN query). ``DenoisingOutputs.pred_*`` rows follow the same order (:1065-1075).
"""

from __future__ import annotations

from typing import Any, Sequence


# ------------------------------------------------------------------------------------------------ pure helpers
def dn_bookkeeping(label_targets: Sequence[int], background_id: int, num_gt: int) -> dict[str, list[int]]:
    """``dn.gt_row``, ``dn.group``, ``dn.is_negative``, ``dn.noisy_label`` for D = G * num_gt DN queries (B = 1)."""
    d = len(label_targets)
    if num_gt <= 0:
        return {"gt_row": [], "group": [], "is_negative": [], "noisy_label": []}
    if d % num_gt:
        raise ValueError(f"{d} DN queries is not a multiple of {num_gt} GT boxes")
    return {
        "gt_row": [i % num_gt for i in range(d)],
        "group": [i // num_gt for i in range(d)],
        "is_negative": [1 if int(t) == int(background_id) else 0 for t in label_targets],
        "noisy_label": [int(t) for t in label_targets],
    }


def denormalize(points: Sequence[Sequence[float]], range_min: Sequence[float], range_size: Sequence[float]
                ) -> list[list[float]]:
    """[0, 1]-normalized centres -> metric (``x * range + min``, inverse of ``denoising.py:295``)."""
    return [[float(p[i]) * float(range_size[i]) + float(range_min[i]) for i in range(3)] for p in points]


# ------------------------------------------------------------------------------------------------ torch glue
def tree_clone(x: Any) -> Any:
    """Clone every tensor in NamedTuples / dataclasses / lists / dicts (other leaves shared)."""
    import dataclasses

    import torch

    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*(tree_clone(v) for v in x))
    if isinstance(x, (list, tuple)):
        return type(x)(tree_clone(v) for v in x)
    if isinstance(x, dict):
        return {k: tree_clone(v) for k, v in x.items()}
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        kw = {f.name: tree_clone(getattr(x, f.name)) for f in dataclasses.fields(x) if f.init}
        return dataclasses.replace(x, **kw)
    return x


def dn_replay(fh: Any, fh_input: Any, memory_state: Any, fusion_gt: Any, hooks: Any, *, seed: int = 0,
              b: int = 0, main_last_logits: Any = None) -> tuple[dict, dict]:
    """Run the DN replay for one frame; returns (tensors, checks). See module docstring."""
    import torch

    from xtorch_usecases.multimodal.tasks.sparse_detection.fusion_head import _compute_scores_indices_labels_keep_slot

    captured: dict[str, Any] = {}

    def on_denoiser(module: Any, args: tuple, output: Any) -> None:  # read-only
        captured["ref"] = output[0].detach()
        captured["num_noisy"] = int(output[2])
        captured["data"] = output[3]

    handle = fh._query_denoiser.register_forward_hook(on_denoiser)
    dev = fusion_gt.bboxes.device
    devices = [dev] if dev.type == "cuda" else []
    try:
        with torch.no_grad(), hooks.suspended(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            mem = tree_clone(memory_state) if memory_state is not None else None
            out, denoise, _new_mem, _th = fh(fh_input._replace(gt=fusion_gt), mem)
    finally:
        handle.remove()
    checks: dict[str, Any] = {}
    if denoise is None or "data" not in captured:
        return {}, {"dn_replay": "no DN output (no GT boxes?)"}
    data = captured["data"]
    num_gt = int(fusion_gt.valid_mask[b].sum())
    bg = int(fh._query_denoiser._background_id)
    book = dn_bookkeeping(data.label_targets.tolist(), bg, num_gt)
    ref = captured["ref"][data.batch_indices, data.box_indices].float()     # normalized noisy centres [D, 3]
    centers = denormalize(ref.tolist(), fh._det_range_min.tolist(), fh._det_range.tolist())
    logits = denoise.pred_class_logits.float()                              # [L, D, K]
    boxes = denoise.pred_bboxes.float()                                     # [L, D, coords]
    num_l, d = int(logits.shape[0]), int(logits.shape[1])
    scores = fh._compute_max_scores(logits[..., : fh._num_parent_classes])  # [L, D]
    # class ids exactly like the decoder (subclass resolution) via the reference scoring function
    _, ids, labels = _compute_scores_indices_labels_keep_slot(logits, d, reorder_topk=False, num_memory_tokens=0,
                                                              predict_subclasses=bool(fh._predict_subclasses))
    cls = torch.empty_like(labels)
    cls.scatter_(1, ids, labels)                                            # back to DN order
    # raw label ids like q.layer.cls / the frame GT (the decoder reverts the offset, fusion_head.py:258-259)
    from xtorch_usecases.multimodal.common.data.dyo_label_utils import DyoLabelClasses

    cls = DyoLabelClasses.revert_label_class_offset_removal(cls)
    lt = data.label_targets.long()
    neg = lt == bg
    noisy_label = torch.where(neg, torch.full_like(lt, -1),
                              DyoLabelClasses.revert_label_class_offset_removal(lt.clamp(max=bg - 1)))
    tensors = {
        "dn.gt_row": ("i32", book["gt_row"]),
        "dn.group": ("i32", book["group"]),
        "dn.is_negative": ("u8", book["is_negative"]),
        "dn.noisy_center": ("f32", centers),
        "dn.noisy_label": ("i32", noisy_label.to(torch.int32).cpu().numpy()),
        "dn.layer.center": ("f32", boxes[..., 0:3].cpu().numpy()),
        "dn.layer.size": ("f32", boxes[..., 3:6].exp().cpu().numpy()),
        "dn.layer.yaw": ("f32", torch.atan2(boxes[..., 6], boxes[..., 7]).cpu().numpy()),
        "dn.layer.score": ("f32", scores.cpu().numpy()),
        "dn.layer.cls": ("i32", cls.to(torch.int32).cpu().numpy()),
    }
    # the DN mask forbids clean -> DN attention (denoising.py:364-460), so the clean outputs of the replay must
    # equal the normal forward (up to kernel non-determinism / different attention lengths)
    checks["dn_num_queries"] = d
    checks["dn_num_layers"] = num_l
    checks["dn_seed"] = seed
    if main_last_logits is not None and out.box_logits[-1].shape == main_last_logits.shape:
        checks["dn_clean_vs_main_logits_max_abs"] = float(
            (out.box_logits[-1].float() - main_last_logits.float()).abs().max())
    return tensors, checks
