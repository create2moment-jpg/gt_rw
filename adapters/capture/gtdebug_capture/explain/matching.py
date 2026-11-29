"""Hungarian matching with per-term cost decomposition (schema 1.3 §2.2).

The model's own loss is used: ``SparseDetectionTask.loss`` builds ``SparseDetectionLoss(FusionHeadLoss(...))`` from
the task config (``SD/task.py:616-669``); its ``FusionHeadLoss`` owns the matcher (``SD/fusion_head_loss.py:247-255``:
``HungarianDetectionMatcher(box_cost_functions=[BoxCost(...)], box_cost_weights=[1.0],
label_cost_functions=[focal_loss_cost], label_cost_weights=[class_loss_weight])``).

The assignment is produced by the *same* calls the loss makes (``SD/fusion_head_loss.py:1049-1078``):
``preds.float()`` -> ``_prepare_gt_matching_context`` (:282-336) -> ``_project_and_match_decoder_layers`` (:390-447,
which builds the memory-query cost bias :366-388 and calls ``_match_decoder_layers`` :449-483 ->
``matcher.forward_parallel_dense``). Inputs are built like ``SparseDetectionLoss.forward`` (``SD/loss.py``):
``logits = fho.box_logits``, ``bboxes = fho.box_coords``, GT = ``SparseDetectionGT.fusion`` with
``camera_models = SparseDetectionGT.camera_models``.

The per-term costs replicate the two list comprehensions of ``forward_parallel_dense``
(``xtorch_extensions/matching/hungarian_matcher.py:173-188``), calling the matcher's own cost functions and weights
(the matcher does not return its cost matrix). Checks: the terms + bias reproduce an assignment of equal total cost
(``scipy.optimize.linear_sum_assignment`` on our total, GPU machine), and the BoxCost coordinate split sums to BoxCost.
A ``BoxCost`` with ``p == 1`` and no image cost is split exactly into position / size / yaw groups by calling it on
coordinate-masked inputs (``fusion_head_loss.py:109-117``: weighted L1 over the first ``num_coords`` coordinates).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

# coordinate names of the StreamPETR box format used by the loss (fusion_head_loss.py:169-186)
BOX_COORD_NAMES = ("x", "y", "z", "log_l", "log_w", "log_h", "sin_yaw", "cos_yaw")
BOX_SPLIT_GROUPS = (("pos", (0, 1, 2)), ("size", (3, 4, 5)), ("yaw", (6, 7)))


# ------------------------------------------------------------------------------------------------ pure helpers
def assignment_matrix(pred_idx: Sequence[Sequence[int]], tgt_idx: Sequence[Sequence[int]], n: int) -> list[list[int]]:
    """``m.assign`` [L][N]: matched GT row per layer and slot, −1 if unmatched (pairs from the matcher result)."""
    out = []
    for preds, tgts in zip(pred_idx, tgt_idx):
        row = [-1] * n
        for p, g in zip(preds, tgts):
            row[int(p)] = int(g)
        out.append(row)
    return out


def map_gt_rows(loss_centers: Sequence[Sequence[float]], loss_cls: Sequence[int] | None, frame_gt: Sequence[dict],
                tol: float = 0.05) -> list[int]:
    """``m.gt_rows``: loss GT row -> frame ``gt[].id`` (nearest unused non-ignore centre within ``tol`` metres; −1).

    The loss GT (``DenseFusionGT``) is built by the data converter from the same release boxes but filtered and
    re-packed (``SD/data_converter.py:55-183``), so the mapping is geometric. Class is not compared (the loss uses
    offset-removed / parent ids).
    """
    used: set[int] = set()
    out = []
    for c in loss_centers:
        best, best_d = -1, tol
        for g in frame_gt:
            if g.get("ignore") or g["id"] in used:
                continue
            d = math.dist([float(v) for v in c[:3]], [float(v) for v in g["center"][:3]])
            if d <= best_d:
                best, best_d = g["id"], d
        if best >= 0:
            used.add(best)
        out.append(best)
    return out


def total_from_terms(terms: Sequence[Sequence[Sequence[float]]], bias: Sequence[float]) -> list[list[float]]:
    """Total [N][G] = sum over the T weighted terms [T][N][G] + bias [N] (hungarian_matcher.py:185-188)."""
    n = len(terms[0]) if terms else len(bias)
    g = len(terms[0][0]) if terms and terms[0] else 0
    return [[sum(t[i][j] for t in terms) + float(bias[i]) for j in range(g)] for i in range(n)]


def decomposition_residual(terms: Sequence[Sequence[Sequence[float]]], bias: Sequence[float],
                           total: Sequence[Sequence[float]]) -> float:
    """max |Σ terms + bias − total| (0 for an exact decomposition)."""
    rec = total_from_terms(terms, bias)
    return max((abs(a - b) for ra, rb in zip(rec, total) for a, b in zip(ra, rb)), default=0.0)


def assignment_cost(total: Sequence[Sequence[float]], assign_row: Sequence[int]) -> float:
    """Total cost of one layer's assignment (slot -> GT row, −1 unmatched)."""
    return sum(total[i][g] for i, g in enumerate(assign_row) if g >= 0)


def nearest_gt_idx(total_last: Sequence[Sequence[float]], r: int, assigned_last: Sequence[int] | None = None
                   ) -> list[list[int]]:
    """``m.cost_sparse_idx`` [N][R]: the R lowest-total-cost GT rows per slot (last layer); the slot's own assigned
    GT is always included (replacing the worst); padded with −1 when G < R."""
    out = []
    for i, row in enumerate(total_last):
        order = sorted(range(len(row)), key=lambda j: (row[j], j))[:r]
        a = assigned_last[i] if assigned_last is not None else -1
        if a >= 0 and a not in order:
            order = order[:-1] + [a] if len(order) == r else order + [a]
        out.append(order + [-1] * (r - len(order)))
    return out


def gather_sparse(cost: Sequence[Sequence[Sequence[Sequence[float]]]], idx: Sequence[Sequence[int]]) -> list:
    """Dense ``[L][T+1][N][G]`` -> sparse ``[L][T+1][N][R]`` (NaN where idx is −1)."""
    return [[[[row[j] if j >= 0 else float("nan") for j in idx[i]] for i, row in enumerate(term)] for term in layer]
            for layer in cost]


def use_sparse(num_layers: int, num_terms: int, n: int, g: int, budget: int) -> bool:
    return num_layers * (num_terms + 1) * n * g > budget


def cost_term_entries(label_terms: Sequence[tuple[str, float]], box_terms: Sequence[tuple[str, float, str | None]],
                      bias_value: float, num_memory: int) -> list[dict]:
    """``manifest.model.explain.matching.cost_terms``: names + weights of every term, then the bias description."""
    out = [{"name": n, "kind": "label", "weight": float(w)} for n, w in label_terms]
    for n, w, split_of in box_terms:
        e = {"name": n, "kind": "box", "weight": float(w)}
        if split_of:
            e["split_of"] = split_of
        out.append(e)
    out.append({"name": "memory_query_cost_bias", "kind": "bias", "value": float(bias_value),
                "applies_to": f"last {num_memory} slots, not on the first frame (fusion_head_loss.py:366-388)"})
    return out


# ------------------------------------------------------------------------------------------------ torch glue
def build_loss(task: Any, device: Any) -> Any:
    """The task's own FusionHeadLoss, eval mode, on ``device`` (never trained, no optimizer)."""
    loss = task.loss
    fl = loss._fusion_head_loss
    fl.to(device)
    fl.eval()
    for p in fl.parameters():
        p.requires_grad_(False)
    return fl


def _fn_name(fn: Any) -> str:
    return getattr(fn, "__name__", None) or type(fn).__name__


def _box_split(fn: Any) -> list[tuple[str, tuple[int, ...]]] | None:
    """Coordinate groups for an exact BoxCost split (p == 1, no image cost), else None."""
    if type(fn).__name__ != "BoxCost":
        return None
    if getattr(fn, "_image_weight", 1.0) > 0 or float(getattr(fn, "_p", 2)) != 1.0:
        return None
    nc = int(getattr(fn, "_num_coords", 8))
    groups = [(g, tuple(i for i in idx if i < nc)) for g, idx in BOX_SPLIT_GROUPS]
    rest = tuple(range(8, nc))
    if rest:
        groups.append(("other", rest))
    return [(g, idx) for g, idx in groups if idx]


def loss_forward_assignment(fusion_loss: Any, fho: Any, sd_gt: Any, is_first_frame: Any, *, b: int = 0
                            ) -> list[list[int]] | str:
    """Validation only (``equivalence --level explain``): run the *full* ``FusionHeadLoss.forward`` on the frame,
    record what its matcher returned (``unittest.mock.patch.object(..., wraps=...)`` on the explain-owned loss
    instance, never on the model) and return the assignment as ``m.assign``; a string on error."""
    from unittest import mock

    import torch

    from xtorch_usecases.multimodal.tasks.sparse_detection.definitions import SparseDetectionFusionPreds

    fl = fusion_loss
    gt = sd_gt.fusion._replace(camera_models=sd_gt.camera_models, denoising=None)
    preds = SparseDetectionFusionPreds(logits_per_decoder_layer=fho.box_logits, bboxes_per_decoder_layer=fho.box_coords,
                                       denoising=None, token_halting_output=None,
                                       quality_logits_per_decoder_layer=fho.box_quality_logits)
    seen: list[dict] = []
    real = fl._matcher.forward_parallel_dense

    def record(*a: Any, **kw: Any) -> dict:
        out = real(*a, **kw)
        seen.append(out)
        return out

    try:
        with torch.no_grad(), mock.patch.object(fl._matcher, "forward_parallel_dense", side_effect=record):
            fl(preds, gt, batch_mask=sd_gt.valid_frame, sample_weights=sd_gt.sample_weights,
               is_first_frame=is_first_frame)
    except Exception as e:  # noqa: BLE001 - reported as a check value
        return f"loss forward failed: {type(e).__name__}: {str(e)[:200]}"
    if not seen:
        return "matcher not called"
    g = int(fl._prepare_gt_matching_context(gt.label_ids, gt.bboxes, gt.valid_mask, gt.camera_models).box_sizes[b])
    n = int(fho.box_logits[-1].shape[1])
    return assignment_matrix(seen[0]["pred"][0, :, :g].tolist(), seen[0]["target"][0, :, :g].tolist(), n)


def compute_matching(fusion_loss: Any, fho: Any, sd_gt: Any, is_first_frame: Any, frame_gt: Sequence[dict], *,
                     b: int = 0, budget: int = 4_000_000, sparse_r: int = 8) -> tuple[dict, dict, dict]:
    """§2.2 tensors, manifest entries and checks for one frame (batch element ``b`` of a batch of 1)."""
    import torch

    fl = fusion_loss
    gt = sd_gt.fusion._replace(camera_models=sd_gt.camera_models)  # SD/loss.py: fusion_head_gt
    checks: dict[str, Any] = {}
    with torch.no_grad():
        logits = [t.float() for t in fho.box_logits]                       # fusion_head_loss.py:1049
        bboxes = [t.float() for t in fho.box_coords]                       # :1050 (SD/loss.py box_coords)
        ctx = fl._prepare_gt_matching_context(gt.label_ids, gt.bboxes, gt.valid_mask, gt.camera_models)  # :1070
        matches, proj = fl._project_and_match_decoder_layers(logits, bboxes, ctx, gt.camera_models,
                                                             is_first_frame)  # :1076-1078
        # ---- per-term decomposition (hungarian_matcher.py:173-188, same functions / weights / inputs)
        m = fl._matcher
        cls_stack = torch.stack(logits, dim=0)[None]                       # (1, L, B, Q, K)  (:474)
        box_for_match = [fl._build_bbox_preds_for_matching(bx, pj) for bx, pj in zip(bboxes, proj)]
        box_stack = torch.stack(box_for_match, dim=0)[None]                # (1, L, B, Q, D)  (:475)
        tgt_ids, tgt_boxes = ctx.labels_for_matching, ctx.bboxes_for_matching
        terms, label_entries, box_entries = [], [], []
        for w, fn in zip(m._label_cost_weights, m._label_cost_functions):
            terms.append(w * fn(cls_stack.swapaxes(2, 3), tgt_ids).swapaxes(2, 3))
            label_entries.append((f"label:{_fn_name(fn)}", float(w)))
        for w, fn in zip(m._box_cost_weights, m._box_cost_functions):
            full = w * fn(box_stack, tgt_boxes)
            split = _box_split(fn)
            if split is None:
                terms.append(full)
                box_entries.append((f"box:{_fn_name(fn)}", float(w), None))
                continue
            parts = []
            for gname, idx in split:
                mask = torch.zeros(box_stack.shape[-1], dtype=box_stack.dtype, device=box_stack.device)
                mask[list(idx)] = 1.0
                gmask = torch.zeros(tgt_boxes.shape[-1], dtype=tgt_boxes.dtype, device=tgt_boxes.device)
                gmask[list(idx)] = 1.0
                parts.append(w * fn(box_stack * mask, tgt_boxes * gmask))
                box_entries.append((f"box:{_fn_name(fn)}.{gname}", float(w), f"box:{_fn_name(fn)}"))
            checks["box_split_max_abs_diff"] = float((torch.stack(parts).sum(0) - full).abs().max()) \
                if full.numel() else 0.0
            terms.extend(parts)
        bias = fl._build_memory_query_cost_bias(logits[0], is_first_frame)  # (B, Q)  (:443)
        term_t = torch.stack(terms)[:, 0, :, b]                             # (T, L, Q, Gpad)
        g = int(ctx.box_sizes[b])
        term_t = term_t[..., :g]
        total = term_t.sum(0) + bias[b][None, :, None]                      # (L, Q, G)
        cost = torch.cat([term_t.permute(1, 0, 2, 3), total[:, None]], dim=1)  # (L, T+1, Q, G)
    num_layers, n = int(cost.shape[0]), int(cost.shape[2])
    off = sum(ctx.box_sizes[:b])
    pred = matches["pred"][0, :, off:off + g].tolist()
    tgt = matches["target"][0, :, off:off + g].tolist()
    assign = assignment_matrix(pred, tgt, n)
    tensors: dict[str, tuple] = {"m.assign": ("i32", assign), "m.bias": ("f32", bias[b].float().cpu().numpy())}
    centers = gt.bboxes[b, :g, :3].float().tolist()
    tensors["m.gt_rows"] = ("i32", map_gt_rows(centers, gt.label_ids[b, :g].tolist(), frame_gt))
    if g == 0:
        tensors["m.cost"] = ("f16", cost.float().cpu().numpy())
    elif use_sparse(num_layers, len(terms), n, g, budget):
        r = min(sparse_r, g)
        idx = nearest_gt_idx(total[-1].float().tolist(), r, assign[-1])
        it = torch.as_tensor(idx, dtype=torch.long, device=cost.device).clamp(min=0)  # g >= r so no -1 here
        sparse = torch.gather(cost, 3, it[None, None].expand(num_layers, cost.shape[1], n, r))
        tensors["m.cost"] = ("f16", sparse.float().cpu().numpy())
        tensors["m.cost_sparse_idx"] = ("i32", idx)
    else:
        tensors["m.cost"] = ("f16", cost.float().cpu().numpy())
    # ---- checks: our total reproduces an optimal assignment of the matcher's total cost
    try:
        from scipy.optimize import linear_sum_assignment

        worst = 0.0
        for li in range(num_layers):
            tot = total[li].double().cpu().numpy()
            if g == 0:
                continue
            r_idx, c_idx = linear_sum_assignment(tot)
            opt = float(tot[r_idx, c_idx].sum())
            got = assignment_cost(tot.tolist(), assign[li])
            worst = max(worst, abs(got - opt) / max(1.0, abs(opt)))
        checks["matching_rel_cost_gap_vs_scipy"] = worst
    except ImportError:  # pragma: no cover
        checks["matching_rel_cost_gap_vs_scipy"] = None
    checks["matching_num_gt"] = g
    checks["matching_unmapped_gt_rows"] = sum(1 for x in tensors["m.gt_rows"][1] if x < 0)
    manifest = {"cost_terms": cost_term_entries(label_entries, box_entries, float(fl._memory_query_cost_bias),
                                                int(fl._num_memory_tokens)),
                "sparse_r": sparse_r, "dense_budget": budget}
    return tensors, manifest, checks
