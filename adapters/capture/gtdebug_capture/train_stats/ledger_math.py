"""The calculations of the training ledger: plain functions on tensors, one value per frame of the batch.

Everything stays on the device and no boolean index is used, so nothing here waits for the device. Shapes: B frames,
Q predictions, K classes. Boxes are in the normalized GT / prediction format of the head: centre in metres first; the
labels carry the velocity over ground (x, y in ego axes, m/s) in ``VELOCITY``.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import torch

VELOCITY = slice(11, 13)          # of a label box (``GtNormSlices.VELOCITY`` of the model project)
FOUND_SCORE, FOUND_M = 0.3, 2.0
DIST_CAP_M = 20.0
LAG_MIN_SPEED, LAG_MAX_M = 0.5, 5.0

FRAME_VALUES = ("used", "n", "matched", "background", "background_queries", "box", "found", "dist",
                "lag_n", "lag_uu", "lag_ur", "lag_rr", "lag_du", "lag_dr")


def class_sums(logits: Any, targets: Any, ignore: Any, alpha: float, gamma: float,
               class_mask: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """Focal loss of one decoder layer (B, Q, K) split into the queries with a label and the others, both summed per frame,
    before any weight. Queries that the loss ignores (``ignore`` False and no label) count in neither."""
    sigmoid_focal_loss = importlib.import_module("torchvision.ops").sigmoid_focal_loss      # the one the loss uses

    loss = sigmoid_focal_loss(logits.float(), targets.float(), alpha=alpha, gamma=gamma)
    if class_mask is not None:
        loss = loss * class_mask(targets)
    matched = (targets > 0).any(-1)                                   # (B, Q)
    counted = ~matched if ignore is None else ignore.bool() & ~matched
    per_query = loss.double().sum(-1)
    return {"n": matched.sum(1), "matched": (per_query * matched).sum(1),
            "background": (per_query * counted).sum(1), "background_queries": counted.sum(1), "is_matched": matched,
            "per_query": per_query, "is_counted": counted}


def found_per_query(logits: Any, boxes: Any, targets: Any, label_boxes: Any, matched: Any, parents: int) -> tuple[Any, Any]:
    """(B, Q): the label is found (right main class, score above 0.3, within 2 m), and its BEV centre distance."""
    score, best = logits[..., :parents].float().max(-1)
    right = targets[..., :parents].gather(-1, best.unsqueeze(-1)).squeeze(-1) > 0
    dist = (boxes[..., :2].float() - label_boxes[..., :2].float()).norm(dim=-1)
    found = matched & right & (score.sigmoid() > FOUND_SCORE) & (dist < FOUND_M)
    return found, torch.where(matched, dist.clamp(max=DIST_CAP_M), 0.0).double()


def found_and_distance(logits: Any, boxes: Any, targets: Any, label_boxes: Any, matched: Any, parents: int) -> tuple[Any, Any]:
    """Labels found and the summed centre distance, per frame."""
    found, dist = found_per_query(logits, boxes, targets, label_boxes, matched, parents)
    return found.sum(1), dist.sum(1)


def lag_sums(boxes: Any, label_boxes: Any, matched: Any, motion: Any, ego: tuple[Any, Any] | None, first: Any = None) -> Any:
    """Sums for the time lag, (B, 6): n, Σu·u, Σu·r, Σr·r, Σd·u, Σd·r.

    ``u`` is what the object does relative to us (velocity over ground plus what our own motion does to a point at rest),
    ``r`` the unit vector from us to it, ``d`` prediction minus label. ``ego``: (T current from previous (B, 4, 4),
    seconds (B,) or (B, 1)); without it, or for the first frame of a clip (``first`` (B,)), nothing is counted.
    """
    b = matched.shape[0]
    if ego is None or label_boxes.shape[-1] < VELOCITY.stop:
        return torch.zeros(b, 6, dtype=torch.float64, device=matched.device)
    pose, dt = ego[0].double(), ego[1].double().reshape(b)
    p = label_boxes[..., :3].double()
    moved = p @ pose[:, :3, :3].transpose(1, 2) + pose[:, None, :3, 3] - p
    known = dt > 1e-3
    if first is not None:
        known = known & ~first.reshape(b).bool()
    u = label_boxes[..., VELOCITY].double() + moved[..., :2] / dt.clamp(min=1e-3)[:, None, None]
    xy = label_boxes[..., :2].double()
    r = xy / xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    d = boxes[..., :2].double() - xy
    use = (matched & motion.bool() & known[:, None] & (u.norm(dim=-1) > LAG_MIN_SPEED) & (d.norm(dim=-1) < LAG_MAX_M))
    terms = torch.stack([torch.ones_like(d[..., 0]), (u * u).sum(-1), (u * r).sum(-1), (r * r).sum(-1),
                         (d * u).sum(-1), (d * r).sum(-1)], -1)
    return torch.where(use[..., None], terms, 0.0).sum(1)


def broken(*tensors: Any) -> Any:
    """How many numbers are not finite, as one value on the device."""
    return sum((~t.isfinite()).sum() for t in tensors)
