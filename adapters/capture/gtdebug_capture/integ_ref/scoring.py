"""The reference's private box scoring function, behind one name."""

from __future__ import annotations

from typing import Any


def scores_indices_labels(logits: Any, k: int, *, reorder_topk: bool, num_memory_tokens: int,
                          predict_subclasses: bool) -> tuple[Any, Any, Any]:
    """(scores, slot indices, labels) of the ``k`` best slots, exactly as the reference decoder picks them."""
    from xtorch_usecases.multimodal.tasks.sparse_detection.fusion_head import _compute_scores_indices_labels_keep_slot

    return _compute_scores_indices_labels_keep_slot(logits, k, reorder_topk=reorder_topk,
                                                    num_memory_tokens=num_memory_tokens,
                                                    predict_subclasses=predict_subclasses)
