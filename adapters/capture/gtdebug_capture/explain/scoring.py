"""Scoring, top-k funnel, memory selection and track decisions (schema 1.3 §2.1).

Reference (xtorch_usecases/.../multimodal/tasks/sparse_detection = "SD/"):
- ``SD/fusion_head.py:126-178`` ``_compute_scores_indices_labels_keep_slot``: max logit over (parent) classes,
  ``topk(max_num_detections)``, optional slot-keeping reorder, sigmoid. Called here unchanged (no re-implementation)
  for the rank (``max_num_detections = N``, no reorder) and for the output top-k (the decoder's own parameters).
- ``SD/fusion_head.py:847-867`` ``FusionHead._compute_max_scores`` (sigmoid of the max parent logit, the memory and
  tracker score, ``:1094``). Called unchanged.
- ``SD/fusion_head.py:1225-1230`` boosted memory score ``scores + active_track_mask * scores.max()`` with the first
  ``num_new_query`` slots never boosted. Re-implemented in :func:`boosted_scores` because the reference computes it
  inline inside ``_update_tracking_state`` (which also mutates ``memory_state.max_track_id`` in place through
  ``TrackIdManager``, ``xtorch/nn/heads/object_detection/track_id_manager.py:94``, so it must not be re-called).
  Equivalence is checked per frame against the selection the model actually used (``mem_boost_verified``).
- ``SD/memory_manager.py:462-469`` topk + reorder when no external selection is given.
- ``TrackIdManager.forward`` (``track_id_manager.py:76-101``): decisions are derived from its inputs (cloned in a
  pre-hook, they are mutated in place) and outputs.

The bookkeeping below is pure Python on lists (unit-tested); :func:`compute_scoring` is the torch glue.
"""

from __future__ import annotations

from typing import Any, Sequence

INACTIVE_ID = -1
DECISION_CODES = {"none": 0, "birth": 1, "continue": 2, "miss": 3, "kill": 4}


# ------------------------------------------------------------------------------------------------ pure helpers
def ranks_from_sorted_ids(ids_desc: Sequence[int], n: int) -> list[int]:
    """Rank of every slot given the slot ids sorted by descending score (0 = best); slots not listed get n."""
    rank = [n] * n
    for r, i in enumerate(ids_desc):
        rank[int(i)] = r
    return rank


def topk_keep_and_index(selected_ids: Sequence[int], n: int) -> tuple[list[int], list[int]]:
    """``post.topk_keep`` (u8) and ``post.out_index`` (detection index or −1) from the decoder's slot ids."""
    keep, out = [0] * n, [-1] * n
    for k, i in enumerate(selected_ids):
        keep[int(i)] = 1
        out[int(i)] = k
    return keep, out


def score_threshold_keep(scores: Sequence[float], threshold: float | None) -> list[int]:
    """``post.score_thr_keep``: score >= threshold (the metric uses ``>=``, ``SD/fusion_head.py:512``)."""
    if threshold is None:
        return [1] * len(scores)
    return [1 if float(s) >= threshold else 0 for s in scores]


def boosted_scores(scores: Sequence[float], track_ids: Sequence[int], num_new: int, prioritise: bool) -> list[float]:
    """Memory-selection score (``SD/fusion_head.py:1227-1229``): active tracks outside the first ``num_new`` slots
    get ``+ max(scores)``. Without ``prioritise_tracks`` the raw score is used (memory_manager.py:463)."""
    s = [float(x) for x in scores]
    if not prioritise or not s:
        return s
    top = max(s)
    return [v + (top if (i >= num_new and int(t) != INACTIVE_ID) else 0.0) for i, (v, t) in enumerate(zip(s, track_ids))]


def topk_set(scores: Sequence[float], k: int) -> set[int]:
    """Indices of the k largest scores (ties broken by lower index, deterministic)."""
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return set(order[:k])


def as_int_list(x: Any) -> list[int] | None:
    """Slot ids from a list, a numpy array or a torch tensor (any shape, e.g. [1, k] with the batch axis) -> a flat
    list of ints; None stays None. (An array must never be tested with ``x or []``: numpy refuses the truth value of
    an array with more than one element, owner report 2026-12-05.)"""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    if hasattr(x, "tolist"):
        x = x.tolist()
    out: list[int] = []

    def walk(v: Any) -> None:
        if isinstance(v, (list, tuple)):
            for w in v:
                walk(w)
        else:
            out.append(int(v))

    walk(x)
    return out


def keep_mask(selected: Any, n: int) -> list[int]:
    """``mem.keep``: 1 for slots propagated to the next frame's memory."""
    keep = [0] * n
    for i in as_int_list(selected) or []:
        if 0 <= i < n:
            keep[i] = 1
    return keep


def kept_by_boost(raw_scores: Sequence[float], keep: Sequence[int], k: int, prioritise: bool) -> list[int]:
    """``mem.kept_by_boost``: kept, but not among the top-k on the raw score (only possible with the boost)."""
    if not prioritise:
        return [0] * len(keep)
    raw_top = topk_set(raw_scores, k)
    return [1 if (kp and i not in raw_top) else 0 for i, kp in enumerate(keep)]


def track_decisions(prev_ids: Sequence[int], post_ids: Sequence[int], prev_misses: Sequence[int],
                    post_misses: Sequence[int]) -> list[int]:
    """``trk.decision`` per slot from TrackIdManager input/output (codes :data:`DECISION_CODES`).

    birth: inactive -> active; kill: active -> inactive; miss: stays active and the miss counter grew;
    continue: stays active otherwise; none: stays inactive.
    """
    out = []
    for a, b, ma, mb in zip(prev_ids, post_ids, prev_misses, post_misses):
        was, now = int(a) != INACTIVE_ID, int(b) != INACTIVE_ID
        if not was and now:
            out.append(DECISION_CODES["birth"])
        elif was and not now:
            out.append(DECISION_CODES["kill"])
        elif was and now:
            out.append(DECISION_CODES["miss"] if int(mb) > int(ma) else DECISION_CODES["continue"])
        else:
            out.append(DECISION_CODES["none"])
    return out


def same_set(a: Any, b: Any) -> bool | None:
    la, lb = as_int_list(a), as_int_list(b)
    if la is None or lb is None:
        return None
    return sorted(la) == sorted(lb)


def scoring_tensors(*, n: int, rank_ids: Sequence[int], out_ids: Sequence[int], final_scores: Sequence[float],
                    score_threshold: float | None, mem_scores: Sequence[float] | None = None,
                    post_track_ids: Sequence[int] | None = None, num_new: int = 0, prioritise: bool = False,
                    memory_selected: Any = None, memory_k: int = 0,   # list / array / tensor (as_int_list)
                    tim_prev: tuple[Sequence[int], Sequence[int]] | None = None,
                    tim_post: tuple[Sequence[int], Sequence[int]] | None = None) -> tuple[dict, dict]:
    """§2.1 ``post.*`` / ``mem.*`` / ``trk.*`` tensors from lists; returns (tensors, checks)."""
    t: dict[str, tuple] = {}
    checks: dict[str, Any] = {}
    memory_selected = as_int_list(memory_selected)
    t["post.rank"] = ("i32", ranks_from_sorted_ids(rank_ids, n))
    keep, out_index = topk_keep_and_index(out_ids, n)
    t["post.topk_keep"] = ("u8", keep)
    t["post.out_index"] = ("i32", out_index)
    t["post.score_thr_keep"] = ("u8", score_threshold_keep(final_scores, score_threshold))
    if mem_scores is not None and memory_k > 0:
        tids = list(post_track_ids) if post_track_ids is not None else [INACTIVE_ID] * n
        boosted = boosted_scores(mem_scores, tids, num_new, prioritise)
        t["mem.boosted_score"] = ("f32", boosted)
        mk = keep_mask(memory_selected, n)
        t["mem.keep"] = ("u8", mk)
        t["mem.kept_by_boost"] = ("u8", kept_by_boost(mem_scores, mk, memory_k, prioritise))
        if prioritise:  # the selection must be the top-k of the boosted score (fusion_head.py:1230)
            checks["mem_boost_verified"] = same_set(sorted(topk_set(boosted, memory_k)), memory_selected)
    if tim_prev is not None and tim_post is not None:
        t["trk.decision"] = ("u8", track_decisions(tim_prev[0], tim_post[0], tim_prev[1], tim_post[1]))
    return t, checks


# ------------------------------------------------------------------------------------------------ torch glue
def compute_scoring(fh: Any, decoder: Any, fho: Any, *, b: int = 0, score_threshold: float | None,
                    mm_kwargs: dict | None, memory_selected: Sequence[int] | None, tim_io: dict | None,
                    want_logits: bool, want_topk: bool) -> tuple[dict, dict]:
    """Torch part of §2.1 on the FusionHeadOutput of the frame (GPU machine)."""
    import torch

    from xtorch_usecases.multimodal.tasks.sparse_detection.fusion_head import (
        _compute_scores_indices_labels_keep_slot,
    )

    tensors: dict[str, tuple] = {}
    checks: dict[str, Any] = {}
    n = int(fho.box_logits[-1].shape[1])
    if want_logits:
        tensors["q.layer.logits"] = ("f16", torch.stack([x[b] for x in fho.box_logits]).float().cpu().numpy())
        if fho.box_quality_logits is not None:
            tensors["q.layer.quality"] = ("f16", torch.stack([x[b] for x in fho.box_quality_logits])
                                          .float().cpu().numpy())
    if not want_topk:
        return tensors, checks
    last = fho.box_logits[-1]
    # rank: the reference scoring with K = N and no reorder (sorted descending)
    _, rank_ids, _ = _compute_scores_indices_labels_keep_slot(
        last, n, reorder_topk=False, num_memory_tokens=decoder._num_memory_tokens,
        predict_subclasses=decoder._predict_subclasses)
    # output top-k: exactly the decoder call (fusion_head.py:215, hooks._on_box_decoder)
    out_scores, out_ids, _ = _compute_scores_indices_labels_keep_slot(
        last, decoder._max_num_detections, reorder_topk=decoder._reorder_topk,
        num_memory_tokens=decoder._num_memory_tokens, predict_subclasses=decoder._predict_subclasses)
    # final per-slot score = the score the decoder would assign (sigmoid of the max (parent) logit)
    # (_num_parent_classes == num_classes without subclasses, fusion_head.py:681-683, so this equals :148-160)
    final = fh._compute_max_scores(last[..., : fh._num_parent_classes])[b]
    mem_scores = post_tids = None
    if mm_kwargs is not None:
        mem_scores = mm_kwargs["scores"][b].float().tolist()
        post_tids = mm_kwargs["track_indices"][b].tolist()
        checks["mem_scores_equal_compute_max_scores"] = bool(torch.equal(
            mm_kwargs["scores"][b], fh._compute_max_scores(last[..., : fh._num_parent_classes])[b]))
    tim_prev = tim_post = None
    if tim_io:
        tim_prev = (tim_io["prev_ids"][b].tolist(), tim_io["prev_misses"][b].tolist())
        tim_post = (tim_io["post_ids"][b].tolist(), tim_io["post_misses"][b].tolist())
    t, c = scoring_tensors(
        n=n, rank_ids=rank_ids[b].tolist(), out_ids=out_ids[b].tolist(), final_scores=final.float().tolist(),
        score_threshold=score_threshold, mem_scores=mem_scores, post_track_ids=post_tids,
        num_new=n - int(fh._num_memory_tokens), prioritise=bool(fh._prioritise_tracks),
        memory_selected=memory_selected, memory_k=int(fh._num_memory_tokens), tim_prev=tim_prev, tim_post=tim_post)
    tensors.update(t)
    checks.update(c)
    # equivalence with the decoder's output scores (scores of the selected slots)
    sel = torch.as_tensor(out_ids[b].tolist(), dtype=torch.long, device=final.device)
    checks["topk_score_max_abs_diff"] = float((final[sel].float() - out_scores[b].float()).abs().max()) \
        if sel.numel() else 0.0
    return tensors, checks
