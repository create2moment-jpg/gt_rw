"""Radar heatmap proposals of the 1v5r head, per radar query slot (W38 B7; no torch import, pure Python).

The reference head (``SD/head.py:241-319`` ``_extract_radar_queries``, called at ``:451-473``) takes the radar head's
decoded peaks (``BevBox3dInferenceDecoding``: ``center`` [B, K_raw, 3], ``objectness`` [B, K_raw, 1]), keeps the top
``num_radar_queries`` (32) by score and **parks** every proposal below ``radar_query_score_threshold`` (0.01) at the
metric origin with score 0 (finding F-112 / 1V-C1, ``docs/online_1v5r/04_query_lifecycle.md`` section 3.3). The parked
score is overwritten in the reference, so the capture cannot read it back from ``RadarQueryProposals``: a forward hook
on ``head._radar_head`` (read-only, no monkeypatching) takes the decoded peaks and repeats the selection here.

Tensors per frame (radar slots are the first R slots of the fusion head, in this order):
``r.prop.score`` f32 [R] proposal score before parking, ``r.prop.center`` f32 [R,3] proposal centre before parking,
``r.prop.parked`` u8 [R] 1 = the reference moved this slot to the origin, ``r.prop.ref_err`` f32 [R] distance between
the slot's captured reference point ``q.ref_point`` and the position the reference would have used (origin when parked,
else the centre): a check that this repeat of the selection matches the model (0 within float error), and at level
full ``r.prop.heatmap`` f16 [X,Y] (the radar head's objectness map; evaluation mode only). Units: ``r.prop.score`` is
a probability (the decoder's sigmoid output, ``box3d/head.py:94``), but ``r.prop.heatmap`` is the train-output
objectness, i.e. LOGITS (apply a sigmoid to compare it with the scores).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def decoding_of(result: Any) -> Any:
    """The ``BevBox3dInferenceDecoding`` inside the radar head's result, or None (training output: not decoded).

    Mirrors ``head.py:451-470``: inference ``(decoding, topk_indices)`` (the second item is a tensor), evaluation
    ``(train_output, (decoding, topk_indices))`` (the second item is a tuple)."""
    if isinstance(result, tuple) and len(result) == 2:
        first, second = result
        if isinstance(second, tuple) and len(second) == 2:
            return second[0]
        return first if hasattr(first, "center") and hasattr(first, "objectness") else None
    return None


def heatmap_of(result: Any) -> Any:
    """The train-output objectness map ``[B, 1, X, Y]`` of an evaluation-mode result, else None."""
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], tuple):
        return getattr(result[0], "objectness", None)
    return None


def select(scores: Sequence[float], centers: Sequence[Sequence[float]], num_queries: int,
           threshold: float) -> dict[str, Any]:
    """Top ``num_queries`` proposals by score and which ones the reference parks.

    ``scores`` [K_raw] and ``centers`` [K_raw][3] are the decoded peaks of one batch element. Fewer peaks than
    ``num_queries`` are padded with zero score at the origin and count as parked (``head.py:289-296``). With a
    positive ``threshold`` a score below it is parked (``head.py:299-304``), so ``score`` keeps the value the
    reference zeroes. Ties keep the lower raw index first (``torch.topk`` does not promise an order for equal
    scores; ``r.prop.ref_err`` shows when it differed). A non-finite (NaN) score sorts FIRST, as ``torch.topk`` does,
    and is parked (``NaN >= threshold`` is False in ``head.py:299``)."""
    if num_queries < 0 or len(scores) != len(centers):
        raise ValueError("scores and centers must be the same length and num_queries >= 0")
    order = sorted(range(len(scores)), key=lambda i: (0, 0.0, i) if math.isnan(float(scores[i])) else (1, -float(scores[i]), i)
                   )[:num_queries]
    score = [float(scores[i]) for i in order]
    center = [[float(x) for x in centers[i][:3]] for i in order]
    parked = [bool(threshold > 0.0 and not s >= threshold) for s in score]
    for _ in range(num_queries - len(order)):
        score.append(0.0)
        center.append([0.0, 0.0, 0.0])
        parked.append(True)
    return {"score": score, "center": center, "parked": parked}


def ref_error(ref_point: Sequence[Sequence[float]], center: Sequence[Sequence[float]],
              parked: Sequence[bool], bounds: Sequence[float] | None = None) -> list[float]:
    """Distance (m) per radar slot between the captured ``q.ref_point`` and where the reference puts the query.

    ``bounds`` = the head detection range ``(x_min, y_min, z_min, x_max, y_max, z_max)``: the captured reference point
    is the position after the head's rescaler, which stays inside the range, so the expected centre (a decoded peak that
    can lie outside it in z) is clamped to it before the comparison, else a legal out-of-range peak reads as a failed
    capture check."""
    lo = hi = None
    if bounds is not None and len(bounds) == 6:
        lo, hi = [float(v) for v in bounds[:3]], [float(v) for v in bounds[3:]]
    out = []
    for r, (c, p) in enumerate(zip(center, parked, strict=True)):
        if r >= len(ref_point):
            out.append(math.nan)
            continue
        want = (0.0, 0.0, 0.0) if p else tuple(float(x) for x in c[:3])
        if lo is not None and hi is not None:
            want = tuple(min(max(w, a), b) for w, a, b in zip(want, lo, hi, strict=True))
        out.append(math.dist([float(x) for x in ref_point[r][:3]], want))
    return out
