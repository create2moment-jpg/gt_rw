"""Link of the frames a model evaluated to the frames of a dataset version (MODULE_INTERFACE section 2).

Predictions carry the camera time, labels their own time (some milliseconds apart). For each evaluated frame the nearest
frame of the dataset version within the window is taken; the difference is kept. Two evaluated frames never share one
dataset frame: the nearer one keeps it, the other is ``no_frame`` (and counted, so that nothing is lost silently).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OK, NO_FRAME, NOT_LABELLED = "ok", "no_frame", "not_labelled"


@dataclass(frozen=True)
class Link:
    frame_pos: np.ndarray  # int64: position in the dataset frame list, -1 = none
    offset_ms: np.ndarray  # float64: frame time minus prediction time; NaN = none
    status: np.ndarray  # object array of str
    shared: int  # evaluated frames that lost their dataset frame to a nearer one


def link_frames(pred_time_ns: np.ndarray, frame_time_ns: np.ndarray, labelled: np.ndarray, max_offset_ns: int) -> Link:
    """``frame_time_ns`` must be sorted ascending. Ties between two dataset frames go to the earlier one."""
    n = len(pred_time_ns)
    pos = np.full(n, -1, dtype=np.int64)
    off = np.full(n, np.nan)
    status = np.full(n, NO_FRAME, dtype=object)
    if n == 0 or len(frame_time_ns) == 0:
        return Link(pos, off, status, 0)
    right = np.clip(np.searchsorted(frame_time_ns, pred_time_ns), 0, len(frame_time_ns) - 1)
    left = np.clip(right - 1, 0, len(frame_time_ns) - 1)
    dl, dr = np.abs(frame_time_ns[left] - pred_time_ns), np.abs(frame_time_ns[right] - pred_time_ns)
    best = np.where(dl <= dr, left, right)
    dist = np.minimum(dl, dr)
    near = dist <= max_offset_ns
    # one dataset frame per evaluated frame: the nearest evaluated frame wins, on a tie the earlier one
    order = np.lexsort((np.arange(n), dist))
    taken: set[int] = set()
    shared = 0
    for i in order.tolist():
        if not near[i]:
            continue
        b = int(best[i])
        if b in taken:
            shared += 1
            continue
        taken.add(b)
        pos[i] = b
        off[i] = (frame_time_ns[b] - pred_time_ns[i]) / 1e6
        status[i] = OK if labelled[b] else NOT_LABELLED
    return Link(pos, off, status, shared)
