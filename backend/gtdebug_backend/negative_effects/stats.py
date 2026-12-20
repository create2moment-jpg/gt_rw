"""Paired bootstrap of the recall difference, resampled by sequence (numpy, loaded on first use)."""
from __future__ import annotations

MIN_VALID_SHARE = 0.8      # share of resamples in which a cell has at least one GT object, else no interval
BLOCK_CELLS = 500_000      # resamples x rows held at once (bounds the memory of a run with many cells)


def paired_intervals(counts: list[list[list[int]]], n_seq: int, resamples: int, seed: int, level: float
                     ) -> list[tuple[float, float] | None]:
    """The interval of ``recall_B - recall_A`` per row.

    ``counts[row][sequence] = [n, tp_a, tp_b, ...]``. One set of resampled sequences is shared by every row and by A and B (paired:
    a sequence that is drawn counts for both runs). A resample in which a row has no GT object is skipped; a row with too many
    skipped resamples (it lives in a few sequences only) gets ``None``. Rows are processed in blocks, so the memory is bounded by
    ``BLOCK_CELLS`` values per array. Deterministic for a fixed seed."""
    import numpy as np
    if not counts:
        return []
    arr = np.asarray([[c[:3] for c in row] for row in counts], dtype=np.float64).reshape(len(counts), n_seq, 3)   # row, sequence, (n, a, b)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_seq, [1.0 / n_seq] * n_seq, size=resamples).astype(np.float64)    # resample, sequence
    alpha = (1.0 - level) / 2.0
    block = max(1, BLOCK_CELLS // max(1, resamples))
    out: list[tuple[float, float] | None] = []
    for lo_row in range(0, arr.shape[0], block):
        part = arr[lo_row:lo_row + block]
        n = w @ part[:, :, 0].T                                                       # resample, row
        a = w @ part[:, :, 1].T
        b = w @ part[:, :, 2].T
        delta = np.full(n.shape, np.nan)
        np.divide(b - a, n, out=delta, where=n > 0)
        for j in range(delta.shape[1]):
            col = delta[:, j]
            col = col[~np.isnan(col)]
            if col.size < MIN_VALID_SHARE * resamples:
                out.append(None)
                continue
            lo, hi = np.quantile(col, [alpha, 1.0 - alpha])
            out.append((float(lo), float(hi)))
    return out


def median(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    m = len(s) // 2
    return float(s[m]) if len(s) % 2 else (s[m - 1] + s[m]) / 2.0
