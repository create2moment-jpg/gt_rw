"""Statistics of answers (DR-30): sums per recording, then a bootstrap over RECORDINGS (the unit that is independent).

Objects of one recording share road, weather and driver, so objects are not resampled. A draw is a multiplicity vector
(how often each recording is taken); with the draws as a matrix ``M`` (draws x recordings) every statistic of every draw
is one matrix product with the per-recording sums. Two runs use the SAME draws (paired), so the difference has the
noise of the model, not of the recordings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_RECORDINGS = 20  # below this no interval is trusted: enough_data = false
DRAWS = 2000
SEED = 20260101


def draw_matrix(n_recordings: int, n_draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """``M[b, r]``: how often recording ``r`` is taken in draw ``b`` (rows sum to ``n_recordings``). float64 for matmul."""
    if n_recordings == 0:
        return np.zeros((n_draws, 0))
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_recordings, np.full(n_recordings, 1.0 / n_recordings), size=n_draws).astype(np.float64)


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float] | None:
    """Percentile interval of the finite draws; None when fewer than half of the draws are defined."""
    v = values[np.isfinite(values)]
    if v.size == 0 or v.size < values.size / 2:
        return None
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(v, [a, 1.0 - a])
    return float(lo), float(hi)


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Elementwise num / den, NaN (unknown) where den is 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


@dataclass(frozen=True)
class Episodes:
    per_recording: np.ndarray  # episodes per recording
    false_frames: np.ndarray  # boxes (frames) per recording
    longest_s: float
    without_track: int  # boxes that have no track id (not counted as episodes)


def count_episodes(rec: np.ndarray, track: np.ndarray, time_ns: np.ndarray, n_recordings: int, bridge_s: float = 1.0) -> Episodes:
    """Episodes of false boxes: the same track id, gaps up to ``bridge_s`` bridged, counted at the first frame.

    ``rec``: recording index per box; ``track``: float, NaN = no track id; boxes without track id are not episodes."""
    has = np.isfinite(track)
    frames = np.bincount(rec, minlength=n_recordings).astype(np.float64)
    if not has.any():
        return Episodes(np.zeros(n_recordings), frames, 0.0, int((~has).sum()))
    r, k, t = rec[has], track[has], time_ns[has]
    order = np.lexsort((t, k, r))
    r, k, t = r[order], k[order], t[order]
    new = np.ones(len(r), dtype=bool)
    new[1:] = (r[1:] != r[:-1]) | (k[1:] != k[:-1]) | ((t[1:] - t[:-1]) > bridge_s * 1e9)
    per = np.bincount(r[new], minlength=n_recordings).astype(np.float64)
    ep_id = np.cumsum(new) - 1
    first = np.full(ep_id[-1] + 1, np.iinfo(np.int64).max, dtype=np.int64)
    last = np.zeros(ep_id[-1] + 1, dtype=np.int64)
    np.minimum.at(first, ep_id, t)
    np.maximum.at(last, ep_id, t)
    return Episodes(per, frames, float((last - first).max() / 1e9), int((~has).sum()))


def bounds_ratio(hit_in: float, miss_in: float, hit_unknown: float, miss_unknown: float) -> tuple[float | None, float | None, float | None]:
    """(value, low, high) of hits / (hits + misses). Unknown-membership objects are in the cohort or not, we do not know:
    the low bound adds only the unknown misses, the high bound only the unknown hits (the extremes of every possible split)."""
    den = hit_in + miss_in
    value = hit_in / den if den > 0 else None
    lo_den = den + miss_unknown
    hi_den = den + hit_unknown
    low = hit_in / lo_den if lo_den > 0 else None
    high = (hit_in + hit_unknown) / hi_den if hi_den > 0 else None
    return value, low, high
