"""Helpers of the fact group `frame_scene` (not a group itself): seconds lined up to frames, "seconds until / since", the clock check.

All times are integer nanoseconds. A "second" is one row of a scene stream (``SceneSecond``); there is about one per second.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sensor_state.core.model import SceneSecond

BOOL_FIELDS = ("on_highway", "on_ramp", "in_tunnel", "at_intersection", "on_roundabout")
FIELDS = (*BOOL_FIELDS, "road_type")


@dataclass(frozen=True)
class Merged:
    """Seconds sorted by time, one per time; ``values[field][i]`` is the value or None (no value, or rows that disagree)."""

    times: np.ndarray  # int64, corrected by the clock shift
    values: dict[str, list[Any]]


def merge(seconds: Sequence[SceneSecond], shift_ns: int = 0) -> Merged:
    """Rows at the same time are one second: a field with one value in all of them keeps it; no value or a disagreement is unknown."""
    by_time: dict[int, list[SceneSecond]] = {}
    for s in seconds:
        by_time.setdefault(int(s.time_ns) + shift_ns, []).append(s)
    times = sorted(by_time)
    values: dict[str, list[Any]] = {f: [] for f in FIELDS}
    for t in times:
        for f in FIELDS:
            got = [getattr(r, f) for r in by_time[t]]
            values[f].append(got[0] if all(g is not None and g == got[0] for g in got) else None)
    return Merged(np.asarray(times, dtype=np.int64), values)


def nearest(times: np.ndarray, queries: np.ndarray, window_ns: int) -> np.ndarray:
    """Index of the time nearest to each query within the window, -1 for none; on a tie the earlier one (as the readers do)."""
    out = np.full(len(queries), -1, dtype=np.int64)
    if len(times) == 0 or len(queries) == 0:
        return out
    i = np.searchsorted(times, queries)
    lo = np.clip(i - 1, 0, len(times) - 1)
    hi = np.clip(i, 0, len(times) - 1)
    d_lo, d_hi = np.abs(times[lo] - queries), np.abs(times[hi] - queries)
    best = np.where(d_hi < d_lo, hi, lo)
    d = np.minimum(d_lo, d_hi)
    return np.where(d <= window_ns, best, out)


def distance_s(times: np.ndarray, flag: Sequence[bool | None], i: int, t: int, forward: bool, max_gap_ns: int,
               horizon_s: float, edge_known: bool) -> float | None:
    """Seconds from frame time ``t`` (whose nearest second is ``i``) to the next (``forward``) or last true second.
    0 when the frame's own second is true. An unknown second, or a step between seconds above ``max_gap_ns``, makes it unknown.
    Running off the end of the seconds gives ``horizon_s`` (60 = "60 s or more, or none inside this recording") when the seconds
    reach the end of the recording (``edge_known``), else unknown. Never more than ``horizon_s``."""
    if flag[i] is None:
        return None
    if flag[i]:
        return 0.0
    step, j, prev = (1 if forward else -1), i, i
    horizon_ns = horizon_s * 1e9
    while True:
        j += step
        if not 0 <= j < len(times):
            return horizon_s if edge_known else None
        if abs(int(times[j]) - int(times[prev])) > max_gap_ns:
            return None
        if flag[j] is None:
            return None
        gap = abs(int(times[j]) - t)
        if flag[j]:
            return min(horizon_s, gap / 1e9)
        if gap >= horizon_ns:
            return horizon_s
        prev = j


@dataclass(frozen=True)
class Shift:
    """Result of the clock check: ``seconds`` is the shift to ADD to the stream's times to get the frame clock, None when it
    cannot be decided (``why`` says so in words)."""

    seconds: int | None
    corr: float | None
    why: str = ""


def find_shift(seconds: Sequence[SceneSecond], frame_times: np.ndarray, frame_speed: np.ndarray, *, window_ns: int, max_shift_s: int,
               min_pairs: int, min_corr: float, margin: float) -> Shift:
    """Compare the ego speed of the stream with that of the frames at every whole-second shift from -max to +max. The best shift
    counts when it has at least ``min_pairs`` pairs, a correlation of at least ``min_corr``, is higher than both neighbours
    (a peak at 1 s) and higher than every shift more than 3 s away by ``margin``. Correlation, not difference: the unit of the
    stream's speed is not assumed."""
    s_t = np.asarray([s.time_ns for s in seconds if s.ego_speed is not None], dtype=np.int64)
    s_v = np.asarray([s.ego_speed for s in seconds if s.ego_speed is not None], dtype=float)
    ok = ~np.isnan(frame_speed)
    f_t, f_v = frame_times[ok], frame_speed[ok]
    if len(s_t) < min_pairs or len(f_t) < min_pairs:
        return Shift(None, None, "too few ego speeds to compare the clocks")
    order = np.argsort(f_t, kind="stable")
    f_t, f_v = f_t[order], f_v[order]
    shifts = list(range(-max_shift_s, max_shift_s + 1))
    corr = np.full(len(shifts), np.nan)
    for k, sh in enumerate(shifts):
        idx = nearest(f_t, s_t + sh * 1_000_000_000, window_ns)
        use = idx >= 0
        if use.sum() < min_pairs:
            continue
        a, b = s_v[use], f_v[idx[use]]
        if np.std(a) < 1e-9 or np.std(b) < 1e-9:
            continue  # a constant speed says nothing about the clock
        corr[k] = float(np.corrcoef(a, b)[0, 1])
    if np.all(np.isnan(corr)):
        return Shift(None, None, "the ego speed is constant or the clocks do not overlap at any shift")
    k = int(np.nanargmax(corr))
    best = float(corr[k])
    if best < min_corr:
        return Shift(None, best, f"best correlation {best:.2f} is below {min_corr:.2f}")
    if k in (0, len(shifts) - 1):
        return Shift(None, best, "the best shift is at the end of the range searched")
    for nb in (k - 1, k + 1):
        if not np.isnan(corr[nb]) and corr[nb] >= best:
            return Shift(None, best, "no single peak at 1 s")
    far = np.array([abs(sh - shifts[k]) > 3 for sh in shifts]) & ~np.isnan(corr)
    if far.any() and float(corr[far].max()) > best - margin:
        return Shift(None, best, f"another shift is as good (within {margin:g})")
    return Shift(shifts[k], best)
