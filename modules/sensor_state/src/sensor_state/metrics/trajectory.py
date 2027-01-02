"""One object over time: does a model follow it, and where is its box? Plain arrays, no store and no SQL: the core of ``scenarios``.

* :func:`episodes` cuts tracks into parts that fulfil a condition; :func:`follow` says for each part whether the model saw the object all the time, with holes or never.
* :func:`along_across` turns an error from the axes of our car into the way the object drives; :func:`behind_turn` gives a heading error the side of the turn.
* :func:`staying` are the false boxes a tracker would open a track for.
* :func:`ratio` and :func:`median` give one number of one model with its draws; :func:`told` compares it with the same number of the first model. All models share the
  draws of recordings (``stats.draw_matrix``), so a difference has the noise of the models and not of the recordings.

Units: metres, seconds, degrees; x forward, y left, counter-clockwise positive. NaN = not known, never 0. Rows of an episode stand together, in the order of time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sensor_state.metrics import missing_labels as M
from sensor_state.questions import stats

BRIDGE_S = 1.5  # the condition may be false this long inside one episode
MIN_JUDGED = 3  # frames; a shorter episode says nothing about holes
LONG_HOLE = 2  # misses in a row; one missed frame is repaired by the tracker
MOVING_M_S = 1.0  # from here an object has a direction of travel
TURN_DEG_S = 3.0  # from here the turn of the object against ours has a side


# ------------------------------------------------------------------------------------------------------------------- episodes
def episodes(track: np.ndarray, time_s: np.ndarray, bridge_s: float = BRIDGE_S) -> np.ndarray:
    """The episode number of every row that fulfils the condition, ordered by track and time. ``track`` below 0 (no track): -1. Give the rows that are not judged too: the
    condition holds there, so they do not end an episode."""
    new = np.ones(track.size, dtype=bool)
    new[1:] = (track[1:] != track[:-1]) | (time_s[1:] - time_s[:-1] > bridge_s)
    has = track >= 0
    return np.where(has, np.cumsum(new & has) - 1, -1)


@dataclass(frozen=True)
class Followed:
    """What one model made of every episode. Counts are judged frames. ``after``: behind the first find; a miss before it is a late find, not a hole."""

    judged: np.ndarray
    seen: np.ndarray
    delay_s: np.ndarray  # first judged frame to first find, NaN = never found
    after: np.ndarray
    missed_after: np.ndarray
    hole_after: np.ndarray  # the longest one behind the first find
    lost_at_end: np.ndarray  # misses in a row up to the end, 0 when never found
    hole: np.ndarray  # the longest one anywhere, also before the first find
    hole_row: np.ndarray  # the row where that one starts, -1 = no miss


def _longest(miss: np.ndarray, episode: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(length, first row) of the longest run of misses of every episode, the earliest of equal ones."""
    starts = miss.copy()
    starts[1:] &= ~(miss[:-1] & (episode[1:] == episode[:-1]))
    first = np.flatnonzero(starts)
    size, row = np.zeros(n, dtype=np.int64), np.full(n, -1, dtype=np.int64)
    if first.size:
        length = np.bincount((np.cumsum(starts) - 1)[miss], minlength=first.size)
        of = episode[first]
        order = np.lexsort((first, -length, of))
        names, at = np.unique(of[order], return_index=True)
        size[names], row[names] = length[order][at], first[order][at]
    return size, row


def after_find(episode: np.ndarray, seen: np.ndarray, n: int) -> np.ndarray:
    """True for the rows behind the first find of their episode."""
    first = np.full(n, seen.size, dtype=np.int64)
    names, at = np.unique(episode[seen], return_index=True)
    first[names] = np.flatnonzero(seen)[at]
    return np.arange(seen.size) > first[episode]


def follow(episode: np.ndarray, time_s: np.ndarray, seen: np.ndarray, n: int) -> Followed:
    """``episode``: 0 to ``n`` - 1, one per judged row. Rows that are not judged are left out before: they neither extend nor end a hole."""
    rows = np.arange(seen.size)
    begin, last = np.zeros(n, dtype=np.int64), np.full(n, -1, dtype=np.int64)
    names, at = np.unique(episode, return_index=True)
    begin[names] = at
    last[episode] = rows
    after = after_find(episode, seen, n)
    count = lambda m: np.bincount(episode[m], minlength=n)  # noqa: E731
    delay = np.full(n, np.nan)
    found, at = np.unique(episode[seen], return_index=True)
    delay[found] = time_s[np.flatnonzero(seen)[at]] - time_s[begin[found]]
    last_seen = np.full(n, -1, dtype=np.int64)
    last_seen[episode[seen]] = rows[seen]
    hole, hole_row = _longest(~seen, episode, n)
    return Followed(judged=count(np.ones(seen.size, dtype=bool)), seen=count(seen), delay_s=delay, after=count(after), missed_after=count(after & ~seen),
                    hole_after=_longest(after & ~seen, episode, n)[0], lost_at_end=np.where(last_seen >= 0, last - last_seen, 0), hole=hole, hole_row=hole_row)


def per_episode_median(episode: np.ndarray, value: np.ndarray, n: int) -> np.ndarray:
    """Median of the values that are not NaN (``inf`` counts as large), NaN without one."""
    ok = ~np.isnan(value)
    e, v = episode[ok], value[ok]
    order = np.lexsort((v, e))
    e, v = e[order], v[order]
    out = np.full(n, np.nan)
    names, start, count = np.unique(e, return_index=True, return_counts=True)
    out[names] = (v[start + (count - 1) // 2] + v[start + count // 2]) / 2.0
    return out


# ------------------------------------------------------------------------------------------------------------------- geometry
def along_across(dx: np.ndarray, dy: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A difference (box minus label) along the way the object drives, ahead positive, and across it, left positive. NaN below ``MOVING_M_S``: no direction."""
    speed = np.hypot(vx, vy)
    with np.errstate(divide="ignore", invalid="ignore"):
        ux, uy = (np.where(speed >= MOVING_M_S, v / speed, np.nan) for v in (vx, vy))
    return dx * ux + dy * uy, dy * ux - dx * uy


def half_turn(deg: np.ndarray) -> np.ndarray:
    """Front and back mixed up is another fault than a turned box: the error modulo half a turn, -90 to 90."""
    return (deg + 90.0) % 180.0 - 90.0


def behind_turn(heading_error: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """The heading error with the side of the turn: negative = the box is behind it. ``turn``: that of the object minus ours, because the error is in the axes of our car."""
    return np.where(np.abs(turn) >= TURN_DEG_S, half_turn(heading_error) * np.sign(turn), np.nan)


def at_label_time(x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, our_speed: np.ndarray, our_turn: np.ndarray, offset_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far the object moves in the axes of our car in ``offset_s`` (frame time minus prediction time): what to add to a box of the earlier moment."""
    w = np.radians(our_turn)
    some = offset_s != 0.0  # without an offset nothing has to be known
    return np.where(some, (vx - our_speed + w * y) * offset_s, 0.0), np.where(some, (vy - w * x) * offset_s, 0.0)


# ---------------------------------------------------------------------------------------------------------------- false boxes
@dataclass(frozen=True)
class Staying:
    """The false boxes that stay at their place: one row per box, ``chain`` says which belong together."""

    chain: np.ndarray
    frame: np.ndarray
    cls: np.ndarray
    x: np.ndarray
    y: np.ndarray
    first: np.ndarray  # per chain: its first frame
    length_s: np.ndarray


def staying(frame: np.ndarray, cls: np.ndarray, x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, frames: M.Frames) -> Staying:
    """Chains (``missing_labels.chains``) over at least ``MIN_FRAMES`` labelled frames in a row. ``frame``: row in ``frames``."""
    none = np.empty(frame.size, dtype=object)
    rows = [c for c in M.chains(M.Seen(frame, cls, x, y, vx, vy, none, none), frames) if len(c) >= M.MIN_FRAMES]
    at = np.array([i for c in rows for i in c], dtype=np.int64)
    first, last = (np.array([int(frame[c[k]]) for c in rows], dtype=np.int64) for k in (0, -1))
    return Staying(np.repeat(np.arange(len(rows)), [len(c) for c in rows]), frame[at], cls[at], x[at], y[at], first, frames.time_s[last] - frames.time_s[first])


def shared(mine: Staying, others: list[Staying]) -> np.ndarray:
    """Per chain: another model has a staying box of the same class within the match distance, in at least ``MIN_FRAMES`` frames of it."""
    out = np.zeros(mine.first.size, dtype=bool)
    for o in others:
        order = np.argsort(o.frame, kind="stable")
        of = o.frame[order]
        begin = np.searchsorted(of, mine.frame, side="left")
        count = np.searchsorted(of, mine.frame, side="right") - begin
        i = np.repeat(np.arange(mine.frame.size), count)
        j = order[np.arange(i.size) - np.repeat(np.cumsum(count) - count, count) + begin[i]]
        near = (mine.cls[i] == o.cls[j]) & (np.hypot(mine.x[i] - o.x[j], mine.y[i] - o.y[j]) <= M.MATCH_M)
        out |= np.bincount(mine.chain[np.unique(i[near])], minlength=out.size) >= M.MIN_FRAMES
    return out


# ------------------------------------------------------------------------------------------------------- numbers and intervals
@dataclass(frozen=True)
class Bins:
    """A histogram for medians. Its bins are centred on multiples of ``step``, so 0 stays 0. Values beyond the ends count at the ends."""

    step: float
    low: float
    high: float

    def count(self, value: np.ndarray, recording: np.ndarray, n_recordings: int) -> tuple[np.ndarray, int]:
        """(recordings x bins, the number of the first bin): only the bins that are used."""
        k = np.rint(np.clip(value, self.low, self.high) / self.step).astype(np.int64)
        first = int(k.min())
        width = int(k.max()) - first + 1
        return np.bincount(recording * width + k - first, minlength=n_recordings * width).reshape(n_recordings, width).astype(np.float32), first


@dataclass(frozen=True)
class Number:
    """One measure of one model. ``draws``: its value in every draw, None = too few recordings. ``over``: the median lies beyond what can be measured."""

    value: float | None
    n: int
    draws: np.ndarray | None = None
    over: bool = False
    step: float = 0.0


def enough(recording: np.ndarray, draws: np.ndarray | None) -> bool:
    return draws is not None and np.unique(recording).size >= stats.MIN_RECORDINGS


def ratio(part: np.ndarray, whole: np.ndarray, recording: np.ndarray, draws: np.ndarray | None, factor: float = 1.0) -> Number:
    """``factor`` x sum of ``part`` / sum of ``whole``. ``draws``: draws x recordings, or None for no interval; ``recording``: column of it."""
    n = float(whole.sum())
    if not n > 0:
        return Number(None, 0)
    got = None
    if draws is not None and enough(recording[whole > 0], draws):
        a, b = (draws @ np.bincount(recording, weights=v, minlength=draws.shape[1]) for v in (part, whole))
        got = factor * stats.ratio(a, b)
    return Number(factor * float(part.sum()) / n, round(n), got)


def median(value: np.ndarray, recording: np.ndarray, draws: np.ndarray | None, bins: Bins) -> Number:
    """The exact median of the values that are not NaN; its draws come from a histogram per recording. ``inf``: larger than can be measured; a median there is ``over``."""
    ok = ~np.isnan(value)
    v, rec = value[ok].astype(np.float64), recording[ok]
    if not v.size:
        return Number(None, 0)
    got = None
    if draws is not None and enough(rec, draws):
        table, first = bins.count(v, rec, draws.shape[1])
        upto = np.cumsum(draws.astype(np.float32) @ table, axis=1, dtype=np.float64)
        n = upto[:, -1:]
        middle = (np.sum(upto <= (n - 1) // 2, axis=1) + np.sum(upto <= n // 2, axis=1)) / 2.0
        got = np.where(n[:, 0] > 0, (middle + first) * bins.step, np.nan)
    m = float(np.median(v))
    over = bool(np.isinf(m))
    return Number(None if over else m, int(v.size), got, over, bins.step)


def _range(draws: np.ndarray, value: float | None, step: float) -> list[float] | None:
    got = stats.interval(draws)
    if got is None:
        return None
    low, high = got
    if value is not None:  # the draws are on the grid of the histogram, the value is not
        low = value if low - step <= value < low else low
        high = value if high < value <= high + step else high
    return [round(low, 6), round(high, 6)]


def told(x: Number, first: Number | None) -> dict[str, Any]:
    """The number for the answer, with the difference to that of the first model (None: this is the first one)."""
    out: dict[str, Any] = {"value": None if x.value is None else round(x.value, 6), "n": x.n, "interval": None if x.draws is None else _range(x.draws, x.value, x.step), "over": x.over}
    if first is None:
        return out
    diff = None if x.value is None or first.value is None else x.value - first.value
    both = None if diff is None or x.draws is None or first.draws is None else _range(x.draws - first.draws, diff, x.step + first.step)
    return {**out, "diff": None if diff is None else round(diff, 6), "diff_interval": both}
