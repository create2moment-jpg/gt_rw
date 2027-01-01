"""Are labels and our own position from the same moment? Parked vehicles tell it, without a model.

A parked vehicle has one place in the world. Where the label puts it, in the car, and where that place is seen from our pose differ by ``t * (w J x + v)`` when the
label is ``t`` seconds older than the pose: we turned by ``w`` and drove ``v`` in between. ``x`` is the place in the car, ``J`` a quarter turn. So the error has a known
pattern, and its size is the time. Like in ``turning``: positive = the labels lie where vehicles were before the moment of the pose.

* The place of a track comes from the frames in which we hardly turn (``CALM``): in a turn the error itself would move it. "Parked" is decided there too, because a time
  error gives far parked vehicles a speed in a turn. What the place inherits from those frames is taken out of the pattern in the same way.
* A label frame that is a constant piece too far forward or left has columns of its own.
* The pose is read at its nearest sample; the distance of that sample to the frame time is known and taken out first.

What it cannot say: if the labels or the pose are late. And labels that were placed once in the world and projected with this same pose fit it by construction:
then ``fixed`` is true and there is nothing to measure.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sensor_state.metrics import turning as T
from sensor_state.metrics.label_rules import VEHICLES, Labels, _per_group, _runs

CALM = 2.0  # deg/s
MIN_CALM = 3  # frames of a track in which we do not turn
PARKED_MOVE_M = 1.0  # in calm frames
FIXED_M = 0.02  # parked labels that stay this exactly at one place were not placed frame by frame
SPLIT_M = 20.0


def rows(a: Labels, speed: np.ndarray, pose_ms: np.ndarray, heading: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """One row per label of a parked vehicle within 5 to 50 m. ``a`` ordered by recording, track, frame; ``speed`` ours in m/s; ``heading`` ours in the world (deg)."""
    n = a.frame.size
    c, s = np.cos(np.radians(heading)), np.sin(np.radians(heading))
    w, lag = np.radians(a.turn), np.nan_to_num(pose_ms) / 1000.0
    px, py = -w * a.y + speed, w * a.x  # w J x + v, in the car
    pat = np.stack([c * px - s * py, s * px + c * py], 1)  # in the world
    fwd, left = np.stack([c, s], 1), np.stack([-s, c], 1)
    place = np.stack([a.wx, a.wy], 1) - lag[:, None] * pat  # as if the pose sample were at the frame time
    ok = np.isfinite(place).all(1) & np.isfinite(a.turn) & np.isfinite(speed) & (a.track != "") & np.isin(a.cls, VEHICLES)
    keep = np.zeros(n, bool)
    err, pattern, f, lf = (np.zeros((n, 2)) for _ in range(4))
    seen = {"tracks": 0, "parked": 0}
    spread: list[float] = []
    start, _ = _runs(a.recording, a.track)

    def one(g: slice) -> None:
        i = np.flatnonzero(ok[g]) + g.start
        calm = i[np.abs(a.turn[i]) < CALM]
        if calm.size < MIN_CALM:
            return
        seen["tracks"] += 1
        middle = np.median(place[calm], 0)
        away = np.hypot(*(place[calm] - middle).T)
        if away.max() > PARKED_MOVE_M:
            return
        seen["parked"] += 1
        spread.append(float(np.median(np.hypot(*(place[i] - middle).T))))
        keep[i] = True
        for to, of in ((err, place), (pattern, pat), (f, fwd), (lf, left)):
            to[i] = of[i] - of[calm].mean(0)

    _per_group(start, n, one)
    r = a.distance
    keep &= (r >= T.NEAR_M) & (r <= T.FAR_M)
    i = np.flatnonzero(keep)
    side = np.stack([c[i] * -a.y[i] - s[i] * a.x[i], s[i] * -a.y[i] + c[i] * a.x[i]], 1) / r[i, None]  # across the line of sight, in the world
    across = lambda v: np.degrees((v[i] * side).sum(1) / r[i])  # noqa: E731
    out = {"recording": a.recording[i], "track": a.track[i], "frame": a.frame[i], "turn": a.turn[i], "distance": r[i], "angle": across(err), "pattern": across(pattern), "forward": across(f), "left": across(lf)}
    return out, {**seen, "fixed": int(bool(spread) and float(np.median(spread)) < FIXED_M)}


def time_of(t: dict[str, np.ndarray], more: tuple[str, ...]) -> dict[str, Any]:
    """The time in ``angle``, over all, near and far, and of every recording. ``t``: columns recording, frame, turn, distance, angle, pattern and ``more``, a row per vehicle."""
    def one(m: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        return T.fit(t["pattern"][m], t["angle"][m], t["recording"][m], [t[k][m] for k in more], turning=t["turn"][m])

    n = t["turn"].size
    got, clean = one(np.ones(n, bool))
    _, first, number = np.unique(np.char.add(np.char.add(t["recording"].astype(str), "|"), t["frame"].astype(str)), return_index=True, return_inverse=True)
    each = T.by_recording(T.per_frame(number, t["pattern"], first.size), T.per_frame(number, clean, first.size), t["recording"][first])
    near = t["distance"] < SPLIT_M
    return {"verdict": T.verdict(got, None, each), "time": got, "near": one(near)[0], "far": one(~near)[0], "by_recording": each}


def measure(t: dict[str, np.ndarray], seen: dict[str, int]) -> dict[str, Any]:
    """Labels against our pose; ``t`` and ``seen``: what :func:`rows` gives, also of many recordings put together."""
    got = time_of(t, ("forward", "left"))
    return {**got, "verdict": "fixed" if seen["fixed"] else got["verdict"], "tracks": seen["tracks"], "parked": seen["parked"]}
