"""Which labels contradict themselves? Rules on plain arrays, without a model and without sensor data: the one core of ``gt-quality`` (a store) and of the
dataset check "label quality" (original files).

A rule that fires is a **suspicion**, not a proven error. The limits come from physics and are never fitted to data.

``Labels``: one row per labelled object, in any order; ``Frames``: one row per labelled frame. Units: metres, seconds, degrees; left and counter-clockwise positive.
``frame`` counts the labelled frames of a recording from 0 without holes, so neighbour frames differ by 1.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

VEHICLES = ("PassengerCar", "LargeVehicle", "RidableVehicle")
STEP_MAX_S = 0.7  # neighbour frames further apart are not compared (the usual step is 0.47 s)
JUMP_M_S2 = 10.0  # no road user accelerates more: 0.5 * a * dt^2 beside the line between the neighbours, about 1.1 m
TURN_AROUND_DEG = 120.0
SIZE_M, SIZE_SHARE = 0.5, 0.10
MIN_TRACK = 3  # frames, before a track has a usual class and size
BROKEN_M, BROKEN_FRAMES = 2.0, 2  # the next track starts this close to where the first would be, within so many frames
DOUBLE_M = 0.5
EMPTY_M = 50.0
HIDDEN_SHARE = 0.5  # more of the rays end in front of the box: hidden, so no point is expected
FAULT_SHARE, FAULT_LEAST = 0.5, 3  # so many tracks of one frame jump together: the frame is wrong, not the labels
DISTANCES = (0.0, 50.0, 100.0, 150.0, np.inf)
TURNS = (0.0, 2.0, 6.0, 15.0, np.inf)  # deg/s, our own turn rate
OFF_M, AT_M = 0.5, 25.0  # a moment is worth a look when it moves something AT_M away by more than this, if nobody corrected it

LABEL_RULES = ("jump", "turn_around", "class_change", "size_change", "hole", "broken", "double", "empty")
FRAME_RULES = ("frame_fault", "frame_gap", "lidar_moment", "pose_moment")
UNITS = {"jump": "m", "turn_around": "deg", "class_change": "", "size_change": "m", "hole": "frames", "broken": "m", "double": "m", "empty": "", "frame_fault": "tracks",
         "frame_gap": "s", "lidar_moment": "m", "pose_moment": "m"}


@dataclass(frozen=True)
class Labels:
    recording: np.ndarray
    frame: np.ndarray  # int
    time_s: np.ndarray
    track: np.ndarray  # text, "" = no track
    cls: np.ndarray
    x: np.ndarray  # car axes
    y: np.ndarray
    length: np.ndarray
    wx: np.ndarray  # in the world; NaN without a pose
    wy: np.ndarray
    wyaw: np.ndarray
    turn: np.ndarray  # our turn rate
    points: np.ndarray  # lidar points in the box, NaN = no lidar
    hidden: np.ndarray  # share of rays blocked in front, NaN = not known

    @property
    def distance(self) -> np.ndarray:
        return np.hypot(self.x, self.y)

    def take(self, i: np.ndarray) -> Labels:
        return Labels(**{k: v[i] for k, v in self.__dict__.items()})


@dataclass(frozen=True)
class Frames:
    recording: np.ndarray
    frame: np.ndarray
    time_s: np.ndarray
    turn: np.ndarray
    lidar_ms: np.ndarray  # sample minus frame time, NaN = no sample
    pose_ms: np.ndarray


@dataclass(frozen=True)
class Found:
    """One rule: which rows it could judge, which fired, and by how much (``value``, unit in ``UNITS``)."""

    checked: np.ndarray
    fired: np.ndarray
    value: np.ndarray
    note: dict[int, str] = field(default_factory=dict)  # row -> text (the class it changed from)


def wrap(deg: Any) -> Any:
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def order(a: Labels) -> Labels:
    """By recording, track and frame: the order all rules need."""
    return a.take(np.lexsort((a.frame, a.track, a.recording)))


def _runs(*keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(start of every group of equal neighbours, group number of every row)."""
    n = keys[0].size
    if not n:
        return np.zeros(0, int), np.zeros(0, int)
    new = np.ones(n, bool)
    new[1:] = np.logical_or.reduce([k[1:] != k[:-1] for k in keys])
    return np.flatnonzero(new), np.cumsum(new) - 1


def _per_group(start: np.ndarray, n: int, fn: Callable[[slice], None]) -> None:
    for a, b in zip(start, [*start[1:], n], strict=True):
        fn(slice(int(a), int(b)))


def _none(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)


def track_rules(a: Labels) -> dict[str, Found]:
    """``a`` in the order of :func:`order`."""
    n = a.frame.size
    start, group = _runs(a.recording, a.track)
    tracked = a.track != ""
    # a track number that is in a frame twice cannot be followed
    twice = np.zeros(n, bool)
    twice[1:] = (group[1:] == group[:-1]) & (a.frame[1:] == a.frame[:-1])
    bad = np.zeros(start.size, bool)
    bad[group[twice]] = True
    usable = tracked & ~bad[group] if n else tracked
    size = np.bincount(group, minlength=start.size)
    vehicle = np.isin(a.cls, VEHICLES)

    step = np.zeros(n, bool)  # this row and the one before are neighbour frames of one track
    step[1:] = (group[1:] == group[:-1]) & (a.frame[1:] - a.frame[:-1] == 1) & (a.time_s[1:] - a.time_s[:-1] < STEP_MAX_S)
    step &= usable
    out: dict[str, Found] = {}

    checked, fired, value = _none(n)
    if n > 2:
        m = np.flatnonzero(step[1:-1] & step[2:]) + 1
        dt0, dt1 = a.time_s[m] - a.time_s[m - 1], a.time_s[m + 1] - a.time_s[m]
        w = dt0 / (dt0 + dt1)
        off = np.hypot(a.wx[m] - (a.wx[m - 1] * (1 - w) + a.wx[m + 1] * w), a.wy[m] - (a.wy[m - 1] * (1 - w) + a.wy[m + 1] * w))
        checked[m], value[m] = np.isfinite(off), off
        fired[m] = np.nan_to_num(off) > 0.5 * JUMP_M_S2 * dt0 * dt1
        v = np.nan_to_num(value)  # one wrong place bends the line at its two neighbours too: only the largest of them is the jump
        fired[1:] &= (group[1:] != group[:-1]) | (v[1:] >= v[:-1])
        fired[:-1] &= (group[1:] != group[:-1]) | (v[:-1] > v[1:]) | ~fired[1:]
    out["jump"] = Found(checked, fired, value)

    checked, fired, value = _none(n)
    m = np.flatnonzero(step & vehicle)
    turned = np.abs(wrap(a.wyaw[m] - a.wyaw[m - 1]))
    checked[m], value[m] = np.isfinite(turned), turned
    _turned_around(checked, fired, value)
    out["turn_around"] = Found(checked, fired, value)

    c_checked, c_fired, c_value = _none(n)
    s_checked, s_fired, s_value = _none(n)
    note: dict[int, str] = {}

    def one(s: slice) -> None:
        if not usable[s.start] or s.stop - s.start < MIN_TRACK:
            return
        names, count = np.unique(a.cls[s], return_counts=True)
        if (count == count.max()).sum() == 1:
            usual = names[count.argmax()]
            other = a.cls[s] != usual
            c_checked[s], c_fired[s] = True, other
            note.update({int(s.start + i): f"{a.cls[s.start + i]}, else {usual}" for i in np.flatnonzero(other)})
        middle = float(np.median(a.length[s]))
        d = np.abs(a.length[s] - middle)
        s_checked[s], s_value[s], s_fired[s] = True, d, (d > SIZE_M) & (d > SIZE_SHARE * middle)

    _per_group(start, n, one)
    out["class_change"], out["size_change"] = Found(c_checked, c_fired, c_value, note), Found(s_checked, s_fired, s_value)

    checked, fired, value = _none(n)
    m = np.flatnonzero(usable[1:] & (group[1:] == group[:-1])) + 1
    missing = a.frame[m] - a.frame[m - 1] - 1
    checked[m], fired[m], value[m] = True, missing > 0, missing  # shown at the frame in which it is back
    out["hole"] = Found(checked, fired, value)

    out["broken"] = _broken(a, start, size, usable, bad)
    return out


def _turned_around(checked: np.ndarray, fired: np.ndarray, value: np.ndarray) -> None:
    """Sets ``fired`` once per wrong stretch. A label that is wrong in one frame turns twice, there and back: the headings that fewer labels of the track have are
    the wrong ones. Shown at the first label of such a stretch, at the start of a track at its last one. As many of both: the later ones."""
    n = value.size
    turn = checked & (np.nan_to_num(value) > TURN_AROUND_DEG)
    if not turn.any():
        return
    part = np.cumsum(~checked) - 1  # labels that can be compared without a break: the first of each has none before it, so it is not checked
    turns = np.cumsum(turn)
    since = turns - turns[np.flatnonzero(~checked)][part]
    other = since % 2 == 1
    size, others = np.bincount(part), np.bincount(part, weights=other)
    wrong = other == (others * 2 <= size)[part]
    fired |= turn & wrong
    last = np.zeros(n, bool)  # wrong from the start of the part on: no turn into it, so its last label
    last[:-1] = wrong[:-1] & (since[:-1] == 0) & turn[1:]
    at = np.flatnonzero(last)
    fired[at], checked[at], value[at] = True, True, value[at + 1]


def _broken(a: Labels, start: np.ndarray, size: np.ndarray, usable: np.ndarray, bad: np.ndarray) -> Found:
    """A track ends and another of its class starts where it would be. Shown at the first label of the second one."""
    n = a.frame.size
    checked, fired, value = _none(n)
    if not n:
        return Found(checked, fired, value)
    end = start + size - 1
    good = usable[start] & ~bad
    last: dict[Any, int] = {}
    for r, f in zip(a.recording, a.frame, strict=True):
        last[r] = max(last.get(r, 0), int(f))
    by_start: dict[tuple[Any, int], list[int]] = {}
    for g in np.flatnonzero(good):
        by_start.setdefault((a.recording[start[g]], int(a.frame[start[g]])), []).append(int(g))
    for g in np.flatnonzero(good & (size >= 2)):
        e = int(end[g])
        rec, f = a.recording[e], int(a.frame[e])
        if f >= last[rec] or a.frame[e] - a.frame[e - 1] != 1 or not np.isfinite(a.wx[e] + a.wx[e - 1]):
            continue
        checked[e] = True
        dt = a.time_s[e] - a.time_s[e - 1]
        vx, vy = (a.wx[e] - a.wx[e - 1]) / dt, (a.wy[e] - a.wy[e - 1]) / dt
        best = (BROKEN_M, -1)
        for k in range(1, BROKEN_FRAMES + 1):
            for h in by_start.get((rec, f + k), []):
                s = int(start[h])
                ahead = a.time_s[s] - a.time_s[e]
                off = float(np.hypot(a.wx[s] - a.wx[e] - vx * ahead, a.wy[s] - a.wy[e] - vy * ahead))
                if a.cls[s] == a.cls[e] and off < best[0]:
                    best = (off, s)
        if best[1] >= 0:
            fired[e], value[e] = True, best[0]
    return Found(checked, fired, value)


def box_rules(a: Labels) -> dict[str, Found]:
    n = a.frame.size
    checked, fired, value = _none(n)
    car = np.flatnonzero(a.cls != "Pedestrian")  # people can stand this close
    by_frame = car[np.lexsort((a.frame[car], a.recording[car]))]
    start, _ = _runs(a.recording[by_frame], a.frame[by_frame])
    checked[car] = True

    def one(s: slice) -> None:
        i = by_frame[s]
        d = np.hypot(a.x[i][:, None] - a.x[i], a.y[i][:, None] - a.y[i])
        p, q = np.nonzero(np.triu(d < DOUBLE_M, 1))
        fired[i[p]] = True  # a pair counts once
        value[i[p]] = d[p, q]

    _per_group(start, by_frame.size, one)
    double = Found(checked, fired, value)
    see = np.isfinite(a.points) & (a.distance < EMPTY_M) & ~(a.hidden > HIDDEN_SHARE)
    return {"double": double, "empty": Found(see, see & (a.points == 0), np.full(n, np.nan))}


def _frame_of(a: Labels, fr: Frames) -> np.ndarray:
    where = {(r, int(f)): i for i, (r, f) in enumerate(zip(fr.recording, fr.frame, strict=True))}
    return np.array([where[(r, int(f))] for r, f in zip(a.recording, a.frame, strict=True)], dtype=int)


def frame_rules(a: Labels, fr: Frames, jump: Found) -> tuple[dict[str, Found], Found]:
    """(the rules per frame, ``jump`` without the frames in which most tracks jump together). ``fr`` by recording and frame."""
    n = fr.frame.size
    at = _frame_of(a, fr)
    judged, jumped = np.bincount(at[jump.checked], minlength=n), np.bincount(at[jump.fired], minlength=n)
    able = judged >= FAULT_LEAST
    fault = able & (jumped >= FAULT_LEAST) & (jumped >= FAULT_SHARE * judged)
    # the neighbours of a wrong frame jump too, to the other side
    near = fault.copy()
    same = fr.recording[1:] == fr.recording[:-1]
    near[1:] |= fault[:-1] & same
    near[:-1] |= fault[1:] & same
    out = {"frame_fault": Found(able, fault, np.where(fault, jumped, np.nan).astype(float))}

    step = np.full(n, np.nan)
    step[1:] = np.where(same, fr.time_s[1:] - fr.time_s[:-1], np.nan)
    usual = np.full(n, np.nan)
    start, _ = _runs(fr.recording)

    def one(s: slice) -> None:
        if np.isfinite(step[s]).any():
            usual[s] = np.nanmedian(step[s])

    _per_group(start, n, one)
    out["frame_gap"] = Found(np.isfinite(step), np.nan_to_num(step) > 1.5 * np.nan_to_num(usual, nan=np.inf), step)
    for name, ms in (("lidar_moment", fr.lidar_ms), ("pose_moment", fr.pose_ms)):
        moved = AT_M * np.radians(np.abs(fr.turn) * np.abs(ms) / 1000.0)
        out[name] = Found(np.isfinite(moved), np.nan_to_num(moved) > OFF_M, moved)
    clean = Found(jump.checked & ~near[at], jump.fired & ~near[at], jump.value) if a.frame.size else jump
    return out, clean


def bands(v: np.ndarray, edges: tuple[float, ...]) -> np.ndarray:
    """Number of the band of every value, -1 = not known."""
    i = np.searchsorted(np.asarray(edges[1:-1]), v, side="right")
    return np.where(np.isfinite(v), i, -1)


def judge(a: Labels, fr: Frames) -> dict[str, tuple[Labels | Frames, Found]]:
    """Every rule with the rows it speaks about. ``fr`` in the order recording, frame."""
    a = order(a)
    tracks = track_rules(a)
    frames, jump = frame_rules(a, fr, tracks["jump"])
    labels = {**tracks, "jump": jump, **box_rules(a)}
    return {**{k: (a, labels[k]) for k in LABEL_RULES}, **{k: (fr, frames[k]) for k in FRAME_RULES}}
