"""Where do several models see an object that has no label? Geometry and time on plain arrays, without a store: the core of ``missing-labels``.

The steps, each one function:

1. :func:`free_of_labels`: the false boxes of ONE model that no label explains. Only geometry counts, never the cause of ``why``.
2. :func:`join`: the boxes of different models on one object in one frame. Only places with at least ``MIN_MODELS`` models stay.
3. :func:`chains`: the same object over labelled frames in a row, followed in the world; :func:`over_holes` joins the pieces of one object that was lost for a frame or two.
4. :func:`suspicions`: chains of at least ``MIN_FRAMES`` frames that do not continue a labelled object.

What comes out is a **suspicion**, not a proven error. No limit is fitted to data: each one is taken from an existing rule, named beside it.

Units: metres, seconds, degrees; x forward, y left, counter-clockwise positive. ``frame`` is the row in :class:`Frames` (all labelled frames, ordered by recording
and time), so neighbour frames of a recording differ by 1.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any, Self

import numpy as np

from sensor_state.matching.port import MatchRule
from sensor_state.metrics.label_rules import JUMP_M_S2, MIN_TRACK, STEP_MAX_S
from sensor_state.metrics.why_config import LIMITS

MATCH_M = MatchRule.distance_m  # 2 m, as the rule `strict`: boxes of two models this close are one object, and the least a place may be off from one frame to the next
NEAR_LABEL_M = LIMITS["duplicate_m"]  # a label centre this close: the box is on that object
MISSED_LABEL_M = LIMITS["place_m"]  # a label this close that no model found: the boxes are that object in the wrong place
RANGE_M = LIMITS["label_range_m"]  # nobody promised labels beyond
MIN_FRAMES = MIN_TRACK
MIN_MODELS = 2
HOLE_FRAMES = 2  # labelled frames in a row without two models that do not end an object: one fewer than make one
PAIRS_AT_ONCE = 1_000_000  # memory only: pairs of a box and a label looked at together


@dataclass(frozen=True)
class _Rows:
    """Columns of equal length."""

    def take(self, i: np.ndarray) -> Self:
        return type(self)(**{f.name: getattr(self, f.name)[i] for f in fields(self)})


@dataclass(frozen=True)
class Boxes(_Rows):
    """Boxes of one model, in the axes of our car."""

    frame: np.ndarray  # int
    cls: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    length: np.ndarray
    width: np.ndarray
    height: np.ndarray
    yaw: np.ndarray
    vx: np.ndarray  # speed over the ground in car axes, NaN = the model gives none
    vy: np.ndarray
    score: np.ndarray


@dataclass(frozen=True)
class Labels(_Rows):
    """Every labelled object, whatever its class and whether or not it counts in an evaluation."""

    frame: np.ndarray
    x: np.ndarray
    y: np.ndarray
    length: np.ndarray
    width: np.ndarray
    yaw: np.ndarray
    missed: np.ndarray  # bool, from `missed_by_all`


@dataclass(frozen=True)
class Tracks(_Rows):
    """Labels with a track number, for the question whether a chain goes on from one. ``track`` is unique over all recordings."""

    frame: np.ndarray
    track: np.ndarray
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Frames(_Rows):
    recording: np.ndarray
    time_s: np.ndarray
    ego_x: np.ndarray  # our place in the world, NaN = not known
    ego_y: np.ndarray
    ego_yaw: np.ndarray

    def step_s(self, a: int, b: int) -> float | None:
        """Seconds from frame ``a`` to ``b`` when they are neighbours that may be compared, else None."""
        if a < 0 or b >= self.time_s.size or self.recording[a] != self.recording[b]:
            return None
        dt = float(self.time_s[b] - self.time_s[a])
        return dt if 0 < dt < STEP_MAX_S else None

    def world(self, frame: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vx, vy = self.turned(frame, x, y)
        return self.ego_x[frame] + vx, self.ego_y[frame] + vy

    def turned(self, frame: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A direction in car axes as a direction in the world."""
        a = np.radians(self.ego_yaw[frame])
        return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)


@dataclass(frozen=True)
class Seen(_Rows):
    """One object in one frame, seen by several models. The place is the middle of their boxes, size and heading are those of ``lead``, the box the others joined."""

    frame: np.ndarray
    cls: np.ndarray
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    lead: np.ndarray  # object: (model, row in its boxes)
    boxes: np.ndarray  # object: ((model, row), ...), by model


@dataclass(frozen=True)
class Suspicion:
    rows: tuple[int, ...]  # of `Seen`, one per frame, in the order of time
    shown: int  # the row to look at, see `_to_look_at`
    seen_by: tuple[int, ...]  # models
    distance_m: float


# ------------------------------------------------------------------------------------------------------------------- 1. labels
def _overlap(dx: np.ndarray, dy: np.ndarray, a: tuple[np.ndarray, ...], b: tuple[np.ndarray, ...]) -> np.ndarray:
    """Do two turned rectangles overlap, seen from above? ``dx, dy`` from the centre of a to that of b; ``a``, ``b``: length, width, yaw. They do unless one of the four
    directions of their sides separates them. An unknown value: no."""
    axes = [(np.cos(t), np.sin(t)) for yaw in (a[2], b[2]) for t in (np.radians(yaw), np.radians(yaw) + math.pi / 2)]
    out = np.ones(dx.size, dtype=bool)
    for ux, uy in axes:
        reach = np.zeros(dx.size)
        for length, width, k in ((a[0], a[1], 0), (b[0], b[1], 2)):
            reach += length / 2 * np.abs(axes[k][0] * ux + axes[k][1] * uy) + width / 2 * np.abs(axes[k + 1][0] * ux + axes[k + 1][1] * uy)
        out &= np.abs(dx * ux + dy * uy) < reach
    return out


def missed_by_all(counts: Sequence[np.ndarray], found: Sequence[np.ndarray]) -> np.ndarray:
    """Per label: it counts for at least one model and none of them has a box on it. ``counts``, ``found``: one array per model over the same labels. A label that one model found
    is no excuse for the boxes beside it, and one that counts for no model (its class, its place) was never asked for."""
    return np.any(counts, axis=0) & ~np.any(found, axis=0)


def free_of_labels(boxes: Boxes, labels: Labels) -> np.ndarray:
    """True for each box of a model that no label of its frame explains, whatever the classes: it overlaps no label, no label centre is within ``NEAR_LABEL_M``, and no label
    all models missed is within ``MISSED_LABEL_M``. A found neighbour explains nothing farther off, so a car in a row of labelled parked ones stays."""
    free = np.ones(boxes.frame.size, dtype=bool)
    labels = labels.take(np.argsort(labels.frame, kind="stable"))
    first = np.searchsorted(labels.frame, boxes.frame, side="left")
    count = np.searchsorted(labels.frame, boxes.frame, side="right") - first
    upto = np.cumsum(count)
    start = 0
    while start < free.size:
        before = int(upto[start - 1]) if start else 0
        stop = max(start + 1, int(np.searchsorted(upto, before + PAIRS_AT_ONCE, side="right")))
        n = count[start:stop]
        i = np.repeat(np.arange(start, stop), n)
        j = np.arange(i.size) - np.repeat(np.cumsum(n) - n, n) + first[i]
        dx, dy = labels.x[j] - boxes.x[i], labels.y[j] - boxes.y[i]
        d = np.hypot(dx, dy)
        explained = (d <= NEAR_LABEL_M) | (labels.missed[j] & (d <= MISSED_LABEL_M))
        reach = (np.hypot(boxes.length[i], boxes.width[i]) + np.hypot(labels.length[j], labels.width[j])) / 2
        k = np.flatnonzero(~explained & (d < reach))
        explained[k] = _overlap(dx[k], dy[k], (boxes.length[i[k]], boxes.width[i[k]], boxes.yaw[i[k]]), (labels.length[j[k]], labels.width[j[k]], labels.yaw[j[k]]))
        free[i[explained]] = False
        start = stop
    return free


# ------------------------------------------------------------------------------------------------------------------- 2. models
def clusters(frame: Sequence[int], cls: Sequence[str], score: Sequence[float], x: Sequence[float], y: Sequence[float], model: Sequence[int], distance_m: float) -> list[int]:
    """The object number of every box. The rule of the workbench for boxes of several models (``result_layers/merge.py``; a test keeps them equal): highest score first, a box
    joins the nearest object of its class and frame within the distance that has no box of its own model, else it starts one. An object stays where its first box is."""
    out = [-1] * len(frame)
    cells: dict[tuple[int, str, int, int], list[tuple[float, float, int]]] = defaultdict(list)
    members: list[set[int]] = []
    for i in sorted(range(len(frame)), key=lambda i: (frame[i], -score[i], model[i], i)):
        f, c, px, py = frame[i], cls[i], x[i], y[i]
        gx, gy = math.floor(px / distance_m), math.floor(py / distance_m)
        best, pick = distance_m, -1
        for cell in ((f, c, a, b) for a in (gx - 1, gx, gx + 1) for b in (gy - 1, gy, gy + 1)):
            for ox, oy, k in cells.get(cell, ()):
                d = math.hypot(ox - px, oy - py)
                if (d < best or (d == best and k < pick)) and model[i] not in members[k]:
                    best, pick = d, k
        if pick < 0:
            pick = len(members)
            members.append(set())
            cells[(f, c, gx, gy)].append((px, py, pick))
        members[pick].add(model[i])
        out[i] = pick
    return out


def _mean(v: list[float]) -> float:
    known = [a for a in v if math.isfinite(a)]
    return sum(known) / len(known) if known else math.nan


def _objects(values: Sequence[Any]) -> np.ndarray:
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def join(models: Sequence[Boxes]) -> Seen:
    """The objects that at least ``MIN_MODELS`` models see in the same frame, ordered by frame. ``models``: the boxes of each that :func:`free_of_labels` left."""
    who = [(m, i) for m, b in enumerate(models) for i in range(b.frame.size)]
    col = lambda name: [v for b in models for v in getattr(b, name).tolist()]  # noqa: E731
    frame, cls, score, x, y, vx, vy = (col(n) for n in ("frame", "cls", "score", "x", "y", "vx", "vy"))
    groups: dict[int, list[int]] = defaultdict(list)
    for i, k in enumerate(clusters(frame, cls, score, x, y, [m for m, _ in who], MATCH_M)):
        groups[k].append(i)
    kept = sorted((g for g in groups.values() if len(g) >= MIN_MODELS), key=lambda g: (frame[g[0]], g))
    lead = [min(g, key=lambda i: (-score[i], who[i])) for g in kept]
    middle = lambda v: np.array([_mean([v[i] for i in g]) for g in kept], dtype=np.float64)  # noqa: E731
    return Seen(frame=np.array([frame[i] for i in lead], dtype=np.int64), cls=_objects([cls[i] for i in lead]), x=middle(x), y=middle(y), vx=middle(vx), vy=middle(vy),
                lead=_objects([who[i] for i in lead]), boxes=_objects([tuple(who[i] for i in g) for g in kept]))


# --------------------------------------------------------------------------------------------------------------------- 3. time
def _gate(dt: float) -> float:
    """How far an object may be from where it is expected after ``dt``: the match distance and what the hardest braking changes."""
    return MATCH_M + 0.5 * JUMP_M_S2 * dt * dt


def chains(seen: Seen, frames: Frames) -> list[list[int]]:
    """The rows of ``seen`` that are one object, frame after frame without a hole. An object is expected where its last two places point to; after its first frame, where
    the speed of the models points to, and where they give none, at the same place. Nearest pair first, each once. Without our own pose nothing can be followed."""
    wx, wy = frames.world(seen.frame, seen.x, seen.y)
    mvx, mvy = (np.nan_to_num(v) for v in frames.turned(seen.frame, seen.vx, seen.vy))
    at: dict[int, list[int]] = defaultdict(list)
    for i in np.flatnonzero(np.isfinite(wx) & np.isfinite(wy)).tolist():
        at[int(seen.frame[i])].append(i)
    done: list[list[int]] = []
    open_: list[list[int]] = []
    last = -2
    for f in sorted(at):
        dt = frames.step_s(last, f) if f == last + 1 else None
        rows = at[f]
        taken: dict[int, int] = {}  # row -> chain
        if dt is not None:
            near: list[tuple[float, int, int]] = []
            for k, c in enumerate(open_):
                e = c[-1]
                v = _speed(wx, wy, frames, seen.frame, c[-2], e) if len(c) > 1 else (float(mvx[e]), float(mvy[e]))
                ex, ey = wx[e] + v[0] * dt, wy[e] + v[1] * dt
                near += [(d, k, i) for i in rows if seen.cls[i] == seen.cls[e] and (d := math.hypot(wx[i] - ex, wy[i] - ey)) < _gate(dt)]
            used: set[int] = set()
            for _, k, i in sorted(near):
                if k not in used and i not in taken:
                    used.add(k)
                    taken[i] = k
        went_on = {k: i for i, k in taken.items()}
        done += [c for k, c in enumerate(open_) if k not in went_on]
        open_ = [[*c, went_on[k]] for k, c in enumerate(open_) if k in went_on] + [[i] for i in rows if i not in taken]
        last = f
    return done + open_


def over_holes(seen: Seen, pieces: Sequence[Sequence[int]], frames: Frames) -> list[list[int]]:
    """The pieces of one object as one chain: the next one begins after at most ``HOLE_FRAMES`` labelled frames, with the same class and where the object can be after the time in
    between. Nearest first, each end and each beginning once. A piece may be one frame long. What is between is not filled: a chain has the frames that were seen."""
    wx, wy = frames.world(seen.frame, seen.x, seen.y)
    mvx, mvy = (np.nan_to_num(v) for v in frames.turned(seen.frame, seen.vx, seen.vy))
    begins: dict[int, list[int]] = defaultdict(list)
    for k, c in enumerate(pieces):
        begins[int(seen.frame[c[0]])].append(k)
    near: list[tuple[float, int, int]] = []
    for k, c in enumerate(pieces):
        e, f = c[-1], int(seen.frame[c[-1]])
        for g in range(f + 2, f + 2 + HOLE_FRAMES):
            if any(frames.step_s(a, a + 1) is None for a in range(f, g)):
                break
            dt = float(frames.time_s[g] - frames.time_s[f])
            for n in begins.get(g, ()):
                s = pieces[n]
                if seen.cls[s[0]] != seen.cls[e]:
                    continue
                v = _speed(wx, wy, frames, seen.frame, c[-2], e) if len(c) > 1 else _speed(wx, wy, frames, seen.frame, s[0], s[1]) if len(s) > 1 else (float(mvx[e]), float(mvy[e]))
                if (d := math.hypot(wx[s[0]] - wx[e] - v[0] * dt, wy[s[0]] - wy[e] - v[1] * dt)) < _gate(dt):
                    near.append((d, k, n))
    after: dict[int, int] = {}
    later: set[int] = set()
    for _, k, n in sorted(near):
        if k not in after and n not in later:
            after[k] = n
            later.add(n)
    out = []
    for k in range(len(pieces)):
        if k in later:
            continue
        whole: list[int] = []
        at: int | None = k
        while at is not None:
            whole += pieces[at]
            at = after.get(at)
        out.append(whole)
    return out


def _speed(wx: np.ndarray, wy: np.ndarray, frames: Frames, frame: np.ndarray, a: int, b: int) -> tuple[float, float]:
    dt = float(frames.time_s[frame[b]] - frames.time_s[frame[a]])
    return float(wx[b] - wx[a]) / dt, float(wy[b] - wy[a]) / dt


# --------------------------------------------------------------------------------------------------------------- 4. suspicions
class _Labelled:
    """Does a chain go on from a labelled object, or does one go on from it?"""

    def __init__(self, tracks: Tracks, frames: Frames) -> None:
        self.t = tracks.take(np.argsort(tracks.frame, kind="stable"))
        self.frames = frames
        self.wx, self.wy = frames.world(self.t.frame, self.t.x, self.t.y)

    def _in(self, first: int, last: int) -> slice:
        return slice(int(np.searchsorted(self.t.frame, first, side="left")), int(np.searchsorted(self.t.frame, last, side="right")))

    def continued(self, seen: Seen, chain: Sequence[int], wx: np.ndarray, wy: np.ndarray) -> bool:
        """A label in the frame just before or after, or in a hole of the chain, where the object is expected, whose track has no label in the frames of the chain. A neighbour
        that is labelled all the time does not count, and neither does a label without a track number: nobody can tell."""
        at = [int(seen.frame[i]) for i in chain]
        during = {t for f in at for t in self.t.track[self._in(f, f)].tolist()}
        edges = [(chain[0], chain[1], at[0] - 1), (chain[-1], chain[-2], at[-1] + 1)]
        for k in range(1, len(chain)):
            if at[k] > at[k - 1] + 1:
                edges += [(chain[k - 1], chain[k - 2] if k > 1 else chain[k], at[k - 1] + 1), (chain[k], chain[k - 1], at[k] - 1)]
        for end, beside, other in edges:
            dt = self.frames.step_s(min(other, int(seen.frame[end])), max(other, int(seen.frame[end])))
            if dt is None:
                continue
            vx, vy = _speed(wx, wy, self.frames, seen.frame, beside, end)  # the same whichever of the two is first
            sign = 1.0 if other > seen.frame[end] else -1.0
            s = self._in(other, other)
            near = np.hypot(self.wx[s] - wx[end] - sign * vx * dt, self.wy[s] - wy[end] - sign * vy * dt) < _gate(dt)
            if any(t not in during for t in self.t.track[s][near].tolist()):
                return True
        return False


def _to_look_at(seen: Seen, i: int) -> tuple[int, int, float, int]:
    """Most models first; then more ahead of us than beside us, else at least in front; then nearest. The nearest place alone of a parked car we pass is beside us, outside the front
    camera. The store knows what the cameras see of a label, not of a place, and no angle of view: so "ahead" is plain geometry, 45 degrees to each side."""
    x, y = float(seen.x[i]), float(seen.y[i])
    return -len(seen.boxes[i]), 0 if x > 0 and x >= abs(y) else 1 if x > 0 else 2, math.hypot(x, y), i


def suspicions(seen: Seen, found: Sequence[Sequence[int]], tracks: Tracks, frames: Frames) -> tuple[list[Suspicion], list[Suspicion]]:
    """(suspicions, chains that continue a labelled object: often it is only hidden, so they are counted and left out). ``found``: from :func:`over_holes`."""
    wx, wy = frames.world(seen.frame, seen.x, seen.y)
    labelled = _Labelled(tracks, frames)
    out: tuple[list[Suspicion], list[Suspicion]] = ([], [])
    for c in found:
        if len(c) < MIN_FRAMES:
            continue
        shown = min(c, key=lambda i: _to_look_at(seen, i))
        out[labelled.continued(seen, c, wx, wy)].append(Suspicion(tuple(c), shown, tuple(sorted({m for i in c for m, _ in seen.boxes[i]})), math.hypot(seen.x[shown], seen.y[shown])))
    return out


def largest_first(s: Suspicion) -> tuple[int, int, float]:
    """More models, then more frames, then nearer. No score: those of two models cannot be compared."""
    return -len(s.seen_by), -len(s.rows), s.distance_m
