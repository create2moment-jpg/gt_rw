"""The error budget: how far recall, precision and F1 would rise if ONE kind of error were repaired perfectly (design SS-4).

Pure arrays, no store. :func:`budget` takes the rows of one match rule (:class:`numbers.Rows`, as ``metrics`` counts them) with the places of the
labels and boxes, and answers for the whole run, per class, per distance band and per class x band::

    result = budget(scene, MatchRule(2.0, True))
    result.rows[0].repair, result.rows[0].hits_added, result.rows[0].d_f1    # 'place', 5210, 0.071

Nothing is matched again. A repair takes labels and boxes that the matching left FREE (no hit at the score limit) and moves the counts:

=============  ======  ==========================================================================================================
``place``      model   a free box of the same class up to ``place_m`` away moves onto the label; no row when the match distance reaches that far
``class``      model   a free box of another class below the match distance gets the right class; no row when the rule pairs any class
``score``      model   the label's own box, under the score limit, gets enough score
``duplicate``  model   a free box up to ``duplicate_m`` from a hit box of its class goes
``nothing_near``  model   a free box goes that has no label of any class up to ``place_m`` away, is no duplicate and lies in no ignore region
``never_found``   model   a missed label is found that none of ``place``, ``class``, ``score``, ``no_support`` takes
``no_support``    ruler   a label (found or not) leaves with its box: the camera does not see it and the radar has too little, both known
``ignore``     ruler   a free box with its centre in an ignore region goes
``all``                everything any repair does, together
``rest``               counts only: the false boxes no repair touches (``untouched_false``), then the same by what stands beside them (``REST_REASONS``)
=============  ======  ==========================================================================================================

* One box repairs one label, and as many labels of a frame are repaired as there can be (a maximum pairing), so that a gain is a ceiling. Boxes choose in the
  order of the matching (:func:`matching.port.tie_order`), the nearest free label first (equal distances: the label that comes first in the input); a pair
  is changed only when that repairs one label more.
* ``score`` says that a box is there, not that a score limit would do it. ``under_half`` counts its boxes under half the limit; ``limit_best`` and ``limit_f1``
  are the best that one lower limit for ALL boxes really gives (:class:`Below`), with the false boxes it lets in.
* As in ``metrics`` the whole frame is repaired first and the selection is applied afterwards: the label places a hit in a class and band, the
  box places a false box. Unknown membership is in no value.
* Every repair starts from today's state, so gains are ceilings and do not add up. ``shared`` says how much a repair has in common with others.
* What is not known never makes a repair: a label without a known camera view or radar count is no ``no_support``, a box without a place is not
  ``nothing_near``. If both facts are known for no label at all, the row ``no_support`` is empty with the reason.
* Below 20 sequences (whole run or cell) a repair has counts only: no rate, no gain, no interval.
* The ranking (``top2_share``) is among the ``model`` repairs, because it chooses a training. ``Budget.ruler_first`` names the ``ruler`` repairs that
  outweigh the second largest of them, in the data and in 95 % of the draws: correct the measurement first.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from sensor_state.matching.port import Boxes, MatchRule, tie_order
from sensor_state.metrics import numbers as nb
from sensor_state.metrics.rows import UNKNOWN_GROUP, band_names
from sensor_state.metrics.why_config import LIMITS
from sensor_state.questions import stats
from sensor_state.questions.ask import DEFAULT_BANDS

ALL = "all"  # the repair that is all of them, and the class and band of the whole run
REST = "rest"
KINDS: dict[str, str] = {"place": "model", "class": "model", "score": "model", "duplicate": "model", "nothing_near": "model", "never_found": "model",
                         "no_support": "ruler", "ignore": "ruler"}  # repair -> kind, in the order of the table
REST_REASONS = ("rest_other_class", "rest_outside", "rest_beside_found", "rest_beside_missed", "rest_no_place")  # the first that fits, in this order
NO_LABELS = "no labels here: F1 is not defined"
FEW_SEQUENCES = f"fewer than {stats.MIN_RECORDINGS} sequences: counts only"
FEW_DRAWS = "fewer than half of the draws have a label: no interval"
FACTS_UNKNOWN = "camera view and radar points are not both known for any label"
COUNTS_ONLY = "counts only"
CLEAR_SHARE = 0.95  # a repair is clearly among the two largest from this share of the draws
REST_SHARE = 0.10  # fewer false boxes than this share of all are not worth a warning when no repair takes them
_CHUNK = 200_000  # boxes looked up at once: bounds the memory of the neighbour search
_COUNTS = ("tp", "fn", "fp", "hu", "mu", "fu")


# ------------------------------------------------------------------------------------------------------------------- input
@dataclass(frozen=True)
class Points:
    """Places on the ground (m, car coordinates), each in a frame (the same index as :attr:`Scene.frame`)."""

    frame: np.ndarray  # int64
    x_m: np.ndarray
    y_m: np.ndarray

    def __post_init__(self) -> None:
        _same_length(self)

    def take(self, index: np.ndarray) -> Points:
        return Points(self.frame[index], self.x_m[index], self.y_m[index])


@dataclass(frozen=True)
class Regions(Points):
    """Ignore regions: rectangles with their centre, size (m) and heading (degrees)."""

    length_m: np.ndarray
    width_m: np.ndarray
    yaw_deg: np.ndarray


@dataclass(frozen=True)
class Selected:
    """Where ``metrics`` has a selected label or box, of ANY stored score: the sequence, class and distance of each (repeated or not, in any order).
    The intervals draw from these sequences, for the whole run and for every class and band."""

    recording: np.ndarray  # int64, index as rows.recording
    cls: np.ndarray  # object, as rows.cls
    distance: np.ndarray  # float, m, as rows.distance

    def __post_init__(self) -> None:
        _same_length(self)


@dataclass(frozen=True)
class Below:
    """The selected boxes under the score limit, in steps: ``found`` labels and ``false`` boxes that come in at ``limit`` and not yet at the next higher one of
    the array. A limit counts for a box only where it is lower than the limit the box has today."""

    limit: np.ndarray  # float, each once, in any order
    found: np.ndarray  # int64
    false: np.ndarray  # int64

    def __post_init__(self) -> None:
        _same_length(self)

    def best(self, now: nb.Counts) -> tuple[float, float] | None:
        """(limit, F1) of the best lower limit, equal ones: the highest limit. None: no box is under the limit, or there is no label."""
        if self.limit.size == 0 or now.labels == 0:
            return None
        order = np.argsort(-self.limit)
        tp, fp = now.tp + np.cumsum(self.found[order]), now.fp + np.cumsum(self.false[order])
        f1 = 2 * tp / (tp + fp + now.labels)
        i = int(np.argmax(f1))
        return float(self.limit[order][i]), float(f1[i])


@dataclass(frozen=True)
class Scene:
    """One rule's rows and where everything is. ``rows`` holds what takes part in the numbers: no label or box that is ``outside_range``,
    ``not_supported`` or ``ignored``. The arrays beside it have one entry per row. ``rows`` may leave out free boxes under the score limit; ``selected``
    still names their places. ValueError when lengths differ, an index is negative or ``selected`` lacks a place that ``rows`` has."""

    rows: nb.Rows
    frame: np.ndarray  # int64, index of the frame, from 0
    label_x_m: np.ndarray  # float, NaN = no label
    label_y_m: np.ndarray
    box_x_m: np.ndarray  # float, NaN = no box
    box_y_m: np.ndarray
    box_cls: np.ndarray  # object: class of the box, None = no box (differs from rows.cls when the rule pairs any class)
    camera_sees: np.ndarray  # int8, of the label: 1 yes, 0 no, -1 unknown (``sees`` of why_causes)
    radar_sees: np.ndarray  # int8, of the label: 1 at least ``radar_min_points``, 0 fewer, -1 unknown (``radar_has`` of why_causes)
    other_labels: Points  # labels that take no part but are there: a box beside one is not "nothing near"
    ignore_regions: Regions
    selected: Selected
    support_unknown: str = ""  # why nobody can say what the sensors saw of the labels ("": it is known): the row ``no_support`` is then empty, with this reason
    below: Below | None = None  # what lower score limits would let in (None: not looked at)

    def __post_init__(self) -> None:
        _same_length(self, self.rows.n)
        for index in (self.rows.recording, self.frame, self.other_labels.frame, self.ignore_regions.frame, self.selected.recording):
            if index.size and index.min() < 0:
                raise ValueError("recording and frame are indices from 0; a negative one was given")


def _same_length(owner: object, n: int | None = None) -> None:
    sizes = {k: v.shape[0] for k, v in vars(owner).items() if isinstance(v, np.ndarray)}
    if len({*sizes.values(), *(() if n is None else (n,))}) > 1:
        raise ValueError(f"{type(owner).__name__}: the arrays differ in length: {sizes}" + ("" if n is None else f", rows {n}"))


# ------------------------------------------------------------------------------------------------------------------ output
@dataclass(frozen=True)
class BudgetRow:
    """One repair in one place. Shares are 0 to 1; None = no value, and ``reason`` says why."""

    repair: str
    kind: str | None  # 'model', 'ruler' (changes the measurement, not the model); None for 'all' and 'rest'
    cls: str  # a class or 'all'
    band: str  # a distance band or 'all'
    sequences: int  # with a selected label or box here: what the interval is drawn from (Scene.selected)
    hits_added: int | None = None
    false_removed: int | None = None
    labels_left: int | None = None  # labels that leave the measurement
    shared: int | None = None  # labels and boxes of this repair that another repair takes too
    tp: int | None = None  # the counts after the repair
    fn: int | None = None
    fp: int | None = None
    untouched_false: int | None = None  # 'rest' and its reasons only: false boxes that no repair touches
    under_half: int | None = None  # 'score' only: its boxes with less than half the score limit
    limit_best: float | None = None  # 'score', whole run: the best lower score limit for all boxes, and F1 there (it can be worse than today)
    limit_f1: float | None = None
    recall: float | None = None  # after the repair, and the change; none below 20 sequences
    precision: float | None = None
    f1: float | None = None
    d_recall: float | None = None
    d_precision: float | None = None
    d_f1: float | None = None
    d_f1_low: float | None = None  # 95 % interval over sequences
    d_f1_high: float | None = None
    top2_share: float | None = None  # 'model' rows of the whole run: share of the draws in which the gain is above 0 and among their two largest (equal: both)
    over_second_share: float | None = None  # 'ruler' rows of the whole run: share of the draws in which the gain is above 0 and above the second largest model gain
    reason: str = ""


@dataclass(frozen=True)
class Overlap:
    """What two repairs have in common in the whole run, each time out of the smaller one."""

    labels: int  # labels that both bring in
    of_labels: int
    boxes: int  # false boxes that both take away
    of_boxes: int

    @property
    def same(self) -> bool:
        """More than half is the same: one error seen from two sides."""
        return 2 * self.labels > self.of_labels or 2 * self.boxes > self.of_boxes


@dataclass(frozen=True)
class Verdict:
    """What the whole run says about the ``model`` repairs. ``clear``: every place in the top two is taken clearly; ``one_clear``: one is, the other is open;
    ``not_separated``; ``nothing``: no repair gains anything; ``no_labels``; ``few_sequences``: counts only."""

    state: str
    largest: tuple[str, ...] = ()  # clearly among the two largest; the larger gain first, which says nothing about the order of the two
    overlap: Overlap | None = None  # of the two in ``largest``
    rest_large: bool = False  # more false boxes are in no repair than the second largest one removes, and more than REST_SHARE of all


@dataclass(frozen=True)
class Budget:
    today: Mapping[tuple[str, str], nb.Counts]  # (class, band) -> the counts of ``metrics``; ('all', 'all') is the whole run
    rows: tuple[BudgetRow, ...]  # whole run first, then per class, per band, class x band
    ruler_first: tuple[str, ...] = ()  # 'ruler' repairs of the whole run that gain more than 0 and than the second largest 'model' repair, clearly
    overlaps: Mapping[tuple[str, str], Overlap] = dataclasses.field(default_factory=dict)  # every two 'model' repairs, in the order of KINDS


# ----------------------------------------------------------------------------------------------------------------- repairs
@dataclass(frozen=True)
class Repair:
    """What one repair does, as masks over the rows. ``pairs``: rows of the labels and of the boxes that are brought together."""

    hit: np.ndarray  # labels that become hits
    gone: np.ndarray  # free boxes that are no false box any more
    leave: np.ndarray  # labels that leave, with their box
    pairs: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def touched(self) -> np.ndarray:
        return self.hit | self.gone | self.leave


def repairs(scene: Scene, rule: MatchRule) -> dict[str, Repair]:
    """Every repair that exists under ``rule``, in the order of :data:`KINDS`, and last ``all``."""
    rows = scene.rows
    hit = nb.hits(rows)
    free_label = rows.is_label & ~hit
    free_box = ~rows.is_label & rows.is_box & (rows.score >= rows.limit)
    codes: dict[str, int] = {}
    label_cls, box_cls = _codes(rows.cls, codes), _codes(scene.box_cls, codes)
    labels, boxes = Points(scene.frame, scene.label_x_m, scene.label_y_m), Points(scene.frame, scene.box_x_m, scene.box_y_m)
    none = np.zeros(rows.n, dtype=bool)

    def mask(index: np.ndarray) -> np.ndarray:
        out = none.copy()
        out[index] = True
        return out

    def beside(some: np.ndarray, others: np.ndarray, places: Points, limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(box, other, distance) of the boxes ``some`` that have one of the ``others`` up to ``limit`` away; both given and returned as rows."""
        b, o, d = _near(boxes.take(some), places.take(others), limit)
        return some[b], others[o], d

    fb, fl = np.flatnonzero(free_box), np.flatnonzero(free_label)

    def bring_together(limit: float, *, same_class: bool) -> Repair:
        b, lab, d = beside(fb, fl, labels, limit)
        known = (label_cls[lab] >= 0) & (box_cls[b] >= 0)
        fits = known & ((label_cls[lab] == box_cls[b]) if same_class else (label_cls[lab] != box_cls[b]) & (d < limit))
        lab, b = _pair(b[fits], lab[fits], d[fits], boxes, rows.score)
        return Repair(mask(lab), mask(b), none, (lab, b))

    out: dict[str, Repair] = {}
    if rule.distance_m < LIMITS["place_m"]:
        out["place"] = bring_together(LIMITS["place_m"], same_class=True)
    if rule.same_class:
        out["class"] = bring_together(rule.distance_m, same_class=False)
    out["score"] = Repair(free_label & rows.is_box, none, none)
    b, h, _ = beside(fb, np.flatnonzero(hit), boxes, LIMITS["duplicate_m"])
    duplicate = mask(b[(box_cls[b] >= 0) & (box_cls[b] == box_cls[h])])
    ignored = mask(fb[_inside_any(boxes.take(fb), scene.ignore_regions)])
    near_label = mask(beside(fb, np.flatnonzero(rows.is_label), labels, LIMITS["place_m"])[0])
    near_label[fb[_near(boxes.take(fb), scene.other_labels, LIMITS["place_m"])[0]]] = True
    placed = np.isfinite(boxes.x_m) & np.isfinite(boxes.y_m)
    out["duplicate"] = Repair(none, duplicate, none)
    out["nothing_near"] = Repair(none, free_box & placed & ~near_label & ~duplicate & ~ignored, none)
    unsupported = none if scene.support_unknown else rows.is_label & (scene.camera_sees == 0) & (scene.radar_sees == 0)
    taken = unsupported.copy()
    for name in ("place", "class", "score"):
        if name in out:
            taken |= out[name].hit
    out["never_found"] = Repair(free_label & ~taken, none, none)
    out["no_support"] = Repair(none, none, unsupported)
    out["ignore"] = Repair(none, ignored, none)
    parts = list(out.values())
    out[ALL] = Repair(np.logical_or.reduce([p.hit for p in parts]) & ~unsupported, np.logical_or.reduce([p.gone for p in parts]), unsupported)
    return out


def _rest(scene: Scene, rule: MatchRule, left: np.ndarray) -> dict[str, np.ndarray]:
    """The false boxes ``left`` over (rows), by what stands beside them: the first of :data:`REST_REASONS` that fits. Every one has a reason: a box with a known
    place and no label within ``place_m`` is ``nothing_near``, a duplicate or in an ignore region, so not left over."""
    rows, at = scene.rows, np.flatnonzero(left)
    labels, boxes = np.flatnonzero(scene.rows.is_label), Points(scene.frame, scene.box_x_m, scene.box_y_m).take(at)
    b, i, d = _near(boxes, Points(scene.frame, scene.label_x_m, scene.label_y_m).take(labels), LIMITS["place_m"])
    lab = labels[i]
    codes: dict[str, int] = {}
    label_cls, box_cls = _codes(rows.cls[lab], codes), _codes(scene.box_cls[at[b]], codes)
    found = nb.hits(rows)[lab]
    beside = {"rest_other_class": b[found & (d < rule.distance_m) & (label_cls >= 0) & (box_cls >= 0) & (label_cls != box_cls)],
              "rest_outside": _near(boxes, scene.other_labels, LIMITS["place_m"])[0], "rest_beside_found": b[found], "rest_beside_missed": b[~found],
              "rest_no_place": np.arange(at.size)}
    out: dict[str, np.ndarray] = {}
    open_ = np.ones(at.size, dtype=bool)
    for name in REST_REASONS:
        fits = np.zeros(at.size, dtype=bool)
        fits[beside[name]] = True
        out[name] = np.zeros(rows.n, dtype=bool)
        out[name][at[fits & open_]] = True
        open_ &= ~fits
    return out


def _overlap(a: Repair, b: Repair, inside: np.ndarray) -> Overlap:
    def both(x: np.ndarray, y: np.ndarray) -> tuple[int, int]:
        return int((x & y & inside).sum()), min(int((x & inside).sum()), int((y & inside).sum()))

    return Overlap(*both(a.hit, b.hit), *both(a.gone, b.gone))


def _codes(names: np.ndarray, known: dict[str, int]) -> np.ndarray:
    """Class names as numbers (-1: no class); ``known`` grows, so that several arrays share the numbers."""
    return np.asarray([-1 if c is None else known.setdefault(c, len(known)) for c in names.tolist()], dtype=np.int64)


def _near(a: Points, b: Points, limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(index in ``a``, index in ``b``, distance) of everything in the same frame up to ``limit`` apart. A place that is not known is near nothing."""
    ia, ib = (np.flatnonzero(np.isfinite(p.x_m) & np.isfinite(p.y_m)) for p in (a, b))
    if ia.size == 0 or ib.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0)
    # one sorted axis for all frames: frame after frame, x inside a frame, with a gap wider than the limit between frames
    start = min(a.x_m[ia].min(), b.x_m[ib].min())
    step = max(a.x_m[ia].max(), b.x_m[ib].max()) - start + 3 * limit + 1.0
    key_a, key_b = a.frame[ia] * step + (a.x_m[ia] - start), b.frame[ib] * step + (b.x_m[ib] - start)
    order = np.argsort(key_b, kind="stable")
    ib, key_b = ib[order], key_b[order]
    reach = limit + 4 * float(np.spacing(max(key_a.max(), key_b[-1])))  # the window may be a little wide: the distance below decides
    first, last = np.searchsorted(key_b, key_a - reach, side="left"), np.searchsorted(key_b, key_a + reach, side="right")
    found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for lo in range(0, ia.size, _CHUNK):
        f, n = first[lo:lo + _CHUNK], (last - first)[lo:lo + _CHUNK]
        pa = np.repeat(ia[lo:lo + _CHUNK], n)
        pb = ib[np.repeat(f - (np.cumsum(n) - n), n) + np.arange(int(n.sum()))]
        d = np.hypot(b.x_m[pb] - a.x_m[pa], b.y_m[pb] - a.y_m[pa])
        ok = d <= limit
        found.append((pa[ok], pb[ok], d[ok]))
    pa, pb, d = (np.concatenate(c) for c in zip(*found, strict=True))
    return pa, pb, d


def _pair(box: np.ndarray, label: np.ndarray, d: np.ndarray, boxes: Points, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(labels, boxes) brought together from the possible pairs, as many as there can be: boxes in matching order take their nearest label that is still free;
    then a box without a label gets one where others can change to another label of theirs (augmenting paths). A label that has a box keeps one."""
    rows, at = np.unique(box, return_inverse=True)
    rank = np.empty(rows.size, dtype=np.int64)
    rank[tie_order(Boxes.make(boxes.x_m[rows], boxes.y_m[rows], score=score[rows], row=rows))] = np.arange(rows.size)
    order = np.lexsort((label, d, rank[at]))
    of_label: dict[int, int] = {}
    of_box: dict[int, int] = {}
    reach: dict[int, list[int]] = {}
    for b, lab in zip(box[order].tolist(), label[order].tolist(), strict=True):
        reach.setdefault(b, []).append(lab)
        if b not in of_box and lab not in of_label:
            of_label[lab], of_box[b] = b, lab
    dead: set[int] = set()  # labels from which no free one can be reached; that stays so
    for start in [b for b in reach if b not in of_box]:
        came: dict[int, int] = {}  # label -> the box that asks for it
        end: int | None = None
        queue = [start]
        for b in queue:  # grows while it is read
            for lab in reach[b]:
                if lab in dead or lab in came:
                    continue
                came[lab] = b
                if lab not in of_label:
                    end = lab
                    break
                queue.append(of_label[lab])
            if end is not None:
                break
        if end is None:
            dead.update(came)
        while end is not None:  # back along the path: every box on it takes the label it asked for
            b = came[end]
            before = of_box.get(b)
            of_label[end], of_box[b] = b, end
            end = before
    return np.asarray(list(of_label), dtype=np.int64), np.asarray(list(of_label.values()), dtype=np.int64)


def _inside_any(p: Points, regions: Regions) -> np.ndarray:
    """Which of the points lie in a rectangle of their frame (the edge is inside)."""
    out = np.zeros(p.x_m.size, dtype=bool)
    half = np.hypot(regions.length_m, regions.width_m) / 2
    known = half[np.isfinite(half)]
    if known.size == 0:
        return out
    ip, ir, _ = _near(p, regions, float(known.max()))
    dx, dy, yaw = p.x_m[ip] - regions.x_m[ir], p.y_m[ip] - regions.y_m[ir], np.radians(regions.yaw_deg[ir])
    along, across = dx * np.cos(yaw) + dy * np.sin(yaw), dy * np.cos(yaw) - dx * np.sin(yaw)
    out[ip[(np.abs(along) <= regions.length_m[ir] / 2) & (np.abs(across) <= regions.width_m[ir] / 2)]] = True
    return out


def _apply(rows: nb.Rows, r: Repair) -> nb.Rows:
    """The rows after a repair, to be counted by the functions of ``numbers``."""
    return rows.replace(is_label=rows.is_label & ~r.leave, is_box=(rows.is_box | r.hit) & ~r.leave & ~r.gone, score=np.where(r.hit, rows.limit, rows.score))


# ------------------------------------------------------------------------------------------------------------------ budget
def budget(scene: Scene, rule: MatchRule) -> Budget:
    """The table of the error budget. ``rule``: the match rule that made ``scene.rows``. The selection must be one that boxes have too."""
    rows, found = scene.rows, repairs(scene, rule)
    cells = _Cells(rows, scene.selected)
    singles = {n: r for n, r in found.items() if n != ALL}
    known = rows.is_label & (scene.camera_sees >= 0) & (scene.radar_sees >= 0)
    no_facts = scene.support_unknown or ("" if known.any() or not rows.is_label.any() else FACTS_UNKNOWN)
    inside = np.where(rows.is_label, rows.label_in == nb.IN, rows.is_box & (rows.box_in == nb.IN))
    takers = np.sum([r.touched for r in singles.values()], axis=0)
    today = cells.count(rows)
    if (today["selected"] > cells.selected).any():
        raise ValueError("selected lacks a sequence, class or distance band where rows has a selected label or box")
    today["selected"] = cells.selected
    after = {n: cells.count(_apply(rows, r)) for n, r in found.items()}
    moved = {n: {"hits_added": cells.sum(r.hit & inside), "false_removed": cells.sum(r.gone & inside), "labels_left": cells.sum(r.leave & inside)}
             for n, r in found.items()}
    shared = {n: cells.sum(r.touched & inside & (takers > 1)) for n, r in singles.items()}
    free_box = ~rows.is_label & rows.is_box & (rows.score >= rows.limit)
    left = free_box & ~found[ALL].gone
    rest = {n: cells.sum(m & inside) for n, m in {REST: left, **_rest(scene, rule, left)}.items()}
    under_half = cells.sum(found["score"].hit & inside & (rows.score < rows.limit / 2))
    model = [n for n in singles if KINDS[n] == "model"]
    overlaps = {(a, b): _overlap(found[a], found[b], inside) for i, a in enumerate(model) for b in model[i + 1:]}

    counts: dict[tuple[str, str], nb.Counts] = {}
    out: list[BudgetRow] = []
    drawn: np.ndarray | None = None
    ruler_first: tuple[str, ...] = ()
    for cell in cells.used():
        cls, band = cells.name(cell)
        whole = cell == (None, None)
        per = {k: cells.part(v, cell) for k, v in today.items()}
        keep = np.flatnonzero(per["selected"] > 0)
        counts[cls, band] = now = _counts(per)
        values = nb.ratios(now)
        if keep.size >= stats.MIN_RECORDINGS and (drawn is None or drawn.shape[1] != keep.size):  # the draws depend on the number of sequences only
            drawn = stats.draw_matrix(keep.size)
        draws = drawn if keep.size >= stats.MIN_RECORDINGS else None
        base = None if draws is None else nb.metric_arrays(per, draws, keep)["f1"]
        gains: dict[str, np.ndarray] = {}
        block: list[BudgetRow] = []
        for name in found:
            if name == "no_support" and no_facts:
                block.append(BudgetRow(name, KINDS[name], cls, band, int(keep.size), reason=no_facts))
                continue
            per_after = {k: cells.part(v, cell) for k, v in after[name].items()}
            then = _counts(per_after)
            row = BudgetRow(
                name, KINDS.get(name), cls, band, int(keep.size), **{k: int(cells.part(v, cell).sum()) for k, v in moved[name].items()},
                shared=int(cells.part(shared[name], cell).sum()) if name in shared else None, tp=then.tp, fn=then.fn, fp=then.fp, reason=FEW_SEQUENCES)
            if draws is not None:
                new = nb.ratios(then)
                change = {k: _minus(new[k]["value"], values[k]["value"]) for k in ("recall", "precision", "f1")}
                gains[name] = nb.metric_arrays(per_after, draws, keep)["f1"] - base
                interval = stats.interval(gains[name]) if change["f1"] is not None else None
                row = dataclasses.replace(
                    row, recall=new["recall"]["value"], precision=new["precision"]["value"], f1=new["f1"]["value"],
                    d_recall=change["recall"], d_precision=change["precision"], d_f1=change["f1"],
                    d_f1_low=None if interval is None else interval[0], d_f1_high=None if interval is None else interval[1],
                    reason=NO_LABELS if change["f1"] is None else FEW_DRAWS if interval is None else "")
            if name == "score":
                row = dataclasses.replace(row, under_half=int(cells.part(under_half, cell).sum()))
                best = scene.below.best(now) if whole and draws is not None and scene.below is not None else None
                if best is not None:
                    row = dataclasses.replace(row, limit_best=best[0], limit_f1=best[1])
            block.append(row)
        if whole and base is not None:
            share = _top2_share({n: g for n, g in gains.items() if KINDS.get(n) == "model"}, base)
            over = _over_second_share(gains, base)
            block = [dataclasses.replace(r, top2_share=share.get(r.repair), over_second_share=over.get(r.repair)) for r in block]
            ruler_first = _ruler_first(block)
        block += [BudgetRow(n, None, cls, band, int(keep.size), untouched_false=int(cells.part(v, cell).sum()), reason=COUNTS_ONLY) for n, v in rest.items()]
        out += block
    return Budget(counts, tuple(out), ruler_first, overlaps)


Cell = tuple[int | None, int | None]  # position of the class and of the band; None = all


class _Cells:
    """Sums per recording, class and band. The class and band of a row are those of its label, or of its box when it has no label."""

    def __init__(self, rows: nb.Rows, selected: Selected) -> None:
        recording = np.concatenate([rows.recording, selected.recording])
        cls = [UNKNOWN_GROUP if c is None else str(c) for c in (*rows.cls.tolist(), *selected.cls.tolist())]
        band = band_names(np.concatenate([rows.distance, selected.distance]), DEFAULT_BANDS).tolist()
        edges = band_names(np.asarray(DEFAULT_BANDS[:-1]), DEFAULT_BANDS).tolist()
        self.classes = sorted(set(cls)) or [UNKNOWN_GROUP]
        self.bands = [*edges, *sorted(set(band) - set(edges))]
        ci, bi = {c: i for i, c in enumerate(self.classes)}, {b: i for i, b in enumerate(self.bands)}
        self.shape = (int(recording.max()) + 1 if recording.size else 1, len(self.classes), len(self.bands))
        place = np.asarray([ci[c] * len(self.bands) + bi[b] for c, b in zip(cls, band, strict=True)], dtype=np.int64)
        index = recording * (self.shape[1] * self.shape[2]) + place
        self.index = index[:rows.n]
        self.selected = np.zeros(self.shape)  # 1 where the recording has something selected in the class and band
        self.selected.ravel()[index[rows.n:]] = 1.0

    def count(self, rows: nb.Rows) -> dict[str, np.ndarray]:
        """:func:`numbers.per_recording` for every class and band at once: each (recording, class, band) is counted like a recording."""
        per = nb.per_recording(rows.replace(recording=self.index), None, int(np.prod(self.shape)))
        return {k: v.reshape(self.shape) for k, v in per.items()}

    def sum(self, mask: np.ndarray) -> np.ndarray:
        return np.bincount(self.index[mask], minlength=int(np.prod(self.shape))).reshape(self.shape)

    @staticmethod
    def part(values: np.ndarray, cell: Cell) -> np.ndarray:
        """One value per recording for a cell."""
        c, b = cell
        by_band = values.sum(axis=1) if c is None else values[:, c]
        return by_band.sum(axis=1) if b is None else by_band[:, b]

    def used(self) -> list[Cell]:
        """The whole run, then every class, band and class x band with a selected label or box."""
        cs, bs = range(len(self.classes)), range(len(self.bands))
        cells: list[Cell] = [*((c, None) for c in cs), *((None, b) for b in bs), *((c, b) for c in cs for b in bs)]
        return [(None, None), *(c for c in cells if self.part(self.selected, c).any())]

    def name(self, cell: Cell) -> tuple[str, str]:
        c, b = cell
        return ALL if c is None else self.classes[c], ALL if b is None else self.bands[b]


def verdict(b: Budget) -> Verdict:
    """What the whole run says, in one answer."""
    model = [r for r in b.rows if (r.cls, r.band, r.kind) == (ALL, ALL, "model")]
    if b.today[ALL, ALL].labels == 0:
        return Verdict("no_labels")
    if any(r.reason == FEW_SEQUENCES for r in model):
        return Verdict("few_sequences")
    gain = sorted((r for r in model if r.d_f1 is not None and r.d_f1 > 0), key=lambda r: -(r.d_f1 or 0.0))
    if not gain:
        return Verdict("nothing")
    rest = next((r.untouched_false or 0 for r in b.rows if (r.cls, r.band, r.repair) == (ALL, ALL, REST)), 0)
    large = rest > max(gain[1].false_removed or 0 if len(gain) > 1 else 0, REST_SHARE * b.today[ALL, ALL].fp)
    sure = tuple(r.repair for r in gain if (r.top2_share or 0.0) >= CLEAR_SHARE)
    if len(sure) == min(2, len(gain)):
        pair = tuple(n for n in KINDS if n in sure)
        return Verdict("clear", sure, b.overlaps.get((pair[0], pair[1])) if len(pair) == 2 else None, large)
    return Verdict("one_clear", sure, rest_large=large) if len(sure) == 1 else Verdict("not_separated", rest_large=large)  # three equal ones: no order either


def _counts(per: Mapping[str, np.ndarray]) -> nb.Counts:
    return nb.Counts(**{k: int(per[k].sum()) for k in _COUNTS}, box_defined=True, found_box_outside=0, box_inside_object_outside=0,
                     box_inside_object_unknown=0, found_box_unknown=0)


def _minus(new: float | None, old: float | None) -> float | None:
    return None if new is None or old is None else new - old


def _top2_share(gains: Mapping[str, np.ndarray], base: np.ndarray) -> dict[str, float]:
    """Share of the draws with an F1 in which a gain is above 0 and at most one other gain is larger; empty when under half of the draws have one."""
    defined = np.isfinite(base)
    if defined.sum() < defined.size / 2:
        return {}
    table = np.stack(list(gains.values()))[:, defined]
    table = np.where(np.isfinite(table), table, -np.inf)
    second = np.sort(table, axis=0)[-2]
    return dict(zip(gains, ((table > 0) & (table >= second)).mean(axis=1).tolist(), strict=True))


def _over_second_share(gains: Mapping[str, np.ndarray], base: np.ndarray) -> dict[str, float]:
    """Of each ``ruler`` repair: share of the draws with an F1 in which its gain is above 0 and above the second largest ``model`` gain; empty as in
    :func:`_top2_share`."""
    defined = np.isfinite(base)
    if defined.sum() < defined.size / 2:
        return {}
    known = {n: np.where(np.isfinite(g[defined]), g[defined], -np.inf) for n, g in gains.items()}
    second = np.sort(np.stack([g for n, g in known.items() if KINDS.get(n) == "model"]), axis=0)[-2]
    return {n: float((g > np.maximum(second, 0.0)).mean()) for n, g in known.items() if KINDS.get(n) == "ruler"}


def _ruler_first(block: list[BudgetRow]) -> tuple[str, ...]:
    """The ``ruler`` repairs that gain more than 0 and more than the second largest ``model`` gain, in the data and in :data:`CLEAR_SHARE` of the draws."""
    model = sorted((r.d_f1 for r in block if r.kind == "model" and r.d_f1 is not None), reverse=True)
    bar = max(0.0, model[1]) if len(model) > 1 else 0.0
    return tuple(r.repair for r in block if r.kind == "ruler" and r.d_f1 is not None and r.d_f1 > bar and (r.over_second_share or 0.0) >= CLEAR_SHARE)


__all__ = ["ALL", "CLEAR_SHARE", "KINDS", "REST", "REST_REASONS", "Below", "Budget", "BudgetRow", "Overlap", "Points", "Regions", "Repair", "Scene", "Selected", "Verdict", "budget", "repairs", "verdict"]
