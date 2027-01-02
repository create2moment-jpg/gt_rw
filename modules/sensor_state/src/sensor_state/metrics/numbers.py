"""The numbers of ``metrics``: counts, ranges, errors, AP, "why missed", the equal-false-boxes limit and the relax table.

Pure arrays: no SQL, no store. A :class:`Rows` object has one row per label of an evaluated frame and one per box without a
label (the rows of the ``match`` table of ONE rule), together with whether the label and the box are inside the selection
(``IN``, ``OUT`` or ``UNKNOWN``). Everything else follows from the design (METRICS.md section 3):

* The label decides for TP and FN, the box decides for FP; pairs across the edge of the selection are counted apart.
* A hit is a pair with ``score >= limit``; the ``result`` column of the match table is never used here.
* Every ratio has a range "if unknown counted"; unknown membership is never dropped silently.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sensor_state.questions import stats

IN, OUT, UNKNOWN = 1, 0, -1  # membership of a label or a box in the selection
AP_DISTANCES = (0.5, 1.0, 2.0, 4.0)
AP_MIN_LABELS = 20  # AP of a class is shown from this many labels in the selection (one constant, METRICS.md section 10)
AP_MIN_RECALL, AP_MIN_PRECISION = 0.1, 0.1  # the nuScenes defaults
WHY_POSITION_M, WHY_CLASS_M = 4.0, 2.0
SIDEWAYS_DEG, FLIPPED_DEG = 45.0, 135.0
MIN_RECORDINGS_FOR_INTERVAL = stats.MIN_RECORDINGS

_PER_ROW = ("recording", "frame_key", "object_key", "prediction_key", "is_label", "is_box", "score", "label_in", "box_in", "cls",
            "distance", "group", "label_kind", "label_lane", "box_lane", "pos_err", "yaw_err", "vel_err", "limit", "near_class",
            "near_pos")


@dataclass(frozen=True)
class Rows:
    """One rule's rows. All arrays have the same length; NaN / '' / None mean unknown or absent."""

    recording: np.ndarray  # int64, index of the recording
    frame_key: np.ndarray  # object
    object_key: np.ndarray  # object, '' = no label
    prediction_key: np.ndarray  # object, '' = no box
    is_label: np.ndarray  # bool
    is_box: np.ndarray  # bool
    score: np.ndarray  # float, NaN = no box
    label_in: np.ndarray  # int8: IN / OUT / UNKNOWN (rows without label: OUT)
    box_in: np.ndarray  # int8, same for the box (rows without box: OUT)
    cls: np.ndarray  # object: class of the label, or of the box of a row without label
    distance: np.ndarray  # float: distance of the label, or of the box of a row without label
    group: np.ndarray  # object: value of the --by column ('' when none)
    label_kind: np.ndarray  # object: manual / auto / None
    label_lane: np.ndarray  # object: 'lane0', 'across', ... None = unknown
    box_lane: np.ndarray  # object
    pos_err: np.ndarray  # float, m (pair)
    yaw_err: np.ndarray  # float, deg, absolute
    vel_err: np.ndarray  # float, m/s
    limit: np.ndarray  # float: the score limit that applies to the row
    near_class: np.ndarray  # bool: a box of another class within WHY_CLASS_M (labels without a box only)
    near_pos: np.ndarray  # bool: a box of the class within WHY_POSITION_M

    @property
    def n(self) -> int:
        return int(self.score.shape[0])

    def take(self, mask: np.ndarray) -> Rows:
        return Rows(**{f: getattr(self, f)[mask] for f in _PER_ROW})

    def replace(self, **kw: np.ndarray) -> Rows:
        return dataclasses.replace(self, **kw)


def blank(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A copy of an object array with None where ``mask`` is true."""
    out = np.array(values, dtype=object)
    out[mask] = None
    return out


def empty_rows() -> Rows:
    f, i, b, o = (np.zeros(0, dtype=t) for t in (np.float64, np.int64, bool, object))
    s = np.zeros(0, dtype=np.int8)
    return Rows(i, o, o, o, b, b, f, s, s, o, f, o, o, o, o, f, f, f, f, b, b)


def apply_cut(rows: Rows, cut: float) -> Rows:
    """Drop what the run would not have stored if it had saved only scores from ``cut``: a box under the cut vanishes (a label
    that was paired with it becomes a miss, a box without a label disappears)."""
    low = rows.is_box & (rows.score < cut)
    if not low.any():
        return rows  # the usual case: no copy
    gone = low & ~rows.is_label
    kept = rows.take(~gone)
    low = kept.is_box & (kept.score < cut)
    return kept.replace(is_box=kept.is_box & ~low, score=np.where(low, np.nan, kept.score),
                        prediction_key=np.where(low, "", kept.prediction_key).astype(object),
                        box_in=np.where(low, OUT, kept.box_in).astype(np.int8),
                        pos_err=np.where(low, np.nan, kept.pos_err), yaw_err=np.where(low, np.nan, kept.yaw_err),
                        vel_err=np.where(low, np.nan, kept.vel_err), box_lane=blank(kept.box_lane, low))


# ------------------------------------------------------------------------------------------------------------------ counts
@dataclass(frozen=True)
class Counts:
    tp: int
    fn: int
    fp: int
    hu: int  # unknown membership: hits, misses, false boxes
    mu: int
    fu: int
    box_defined: bool  # False: the selection uses a fact only labels have, so no box is counted
    found_box_outside: int  # label inside, box outside
    box_inside_object_outside: int  # label outside, box inside
    box_inside_object_unknown: int  # label unknown, box inside
    found_box_unknown: int  # label inside, box unknown

    @property
    def labels(self) -> int:
        return self.tp + self.fn

    def as_dict(self) -> dict[str, Any]:
        return {"labels": self.labels, "tp": self.tp, "fn": self.fn, "fp": self.fp if self.box_defined else None,
                "unknown_hits": self.hu, "unknown_misses": self.mu, "unknown_false": self.fu if self.box_defined else None}

    def edge(self) -> dict[str, Any]:
        return {"found_box_outside": self.found_box_outside if self.box_defined else None,
                "box_inside_object_outside": self.box_inside_object_outside if self.box_defined else None,
                "box_inside_object_unknown": self.box_inside_object_unknown if self.box_defined else None,
                "found_box_unknown": self.found_box_unknown if self.box_defined else None}


def hits(rows: Rows, limit: np.ndarray | float | None = None) -> np.ndarray:
    lim = rows.limit if limit is None else limit
    return rows.is_label & rows.is_box & (rows.score >= lim)


def _masks(rows: Rows, limit: np.ndarray | float | None, box_defined: bool) -> dict[str, np.ndarray]:
    lim = rows.limit if limit is None else limit
    lab = rows.is_label
    hit = hits(rows, lim)
    inn, unk, out = rows.label_in == IN, rows.label_in == UNKNOWN, rows.label_in == OUT
    box_ok = rows.is_box & box_defined
    false_box = ~lab & rows.is_box & (rows.score >= lim) & box_defined
    return {
        "tp": lab & inn & hit, "fn": lab & inn & ~hit, "fp": false_box & (rows.box_in == IN),
        "hu": lab & unk & hit, "mu": lab & unk & ~hit, "fu": false_box & (rows.box_in == UNKNOWN),
        "found_box_outside": lab & inn & hit & box_ok & (rows.box_in == OUT),
        "box_inside_object_outside": lab & out & hit & box_ok & (rows.box_in == IN),
        "box_inside_object_unknown": lab & unk & hit & box_ok & (rows.box_in == IN),
        "found_box_unknown": lab & inn & hit & box_ok & (rows.box_in == UNKNOWN)}


def count(rows: Rows, limit: np.ndarray | float | None = None, *, box_defined: bool = True) -> Counts:
    m = _masks(rows, limit, box_defined)
    return Counts(**{k: int(v.sum()) for k, v in m.items()}, box_defined=box_defined)


def mean_if_known(v: Sequence[float | None]) -> float | None:
    """The mean; None when there is nothing or one value is not known."""
    known = [x for x in v if x is not None]
    return float(np.mean(known)) if known and len(known) == len(v) else None


def _ratio(num: float, den: float) -> float | None:
    return float(num) / float(den) if den > 0 else None


def ratios(c: Counts) -> dict[str, dict[str, float | None]]:
    """Recall, precision and F1 with the range "if unknown counted" (METRICS.md section 3). ``None`` = not defined."""
    tp, fn, fp = c.tp, c.fn, c.fp
    out: dict[str, dict[str, float | None]] = {
        "recall": {"value": _ratio(tp, tp + fn), "low": _ratio(tp, tp + fn + c.mu), "high": _ratio(tp + c.hu, tp + c.hu + fn)}}
    if c.box_defined and (tp + fn + c.hu + c.mu) > 0:
        out["precision"] = {"value": _ratio(tp, tp + fp), "low": _ratio(tp, tp + fp + c.fu), "high": _ratio(tp + c.hu, tp + c.hu + fp)}
        out["f1"] = {"value": _ratio(2 * tp, 2 * tp + fp + fn), "low": _ratio(2 * tp, 2 * tp + fp + fn + c.fu + c.mu),
                     "high": _ratio(2 * (tp + c.hu), 2 * (tp + c.hu) + fp + fn)}
    else:  # no boxes to judge, or no labels in the selection: F1 is not defined (never 0)
        out["precision"] = {"value": _ratio(tp, tp + fp), "low": _ratio(tp, tp + fp + c.fu), "high": _ratio(tp + c.hu, tp + c.hu + fp)} if c.box_defined else {"value": None, "low": None, "high": None}
        out["f1"] = {"value": None, "low": None, "high": None}
    return out


def detection(rows: Rows, other_label: np.ndarray, other_box: np.ndarray, *, box_defined: bool = True) -> dict[str, Any]:
    """Two questions that recall and precision mix: was the object FOUND at all, and did it get the RIGHT CLASS. ``other_label`` / ``other_box``: the labels
    without a hit that have a box of another class at their place, and these boxes (``Run.wrong_class``). Shares are None where nothing is counted.

    ``found`` = ``right_class`` + ``wrong_class``; ``found_share`` = found / labels; ``right_class_share`` = right_class / found; ``on_object_share`` = found /
    (found + boxes on no object): precision without asking for the class."""
    lab = rows.is_label & (rows.label_in == IN)
    right, wrong, n = int((hits(rows) & lab).sum()), int((other_label & lab).sum()), int(lab.sum())
    nothing = int((~rows.is_label & rows.is_box & (rows.score >= rows.limit) & (rows.box_in == IN) & ~other_box).sum()) if box_defined else None
    found = right + wrong
    return {"labels": n, "found": found, "right_class": right, "wrong_class": wrong, "boxes_on_nothing": nothing, "found_share": _ratio(found, n),
            "right_class_share": _ratio(right, found), "on_object_share": None if nothing is None else _ratio(found, found + nothing)}


def false_boxes(c: Counts, frames: int | None) -> dict[str, Any]:
    """FP as a count, with "if unknown counted" as the high end, and per 100 frames (None: no frames)."""
    if not c.box_defined:
        return {"value": None, "high": None, "per_100_frames": None, "per_100_frames_high": None, "frames": frames}
    per = (lambda v: 100.0 * v / frames) if frames else (lambda v: None)
    return {"value": c.fp, "high": c.fp + c.fu, "per_100_frames": per(c.fp), "per_100_frames_high": per(c.fp + c.fu), "frames": frames}


# ------------------------------------------------------------------------------------------------------------------ errors
def quantiles(v: np.ndarray) -> dict[str, Any]:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "median": None, "p90": None}
    return {"n": int(v.size), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))}


def errors(rows: Rows, limit: np.ndarray | float | None = None) -> dict[str, Any]:
    """Errors of the hits of labels inside: position (m), absolute heading (deg), velocity vector (m/s). The shares sideways
    (45 to 135 deg) and flipped (above 135 deg) show what the median hides."""
    h = hits(rows, limit) & (rows.label_in == IN)
    yaw = rows.yaw_err[h]
    yaw = yaw[np.isfinite(yaw)]
    return {"hits": int(h.sum()), "position_m": quantiles(rows.pos_err[h]), "heading_deg": quantiles(yaw),
            "velocity_m_s": quantiles(rows.vel_err[h]),
            "sideways_share": float(((yaw > SIDEWAYS_DEG) & (yaw <= FLIPPED_DEG)).mean()) if yaw.size else None,
            "flipped_share": float((yaw > FLIPPED_DEG).mean()) if yaw.size else None,
            "n_flipped": int((yaw > FLIPPED_DEG).sum()), "n_with_heading": int(yaw.size)}


# ---------------------------------------------------------------------------------------------------------------------- AP
def average_precision(score: np.ndarray, is_tp: np.ndarray, n_labels: int, tie: Sequence[Any] | np.ndarray | None = None) -> float | None:
    """AP exactly as the project accumulates it (``_calculate_metrics``, then ``calc_ap`` of the nuScenes devkit).

    ``score``/``is_tp``: every detection (a box paired with a label inside, or a box without a label inside); ``n_labels``:
    labels inside. Highest score first; equal scores in the order of ``tie`` (smaller first; default: the given order).
    Precision is cumTP / (cumTP + cumFP) at recall cumTP / N, read at 0.00 to 1.00 in steps of 0.01 (0 beyond the reached
    recall, no envelope); AP = mean over recall 0.11 to 1.00 of max(precision - 0.1, 0) / 0.9. No true positive: 0.
    ``None`` without labels."""
    if n_labels <= 0:
        return None
    score = np.asarray(score, dtype=np.float64)
    tp = np.asarray(is_tp, dtype=bool)
    if score.size == 0 or not tp.any():
        return 0.0
    keys = np.arange(score.size) if tie is None else np.asarray(tie)
    keys = keys.astype(str) if keys.dtype == object else keys
    order = np.lexsort((keys, -score))
    t = tp[order].astype(np.float64)
    ctp, cfp = np.cumsum(t), np.cumsum(1.0 - t)
    precision = np.interp(np.linspace(0.0, 1.0, 101), ctp / float(n_labels), ctp / (ctp + cfp), right=0.0)
    clipped = np.maximum(precision[round(100 * AP_MIN_RECALL) + 1:] - AP_MIN_PRECISION, 0.0)
    return float(clipped.mean() / (1.0 - AP_MIN_PRECISION))


def ap_by_class(rows: Rows, min_labels: int = AP_MIN_LABELS) -> dict[str, dict[str, Any]]:
    """Per class: labels inside, boxes counted as false, and AP when the class has ``min_labels`` labels (else ``None``)."""
    inside_label = rows.is_label & (rows.label_in == IN)
    det = rows.is_box & ((rows.is_label & (rows.label_in == IN)) | (~rows.is_label & (rows.box_in == IN)))
    out: dict[str, dict[str, Any]] = {}
    for c in sorted({str(x) for x in rows.cls[inside_label | det].tolist() if x is not None}):
        of = rows.cls == c
        n = int((of & inside_label).sum())
        d = of & det
        ap = average_precision(rows.score[d], rows.is_label[d], n, rows.prediction_key[d]) if n >= min_labels else None
        out[c] = {"labels": n, "false_boxes": int((d & ~rows.is_label).sum()), "ap": ap}
    return out


def ap_summary(per_distance: Mapping[float, Mapping[str, Mapping[str, Any]]], wanted: Sequence[float] = AP_DISTANCES) -> dict[str, Any]:
    """AP per class and distance, and the mean over the classes that are shown (>= AP_MIN_LABELS labels). ``per_distance``:
    ``ap_by_class`` per distance for the distances the match set has."""
    have = [d for d in wanted if d in per_distance]
    classes: dict[str, dict[str, Any]] = {}
    for d in have:
        for c, v in per_distance[d].items():
            e = classes.setdefault(c, {"labels": v["labels"], "false_boxes": v["false_boxes"], "ap": {}, "mean": None})
            e["ap"][f"{d:g}"] = v["ap"]
    shown = sorted(c for c, e in classes.items() if e["labels"] >= AP_MIN_LABELS)
    for c in shown:
        vals = [classes[c]["ap"][f"{d:g}"] for d in have]
        classes[c]["mean"] = float(np.mean(vals)) if vals and all(v is not None for v in vals) else None
    map_by_d = {f"{d:g}": (float(np.mean([classes[c]["ap"][f"{d:g}"] for c in shown])) if shown else None) for d in have}
    means = [classes[c]["mean"] for c in shown if classes[c]["mean"] is not None]
    return {"distances": [f"{d:g}" for d in have], "missing_distances": [f"{d:g}" for d in wanted if d not in per_distance],
            "classes": classes, "shown_classes": shown, "map_by_distance": map_by_d, "map": float(np.mean(means)) if means else None,
            "min_labels": AP_MIN_LABELS, "hidden_classes": sorted(c for c in classes if c not in shown),
            "false_boxes_without_labels": {c: e["false_boxes"] for c, e in classes.items() if e["labels"] == 0 and e["false_boxes"]}}


# ------------------------------------------------------------------------------------------------------------- why missed
def why_missed(rows: Rows, limit: np.ndarray | float | None = None) -> dict[str, int]:
    """Why the labels inside the selection that were not found were missed; each miss counts once, in this order: a pair
    under the score limit (``score``), a box of another class within 2 m (``class``), a box of the class within 4 m
    (``position``), ``nothing`` near."""
    miss = rows.is_label & (rows.label_in == IN) & ~hits(rows, limit)
    score = miss & rows.is_box
    rest = miss & ~rows.is_box
    cls_ = rest & rows.near_class
    pos = rest & ~rows.near_class & rows.near_pos
    return {"missed": int(miss.sum()), "score": int(score.sum()), "class": int(cls_.sum()), "position": int(pos.sum()),
            "nothing": int((rest & ~rows.near_class & ~rows.near_pos).sum())}


# -------------------------------------------------------------------------------------------------- equal false boxes limit
def false_box_scores(rows: Rows) -> np.ndarray:
    """Scores of the boxes without a label (the false-box candidates), whatever the selection."""
    return rows.score[~rows.is_label & rows.is_box]


def equal_false_boxes_limit(scores: np.ndarray, target: int, floor: float) -> tuple[float, bool]:
    """The lowest limit ``t`` (a stored score) with at most ``target`` of ``scores`` at or above it, and whether it is reached.
    When the run already has no more false boxes than ``target`` at ``floor`` (its lowest stored score), the answer is
    ``(floor, False)``: the run's stored scores do not reach the limit that would be needed."""
    s = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    if s.size <= target:
        return float(floor), False
    boundary = s[target]  # the (target + 1)-th highest: the limit must be above it
    t = float(np.nextafter(boundary, np.inf))  # just above the first false box that must go: no hit of the run is lost
    return max(t, float(floor)), True


def limit_for(classes: np.ndarray, default: float, by_class: Mapping[str, float], floor: float) -> np.ndarray:
    """The score limit of every row by its class: the class value of the rule, else ``default``; never below ``floor``."""
    lim = np.full(classes.shape[0], default, dtype=np.float64)
    for name, value in by_class.items():
        lim[classes == name] = value
    return np.maximum(lim, floor) if lim.size else lim


# ------------------------------------------------------------------------------------------------------------------ relax
def relax_row(rows: Rows, previous: Rows | None, limit: np.ndarray | float | None = None, *, box_defined: bool = True) -> dict[str, Any]:
    """One line of the ``--relax`` table: counts, ratios, position error, and what a looser match added compared with
    ``previous`` (the next smaller distance): new hits of labels inside, of these in another lane / lane unknown, and labels that
    changed their box."""
    c = count(rows, limit, box_defined=box_defined)
    r = ratios(c)
    h = hits(rows, limit) & (rows.label_in == IN)
    row: dict[str, Any] = {**c.as_dict(), "precision": r["precision"]["value"], "recall": r["recall"]["value"], "f1": r["f1"]["value"],
                           "position_error_m": quantiles(rows.pos_err[h])["median"], "new_hits": None, "new_hits_other_lane": None,
                           "new_hits_lane_unknown": None, "label_changed_box": None}
    if previous is not None:
        old = dict(zip(previous.object_key[hits(previous, limit) & (previous.label_in == IN)].tolist(),
                       previous.prediction_key[hits(previous, limit) & (previous.label_in == IN)].tolist(), strict=True))
        keys = rows.object_key[h].tolist()
        new = np.array([k not in old for k in keys], dtype=bool)
        row["new_hits"] = int(new.sum())
        ll, bl = rows.label_lane[h][new], rows.box_lane[h][new]
        unknown = np.array([a is None or b is None for a, b in zip(ll.tolist(), bl.tolist(), strict=True)], dtype=bool)
        other = np.array([a is not None and b is not None and a != b for a, b in zip(ll.tolist(), bl.tolist(), strict=True)], dtype=bool)
        row["new_hits_other_lane"], row["new_hits_lane_unknown"] = int(other.sum()), int(unknown.sum())
        pk = rows.prediction_key[h].tolist()
        row["label_changed_box"] = int(sum(1 for k, p in zip(keys, pk, strict=True) if k in old and old[k] != p))
    return row


# -------------------------------------------------------------------------------------------------------------- intervals
def per_recording(rows: Rows, limit: np.ndarray | float | None, n_recordings: int, *, box_defined: bool = True) -> dict[str, np.ndarray]:
    """tp, fn, fp, hu, mu, fu per recording (float arrays) and ``selected``: 1 where the recording has a selected label or box."""
    m = _masks(rows, limit, box_defined)
    out: dict[str, np.ndarray] = {k: np.bincount(rows.recording[m[k]], minlength=n_recordings).astype(np.float64)
                                  for k in ("tp", "fn", "fp", "hu", "mu", "fu")}
    inside = (rows.is_label & (rows.label_in == IN)) | (rows.is_box & (rows.box_in == IN) & box_defined)
    out["selected"] = (np.bincount(rows.recording[inside], minlength=n_recordings) > 0).astype(np.float64)
    return out


def metric_arrays(per: Mapping[str, np.ndarray], m: np.ndarray, keep: np.ndarray) -> dict[str, np.ndarray]:
    """Recall, precision, F1 and false boxes of every draw (rows of ``m``, :func:`stats.draw_matrix`) over the recordings ``keep``; NaN = not defined."""
    tp, fn, fp = (m @ per[k][keep] for k in ("tp", "fn", "fp"))
    return {"recall": stats.ratio(tp, tp + fn), "precision": stats.ratio(tp, tp + fp), "f1": np.where(tp + fn > 0, stats.ratio(2 * tp, 2 * tp + fp + fn), np.nan),
            "fp": fp}


def intervals(per: Mapping[str, np.ndarray], *, draws: int = stats.DRAWS, seed: int = stats.SEED) -> dict[str, Any]:
    """95 % interval of recall, precision and F1 by bootstrap over recordings with a selected label or box; none below 20."""
    keep = np.flatnonzero(per["selected"] > 0)
    n = int(keep.size)
    if n < MIN_RECORDINGS_FOR_INTERVAL:
        return {"recordings": n, "needed": MIN_RECORDINGS_FOR_INTERVAL, "interval": None}
    arrays = metric_arrays(per, stats.draw_matrix(n, draws, seed), keep)
    return {"recordings": n, "needed": MIN_RECORDINGS_FOR_INTERVAL,
            "interval": {k: (None if (iv := stats.interval(arrays[k])) is None else list(iv)) for k in ("recall", "precision", "f1")}}


def paired_intervals(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray], *, draws: int = stats.DRAWS, seed: int = stats.SEED) -> dict[str, Any]:
    """Interval of (B minus A) for recall, precision, F1 and FP over the recordings both have a selected label or box in; the
    same draws for both runs."""
    keep = np.flatnonzero((a["selected"] > 0) | (b["selected"] > 0))
    n = int(keep.size)
    if n < MIN_RECORDINGS_FOR_INTERVAL:
        return {"recordings": n, "needed": MIN_RECORDINGS_FOR_INTERVAL, "interval": None}
    m = stats.draw_matrix(n, draws, seed)
    ma, mb = metric_arrays(a, m, keep), metric_arrays(b, m, keep)
    return {"recordings": n, "needed": MIN_RECORDINGS_FOR_INTERVAL,
            "interval": {k: (None if (iv := stats.interval(mb[k] - ma[k])) is None else list(iv)) for k in ("recall", "precision", "f1", "fp")}}
