"""AP, true-positive errors and operating-point metrics.

AP and the TP errors reproduce the reference's in-process ``DetectionMetric``
(SD/metrics/detection_matcher.py ``_match_boxes``, ``_calculate_metrics``, ``_calculate_global_metrics``;
SD/metrics/detection_metric.py ``_compute_detection_metrics``), which delegates to the nuScenes devkit for
``calc_ap`` / ``calc_tp`` / ``cummean``. The devkit is not available on the development machine, so those three are
reimplemented from its published definition. Differences are listed in schemas/modelbench_v1.md.

The operating point (precision, recall, F1 and plain mean TP errors of the predictions with
score >= ``operating_score``) is what matters for emitting labels; the reference has no equivalent table.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any

from ..evidence.domain import canonical_json, sha256_text
from ..evidence.evaluation import aligned_iou_3d
from ..geometry import point_in_box_bev, wrap_angle
from ..guard import pace
from ..matching import TP, match_frame
from . import PLACEHOLDER_CLASS_RE, BenchError
from .exchange import Detection

PROTOCOL_SCHEMA = "gtbench.protocol"
TP_ERRORS = ("ate", "ase", "aoe", "ave")
RECALL_POINTS = 101
# numpy.linspace(0, 1, 101) computes i * step; keep the same floats so ties at a recall point resolve identically.
RECALL_GRID = tuple(i * (1.0 / (RECALL_POINTS - 1)) for i in range(RECALL_POINTS))


# ---------------------------------------------------------------- protocol


@dataclass(frozen=True)
class MetricProtocol:
    """Every value that changes a number. All of them are part of the protocol sha."""

    top_k: int                          # detections kept per frame, by score, over all classes
    score_floor: float                  # then drop score < floor
    operating_score: float              # operating point: score >= this
    ignore_policy: str                  # "neutral" | "fp": unmatched prediction centred in an ignore box
    match_distances_m: tuple[float, ...]
    tp_error_distance_m: float
    min_recall: float
    min_precision: float
    range_mode: str                     # "bev_box" (contract bev_range) | "radial" (r < r_max_m)
    r_max_m: float | None
    radial_bins_m: tuple[float, ...]    # bin edges; [] = no bins
    tied_scores: str                    # "grouped": one curve point per distinct score; "ordered": as the reference
    subclass_parents: tuple[tuple[str, str], ...]   # (placeholder id_<k>, parent class) for GT and predictions

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> MetricProtocol:
        """Parse the TOML / contract form. Every key is required (no hidden defaults) and unknown keys fail."""
        keys = {"schema", "top_k", "score_floor", "operating_score", "ignore_policy", "match_distances_m",
                "tp_error_distance_m", "min_recall", "min_precision", "range", "tied_scores",
                "subclass_parents"}
        if not isinstance(d, Mapping) or d.get("schema") != PROTOCOL_SCHEMA:
            raise BenchError(f"protocol: expected schema = {PROTOCOL_SCHEMA!r}")
        if set(d) != keys:
            raise BenchError(f"protocol: missing {sorted(keys - set(d))}, unknown {sorted(set(d) - keys)}")
        parents = d["subclass_parents"]
        if not isinstance(parents, Mapping) or not all(
                isinstance(k, str) and PLACEHOLDER_CLASS_RE.match(k) and isinstance(v, str) and v
                and not PLACEHOLDER_CLASS_RE.match(v) for k, v in parents.items()):
            raise BenchError('protocol.subclass_parents: expected a table of id_<k> = "<parent class>"')
        rng = d["range"]
        if not isinstance(rng, Mapping):
            raise BenchError("protocol.range: expected a table")
        mode = rng.get("mode")
        want = {"mode", "radial_bins_m"} | ({"r_max_m"} if mode == "radial" else set())
        if mode not in ("bev_box", "radial") or set(rng) != want:
            raise BenchError("protocol.range: mode = 'bev_box' (keys mode, radial_bins_m) or 'radial' "
                             "(keys mode, r_max_m, radial_bins_m)")
        try:
            p = MetricProtocol(
                top_k=int(d["top_k"]), score_floor=float(d["score_floor"]),
                operating_score=float(d["operating_score"]), ignore_policy=str(d["ignore_policy"]),
                match_distances_m=tuple(float(x) for x in d["match_distances_m"]),
                tp_error_distance_m=float(d["tp_error_distance_m"]), min_recall=float(d["min_recall"]),
                min_precision=float(d["min_precision"]), range_mode=str(mode),
                r_max_m=float(rng["r_max_m"]) if mode == "radial" else None,
                radial_bins_m=tuple(float(x) for x in rng["radial_bins_m"]),
                tied_scores=str(d["tied_scores"]), subclass_parents=tuple(sorted(parents.items())))
        except (TypeError, ValueError) as e:
            raise BenchError(f"protocol: {e}") from e
        p._validate()
        return p

    def _validate(self) -> None:
        bins = self.radial_bins_m
        checks = (
            (self.top_k > 0, "top_k must be > 0"),
            (0.0 <= self.score_floor <= 1.0, "score_floor must be in [0, 1]"),
            (self.score_floor <= self.operating_score <= 1.0, "operating_score must be in [score_floor, 1]"),
            (self.ignore_policy in ("neutral", "fp"), "ignore_policy must be 'neutral' or 'fp'"),
            (self.tied_scores in ("grouped", "ordered"), "tied_scores must be 'grouped' or 'ordered'"),
            (bool(self.match_distances_m) and all(x > 0 for x in self.match_distances_m)
             and list(self.match_distances_m) == sorted(set(self.match_distances_m)),
             "match_distances_m must be positive and ascending"),
            (self.tp_error_distance_m in self.match_distances_m, "tp_error_distance_m must be a match distance"),
            (0.0 <= self.min_recall < 1.0 and 0.0 <= self.min_precision < 1.0, "min_recall / min_precision in [0, 1)"),
            (self.r_max_m is None or self.r_max_m > 0, "r_max_m must be > 0"),
            (not bins or (len(bins) > 1 and bins[0] >= 0 and list(bins) == sorted(set(bins))),
             "radial_bins_m must be ascending bin edges (at least two) or empty"),
        )
        for ok, message in checks:
            if not ok:
                raise BenchError(f"protocol: {message}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        rng: dict[str, Any] = {"mode": d.pop("range_mode"), "radial_bins_m": list(d.pop("radial_bins_m"))}
        r_max = d.pop("r_max_m")
        if r_max is not None:
            rng["r_max_m"] = r_max
        d["match_distances_m"] = list(d["match_distances_m"])
        d["subclass_parents"] = dict(d["subclass_parents"])
        return {"schema": PROTOCOL_SCHEMA, **d, "range": rng}

    @property
    def sha256(self) -> str:
        return sha256_text(canonical_json(self.to_dict()))


# ---------------------------------------------------------------- inputs


@dataclass(frozen=True)
class GtBox:
    """One label box. ``velocity`` None = the label has no motion ground truth."""

    cls_name: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float
    velocity: tuple[float, float] | None = None
    ignore: bool = False


@dataclass(frozen=True)
class EvalFrame:
    seq_id: str
    index: int
    gts: tuple[GtBox, ...]
    detections: tuple[Detection, ...]   # pooled order (evaluate.pool); the position is the tie-break id


@dataclass(frozen=True)
class _Record:
    """One prediction of one class at one distance threshold."""

    score: float
    order: tuple[str, int, int]         # (seq_id, frame index, position in the frame)
    tp: bool
    errors: tuple[float, ...] = ()      # TP_ERRORS order, NaN = not measurable; only at the TP-error distance


# ---------------------------------------------------------------- range


def in_range(center: Sequence[float], protocol: MetricProtocol, bev_range: Mapping[str, Sequence[float]]) -> bool:
    """Range filter by box centre. bev_box: inside the contract's x / y limits (inclusive); radial: r < r_max_m."""
    x, y = center[0], center[1]
    if protocol.range_mode == "radial":
        assert protocol.r_max_m is not None
        return math.hypot(x, y) < protocol.r_max_m
    return bev_range["x"][0] <= x <= bev_range["x"][1] and bev_range["y"][0] <= y <= bev_range["y"][1]


def filter_frame(frame: EvalFrame, keep) -> EvalFrame:
    """Apply a centre predicate to GT and predictions. Ignore boxes are areas, not objects: all are kept."""
    return EvalFrame(frame.seq_id, frame.index, tuple(g for g in frame.gts if g.ignore or keep(g.center)),
                     tuple(d for d in frame.detections if keep(d.center)))


# ---------------------------------------------------------------- numpy equivalents


def interp(x: Sequence[float], xp: Sequence[float], fp: Sequence[float], right: float | None = None) -> list[float]:
    """``numpy.interp`` for non-decreasing ``xp`` (including its choice among repeated ``xp`` values)."""
    out = []
    last = len(xp) - 1
    for v in x:
        if v > xp[last]:
            out.append(fp[last] if right is None else right)
        elif v < xp[0]:
            out.append(fp[0])
        else:
            j = bisect_right(xp, v) - 1
            if j == last or xp[j] == v:
                out.append(fp[j])
            else:
                out.append(fp[j] + (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) * (v - xp[j]))
    return out


def cummean(values: Sequence[float]) -> list[float]:
    """nuScenes ``cummean``: NaN-aware running mean; all NaN gives ones; leading NaNs give 0."""
    if all(math.isnan(v) for v in values):
        return [1.0] * len(values)
    total, count, out = 0.0, 0, []
    for v in values:
        if not math.isnan(v):
            total += v
            count += 1
        out.append(total / count if count else 0.0)
    return out


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


# ---------------------------------------------------------------- curve metrics


def _ranked(records: Sequence[_Record], tied_scores: str) -> list[_Record]:
    """Descending score. Ties: by (frame, position) for "grouped" (where it cannot change a curve value); for
    "ordered" later frames first, as the reference's reversed stable argsort over frames in loading order."""
    if tied_scores == "grouped":
        return sorted(records, key=lambda r: (-r.score, r.order))
    out = sorted(records, key=lambda r: r.order[2])
    out.sort(key=lambda r: r.order[:2], reverse=True)
    out.sort(key=lambda r: -r.score)
    return out


def _curve_points(ranked: Sequence[_Record], tied_scores: str) -> list[int]:
    """Indices of the ranked records at which the curve has a point."""
    last = len(ranked) - 1
    return [i for i, r in enumerate(ranked)
            if tied_scores == "ordered" or i == last or ranked[i + 1].score != r.score]


def curve_metrics(records: Sequence[_Record], num_gt: int, protocol: MetricProtocol,
                  with_errors: bool) -> tuple[float, dict[str, float]]:
    """(AP, TP errors) of one class at one distance threshold. No GT or no TP: AP 0 and errors 1 (reference)."""
    ranked = _ranked(records, protocol.tied_scores)
    worst = (0.0, {name: 1.0 for name in TP_ERRORS} if with_errors else {})
    if num_gt == 0 or not any(r.tp for r in ranked):
        return worst
    tp, cumulative = 0, []
    for r in ranked:
        tp += r.tp
        cumulative.append(tp)
    points = _curve_points(ranked, protocol.tied_scores)
    precision = [cumulative[i] / (i + 1) for i in points]
    recall = [cumulative[i] / num_gt for i in points]
    p_grid = interp(RECALL_GRID, recall, precision, right=0.0)
    first = round((RECALL_POINTS - 1) * protocol.min_recall) + 1
    tail = [max(p - protocol.min_precision, 0.0) for p in p_grid[first:]]
    ap = (math.fsum(tail) / len(tail) / (1.0 - protocol.min_precision)) if tail else 0.0
    if not with_errors:
        return ap, {}
    # TP errors are resampled on the confidence curve (not on recall), as in the reference.
    conf_grid = interp(RECALL_GRID, recall, [ranked[i].score for i in points], right=0.0)
    last = max((i for i, c in enumerate(conf_grid) if c != 0.0), default=0)
    if last < first:
        return ap, worst[1]
    matches = [r for r in ranked if r.tp]
    kept = _curve_points(matches, protocol.tied_scores)
    xp = [matches[i].score for i in reversed(kept)]
    errors = {}
    for k, name in enumerate(TP_ERRORS):
        running = cummean([r.errors[k] for r in matches])
        curve = interp(conf_grid[::-1], xp, [running[i] for i in reversed(kept)])[::-1]
        errors[name] = math.fsum(curve[first:last + 1]) / (last + 1 - first)
    return ap, errors


# ---------------------------------------------------------------- operating point


def _counts(tp: int, fp: int, num_gt: int) -> dict[str, Any]:
    fn = num_gt - tp
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / num_gt if num_gt else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None}


def _plain_errors(matches: Sequence[_Record]) -> dict[str, float | None]:
    return {name: _mean([r.errors[k] for r in matches if not math.isnan(r.errors[k])])
            for k, name in enumerate(TP_ERRORS)}


# ---------------------------------------------------------------- matching


def _pair_errors(gt: GtBox, det: Detection) -> tuple[float, ...]:
    sizes = [dict(zip(("length_m", "width_m", "height_m"), box.size, strict=True)) for box in (gt, det)]
    ave = math.nan
    if gt.velocity is not None and det.velocity is not None:
        ave = math.hypot(det.velocity[0] - gt.velocity[0], det.velocity[1] - gt.velocity[1])
    return (math.hypot(det.center[0] - gt.center[0], det.center[1] - gt.center[1]),
            1.0 - aligned_iou_3d(sizes[0], sizes[1]),
            abs(wrap_angle(det.yaw - gt.yaw)),
            ave)


def _match_records(frames: Sequence[EvalFrame], distance: float,
                   protocol: MetricProtocol) -> dict[str, list[_Record]]:
    """{class: records} at one distance threshold (greedy by score, same class, BEV centre distance < distance)."""
    out: dict[str, list[_Record]] = {}
    with_errors = distance == protocol.tp_error_distance_m
    for n, frame in enumerate(frames):
        pace(frames=n)
        gts = [{"cls": g.cls_name, "center": g.center, "ignore": g.ignore} for g in frame.gts]
        dets = [{"id": i, "cls": d.cls_name, "score": d.score, "center": d.center}
                for i, d in enumerate(frame.detections)]
        matched = match_frame(gts, dets, dist_thr=distance, score_thr=0.0)
        ignored = [g for g in frame.gts if g.ignore] if protocol.ignore_policy == "neutral" else []
        for i, det in enumerate(frame.detections):
            order = (frame.seq_id, frame.index, i)
            if matched.det_status[i] == TP:
                errors = _pair_errors(frame.gts[matched.det_gt[i]], det) if with_errors else ()
                out.setdefault(det.cls_name, []).append(_Record(det.score, order, True, errors))
            elif not any(point_in_box_bev(det.center[0], det.center[1], g.center, g.size, g.yaw) for g in ignored):
                out.setdefault(det.cls_name, []).append(_Record(det.score, order, False))
    return out


# ---------------------------------------------------------------- one scope (all range, or one bin)


def composite(mean_ap: float | None, errors: Mapping[str, float | None]) -> float | None:
    """``nds_ws = (5 mAP + sum(1 - min(1, e))) / 9``; a null error leaves the sum and the denominator. Not NDS."""
    if mean_ap is None:
        return None
    terms = [1.0 - min(1.0, e) for e in errors.values() if e is not None]
    return (5.0 * mean_ap + math.fsum(terms)) / (5 + len(terms))


def evaluate_scope(frames: Sequence[EvalFrame], classes: Sequence[str], protocol: MetricProtocol,
                   empty_is_null: bool, score_velocity: bool = True) -> dict[str, Any]:
    """All metrics of the given (already range-filtered) frames.

    ``empty_is_null``: a class without GT has null AP and errors and is left out of the means (range bins, which the
    reference does not have). Otherwise it counts as AP 0 / errors 1, like the reference's ``all.mAP``.
    ``score_velocity`` False (the model's velocities are unavailable): AVE and ``nds_ws`` are null, so the missing
    velocity neither helps nor hurts; ``nds_ws_no_ave`` is the composite every model can be compared on.
    """
    distances = protocol.match_distances_m
    records = {d: _match_records(frames, d, protocol) for d in distances}
    num_gt = {c: 0 for c in classes}
    num_pred = {c: 0 for c in classes}
    for frame in frames:
        for g in frame.gts:
            if not g.ignore and g.cls_name in num_gt:
                num_gt[g.cls_name] += 1
        for det in frame.detections:
            if det.cls_name in num_pred:
                num_pred[det.cls_name] += 1
    per_class: dict[str, Any] = {}
    pooled: dict[float, list[int]] = {d: [0, 0] for d in distances}   # distance -> [tp, fp] at the operating point
    pooled_matches: list[_Record] = []
    for name in classes:
        null = empty_is_null and num_gt[name] == 0
        ap: dict[str, float | None] = {}
        errors: dict[str, float | None] = dict.fromkeys(TP_ERRORS)
        by_distance: dict[str, Any] = {}
        op_errors: dict[str, float | None] = dict.fromkeys(TP_ERRORS)
        velocity_pairs = 0
        for d in distances:
            rec = records[d].get(name, [])
            is_tp_distance = d == protocol.tp_error_distance_m
            value, err = curve_metrics(rec, num_gt[name], protocol, is_tp_distance)
            ap[f"{d:g}"] = None if null else value
            above = [r for r in rec if r.score >= protocol.operating_score]
            matches = [r for r in above if r.tp]
            by_distance[f"{d:g}"] = _counts(len(matches), len(above) - len(matches), num_gt[name])
            pooled[d][0] += len(matches)
            pooled[d][1] += len(above) - len(matches)
            if is_tp_distance:
                if not null:
                    errors.update(err)
                op_errors = _plain_errors(matches)
                pooled_matches += matches
                velocity_pairs = sum(1 for r in rec if r.tp and not math.isnan(r.errors[TP_ERRORS.index("ave")]))
        if not score_velocity:
            errors["ave"] = op_errors["ave"] = None
            velocity_pairs = 0
        per_class[name] = {
            "num_gt": num_gt[name], "num_pred": num_pred[name], "ap": ap,
            "mean_ap": None if null else _mean([v for v in ap.values() if v is not None]),
            "tp_errors": errors, "velocity_pairs": velocity_pairs,
            "operating": {"by_distance": by_distance, "tp_errors": op_errors},
        }
    mean_ap = _mean([c["mean_ap"] for c in per_class.values() if c["mean_ap"] is not None])
    mean_errors = {name: _mean([c["tp_errors"][name] for c in per_class.values() if c["tp_errors"][name] is not None])
                   for name in TP_ERRORS}
    total_gt = sum(num_gt.values())
    pooled_errors = _plain_errors(pooled_matches)
    if not score_velocity:
        pooled_errors["ave"] = None
    return {
        "num_gt": total_gt, "mAP": mean_ap, "tp_errors": mean_errors,
        "nds_ws": composite(mean_ap, mean_errors) if score_velocity else None,
        "nds_ws_no_ave": composite(mean_ap, {k: v for k, v in mean_errors.items() if k != "ave"}),
        "classes": per_class,
        "operating": {   # all classes pooled (counts summed; errors over all matched pairs)
            "score": protocol.operating_score,
            "by_distance": {f"{d:g}": _counts(tp, fp, total_gt) for d, (tp, fp) in pooled.items()},
            "tp_errors": pooled_errors,
        },
    }


def evaluate_frames(frames: Sequence[EvalFrame], classes: Sequence[str], protocol: MetricProtocol,
                    bev_range: Mapping[str, Sequence[float]], score_velocity: bool = True) -> dict[str, Any]:
    """{"all": scope, "bins": [{"range_m": [lo, hi], **scope}]}.

    `frames` carry the pooled (top-K, floor) detections in `evaluate.pool` order. Each radial bin [lo, hi) filters GT and
    predictions before matching, so a prediction cannot match a label on the other side of a bin edge.
    """
    ordered = sorted(frames, key=lambda f: (f.seq_id, f.index))
    ranged = [filter_frame(f, lambda c: in_range(c, protocol, bev_range)) for f in ordered]
    bins = []
    for lo, hi in pairwise(protocol.radial_bins_m):
        subset = [filter_frame(f, lambda c, lo=lo, hi=hi: lo <= math.hypot(c[0], c[1]) < hi) for f in ranged]
        bins.append({"range_m": [lo, hi], **evaluate_scope(subset, classes, protocol, True, score_velocity)})
    return {"all": evaluate_scope(ranged, classes, protocol, False, score_velocity), "bins": bins}
