"""Metric rules: AP, TP errors, ignore, range, top-K, operating point; cross-check against a numpy transcription of
the reference's SD/metrics/detection_matcher.py ``_calculate_metrics`` and the devkit's calc_ap / calc_tp."""
import math
import random

import numpy as np
import pytest
from bench_helpers import SHIPPED
from gtdebug_backend.matching import match_frame
from gtdebug_backend.modelbench import BenchError
from gtdebug_backend.modelbench.contract import load_protocol
from gtdebug_backend.modelbench.curves import (
    TP_ERRORS,
    EvalFrame,
    GtBox,
    MetricProtocol,
    _Record,
    curve_metrics,
    evaluate_frames,
    evaluate_scope,
    interp,
)
from gtdebug_backend.modelbench.evaluate import pool
from gtdebug_backend.modelbench.exchange import Detection
from hypothesis import given, settings
from hypothesis import strategies as st

BEV = {"x": [-96.0, 192.0], "y": [-48.0, 48.0], "z": [-5.0, 5.0]}
V1 = load_protocol(SHIPPED / "protocol_v1.toml")
M0 = load_protocol(SHIPPED / "protocol_m0.toml")


def protocol(**changes) -> MetricProtocol:
    d = V1.to_dict()
    rng = changes.pop("range", None)
    d.update(changes)
    if rng:
        d["range"] = rng
    return MetricProtocol.from_dict(d)


def label(x, y=0.0, cls="car", ignore=False, size=(4.0, 2.0, 1.5), yaw=0.0, velocity=(1.0, 0.0)):
    return GtBox(cls, (x, y, 0.75), size, yaw, velocity, ignore)


def det(x, y=0.0, score=0.9, cls="car", size=(4.0, 2.0, 1.5), yaw=0.0, velocity=(1.0, 0.0)):
    return Detection(cls, score, (x, y, 0.75), size, yaw, velocity)


def frame(gts, dets, seq="s", index=0):
    return EvalFrame(seq, index, tuple(gts), tuple(sorted(dets, key=Detection.sort_key)))


def scope(frames, classes=("car",), p=V1, empty_is_null=False):
    return evaluate_scope(frames, list(classes), p, empty_is_null)


def test_perfect_predictions():
    gts = [label(10), label(30), label(50, cls="truck")]
    dets = [det(10), det(30, score=0.8), det(50, score=0.7, cls="truck")]
    r = scope([frame(gts, dets)], ("car", "truck"))
    assert r["mAP"] == pytest.approx(1.0)
    assert r["nds_ws"] == pytest.approx(1.0)
    assert r["tp_errors"] == {name: pytest.approx(0.0) for name in TP_ERRORS}
    for counts in r["operating"]["by_distance"].values():
        assert (counts["tp"], counts["fp"], counts["fn"]) == (3, 0, 0)
        assert counts["precision"] == counts["recall"] == counts["f1"] == 1.0


def test_hand_computed_ap():
    """2 labels; TP 0.9, FP 0.8, TP 0.7. Recall .5 .5 1, precision 1 .5 2/3. On the 101-point grid: indices 11..49
    precision 1, index 50 precision .5 (last of the repeated recall), 51..100 linear from .5 to 2/3."""
    r = scope([frame([label(10), label(30)], [det(10, score=0.9), det(60, score=0.8), det(30, score=0.7)])])
    expected = (39 * 0.9 + 0.4 + 50 * 0.4 + sum(range(1, 51)) / 300) / 90 / 0.9
    assert r["classes"]["car"]["ap"]["2"] == pytest.approx(expected)
    assert expected == pytest.approx(59.75 / 81)


def test_empty_predictions_and_class_without_gt():
    r = scope([frame([label(10)], [])], ("car", "truck"))
    for name in ("car", "truck"):
        assert r["classes"][name]["mean_ap"] == 0.0
        assert set(r["classes"][name]["tp_errors"].values()) == {1.0}
    assert r["mAP"] == 0.0 and r["nds_ws"] == 0.0
    car = r["classes"]["car"]["operating"]["by_distance"]["2"]
    assert (car["precision"], car["recall"], car["f1"]) == (None, 0.0, 0.0)
    truck = r["classes"]["truck"]["operating"]["by_distance"]["2"]
    assert (truck["precision"], truck["recall"], truck["f1"]) == (None, None, None)


def test_class_without_gt_counts_as_zero_overall_and_is_null_in_bins():
    frames = [frame([label(10)], [det(10)])]
    overall = scope(frames, ("car", "truck"))
    assert overall["mAP"] == pytest.approx(0.5)            # like the reference's all.mAP
    binned = scope(frames, ("car", "truck"), empty_is_null=True)
    assert binned["classes"]["truck"]["mean_ap"] is None
    assert binned["mAP"] == pytest.approx(1.0)
    nothing = scope([frame([], [det(10)])], empty_is_null=True)
    assert nothing["mAP"] is None and nothing["nds_ws"] is None


def test_distance_exactly_at_threshold_is_fp():
    r = scope([frame([label(10)], [det(12.0)])])
    assert r["classes"]["car"]["ap"]["2"] == 0.0
    assert r["classes"]["car"]["ap"]["4"] == pytest.approx(1.0)
    assert r["classes"]["car"]["operating"]["by_distance"]["2"]["fp"] == 1


def test_tp_error_values_and_missing_velocity():
    gts = [label(10, yaw=math.pi - 0.1, velocity=(2.0, 0.0))]
    dets = [det(11, yaw=-math.pi + 0.1, size=(4.0, 2.0, 3.0), velocity=(2.0, 3.0))]
    errors = scope([frame(gts, dets)])["classes"]["car"]["tp_errors"]
    assert errors["ate"] == pytest.approx(1.0)
    assert errors["ase"] == pytest.approx(0.5)
    assert errors["aoe"] == pytest.approx(0.2)
    assert errors["ave"] == pytest.approx(3.0)
    car = scope([frame([label(10, velocity=None)], [det(10)])])["classes"]["car"]
    assert car["velocity_pairs"] == 0
    assert car["tp_errors"]["ave"] == 1.0                  # reference cummean: nothing measurable gives 1
    assert car["operating"]["tp_errors"]["ave"] is None    # a plain mean of nothing stays null


def test_tp_errors_are_one_below_eleven_percent_recall():
    gts = [label(float(5 * i)) for i in range(20)]
    car = scope([frame(gts, [det(0.0), det(5.0)])])["classes"]["car"]     # recall 0.10
    assert set(car["tp_errors"].values()) == {1.0}


def test_ignore_neutral_versus_fp():
    gts = [label(10), label(40, ignore=True)]
    dets = [det(10, score=0.8), det(40, score=0.9)]
    neutral = scope([frame(gts, dets)])
    strict = scope([frame(gts, dets)], p=protocol(ignore_policy="fp"))
    assert neutral["mAP"] == pytest.approx(1.0)
    assert neutral["classes"]["car"]["operating"]["by_distance"]["2"]["fp"] == 0
    assert strict["mAP"] < neutral["mAP"]
    assert strict["classes"]["car"]["operating"]["by_distance"]["2"]["fp"] == 1
    assert neutral["classes"]["car"]["num_gt"] == 1


def test_range_filter_and_bins():
    gts = [label(10), label(30), label(190, 47), label(193)]
    dets = [det(10), det(30), det(190, 47), det(193)]
    box = evaluate_frames([frame(gts, dets)], ["car"], V1, BEV)
    assert box["all"]["num_gt"] == 3                       # 193 m is outside x <= 192
    by_range = {tuple(b["range_m"]): b["num_gt"] for b in box["bins"]}
    assert by_range[(0.0, 20.0)] == 1 and by_range[(20.0, 40.0)] == 1
    assert sum(by_range.values()) == 2                     # (190, 47) is 195.7 m away: in the box, beyond the bins
    radial = protocol(range={"mode": "radial", "r_max_m": 30.0, "radial_bins_m": []})
    result = evaluate_frames([frame(gts, dets)], ["car"], radial, BEV)
    assert result["all"]["num_gt"] == 1 and result["bins"] == []      # r < r_max is strict


def test_bin_edge_filters_before_matching_and_keeps_ignore_regions():
    gts = [label(19.5), label(21.0, ignore=True, size=(6.0, 2.0, 1.5))]
    r = evaluate_frames([frame(gts, [det(20.5)])], ["car"], V1, BEV)
    assert r["all"]["mAP"] == pytest.approx(0.5)           # 1.0 m apart: matched at 2 m and 4 m only
    far = next(b for b in r["bins"] if b["range_m"] == [20.0, 40.0])
    assert far["classes"]["car"]["operating"]["by_distance"]["2"]["fp"] == 0      # ignore box, centre in range
    near = next(b for b in r["bins"] if b["range_m"] == [0.0, 20.0])
    assert near["classes"]["car"]["operating"]["by_distance"]["2"]["fn"] == 1     # its match is in the next bin


def test_top_k_and_score_floor():
    dets = tuple(det(float(i), score=s) for i, s in enumerate((0.1, 0.9, 0.5, 1e-6, 0.7)))
    kept, cut, low = pool(dets, protocol(top_k=3))
    assert [d.score for d in kept] == [0.9, 0.7, 0.5] and (cut, low) == (2, 0)
    kept, cut, low = pool(dets, V1)
    assert len(kept) == 4 and (cut, low) == (0, 1)


def test_operating_point():
    gts = [label(10), label(30), label(50), label(70, cls="truck")]
    dets = [det(10.5, score=0.9), det(31, score=0.3), det(50, score=0.29), det(100, score=0.6),
            det(70, score=0.8, cls="truck", yaw=0.4)]
    r = scope([frame(gts, dets)], ("car", "truck"))
    car = r["classes"]["car"]["operating"]
    counts = car["by_distance"]["2"]
    assert (counts["tp"], counts["fp"], counts["fn"]) == (2, 1, 1)          # 0.3 counts, 0.29 does not
    assert counts["precision"] == pytest.approx(2 / 3) and counts["recall"] == pytest.approx(2 / 3)
    assert counts["f1"] == pytest.approx(2 / 3)
    assert car["tp_errors"]["ate"] == pytest.approx(0.75)
    assert car["by_distance"]["0.5"]["tp"] == 0                             # 0.5 m is not < 0.5 m
    pooled = r["operating"]["by_distance"]["2"]
    assert (pooled["tp"], pooled["fp"], pooled["fn"]) == (3, 1, 1)
    assert r["operating"]["tp_errors"]["aoe"] == pytest.approx(0.4 / 3)
    strict = scope([frame(gts, dets)], ("car", "truck"), p=protocol(operating_score=0.85))
    assert strict["operating"]["by_distance"]["2"]["tp"] == 1
    assert strict["mAP"] == r["mAP"]                                        # the curve does not depend on it


def test_operating_counts_per_range_bin():
    gts = [label(10), label(30), label(35)]
    dets = [det(10), det(30), det(25, score=0.5), det(35, score=0.1)]
    r = evaluate_frames([frame(gts, dets)], ["car"], V1, BEV)
    far = next(b for b in r["bins"] if b["range_m"] == [20.0, 40.0])
    counts = far["classes"]["car"]["operating"]["by_distance"]["2"]
    assert (counts["tp"], counts["fp"], counts["fn"]) == (1, 1, 1)
    assert counts["precision"] == counts["recall"] == counts["f1"] == 0.5
    assert far["classes"]["car"]["operating"]["tp_errors"]["ate"] == 0.0


def test_operating_counts_equal_matching_at_that_threshold():
    """Greedy matching by score is prefix-stable, so filtering after matching equals matching with score_thr."""
    rng = random.Random(3)
    gts = [label(rng.uniform(0, 40), rng.uniform(-5, 5)) for _ in range(15)]
    dets = [det(rng.uniform(0, 40), rng.uniform(-5, 5), score=rng.random()) for _ in range(40)]
    f = frame(gts, dets)
    direct = match_frame([{"cls": "car", "center": g.center} for g in gts],
                         [{"id": i, "cls": "car", "score": d.score, "center": d.center}
                          for i, d in enumerate(f.detections)], dist_thr=2.0, score_thr=0.3).counts
    counts = scope([f])["classes"]["car"]["operating"]["by_distance"]["2"]
    assert (counts["tp"], counts["fp"], counts["fn"]) == (direct["tp"], direct["fp"], direct["fn"])


def test_protocol_sha_and_validation():
    assert protocol(operating_score=0.35).sha256 != V1.sha256
    assert MetricProtocol.from_dict(V1.to_dict()).sha256 == V1.sha256
    m0 = load_protocol(SHIPPED / "protocol_m0.toml")
    assert (m0.top_k, m0.ignore_policy, m0.range_mode, m0.r_max_m) == (256, "fp", "radial", 192.0)
    assert (V1.top_k, V1.tied_scores, m0.tied_scores) == (256, "grouped", "ordered")
    for bad in ({"extra": 1}, {"top_k": 0}, {"ignore_policy": "drop"}, {"operating_score": 2.0},
                {"tp_error_distance_m": 3.0}, {"match_distances_m": [2.0, 1.0]},
                {"range": {"mode": "bev_box", "r_max_m": 1.0, "radial_bins_m": []}}):
        with pytest.raises(BenchError):
            protocol(**bad)


# ---------------------------------------------------------------- against numpy / the reference


@given(st.lists(st.integers(0, 6), min_size=1, max_size=12), st.lists(st.integers(-2, 20), min_size=1, max_size=20))
def test_interp_equals_numpy(xp_raw, x_raw):
    xp = [v / 7 for v in sorted(xp_raw)]
    fp = [math.sin(i) for i in range(len(xp))]
    x = [v / 21 for v in x_raw]
    for right in (None, 0.0):
        assert interp(x, xp, fp, right) == pytest.approx(list(np.interp(x, xp, fp, right=right)))


def _devkit_cummean(x):
    if np.isnan(x).all():
        return np.ones(len(x))
    total, count = np.nancumsum(x.astype(float)), np.cumsum(~np.isnan(x))
    return np.divide(total, count, out=np.zeros_like(total), where=count != 0)


def _reference(tps, scores, errors, num_gt):
    """detection_matcher._calculate_metrics + devkit calc_ap / calc_tp, on score-sorted arrays.

    `errors` is [matches, 4]; returns (AP, [4 TP errors])."""
    tps = np.array(tps)
    if num_gt == 0 or tps.sum() == 0:
        return 0.0, [1.0] * 4
    tp, fp = np.cumsum(tps).astype(float), np.cumsum(1 - tps).astype(float)
    recall = tp / num_gt
    grid = np.linspace(0, 1, 101)
    precision = np.interp(grid, recall, tp / (tp + fp), right=0)
    conf = np.interp(grid, recall, np.array(scores), right=0)
    match_conf = np.array(scores)[tps == 1]
    prec = np.copy(precision)[11:] - 0.1
    prec[prec < 0] = 0
    nonzero = np.nonzero(conf)[0]
    last = nonzero[-1] if len(nonzero) else 0
    out = []
    for column in np.array(errors).T:
        curve = np.interp(conf[::-1], match_conf[::-1], _devkit_cummean(column)[::-1])[::-1]
        out.append(1.0 if last < 11 else float(np.mean(curve[11:last + 1])))
    return float(np.mean(prec)) / 0.9, out


_error = st.one_of(st.none(), st.integers(0, 30))


@settings(max_examples=150, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 20), st.booleans(), st.tuples(_error, _error, _error, _error)),
                min_size=1, max_size=40), st.integers(0, 30))
def test_curve_equals_reference_transcription(rows, extra_gt):
    """The four TP errors are independent values, so a swapped column would show."""
    rows = sorted(rows, key=lambda r: -r[0])      # one frame: "ordered" keeps ties in this order
    num_gt = sum(tp for _, tp, _ in rows) + extra_gt
    values = [[math.nan if e is None else (e + 7 * k) / 10 for k, e in enumerate(errs)] for _, _, errs in rows]
    records = [_Record(s / 20, ("s", 0, i), tp, tuple(values[i]) if tp else ()) for i, (s, tp, _) in enumerate(rows)]
    ap, err = curve_metrics(records, num_gt, M0, with_errors=True)
    matched = [values[i] for i, (_, tp, _) in enumerate(rows) if tp]
    ref_ap, ref_err = _reference([int(tp) for _, tp, _ in rows], [s / 20 for s, _, _ in rows], matched, num_gt)
    assert ap == pytest.approx(ref_ap, abs=1e-12)
    assert [err[name] for name in TP_ERRORS] == pytest.approx(ref_err, abs=1e-12)


# ---------------------------------------------------------------- tied scores


def _tied(order):
    """One TP and one FP with the same score, in two frames; `order` says which frame holds the TP."""
    hit = ([label(10)], [det(10, score=0.5)])
    miss = ([label(30)], [det(60, score=0.5)])
    return [frame(*spec, seq=name) for name, spec in zip(order, (hit, miss), strict=True)]


def test_tied_scores_do_not_depend_on_names_when_grouped():
    results = [scope(_tied(order))["classes"]["car"] for order in (("a", "b"), ("b", "a"))]
    assert results[0] == results[1]
    # one curve point (recall .5, precision .5) for the whole group: indices 11..50 give .5, beyond it 0
    assert results[0]["ap"]["2"] == pytest.approx(40 * 0.4 / 90 / 0.9)
    assert results[0]["tp_errors"]["ate"] == 0.0


def test_ordered_ties_follow_the_reference_order():
    """Later frames first, as in the reference: the result depends on where the true positive is."""
    tp_first = scope(_tied(("b", "a")), p=M0)["classes"]["car"]["ap"]["2"]
    fp_first = scope(_tied(("a", "b")), p=M0)["classes"]["car"]["ap"]["2"]
    assert tp_first > fp_first
    first, second = det(1.0, score=0.5), det(2.0, score=0.5)
    assert [d.center[0] for d in pool((first, second), M0)[0]] == [2.0, 1.0]        # reversed input order
    assert [d.center[0] for d in pool((second, first), V1)[0]] == [1.0, 2.0]        # content order
    assert protocol(tied_scores="ordered").sha256 != V1.sha256
    with pytest.raises(BenchError):
        protocol(tied_scores="random")


# ---------------------------------------------------------------- permutation invariance

_box = st.tuples(st.integers(0, 12), st.integers(-3, 3), st.sampled_from([0.2, 0.5, 0.5, 0.9]),
                 st.sampled_from(["car", "truck"]))


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.lists(_box, max_size=5), st.lists(_box, max_size=6)), min_size=1, max_size=3),
       st.randoms(use_true_random=False))
def test_permutation_invariance(spec, rnd):
    """Neither the frame order nor the detection order matters, tied scores included."""
    def build(shuffle):
        frames = []
        for index, (gts, dets) in enumerate(spec):
            labels = [label(float(x), float(y), cls) for x, y, _, cls in gts]
            predictions = [det(x + 0.25, float(y), s, cls) for x, y, s, cls in dets]
            if shuffle:
                rnd.shuffle(predictions)
            frames.append(EvalFrame("s", index, tuple(labels), pool(tuple(predictions), V1)[0]))
        if shuffle:
            rnd.shuffle(frames)
        return evaluate_frames(frames, ["car", "truck"], V1, BEV)

    assert build(False) == build(True)
