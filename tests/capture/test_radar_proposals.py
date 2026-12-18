"""Radar heatmap proposals (W38 B7): the pure selection / parking logic, the radar-head forward hook with fake torch
tensors (no torch here), and the tensors it adds to a frame."""
from __future__ import annotations

import math
import sys
import types
from types import SimpleNamespace as NS

import pytest
from gtdebug_capture import convert
from gtdebug_capture import radar_proposals as RP
from gtdebug_capture.hooks import CaptureHooks


def test_select_takes_the_top_k_and_parks_below_the_threshold():
    scores = [0.005, 0.9, 0.02, 0.3, 0.0099]
    centers = [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]]
    sel = RP.select(scores, centers, 4, 0.01)
    assert sel["score"] == [0.9, 0.3, 0.02, 0.0099]               # top 4, descending, the parked score is kept
    assert [c[0] for c in sel["center"]] == [2.0, 4.0, 3.0, 5.0]
    assert sel["parked"] == [False, False, False, True]
    assert RP.select(scores, centers, 2, 0.01)["parked"] == [False, False]


def test_select_pads_with_parked_origin_slots_and_ties_keep_the_lower_index():
    sel = RP.select([0.5, 0.5], [[1, 1, 0], [2, 2, 0]], 4, 0.01)
    assert sel["center"][:2] == [[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]]
    assert sel["score"][2:] == [0.0, 0.0] and sel["center"][2:] == [[0.0] * 3] * 2
    assert sel["parked"] == [False, False, True, True]
    assert RP.select([0.2], [[1, 0, 0]], 1, 0.0)["parked"] == [False]       # threshold 0: nothing parked by score
    with pytest.raises(ValueError):
        RP.select([0.1], [], 1, 0.01)


def test_ref_error_is_zero_when_the_capture_matches_the_reference():
    center = [[10.0, 2.0, 0.5], [30.0, -4.0, 0.5]]
    parked = [False, True]
    ref = [[10.0, 2.0, 0.5], [0.0, 0.0, 0.0], [9.0, 9.0, 9.0]]
    assert RP.ref_error(ref, center, parked) == [0.0, 0.0]
    bad = RP.ref_error([[10.0, 2.0, 1.5], [30.0, -4.0, 0.5]], center, parked)   # slot 1 not parked in the model
    assert bad[0] == pytest.approx(1.0) and bad[1] == pytest.approx(math.dist([30, -4, 0.5], [0, 0, 0]))
    assert math.isnan(RP.ref_error([], center, parked)[0])


def test_ref_error_clamps_the_expected_centre_to_the_detection_range():
    rng = [-100.0, -50.0, -5.0, 200.0, 50.0, 3.0]
    center = [[10.0, 2.0, 7.5]]                        # a decoded peak above the range (z)
    ref = [[10.0, 2.0, 3.0]]                           # the rescaler keeps the reference point inside it
    assert RP.ref_error(ref, center, [False])[0] == pytest.approx(4.5)          # unclamped: a false check failure
    assert RP.ref_error(ref, center, [False], rng) == [0.0]
    assert RP.ref_error([[0.0, 0.0, 0.0]], center, [True], rng) == [0.0]       # parked: origin, inside the range
    far = RP.ref_error([[10.0, 2.0, 2.0]], center, [False], rng)               # a real mismatch is still reported
    assert far[0] == pytest.approx(1.0)
    assert RP.ref_error(ref, center, [False], [1.0, 2.0])[0] == pytest.approx(4.5)   # malformed bounds: no clamp


def test_non_finite_scores_sort_first_and_are_parked_like_torch_topk():
    nan = float("nan")
    sel = RP.select([0.5, nan, 0.9, 0.0001], [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]], 3, 0.01)
    assert sel["center"][0] == [2.0, 0.0, 0.0] and math.isnan(sel["score"][0])   # NaN first (topk treats NaN as largest)
    assert sel["center"][1:] == [[3.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    assert sel["parked"] == [True, False, False]                                 # NaN >= thr is False -> parked
    assert RP.select([nan, nan], [[1, 0, 0], [2, 0, 0]], 2, 0.01)["center"] == [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    assert RP.select([nan], [[1, 0, 0]], 1, 0.0)["parked"] == [False]            # threshold 0: nothing parked


def test_decoding_of_follows_the_reference_result_shapes():
    dec = NS(center=[], objectness=[])
    train = NS(objectness="heat")
    assert RP.decoding_of((dec, "topk_indices_tensor")) is dec        # inference: (decoding, indices)
    assert RP.decoding_of((train, (dec, "idx"))) is dec               # evaluation: (train output, (decoding, indices))
    assert RP.decoding_of(train) is None                              # training output: no decoded peaks
    assert RP.heatmap_of((train, (dec, "idx"))) == "heat" and RP.heatmap_of((dec, "idx")) is None


# ------------------------------------------------------------------------------------------ the hook, fake torch
class T:
    """The few tensor methods the hook uses, over nested lists."""

    def __init__(self, v):
        self.v = v

    def __getitem__(self, i):
        return T(self.v[i])

    def detach(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def reshape(self, *_):
        out = self.v
        while out and isinstance(out[0], list):
            out = [x for row in out for x in row]
        return T(out)

    def tolist(self):
        return self.v

    @property
    def shape(self):
        return (len(self.v), len(self.v[0]) if self.v and isinstance(self.v[0], list) else 0)

    def to(self, *_):
        return self


@pytest.fixture
def fake_torch(monkeypatch):
    mod = types.ModuleType("torch")
    mod.float32, mod.uint8, mod.float16 = "f32", "u8", "f16"   # type: ignore[attr-defined]
    mod.tensor = lambda v, dtype=None: T(v)                    # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", mod)
    return mod


def _head(num_q=3, thr=0.01):
    return NS(_num_radar_queries=num_q, _radar_query_score_threshold=thr)


def _hooks(level="standard", head=None):
    h = CaptureHooks(model=None, level=level)
    h.head = head or _head()
    return h


def test_the_radar_head_hook_records_proposals_per_slot_and_the_manifest_block(fake_torch):
    hooks = _hooks()
    dec = NS(objectness=T([[[0.004], [0.8], [0.02], [0.3]]]), center=T([[[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]]]))
    hooks._on_radar_head(None, (), (dec, "idx"))
    raw = dict(hooks._buf)
    assert raw["prop_score"].v == [0.8, 0.3, 0.02]
    assert raw["prop_parked"].v == [False, False, False]
    assert raw["prop_center"].v[0] == [2.0, 0.0, 0.0]
    assert hooks.meta.radar_proposals == {"num_queries": 3, "score_threshold": 0.01, "heatmap_hw": None}
    assert "prop_heatmap" not in raw


def test_the_hook_ignores_a_training_output_and_stores_the_heatmap_only_at_full(fake_torch):
    hooks = _hooks()
    hooks._on_radar_head(None, (), NS(objectness="train"))
    assert hooks._buf == {}
    heat = T([[[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]]])               # [B, 1, X, Y]
    dec = NS(objectness=T([[[0.5], [0.001]]]), center=T([[[1, 0, 0], [2, 0, 0]]]))
    hooks._on_radar_head(None, (), (NS(objectness=heat), (dec, "idx")))
    assert "prop_heatmap" not in hooks._buf                           # standard level: no heatmap
    full = _hooks("full")
    full._on_radar_head(None, (), (NS(objectness=heat), (dec, "idx")))
    assert full._buf["prop_heatmap"].v == [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    assert full.meta.radar_proposals["heatmap_hw"] == [3, 2]
    assert full._buf["prop_parked"].v == [False, True, True]           # 2 peaks, 3 queries: the pad is parked


def test_the_batched_capture_runs_the_hook_once_per_slot(fake_torch):
    hooks = _hooks()
    dec = NS(objectness=T([[[0.5], [0.4]], [[0.003], [0.9]]]), center=T([[[1, 0, 0], [2, 0, 0]], [[3, 0, 0], [4, 0, 0]]]))
    g = hooks._guard(hooks._on_radar_head)
    hooks.set_slots([0, 1])
    hooks.reset_frame()
    g(None, (), (dec, "idx"))
    assert hooks._bufs[0]["prop_score"].v[:2] == [0.5, 0.4]
    assert hooks._bufs[1]["prop_score"].v[:2] == [0.9, 0.003] and hooks._bufs[1]["prop_parked"].v[1] is True


def test_the_hook_records_the_head_detection_range_for_the_ref_check(fake_torch):
    hooks = _hooks(head=NS(_num_radar_queries=1, _radar_query_score_threshold=0.01,
                           _detection_range=NS(as_tuple=lambda: (-1.0, -2.0, -3.0, 4.0, 5.0, 6.0))))
    dec = NS(objectness=T([[[0.5]]]), center=T([[[1, 0, 0]]]))
    hooks._on_radar_head(None, (), (dec, "idx"))
    assert hooks._buf["ref_bounds"] == [-1.0, -2.0, -3.0, 4.0, 5.0, 6.0]


def test_the_hook_prefers_the_fusion_head_rescaler_range(fake_torch):
    # the rescaler clamps with FusionHeadParams.detection_range (fusion_head.py:724-730), which may differ
    fh = NS(_det_range_min=T([-9.0, -8.0, -7.0]), _det_range_max=T([90.0, 8.0, 7.0]))
    hooks = _hooks(head=NS(_num_radar_queries=1, _radar_query_score_threshold=0.01, _fusion_head=fh,
                           _detection_range=NS(as_tuple=lambda: (-1.0, -2.0, -3.0, 4.0, 5.0, 6.0))))
    dec = NS(objectness=T([[[0.5]]]), center=T([[[1, 0, 0]]]))
    hooks._on_radar_head(None, (), (dec, "idx"))
    assert hooks._buf["ref_bounds"] == [-9.0, -8.0, -7.0, 90.0, 8.0, 7.0]


def test_the_proposals_become_tensors_with_a_reference_point_check():
    raw = {"num_slots": 5, "num_memory": 1, "num_radar": 2, "prop_score": [0.5, 0.004],
           "prop_center": [[10.0, 1.0, 0.5], [20.0, 2.0, 0.5]], "prop_parked": [0, 1],
           "ref_point": [[10.0, 1.0, 0.5], [0.0, 0.0, 0.0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]}
    t = convert.build_tensors(raw, "standard")
    assert t["r.prop.score"] == ("f32", [0.5, 0.004]) and t["r.prop.parked"][0] == "u8"
    assert t["r.prop.ref_err"] == ("f32", [0.0, 0.0])
    assert not any(k.startswith("r.prop") for k in convert.build_tensors({k: v for k, v in raw.items()
                                                                         if not k.startswith("prop")}, "standard"))
    assert not any(k.startswith("r.prop") for k in convert.build_tensors(raw, "minimal"))
    high = {**raw, "prop_center": [[10.0, 1.0, 9.0], [20.0, 2.0, 0.5]],      # a peak above the range, the model clamps it
            "ref_point": [[10.0, 1.0, 3.0], [0.0, 0.0, 0.0], [1, 1, 1], [2, 2, 2], [3, 3, 3]]}
    assert convert.build_tensors(high, "standard")["r.prop.ref_err"][1][0] == pytest.approx(6.0)   # no range: flagged
    ok = convert.build_tensors({**high, "ref_bounds": [-9.0, -9.0, -5.0, 90.0, 9.0, 3.0]}, "standard")
    assert ok["r.prop.ref_err"] == ("f32", [0.0, 0.0])
    full = convert.build_tensors({**raw, "prop_heatmap": [[0.1, 0.2]]}, "full")
    assert full["r.prop.heatmap"] == ("f16", [[0.1, 0.2]])
