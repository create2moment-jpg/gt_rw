"""Batched capture (run_capture --batch B, owner request 2026-12-06: "use the batch inside the model"): one sequence
per batch slot, filters per slot, hooks captured per slot, and the options that need one frame per forward."""
from __future__ import annotations

import argparse

import pytest
from gtdebug_capture import run_capture as rc
from gtdebug_capture.hooks import CaptureHooks


def _state():
    return rc.new_slot_state()


def _args(**kw):
    return argparse.Namespace(**{"max_frames": None, "max_total_frames": None, **kw})


def test_every_slot_is_kept_in_order():
    st, a = _state(), _args()
    assert rc.select_slots(st, ["A", "B"], [0, 0], [True, True], a, None, None) == [(0, "A", 0), (1, "B", 0)]
    assert rc.select_slots(st, ["A", "B"], [1, 1], [True, True], a, None, None) == [(0, "A", 1), (1, "B", 1)]
    assert st["per_seq"] == {"A": 2, "B": 2} and st["total"] == 4


def test_max_frames_per_sequence_and_a_refilled_slot():
    st, a = _state(), _args(max_frames=2)
    rc.select_slots(st, ["A", "B"], [0, 0], [True, True], a, None, None)
    rc.select_slots(st, ["A", "B"], [1, 1], [True, True], a, None, None)
    assert {"A", "B"} <= st["done"]   # both reached --max_frames
    assert rc.select_slots(st, ["A", "B"], [2, 2], [True, True], a, None, None) == []   # past max_frames
    # slot 1 moves on to C (B ended), slot 0 is still in A's long tail
    assert rc.select_slots(st, ["A", "C"], [3, 0], [True, True], a, None, None) == [(1, "C", 0)]


def test_count_of_sequences_and_stop():
    st, a = _state(), _args(max_frames=1)
    assert rc.select_slots(st, ["A", "B"], [0, 0], [True, True], a, None, 1) == [(0, "A", 0)]   # B is the 2nd
    assert rc.slots_finished(st, a, None, 1)   # A has its frame: nothing more to keep


def test_named_sequences_and_dummies():
    st, a = _state(), _args()
    keep = {"B"}
    assert rc.select_slots(st, ["A", "B"], [0, 0], [True, True], a, keep, None) == [(1, "B", 0)]
    assert not rc.slots_finished(st, a, keep, None)
    # the loader pads the last batches with dummy frames: B's slot ended. Without --max_frames (EVAL_FRAMES=-1) a selected
    # recording is over once it was read and no slot holds it any more (a late piece of B is not expected, as for the idle
    # stop): the run ends instead of reading the rest of the split. Frame shuffling keeps reading (no_limit_stop False).
    assert rc.select_slots(st, ["A", "B"], [1, 9], [True, False], a, keep, None) == []
    assert rc.slots_finished(st, a, keep, None)
    a.no_limit_stop = False
    assert not rc.slots_finished(st, a, keep, None)


def test_total_frame_cap():
    st, a = _state(), _args(max_total_frames=3)
    assert len(rc.select_slots(st, ["A", "B"], [0, 0], [True, True], a, None, None)) == 2
    assert len(rc.select_slots(st, ["A", "B"], [1, 1], [True, True], a, None, None)) == 1
    assert rc.slots_finished(st, a, None, None)


def test_two_pieces_of_one_recording_at_once():
    """The loader cuts a recording at frame gaps; two pieces can run in two slots at the same time (review of
    669d57a). The second piece is its own bundle sequence; the recording is not finished because a slot moved on."""
    st, a = _state(), _args(max_frames=3)
    assert rc.select_slots(st, ["R", "R"], [0, 50], [True, True], a, {"R"}, None) == [(0, "R", 0), (1, "R (part 2)", 50)]
    assert rc.select_slots(st, ["R", "S"], [1, 0], [True, True], a, {"R"}, None) == [(0, "R", 1)]   # piece 2 ended
    assert "R" not in st["done"] and not rc.slots_finished(st, a, {"R"}, None)
    assert rc.select_slots(st, ["R", "S"], [2, 1], [True, True], a, {"R"}, None) == [(0, "R", 2)]
    assert rc.slots_finished(st, a, {"R"}, None)   # R's own sequence has its 3 frames
    assert rc.recording_of("R (part 2)") == "R" and rc.recording_of("R") == "R"


def test_a_later_piece_continues_the_recording_when_alone():
    st, a = _state(), _args()
    rc.select_slots(st, ["R"], [0], [True], a, None, None)
    rc.select_slots(st, ["S"], [0], [True], a, None, None)
    assert rc.select_slots(st, ["R"], [7], [True], a, None, None) == [(0, "R", 7)]   # after the gap, same sequence
    assert rc.select_slots(st, ["S"], [0], [True], a, None, None) == [(0, "S (part 2)", 0)]   # below what S wrote


def test_a_slot_going_back_is_an_error():
    st, a = _state(), _args()
    rc.select_slots(st, ["A"], [5], [True], a, None, None)
    with pytest.raises(rc.SlotOrderError):
        rc.select_slots(st, ["A"], [4], [True], a, None, None)


def test_options_that_need_one_frame_per_forward():
    ok = rc.parse_args(["--checkpoint", "x.ckpt", "--level", "detailed", "--batch", "8"])
    assert ok.batch == 8 and rc.batch_blockers(ok) == []
    assert rc.parse_args(["--checkpoint", "x.ckpt"]).batch == 1
    assert any("explain" in w for w in rc.batch_blockers(rc.parse_args(["--checkpoint", "x", "--level", "explain"])))
    assert any("head-inputs" in w for w in rc.batch_blockers(
        rc.parse_args(["--checkpoint", "x", "--save-head-inputs"])))
    assert any("no-model" in w for w in rc.batch_blockers(rc.parse_args(["--no-model"])))
    # the reference evaluator is fed the whole forward batch: with several slots it would score frames that are not kept
    assert any("reference-metrics" in w for w in rc.batch_blockers(
        rc.parse_args(["--checkpoint", "x", "--reference-metrics"])))
    with pytest.raises(SystemExit):
        rc.main(["--checkpoint", "x", "--batch", "4", "--reference-metrics"])


def test_hooks_capture_each_slot_into_its_own_frame():
    hooks = CaptureHooks(model=None, level="standard")

    def body(value):
        hooks._buf["slot"] = hooks.b
        hooks._buf["v"] = value[hooks.b]

    guarded = hooks._guard(body)
    hooks.set_slots([0, 2])
    hooks.reset_frame()
    guarded([10, 11, 12])
    assert hooks.pop_frame(2) == {"slot": 2, "v": 12}
    assert hooks.pop_frame(0) == {"slot": 0, "v": 10}
    with pytest.raises(ValueError):
        hooks.pop_frame()
    hooks.set_slots(None)   # batch 1: element self.b as before
    hooks.reset_frame()
    guarded([7])
    assert hooks.pop_frame() == {"slot": 0, "v": 7}


def _bundle(root, name, score):
    import json

    d = root / name
    (d / "frames" / "s1").mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"sequences": [{"id": "s1", "name": "rec_a", "frames": [{"index": 0}]}]}))
    det = [{"query": 3, "cls": 1, "score": score, "center": [1.0, 2.0, 0.0]}]
    (d / "frames" / "s1" / "000000.json").write_text(json.dumps({"detections": det}))
    return d


def test_compare_bundles_same_and_different(tmp_path):
    from gtdebug_capture import compare_bundles as cb

    a, b, c = _bundle(tmp_path, "a", 0.9), _bundle(tmp_path, "b", 0.9004), _bundle(tmp_path, "c", 0.7)
    assert cb.compare(a, b)["same"]
    r = cb.compare(a, c)
    assert not r["same"] and r["frames_differ"] == 1 and abs(r["max_score_diff"] - 0.2) < 1e-9
    assert "DIFFERENT" in cb.summary(r)
    assert cb.main([str(a), str(b)]) == 0 and cb.main([str(a), str(c)]) == 1
