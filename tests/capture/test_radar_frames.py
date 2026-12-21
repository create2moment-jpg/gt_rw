"""The radar scans-per-sensor knob of a capture (radar_frames.py, decision 0008): fake module trees, no torch, no reference."""
from __future__ import annotations

import json
from typing import Any

import pytest
from gtdebug_capture import parallel_plan as PP
from gtdebug_capture import radar_frames as RF


class FakeWindow:
    min, max = -0.6, 0.0


class FakeVox:
    def __init__(self, k=6, *, with_attr=True) -> None:
        if with_attr:
            self._accumulation_num_frames = k
        self._latency_seconds_lut = {0: 0.0, 5: -0.08, 7: -0.01}
        self._accumulation_window = FakeWindow()
        self.hooks: list = []

    def register_forward_pre_hook(self, fn):
        self.hooks.append(fn)
        outer = self

        class Handle:
            def remove(self) -> None:
                outer.hooks.remove(fn)
        return Handle()

    def call(self) -> None:
        for fn in list(self.hooks):
            fn(self, ())


class FakeOther:
    pass


class FakeModel:
    def __init__(self, *mods) -> None:
        self.mods = list(mods)

    def named_modules(self):
        yield "", self
        for i, m in enumerate(self.mods):
            yield f"enc.{i}", m


@pytest.fixture(autouse=True)
def fake_class(monkeypatch):
    monkeypatch.setattr(RF, "voxelizer_class", lambda: FakeVox)


def test_find_returns_only_voxelizer_instances_with_their_names():
    a, b = FakeVox(), FakeVox()
    assert [n for n, _ in RF.find(FakeModel(FakeOther(), a, b))] == ["enc.1", "enc.2"]


def test_apply_sets_every_instance_and_records_what_ran():
    a, b = FakeVox(), FakeVox()
    rec = RF.apply(FakeModel(a, b), 3)
    assert (a._accumulation_num_frames, b._accumulation_num_frames) == (3, 3)
    assert rec["voxelizer_frames_per_sensor"] == 3 and rec["requested"] == 3 and rec["model_default"] == 6
    assert rec["overridden"] is True and rec["instances"] == ["enc.0", "enc.1"]
    assert rec["latency_s"] == {"0": 0.0, "5": -0.08, "7": -0.01} and rec["window_s"] == [-0.6, 0.0]
    assert rec["status"] == RF.STATUS_OVERRIDDEN
    json.dumps(rec)                                                      # the manifest takes it as is


def test_apply_without_knob_only_reads_the_model_default():
    a = FakeVox()
    rec = RF.apply(FakeModel(a), None)
    assert a._accumulation_num_frames == 6
    assert (rec["voxelizer_frames_per_sensor"], rec["requested"], rec["overridden"], rec["status"]) == (6, None, False, RF.STATUS_DEFAULT)


def test_knob_equal_to_the_model_default_is_not_an_override():
    rec = RF.apply(FakeModel(FakeVox()), 6)
    assert rec["requested"] == 6 and rec["overridden"] is False


def test_no_instance_is_fatal_with_a_knob_and_a_record_without():
    with pytest.raises(RF.RadarFramesError, match="no radar voxelizer"):
        RF.apply(FakeModel(FakeOther()), 4)
    rec = RF.apply(FakeModel(FakeOther()), None)
    assert rec["voxelizer_frames_per_sensor"] is None and rec["status"] == RF.STATUS_NOT_FOUND and rec["instances"] == []


def test_import_error_is_fatal_only_when_the_knob_is_set(monkeypatch):
    def boom():
        raise ImportError("no xtorch_usecases")
    monkeypatch.setattr(RF, "voxelizer_class", boom)
    with pytest.raises(RF.RadarFramesError, match="cannot be imported"):
        RF.apply(FakeModel(), 4)
    assert RF.apply(FakeModel(), None)["status"] == RF.STATUS_NOT_FOUND


@pytest.mark.parametrize("bad", [None, "6", 6.0, True])
def test_attribute_missing_or_not_an_int_is_fatal(bad):
    v = FakeVox(with_attr=False)
    if bad is not None:
        v._accumulation_num_frames = bad
    with pytest.raises(RF.RadarFramesError, match="expected an int"):
        RF.apply(FakeModel(v), 4)
    assert not hasattr(FakeVox(with_attr=False), "_accumulation_num_frames")


def test_instances_that_disagree_are_fatal_and_nothing_is_changed():
    a, b = FakeVox(6), FakeVox(8)
    with pytest.raises(RF.RadarFramesError, match="disagree"):
        RF.apply(FakeModel(a, b), 4)
    assert (a._accumulation_num_frames, b._accumulation_num_frames) == (6, 8)


@pytest.mark.parametrize("bad", [0, 13, -1, 2.5, "3", True])
def test_check_k_refuses_values_outside_1_to_12(bad):
    with pytest.raises(RF.RadarFramesError):
        RF.check_k(bad)
    with pytest.raises(RF.RadarFramesError):
        RF.apply(FakeModel(FakeVox()), bad)


def test_argparse_range_and_the_real_parser():
    import argparse

    from gtdebug_capture.run_capture import parse_args
    assert [RF.argparse_k(str(n)) for n in (1, 6, 12)] == [1, 6, 12]
    for bad in ("0", "13", "x", "2.5", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            RF.argparse_k(bad)
    assert parse_args(["--random_weights"]).radar_frames_per_sensor is None
    assert parse_args(["--random_weights", "--radar-frames-per-sensor", "9"]).radar_frames_per_sensor == 9
    with pytest.raises(SystemExit):
        parse_args(["--random_weights", "--radar-frames-per-sensor", "13"])


def test_run_check_counts_calls_and_fails_a_knob_run_without_any():
    a = FakeVox()
    inst = RF.find(FakeModel(a))
    check = RF.install_run_check(inst)
    with pytest.raises(RF.RadarFramesError, match="never called"):
        check.assert_ran(True)
    check.assert_ran(False)                                              # no radar data in the batch: nothing to prove
    a.call()
    a.call()
    check.assert_ran(True)
    assert check.calls == 2
    check.close()
    assert a.hooks == []
    a.call()
    assert check.calls == 2


def test_prevoxelized_radar_input_is_refused_with_a_knob():
    RF.refuse_prevoxelized(True, [])
    RF.refuse_prevoxelized(False, ["radar"])
    with pytest.raises(RF.RadarFramesError, match="already voxelized"):
        RF.refuse_prevoxelized(True, ["radar"])


def test_what_if_note_only_for_a_run_with_another_k():
    man = {"source": {"radar_accumulation": {"voxelizer_frames_per_sensor": 3, "model_default": 6}}}
    note = RF.what_if_note(man)
    assert note is not None and "k=3" in note and "k=6" in note
    assert RF.what_if_note({"source": {"radar_accumulation": {"voxelizer_frames_per_sensor": 6, "model_default": 6}}}) is None
    assert RF.what_if_note({"source": {}}) is None and RF.what_if_note(None) is None


def test_meta_problem_names_the_disagreement():
    rec = lambda k: {"voxelizer_frames_per_sensor": k}  # noqa: E731
    assert RF.meta_problem([rec(6), rec(6)]) is None
    assert RF.meta_problem([]) is None
    why = RF.meta_problem([rec(6), rec(3)])
    assert why is not None and "3" in why and "6" in why


def _part(root, run, shard, rec):
    d = root / run
    (d / "frames" / "s").mkdir(parents=True)
    (d / "tensors" / "s").mkdir(parents=True)
    (d / "_env").mkdir()
    (d / "progress.json").write_text(json.dumps({"state": "finished"}))
    src = {"kind": "capture", "shard": shard, "notes": ""}
    if rec is not None:
        src["radar_accumulation"] = rec
    (d / "manifest.json").write_text(json.dumps({"schema": "gtdebug.artifact", "run_id": run, "model": {"classes": ["a"], "notes": []},
                                                 "source": src, "sequences": []}), encoding="utf-8")
    return d


def test_merge_keeps_the_record_and_refuses_parts_that_disagree(tmp_path):
    rec = RF.record(3, 6, 3, ["enc.0"])
    ok = PP.merge_parts([_part(tmp_path, "a0", "0/2", rec), _part(tmp_path, "a1", "1/2", rec)], tmp_path / "a", "a")
    assert ok["parts"] == 2
    assert json.loads((tmp_path / "a" / "manifest.json").read_text())["source"]["radar_accumulation"] == rec
    p0, p1 = _part(tmp_path, "b0", "0/2", rec), _part(tmp_path, "b1", "1/2", RF.record(6, 6, None, ["enc.0"]))
    with pytest.raises(ValueError, match="radar scans per sensor differ"):
        PP.merge_parts([p0, p1], tmp_path / "b", "b")
    assert not (tmp_path / "b").exists()                                 # refused before anything was written
    assert p0.exists() and p1.exists()


def test_merge_of_parts_without_a_record_still_works(tmp_path):
    res = PP.merge_parts([_part(tmp_path, "c0", "0/2", None), _part(tmp_path, "c1", "1/2", None)], tmp_path / "c", "c")
    assert res["parts"] == 2


def test_capture_wiring_records_the_setting_in_the_manifest_source_and_the_head_inputs_meta():
    """Static guard: the record reaches both places and the knob is applied once, on the built model, before the frame loop."""
    import inspect

    from gtdebug_capture import run_capture
    src = inspect.getsource(run_capture)
    assert src.count('"radar_accumulation": dict(radar_acc)') == 2          # manifest source + head-inputs meta
    assert src.count("RadarFrames(knob)") == 1 and src.count("RF.install_run_check(") == 1
    assert src.index("RadarFrames(knob)") < src.index("RF.install_run_check(") < src.index("module.predict_step(batch, batch_idx)")
    assert "--radar-frames-per-sensor needs the model" in src               # refused with --no-model


def test_apply_without_knob_never_raises_on_an_unreadable_model():
    rec = RF.apply(FakeModel(FakeVox(with_attr=False)), None)
    assert rec["voxelizer_frames_per_sensor"] is None and rec["status"].startswith("unreadable: ") and rec["overridden"] is False
    rec = RF.apply(FakeModel(FakeVox(6), FakeVox(8)), None)
    assert rec["voxelizer_frames_per_sensor"] is None and "disagree" in rec["status"]
    json.dumps(rec)


def test_knob_equal_to_the_default_is_labelled_as_such():
    assert RF.apply(FakeModel(FakeVox()), 6)["status"] == RF.STATUS_SET_TO_DEFAULT


def test_radar_batch_state_sees_any_radar_input_id(monkeypatch):
    import sys
    import types
    from enum import Enum

    class Vc:
        DATA = "data"

    class Vox:
        pass
    Vox.__name__ = "VoxelizedPointCloud"
    mod: Any = types.ModuleType("xcontract.data.definitions.usage")
    mod.ValueKey = Vc
    for name in ("xcontract", "xcontract.data", "xcontract.data.definitions"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "xcontract.data.definitions.usage", mod)

    class Id(Enum):
        RADAR = "radar_pointcloud"
        RADAR_DRO = "radar_batch"
        LIDAR = "lidar"
    assert RF.radar_batch_state({Id.LIDAR: {"data": 1}}) == (False, False)
    assert RF.radar_batch_state({Id.RADAR_DRO: {"data": object()}}) == (True, False)
    assert RF.radar_batch_state({Id.RADAR: {"data": Vox()}}) == (True, True)
