"""Surround cameras (``--surround-cameras``, gtdebug_capture/surround.py): off by default and invisible when off; the model
input is the batch it is without the option (TV entries leave the batch before the forward and come back for the camera
export only); tv_* views are written; no TV stream gives a clear warning; the config seam (``apply``) against a fake
reference. The real reference loader (``get_input_loader_configs``) is checked on the target (roadmap/BACKLOG.md)."""
from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import pytest
from bundle_reader import read_frame, read_json
from gtdebug_capture import cameras as cm
from gtdebug_capture import run_capture as rc
from gtdebug_capture import sensor_export as se
from gtdebug_capture import surround as sv
from test_cameras import GT, InputDataId, fake_batch

TV = ["tv_front", "tv_left", "tv_right", "tv_rear"]


def ids(views):
    return [v.id for v in views]


def loaded_batch():
    """What the loader yields with the surround option: the TV entry sits under the PRIVATE batch key."""
    b: dict[Any, Any] = dict(fake_batch(with_tv=True))
    b[sv.TV_BATCH_KEY] = b.pop(InputDataId.CAMERA_TV)
    return b


def fake_converter(batch, known=(InputDataId.CAMERA_FC1, InputDataId.CAMERA_FC1_TRIFOCAL_CNN_WIDE,
                                 InputDataId.CAMERA_FC1_TRIFOCAL_CNN_FAR, InputDataId.CAMERA_TV)):
    """Stands in for ada_data_to_sparse_detection_converter: camera models / GT camera fields / visibility mask are built
    for every id of CameraOrder.camera_ordered_ids (TV included) that is IN the batch (data_converter.py:119)."""
    cams = [k for k in known if k in batch]
    return {"camera_models": [k.value for k in cams], "gt_cameras": len(cams), "camera_visibility_mask": [True] * len(cams)}


# ---------------------------------------------------------------------------------------------------------------
# off by default
# ---------------------------------------------------------------------------------------------------------------

def test_off_by_default_and_no_blocker_difference():
    off = rc.parse_args([])
    on = rc.parse_args(["--surround-cameras"])
    assert off.surround_cameras is False and on.surround_cameras is True
    assert not sv.enabled(off) and sv.enabled(on)
    assert rc.parse_args(["--surround_cameras"]).surround_cameras is True
    # the option runs in one process with any batch size: it adds no batch blocker (the TV entries are taken out per batch)
    assert rc.batch_blockers(on) == rc.batch_blockers(off) == []
    assert not hasattr(off, "surround_stats")   # nothing is created when off


def test_summary_line_only_changes_with_the_option():
    def args(**kw):
        a = argparse.Namespace(**kw)
        a.run_diag = (lambda: {"read": 3, "kept": 3, "not_selected": 0, "padded": 0, "beyond": 0}, rc.Diag(), lambda: "")
        return a
    base = rc.end_text(args())
    assert "surround" not in base
    st = sv.SurroundStats()
    st.observe(TV)
    st.observe([])
    assert rc.end_text(args(surround_stats=st)) == base + " | " + st.text()
    assert "TV images in 1 of 2 frames (all 4 views in 1)" in st.text()


def test_check_args_and_camera_options():
    ok = rc.parse_args(["--surround-cameras"])
    sv.check_args(ok, scene=False)
    sv.check_args(rc.parse_args([]), scene=True)   # off: nothing is checked
    with pytest.raises(sv.SurroundError, match="Loomy dataset"):
        sv.check_args(ok, scene=True)
    with pytest.raises(sv.SurroundError, match="--no-images"):
        sv.check_args(rc.parse_args(["--surround-cameras", "--no-images"]), scene=False)
    off_opts = cm.CameraOptions(enabled=False)
    assert sv.camera_options(ok, off_opts).enabled is True            # level minimal: images forced on
    assert sv.camera_options(rc.parse_args([]), off_opts) is off_opts  # option off: untouched


# ---------------------------------------------------------------------------------------------------------------
# the batch seam: what the model receives
# ---------------------------------------------------------------------------------------------------------------

def same(a, b):
    """Deep equality of fake batch values (nested lists / tuples / dicts / numpy arrays)."""
    try:
        import numpy as np
    except ImportError:   # pragma: no cover
        np = None
    if np is not None and (isinstance(a, np.ndarray) or isinstance(b, np.ndarray)):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype \
            and bool((a == b).all())
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def test_forward_inputs_are_identical_with_and_without_the_option():
    without = fake_batch(with_tv=False)           # what a run without the option feeds the model
    loaded = fake_batch(with_tv=True)             # what the loader yields with the TV streams re-added
    loaded = loaded_batch()
    assert any(sv.is_tv_key(k) for k in loaded) and not any(sv.is_tv_key(k) for k in without)
    held = sv.split_tv(loaded)
    assert list(held) == [sv.TV_BATCH_KEY]
    assert list(loaded) == list(without)          # same keys, same order
    assert same(loaded, without)                  # same values (shapes, dtypes, contents)


def test_the_task_entry_the_converter_makes_is_identical_with_and_without_the_option():
    """P1-1: the converter (run in the collate, BEFORE split_tv) must not see the TV images: its output (camera models,
    camera GT, visibility mask) is the one of a run without the option, so explain matching / the loss are unaffected."""
    assert fake_converter(loaded_batch()) == fake_converter(fake_batch(with_tv=False))
    assert fake_converter(fake_batch(with_tv=True))["gt_cameras"] == 4     # with the reference key it WOULD leak (the bug)
    assert fake_converter(loaded_batch())["camera_models"] == fake_converter(fake_batch(with_tv=False))["camera_models"]


def test_the_private_key_is_named_tv_front_left_right_rear_by_the_camera_export():
    batch = loaded_batch()
    held = sv.split_tv(batch)
    views = cm.CameraExporter(cm.CameraOptions(fmt="png"), lambda _n: None).extract(sv.merge_tv(batch, held))
    assert ids(views)[-4:] == TV and views[-1].input_id == sv.TV_BATCH_KEY
    assert cm.view_id(sv.TV_BATCH_KEY, 2, 4) == "tv_right"


def test_a_config_tv_model_input_is_never_taken_out_of_the_batch():
    """A ground-truth config loads InputDataId.CAMERA_TV itself (a model input): split_tv must leave it."""
    b = fake_batch(with_tv=True)
    assert sv.split_tv(b) == {} and InputDataId.CAMERA_TV in b


def test_forward_inputs_identical_for_numpy_tensors():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    fc1 = rng.integers(0, 255, (1, 1, 3, 8, 8), dtype=np.uint8)
    radar = rng.standard_normal((1, 40, 7)).astype(np.float32)
    tv = rng.integers(0, 255, (1, 4, 3, 16, 16), dtype=np.uint8)
    without = {InputDataId.CAMERA_FC1: fc1.copy(), InputDataId.RADAR: radar.copy()}
    loaded = {InputDataId.CAMERA_FC1: fc1, sv.TV_BATCH_KEY: tv, InputDataId.RADAR: radar}
    held = sv.split_tv(loaded)
    assert same(loaded, without)
    assert held[sv.TV_BATCH_KEY] is tv      # nothing copied, nothing converted: the host tensor is kept as is
    assert loaded[InputDataId.CAMERA_FC1].shape == (1, 1, 3, 8, 8) and loaded[InputDataId.RADAR].dtype == np.float32


def test_only_the_private_string_key_is_held():
    b = {sv.TV_BATCH_KEY: 1, "camera_tv": 2, "camera_fc1": 3}
    assert list(sv.split_tv(b).values()) == [1]
    assert list(b) == ["camera_tv", "camera_fc1"]


def test_without_tv_in_the_batch_nothing_is_held_and_merge_is_identity():
    b = fake_batch(with_tv=False)
    held = sv.split_tv(b)
    assert held == {}
    assert sv.merge_tv(b, held) is b


def test_merge_gives_the_camera_export_the_tv_views_only():
    batch = loaded_batch()
    held = sv.split_tv(batch)
    forward_views = cm.CameraExporter(cm.CameraOptions(fmt="png"), lambda _n: None).extract(batch)
    assert sv.tv_view_ids(ids(forward_views)) == []                       # the forward batch has no TV views
    merged = sv.merge_tv(batch, held)
    assert merged is not batch and sv.TV_BATCH_KEY not in batch     # the forward batch is not touched
    views = cm.CameraExporter(cm.CameraOptions(fmt="png"), lambda _n: None).extract(merged)
    assert ids(views) == ["fc1", "fc1_trifocal_cnn_wide", "fc1_trifocal_cnn_far", *TV]
    assert views[3].camera["model"] == "deformed_cylinder"


def test_a_batch_that_cannot_be_changed_is_refused():
    with pytest.raises(sv.SurroundError, match="mutable mapping"):
        sv.split_tv(types.MappingProxyType({"camera_tv": 1}))


# ---------------------------------------------------------------------------------------------------------------
# bundle: tv_* views written through the real seam
# ---------------------------------------------------------------------------------------------------------------

def test_tv_views_are_written_to_the_bundle():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "sv_run"
        w = se.sensor_writer(d, run_id="sv_run", source={"kind": "sensor_export", "config_name": "cfg"})
        exp = cm.CameraExporter(cm.CameraOptions(fmt="png"), w.add_note)
        sink = cm.image_sink(w, exp)
        stats = sv.SurroundStats()
        w.begin_sequence("seq_a")
        for i in range(2):
            batch = loaded_batch()
            held = sv.split_tv(batch)                                   # forward would run here
            views = exp.extract(sv.merge_tv(batch, held))
            assert stats.observe(ids(views)) is None
            cams, pending, checks = exp.frame(views, GT, None)
            se.write_sensor_frame(w, "seq_a", i, 1000 * (i + 1), GT, None, {}, {
                "cameras": cams, cm.PENDING_KEY: pending, "capture_checks": {"cameras": checks}}, sink=sink)
        vs = list(exp.views.values())
        m = se.placeholder_model(["car"], None, "cfg", cm.sensor_specs(vs))
        m["cameras"] = cm.manifest_cameras(vs)
        m["camera_export"] = exp.manifest()
        w.update_model(**m)
        w.add_note(stats.text())
        w.finalize()
        fr = read_frame(d, "seq_a", 0)
        by_id = {c["id"]: c for c in fr["cameras"]}
        assert all(t in by_id and (d / by_id[t]["image"]).exists() for t in TV)
        assert by_id["tv_front"]["model"] == "deformed_cylinder" and by_id["tv_front"]["intrinsics"]["cut_angle"] == 0.25
        man = read_json(d / "manifest.json")
        assert {c["id"] for c in man["model"]["cameras"]} >= set(TV)
        assert "surround: TV images in 2 of 2 frames (all 4 views in 2)" in man["source"]["notes"]


def test_cameras_are_unchanged_when_the_option_is_off():
    """Off: the loader has no TV, the seam is not called, the bytes of the camera export are those of today."""
    a = cm.CameraExporter(cm.CameraOptions(fmt="png"), lambda _n: None).extract(fake_batch(with_tv=False))
    assert not sv.tv_view_ids(ids(a))
    assert [v.data for v in a] == [v.data for v in cm.CameraExporter(cm.CameraOptions(fmt="png"), lambda _n: None)
                                   .extract(fake_batch(with_tv=False))]


# ---------------------------------------------------------------------------------------------------------------
# no TV streams in the data
# ---------------------------------------------------------------------------------------------------------------

def test_no_tv_images_gives_one_loud_warning_after_five_frames():
    st = sv.SurroundStats()
    warns = [st.observe(["fc1"]) for _ in range(8)]
    assert [i for i, w in enumerate(warns) if w] == [sv.WARN_AFTER_FRAMES - 1]       # once
    warning = warns[sv.WARN_AFTER_FRAMES - 1]
    assert warning is not None and "no TV streams" in warning
    assert "NO TV image in any of 8 frames" in st.text()
    assert sv.SurroundStats().text() == "surround: no frame was read"


def test_tv_in_some_frames_does_not_warn():
    st = sv.SurroundStats()
    assert [st.observe(["fc1"]) for _ in range(4)] == [None] * 4
    assert st.observe(["fc1", "tv_front", "tv_left"]) is None
    assert [st.observe(["fc1"]) for _ in range(10)] == [None] * 10
    assert "TV images in 1 of 15 frames (all 4 views in 0)" in st.text()


# ---------------------------------------------------------------------------------------------------------------
# config seam against a fake reference
# ---------------------------------------------------------------------------------------------------------------

class FakeId:
    def __init__(self, name):
        self.name = name
        self.value = name.lower()

    def __repr__(self):
        return self.name


class FakeInputDataId:
    CAMERA_FC1 = FakeId("CAMERA_FC1")
    CAMERA_TV = FakeId("CAMERA_TV")
    CAMERA_TV_REDUCED_RES = FakeId("CAMERA_TV_REDUCED_RES")
    RADAR = FakeId("RADAR")
    RECORDING_META = FakeId("RECORDING_META")
    FAR = FakeId("CAMERA_FC1_TRIFOCAL_CNN_FAR")


@dataclasses.dataclass
class Dl:
    ignore_loading_errors_threshold_num: int = 5


@dataclasses.dataclass
class Loader:
    batch_key: Any
    data_loader_config: Dl = dataclasses.field(default_factory=Dl)


class Task:
    def __init__(self, required=None):
        self.required_input_data_ids = required


class Collection:
    def __init__(self, tasks):
        self.enabled_task_to_config = tasks


class Ldc:
    def __init__(self, keys, task_streams=None):
        self.input_stream_configs = [Loader(k) for k in keys]
        self.task_stream_configs = task_streams if task_streams is not None else {"sparse_detection": []}


class Cfg:
    def __init__(self, keys, tasks, task_streams=None):
        self.loomy_data_config = Ldc(keys, task_streams)
        self._tasks = tasks

    def multi_task_collection(self):
        return Collection(self._tasks)


class FakeInputsModule(types.ModuleType):
    InputDataId: Any = FakeInputDataId
    CAMERA_FC1_TRIFOCAL_INPUT_IDS: tuple = (FakeInputDataId.FAR,)


class FakeLoaderModule(types.ModuleType):
    get_input_loader_configs: Any = None


@pytest.fixture
def fake_reference(monkeypatch):
    calls = []
    inputs = FakeInputsModule("xcontract.data.definitions.inputs")
    cfgmod = FakeLoaderModule("xtorch_common.datasets.loomy.config.input")

    def get_input_loader_configs(enabled_modalities, *, include_recording_metadata=True, **kw):
        calls.append((list(enabled_modalities), include_recording_metadata))
        return [Loader(FakeInputDataId.CAMERA_TV)] if enabled_modalities else []
    cfgmod.get_input_loader_configs = get_input_loader_configs
    for name in ("xcontract", "xcontract.data", "xcontract.data.definitions", "xtorch_common", "xtorch_common.datasets",
                 "xtorch_common.datasets.loomy", "xtorch_common.datasets.loomy.config"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "xcontract.data.definitions.inputs", inputs)
    monkeypatch.setitem(sys.modules, "xtorch_common.datasets.loomy.config.input", cfgmod)
    return calls


def test_apply_readds_the_tv_loader_and_makes_it_optional(fake_reference):
    D = FakeInputDataId
    keys = [D.CAMERA_FC1, D.RADAR, D.RECORDING_META]
    task = Task()
    cfg = Cfg(keys, {"sparse_detection": task})
    notes = sv.apply(cfg)
    assert [c.batch_key for c in cfg.loomy_data_config.input_stream_configs] == [*keys, sv.TV_BATCH_KEY]   # private key
    tv = cfg.loomy_data_config.input_stream_configs[-1]
    assert tv.data_loader_config.ignore_loading_errors_threshold_num == sv.TV_LOADING_ERRORS_THRESHOLD   # P1-2
    required = task.required_input_data_ids
    assert required == keys and sv.TV_BATCH_KEY not in (required or [])   # TV optional
    assert fake_reference == [([D.CAMERA_TV], False)]                                          # the reference's builder
    assert any("OPTIONAL" in n and "sparse_detection" in n for n in notes)


def test_apply_only_freezes_tasks_that_have_task_stream_configs(fake_reference):
    """P2-4: a required list on a task without task stream configs makes the data module raise ValueError."""
    D = FakeInputDataId
    with_streams, without = Task(), Task()
    cfg = Cfg([D.CAMERA_FC1, D.RADAR], {"sparse_detection": with_streams, "other": without},
              task_streams={"sparse_detection": []})
    sv.apply(cfg)
    assert with_streams.required_input_data_ids == [D.CAMERA_FC1, D.RADAR]
    assert without.required_input_data_ids is None


def test_label_loss_is_counted_and_warned_once():
    st = sv.SurroundStats()
    assert st.observe_label(False) is None            # no GT dataset: never labelled, not flagged
    assert st.observe_label(True) is None
    w = st.observe_label(False)
    assert w is not None and "no label entry" in w
    assert st.observe_label(False) is None and st.label_missing == 2     # once
    st.observe(["tv_front"])
    assert "2 frame(s) WITHOUT a label entry" in st.text()
    clean = sv.SurroundStats()
    clean.observe(["tv_front"])
    clean.observe_label(True)
    assert "label" not in clean.text()


def test_apply_uses_the_reduced_resolution_loader_for_trifocal(fake_reference):
    D = FakeInputDataId
    cfg = Cfg([D.CAMERA_FC1, D.FAR, D.RADAR], {"sparse_detection": Task()})
    notes = sv.apply(cfg)
    assert fake_reference == [([D.CAMERA_TV_REDUCED_RES], False)]
    assert "1152" in notes[0]


def test_apply_keeps_an_explicit_required_list(fake_reference):
    D = FakeInputDataId
    task = Task([D.CAMERA_FC1])
    sv.apply(Cfg([D.CAMERA_FC1, D.RADAR], {"sparse_detection": task}))
    assert task.required_input_data_ids == [D.CAMERA_FC1]


def test_apply_is_a_noop_when_the_config_already_has_tv(fake_reference):
    D = FakeInputDataId
    task = Task()
    cfg = Cfg([D.CAMERA_FC1, D.CAMERA_TV], {"sparse_detection": task})
    notes = sv.apply(cfg)
    assert len(cfg.loomy_data_config.input_stream_configs) == 2 and task.required_input_data_ids is None
    assert fake_reference == [] and "already loads the TV cameras" in notes[0]


def test_apply_errors_are_one_clear_line(fake_reference, monkeypatch):
    class NoLoomy:
        loomy_data_config = None
    with pytest.raises(sv.SurroundError, match="no loomy_data_config"):
        sv.apply(NoLoomy())
    monkeypatch.setattr(sys.modules["xtorch_common.datasets.loomy.config.input"], "get_input_loader_configs",
                        lambda *a, **k: [])
    with pytest.raises(sv.SurroundError, match="returned no stream config"):
        sv.apply(Cfg([FakeInputDataId.CAMERA_FC1], {}))


def test_the_reference_is_only_imported_inside_apply():
    """Option off: surround.py (imported by run_capture) must not pull in the reference or torch at import time."""
    import ast

    tree = ast.parse(Path(sv.__file__).read_text(encoding="utf-8"))
    top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {(n.module or "").split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= {"__future__", "dataclasses", "collections", "typing", "cameras"}   # cameras: stdlib-only at import
