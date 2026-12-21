"""The capture's radar point filter (radar_point_filter.py, decision 0012): fake voxelizers and tensors, no torch."""
from __future__ import annotations

import enum
import json

import numpy as np
import pytest
from gtdebug_capture import parallel_plan as PP
from gtdebug_capture import radar_point_filter as RPF


class Idx(enum.IntEnum):   # the model's RadarPointFeatureIndex (xtorch voxelizers/definitions.py)
    X = 0
    Y = 1
    Z = 2
    RADIAL_VELOCITY_OVER_GROUND = 3
    RCS = 4
    DELTA_T = 5
    SENSOR_ID = 6
    SENSOR_GENERATION = 7
    NUMBER_OF_FEATURES = 8


class T:
    """The few tensor methods the wrapper uses, over a numpy array."""

    def __init__(self, a) -> None:
        self.a = np.asarray(a)
        self.device = "cpu"

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return T(self.a.astype(np.float32))

    def numpy(self):
        return self.a

    def new_tensor(self, x):
        return T(np.asarray(x, dtype=self.a.dtype))

    def __and__(self, o):
        return T(self.a & o.a)


class Vox:
    def __init__(self) -> None:
        self.calls = 0

    def _create_valid_points_mask(self, points):
        self.calls += 1
        return T(~np.isnan(points.a).any(axis=1))      # the model's own mask: drop NaN points


def _points():
    # x, y, z, vr_og, rcs, dt, role, gen
    return T(np.array([[5, 0, 0.2, 0.1, 5, -0.05, 1, 7],
                       [6, -8, -0.7, 0.2, -23.5, -0.12, 1, 7],
                       [1, 9, -0.5, -3, -20, -0.05, 1, 7],
                       [3, 2, -0.4, 0.1, -30, -0.02, 2, 7],
                       [3, 2, np.nan, 0.1, -30, -0.02, 2, 7]], dtype=np.float32))


def test_column_map_follows_the_models_enum_and_resolves_the_id_aliases():
    m = RPF.column_map(Idx)
    assert m["device_role"] == 6 and m["device_model"] == 7 and m["radial_velocity_over_ground"] == 3
    assert "number_of_features" not in m and len(m) == 8


def test_the_wrapper_ands_the_rules_into_the_models_mask_and_counts_only_what_the_model_kept():
    v = Vox()
    f = RPF.PointFilter(RPF.parse("static_below_ground ; rcs < -25"), RPF.column_map(Idx)).install([("radar.vox", v)])
    out = v._create_valid_points_mask(_points())
    assert v.calls == 1
    assert out.a.tolist() == [True, False, True, False, False]   # 1: static below ground; 3: both rules; 4: NaN (model)
    rec = f.record()
    assert rec["spec"] == "is_static == 1 & z < -0.3 ; rcs < -25"
    assert (rec["points_seen"], rec["points_model_kept"], rec["points_dropped"]) == (5, 4, 2)
    assert rec["dropped_per_rule"] == [2, 1] and rec["dropped_share"] == 0.5 and rec["instances"] == ["radar.vox"]
    json.dumps(rec)
    f.close()
    assert "_create_valid_points_mask" not in vars(v)            # the class method is back
    assert v._create_valid_points_mask(_points()).a.tolist() == [True, True, True, True, False]


def test_a_rule_on_a_column_the_tensor_lacks_stops_at_the_first_frame():
    v = Vox()
    RPF.PointFilter(RPF.parse("snr < 3"), RPF.column_map(Idx)).install([("v", v)])
    with pytest.raises(RPF.RadarPointFilterError, match="no snr"):
        v._create_valid_points_mask(_points())


def test_no_voxelizer_or_a_filter_that_never_ran_is_refused():
    with pytest.raises(RPF.RadarPointFilterError, match="no radar voxelizer"):
        RPF.PointFilter(RPF.parse("z < 0"), RPF.column_map(Idx)).install([])
    f = RPF.PointFilter(RPF.parse("z < 0"), RPF.column_map(Idx)).install([("v", Vox())])
    f.assert_ran(False)
    with pytest.raises(RPF.RadarPointFilterError, match="never"):
        f.assert_ran(True)


def test_argparse_type_returns_the_canonical_spec_and_refuses_bad_rules():
    import argparse

    assert RPF.argparse_spec("old_scans") == "scan_age >= 3"
    with pytest.raises(argparse.ArgumentTypeError):
        RPF.argparse_spec("z <")


def test_merge_sums_the_parts_and_refuses_mixed_rules():
    a = RPF.record(RPF.parse("z < 0"), model_kept=10, dropped=2, points=12, calls=1, per_rule=[2])
    b = RPF.record(RPF.parse("z < 0"), model_kept=30, dropped=4, points=31, calls=2, per_rule=[4])
    m = RPF.merge([a, b])
    assert m is not None
    assert (m["points_model_kept"], m["points_dropped"], m["dropped_per_rule"], m["dropped_share"]) == (40, 6, [6], 0.15)
    assert RPF.merge([None, None]) is None
    with pytest.raises(ValueError, match="different"):
        RPF.merge([a, RPF.record(RPF.parse("z < 1"))])
    with pytest.raises(ValueError, match="different"):
        RPF.merge([a, None])


def _part(root, name, rec):
    d = root / name
    d.mkdir()
    src = {"radar_accumulation": None, **({"radar_point_filter": rec} if rec else {})}
    (d / "manifest.json").write_text(json.dumps({"run_id": name, "source": src, "model": {}, "sequences": []}))
    return d


def test_parallel_merge_writes_the_summed_record(tmp_path):
    a = RPF.record(RPF.parse("z < 0"), model_kept=10, dropped=2, per_rule=[2])
    parts = [_part(tmp_path, "p0", a), _part(tmp_path, "p1", a)]
    PP.merge_parts(parts, tmp_path / "out", "out", remove_parts=False)
    got = json.loads((tmp_path / "out" / "manifest.json").read_text())["source"]["radar_point_filter"]
    assert got["points_dropped"] == 4 and got["spec"] == "z < 0"


def test_the_voxelizers_dummy_zero_point_passes_untouched_and_uncounted():
    v = Vox()
    f = RPF.PointFilter(RPF.parse("is_static == 1 ; delta_t >= 0"), RPF.column_map(Idx)).install([("v", v)])
    out = v._create_valid_points_mask(T(np.zeros((1, 8), dtype=np.float32)))
    assert out.a.tolist() == [True] and f.points == 0 and f.dropped == 0


def test_what_if_note_names_the_filter():
    from gtdebug_capture import radar_frames as RF

    rec = RPF.record(RPF.parse("rcs < -20"))
    note = RF.what_if_note({"source": {"radar_point_filter": rec}})
    assert note is not None and "radar point filter 'rcs < -20'" in note
    assert RF.what_if_note({"source": {}}) is None
