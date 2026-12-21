"""The radar point filter rules (radar_scans/point_filter.py, decision 0012) and their use in model_used and the launcher."""
from __future__ import annotations

import math

import numpy as np
import pytest
from gtdebug_backend.radar_scans import kernel as K
from gtdebug_backend.radar_scans import params as P
from gtdebug_backend.radar_scans import point_filter as PF

NAN = math.nan


def _cols(n: int = 8) -> dict[str, list[float]]:
    """Two sensors, two scans each; points chosen so each rule below hits known indices."""
    return {
        "x": [5.0, 6.0, 1.0, 10.0, 0.0, 3.0, 3.0, 2.0][:n],
        "y": [0.0, -8.0, 9.0, 0.0, -4.0, 2.0, -2.0, 1.0][:n],
        "z": [0.2, -0.7, -0.5, 0.0, 0.1, -0.4, NAN, 0.0][:n],
        "radial_velocity_over_ground": [0.1, 0.2, -3.0, 0.0, 0.3, 0.1, 0.1, NAN][:n],
        "rcs": [5.0, -23.5, -20.0, 10.0, -16.0, -30.0, -18.0, -25.0][:n],
        "delta_t": [-0.05, -0.12, -0.05, -0.12, -0.02, -0.02, -0.09, -0.09][:n],
        "device_role": [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0][:n],
        "device_model": [7.0] * n,
    }


def _np(c: dict[str, list[float]]) -> dict[str, np.ndarray]:
    return {k: np.asarray(v, dtype=np.float32) for k, v in c.items()}


def test_parse_canonical_text_round_trips_and_resolves_presets_and_aliases():
    r = PF.parse("static_below_ground ; vr_og > 2 & ABS(azimuth_deg) >= 45")
    assert PF.to_text(r) == "is_static == 1 & z < -0.3 ; radial_velocity_over_ground > 2 & abs(azimuth_deg) >= 45"
    assert PF.parse(PF.to_text(r)) == r
    assert PF.from_json(PF.to_json(r)) == r
    assert PF.parse("") == [] and PF.parse(None) == [] and PF.parse(" ; ") == []


@pytest.mark.parametrize("spec, msg", [
    ("z <", "cannot read"), ("z ~ 1", "cannot read"), ("rsc < 1", "unknown field"), ("z < nan", "cannot read"),
    ("z < 1e999", "finite"), ("; ".join(["z < 1"] * 9), "at most 8 rules"),
    (" & ".join(["z < 1"] * 7), "at most 6 conditions"), ("z < 1\nrcs < 2", "one line"), ("z <" + " " * 700 + "1", "at most"),
])
def test_parse_refuses_bad_specs_with_a_readable_reason(spec, msg):
    with pytest.raises(PF.FilterError, match=msg):
        PF.parse(spec)


def test_non_strict_parse_accepts_a_future_model_column_and_evaluation_names_it_when_missing():
    r = PF.parse("snr < 3", strict=False)
    with pytest.raises(PF.FilterError, match="no snr"):
        PF.drop_np(np, _np(_cols()), r)
    drop, _ = PF.drop_np(np, {**_np(_cols()), "snr": np.arange(8, dtype=np.float32)}, r)
    assert drop.tolist() == [True, True, True, False, False, False, False, False]


@pytest.mark.parametrize("spec, want", [
    ("is_static == 1 & z < -0.3", [1, 5]),                 # 6: z NaN never matches; 2: moving
    ("rcs < -20", [1, 5, 7]),
    ("scan_age >= 1", [1, 3, 6, 7]),                        # per sensor: -0.05 newest of role 1, -0.02 of role 2
    ("abs(azimuth_deg) > 45", [1, 2, 4]),
    ("range_m > 9.5", [1, 3]),
    ("is_static == 1 & z < -0.3 ; rcs < -20", [1, 5, 7]),
    ("abs_vr_og >= 3", [2]),
    ("old_scans", []),
])
def test_rules_drop_the_expected_points_in_numpy_and_pure_python(spec, want):
    r = PF.parse(spec)
    d_np, per_np = PF.drop_np(np, _np(_cols()), r)
    d_py, per_py = PF.drop_py(_cols(), r)
    assert [i for i, x in enumerate(d_np.tolist()) if x] == want
    assert d_py == d_np.tolist()
    assert [m.tolist() for m in per_np] == per_py


def test_scan_age_matches_the_kernels_column():
    c = _cols()
    res = K.compute_np(_np(c), P.ScanParams())
    age = PF.DERIVED["scan_age"][0](np, _np(c))
    assert np.array_equal(np.nan_to_num(age, nan=-1), np.nan_to_num(np.asarray(res.scan_age), nan=-1))


def _manifest(spec: str) -> dict:
    return {"source": {"radar_point_filter": {"version": 1, "spec": spec, "rules": PF.to_json(PF.parse(spec))}}}


def test_model_used_drops_the_filtered_points_in_both_kernel_paths():
    c = _cols()
    base = K.compute_np(_np(c), P.ScanParams())
    p = P.params_for(_manifest("rcs < -20"))
    assert p.point_filter and p.key() != P.ScanParams().key()      # the persistent key changes with the rules
    got_np = K.compute_np(_np(c), p)
    got_py = K.compute_py(c, p)
    assert got_np.status is None and got_py.status is None
    want = [0.0 if i in (1, 5, 7) else float(v) for i, v in enumerate(np.asarray(base.model_used).tolist())]
    assert np.asarray(got_np.model_used).tolist() == want
    assert list(got_py.model_used) == want


def test_a_run_without_a_filter_keeps_its_params_and_a_bad_record_is_a_note_not_an_error():
    assert P.params_for({"source": {}}) == P.ScanParams()
    p = P.params_for({"source": {"radar_point_filter": {"rules": [["z", "<"]]}}})
    assert p.point_filter == () and "malformed" in (p.note or "")


def test_help_text_names_every_field_and_preset():
    t = PF.help_text()
    for n in (*PF.BASE_FIELDS, *PF.DERIVED, *PF.PRESETS):
        assert n in t


def test_launcher_check_returns_the_canonical_rules_and_refuses_bad_ones(tmp_path):
    from gtdebug_backend import launcher as L
    from gtdebug_backend.integ_ref import launch_commands as LC
    from gtdebug_backend.store import BadRequest

    p = next(x for c in LC.CATALOG for x in c.params if x.name == "EVAL_RADAR_FILTER")
    lc = L.Launcher.__new__(L.Launcher)
    assert lc.check_value(p, " static_weak ") == "is_static == 1 & rcs < -15"
    assert lc.check_value(p, "") == ""
    with pytest.raises(BadRequest, match="unknown field"):
        lc.check_value(p, "rsc < 1")


@pytest.mark.parametrize("v", [0.123456789, 1234567.0, -0.3, 1e20, 2.5e-7, 42.0])
def test_canonical_text_keeps_the_exact_threshold(v):
    r = PF.parse(f"rcs < {v!r}")
    assert PF.parse(PF.to_text(r)) == r and r[0][0].value == v


@pytest.mark.parametrize("spec", ["z < -0.3", "z <= -0.3", "rcs > -20.1", "range_m > 9.5", "abs(azimuth_deg) > 45"])
def test_numpy_and_pure_python_agree_at_float32_thresholds(spec):
    c = _cols()
    c["z"][0] = float(np.float32(-0.3))
    c["rcs"][0] = float(np.float32(-20.1))
    d_np, _ = PF.drop_np(np, _np(c), PF.parse(spec))
    d_py, _ = PF.drop_py(c, PF.parse(spec))
    assert d_py == d_np.tolist()


def test_run_list_row_names_the_filter():
    from gtdebug_backend import store as S

    r = S.Run.__new__(S.Run)
    r.manifest = {"source": {"radar_point_filter": {"spec": "rcs < -20", "rules": [[["rcs", "<", -20.0, False]]]}}}
    assert r._radar_k()["radar_point_filter"] == "rcs < -20"
    r.manifest = {"source": {}}
    assert r._radar_k()["radar_point_filter"] is None
