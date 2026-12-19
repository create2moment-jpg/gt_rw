"""Radar scan kernel (backend/gtdebug_backend/radar_scans): scan_age and the replica of the model's radar scan / validity filter.

The cases of ``test_create_valid_points_mask_*`` of the reference voxelizer test (read once, transcribed here) run through both
implementations (numpy and pure Python), which must agree on seeded random clouds. A static guard reads the reference voxelizer
source (read only, skipped when no reference project is configured) and fails when an anchor of the replica moved.
"""
from __future__ import annotations

import math
import os
import random
import re
from array import array
from typing import ClassVar

import helpers  # noqa: F401  (sys.path)
import pytest
from gtdebug_backend.radar_scans import kernel as K
from gtdebug_backend.radar_scans import params as P
from gtdebug_backend.resources.config import reference_root
from gtdebug_backend.sensors import vec

np = pytest.importorskip("numpy")

NAMES = ("x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model")
DEFAULT = P.ScanParams()


def f32(x):
    return float(np.float32(x))


def cols_of(rows, names=NAMES):
    """rows [x, y, z, vr, rcs, dt, role, gen] -> {name: float32 numpy column}."""
    a = np.array(rows, dtype=np.float32).reshape(len(rows), len(names))
    return {n: a[:, j] for j, n in enumerate(names)}


def py_cols(cols):
    return {n: array("f", [float(v) for v in c]) for n, c in cols.items()}


def same(a, b):
    a, b = [float(x) for x in a], [float(x) for x in b]
    return len(a) == len(b) and all((math.isnan(x) and math.isnan(y)) or x == y for x, y in zip(a, b, strict=True))


def run_both(cols, p=DEFAULT):
    """Both implementations; asserts they agree on everything and returns the numpy result."""
    rn = K.compute_np(cols, p)
    rp = K.compute_py(py_cols(cols), p)
    assert same(rn.scan_age, rp.scan_age), (list(rn.scan_age), list(rp.scan_age))
    assert same(rn.model_used, rp.model_used), (list(rn.model_used), list(rp.model_used))
    assert (rn.status, rn.gen, rn.latency_s) == (rp.status, rp.gen, rp.latency_s)
    assert rn.scans_per_role == rp.scans_per_role and rn.eligible_per_role == rp.eligible_per_role
    return rn


def used(rows, k=6, window=(-0.6, 0.0)):
    p = P.ScanParams(frames_per_sensor=k, window_min=window[0], window_max=window[1])
    return [bool(v) for v in run_both(cols_of(rows), p).model_used]


# ------------------------------------------------------------------------------------------------ reference cases


def test_window_edges_are_inclusive():
    rows = [[10, 5, 0, 30, 10, d, 0, 0] for d in (0.0, -0.15, -0.3, -0.31, 0.1)]
    assert used(rows, window=(-0.3, 0.0)) == [True, True, True, False, False]


def test_top_k_single_sensor():
    rows = [[10 + i, 5, 0, 30, 10, d, 0, 0] for i, d in enumerate((-0.05, -0.1, -0.15, -0.2, -0.25))]
    assert used(rows, k=3) == [True, True, True, False, False]


def test_top_k_per_sensor():
    rows = [[10, 5, 0, 30, 10, d, s, 0] for d, s in ((-0.05, 0), (-0.1, 0), (-0.15, 0), (-0.2, 1), (-0.25, 0), (-0.3, 1))]
    assert used(rows, k=3) == [True, True, True, True, False, True]


def test_duplicate_delta_t_is_one_scan():
    rows = [[10, 5, 0, 30, 10, d, 0, 0] for d in (-0.05, -0.05, -0.1, -0.1, -0.15, -0.2)]
    assert used(rows, k=3) == [True, True, True, True, True, False]


def test_fewer_scans_than_k():
    rows = [[10, 5, 0, 30, 10, d, 0, 0] for d in (-0.05, -0.1)]
    assert used(rows, k=3) == [True, True]


def test_nan_point_is_invalid_and_not_a_scan():
    rows = [[10, 5, 0, 30, 10, -0.05, 0, 0], [math.nan, 5, 0, 30, 10, -0.1, 0, 0], [12, 5, 0, 30, 10, -0.15, 0, 0],
            [13, 5, 0, 30, 10, -0.2, 0, 0]]
    assert used(rows, k=3) == [True, False, True, True]


def test_combined_filters():
    rows = [[10, 5, 0, 30, 10, -0.05, 0, 0], [math.nan, 5, 0, 30, 10, -0.1, 0, 0], [10, 5, 0, 100, 10, -0.15, 0, 0],
            [10, 5, 0, 30, 10, -0.35, 0, 0], [10, 5, 0, 30, 10, -0.1, 0, 0], [10, 5, 0, 30, 10, -0.15, 0, 0],
            [10, 5, 0, 30, 10, -0.2, 0, 0]]
    assert used(rows, k=3, window=(-0.3, 0.0)) == [True, False, False, False, True, True, False]


def test_empty_cloud():
    r = run_both(cols_of([]))
    assert len(r.scan_age) == 0 and len(r.model_used) == 0 and r.status is None and r.gen == 7


@pytest.mark.parametrize(("gen", "newest"), [(0, -0.005), (7, -0.015), (5, -0.085)])
def test_latency_per_generation(gen, newest):
    d = np.linspace(-0.005, -0.495, 50).astype(np.float32)
    rows = [[0, 0, 0, 0, 0, float(v), 0, gen] for v in d]
    r = run_both(cols_of(rows), p=P.ScanParams(frames_per_sensor=100))
    kept = d[np.asarray(r.model_used) == 1]
    assert kept.size and abs(float(kept.max()) - newest) < 1e-6


# ------------------------------------------------------------------------------------------------ own cases


@pytest.mark.parametrize(("gen", "lat"), [(0, 0.0), (5, -0.08), (7, -0.01)])
def test_latency_boundary_in_float32(gen, lat):
    """A point exactly at the float32 latency is used (<=); the next float32 towards zero is not."""
    at = f32(lat)
    above = float(np.nextafter(np.float32(at), np.float32(1.0)))
    below = float(np.nextafter(np.float32(at), np.float32(-1.0)))
    rows = [[0, 0, 0, 0, 0, d, 0, gen] for d in (above, at, below)]
    assert used(rows, k=6) == [False, True, True]


def test_gen_zero_uses_scan_at_zero():
    assert used([[0, 0, 0, 0, 0, 0.0, 0, 0], [0, 0, 0, 0, 0, -0.1, 0, 0]]) == [True, True]


def test_gen7_never_uses_the_zero_scan_gen5_cuts_the_newest():
    rows7 = [[0, 0, 0, 0, 0, -0.02 * i, 0, 7] for i in range(8)]
    assert used(rows7) == [False, True, True, True, True, True, True, False]       # 0.0 is newer than -0.01: cut; k = 6 keeps -0.02 .. -0.12
    rows5 = [[0, 0, 0, 0, 0, -0.04 * i, 0, 5] for i in range(8)]
    assert used(rows5) == [False, False, True, True, True, True, True, True]       # 0.0 and -0.04 are newer than -0.08: cut


def test_all_nan_cloud_has_no_valid_points():
    r = run_both(cols_of([[math.nan] * 8, [math.nan] * 8]))
    assert r.status == K.STATUS_NO_VALID and list(r.model_used) == [0.0, 0.0]
    assert all(math.isnan(v) for v in r.scan_age)


def test_mixed_gen_5_and_7_is_not_evaluable():
    r = run_both(cols_of([[0, 0, 0, 0, 0, -0.1, 0, 5], [0, 0, 0, 0, 0, -0.2, 0, 7]]))
    assert r.status == K.STATUS_MIXED and all(math.isnan(v) for v in r.model_used)
    assert list(r.scan_age) == [0.0, 1.0]            # scan_age needs only delta_t and device_role


def test_mixed_gen_with_nan_point_ignores_the_invalid_point():
    r = run_both(cols_of([[0, 0, 0, 0, 0, -0.1, 0, 5], [math.nan, 0, 0, 0, 0, -0.2, 0, 7]]))
    assert r.status is None and r.gen == 5


def test_unknown_generation():
    r = run_both(cols_of([[0, 0, 0, 0, 0, -0.1, 0, 3]]))
    assert str(r.status).startswith(K.STATUS_UNKNOWN_GEN) and math.isnan(r.model_used[0])


def test_several_generations_fall_back_to_7_unless_5_and_7():
    for gens in ((0, 7), (3, 4), (0, 5), (3, 5)):
        r = run_both(cols_of([[0, 0, 0, 0, 0, -0.1, 0, g] for g in gens]))
        assert r.status is None and r.gen == 7, gens


def test_window_edge_in_float32():
    lo = f32(-0.6)
    just_out = float(np.nextafter(np.float32(lo), np.float32(-1.0)))
    rows = [[0, 0, 0, 0, 0, d, 0, 0] for d in (lo, just_out)]
    assert used(rows) == [True, False]


def test_abs_radial_velocity_limit_is_inclusive():
    rows = [[0, 0, 0, v, 0, -0.1, 0, 0] for v in (50.0, -50.0, 50.001, -51.0)]
    assert used(rows) == [True, True, False, False]


def test_nan_in_any_model_feature_invalidates():
    rows = [[0, 0, 0, 0, math.nan, -0.1, 0, 0], [0, 0, 0, 0, 0, -0.1, 0, 0]]
    assert used(rows) == [False, True]


def test_columns_outside_the_model_input_are_ignored():
    # a NaN in a field the model never sees (SNR, a generation-specific field of the other generation) must not invalidate a point
    cols = cols_of([[0, 0, 0, 0, 0, -0.1, 0, 0]])
    cols["snr_debug"] = np.array([np.nan], dtype=np.float32)
    assert list(run_both(cols).model_used) == [1.0]


def test_model_columns_picks_exactly_the_model_input_and_resolves_aliases():
    class Cloud:
        names = ("x", "y", "z", "vr_og", "rcs", "delta_t", "sensor_id", "device_model", "snr", "radial_velocity_range_min")
        cols: ClassVar[dict] = {n: np.zeros(2, dtype=np.float32) for n in names}

    got = K.model_columns(Cloud)
    assert tuple(got) == ("x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model")
    assert tuple(sorted(got)) == tuple(sorted(P.MODEL_POINT_FIELDS))


def test_loomy_direct_shaped_cloud_keeps_the_expected_used_set():
    # loomy_direct exports carry extra fields; gen7-only radial_velocity_range_min/max are NaN on gen5 points
    names = (*NAMES, "snr", "radial_velocity_range_min", "radial_velocity_range_max")
    rows = [[0, 0, 0, 0, 0, -0.1, 0, 5, 12, math.nan, math.nan], [0, 0, 0, 0, 0, -0.2, 0, 5, 9, math.nan, math.nan],
            [0, 0, 0, 0, 0, -0.9, 0, 5, 9, math.nan, math.nan]]
    a = np.array(rows, dtype=np.float32)
    cols = {n: a[:, j] for j, n in enumerate(names)}

    class Cloud:
        pass

    Cloud.names, Cloud.cols = names, cols
    r = run_both(K.model_columns(Cloud))
    assert r.status is None and r.gen == 5 and list(r.model_used) == [1.0, 1.0, 0.0]


def test_cloud_without_a_valid_point_reports_no_valid_points():
    r = run_both(cols_of([[0, 0, 0, 0, math.nan, -0.1, 0, 5], [0, 0, 0, 0, 0, -0.1, math.nan, 5]]))
    assert r.status == K.STATUS_NO_VALID and list(r.model_used) == [0.0, 0.0] and r.scan_age[0] == 0.0 and math.isnan(r.scan_age[1])


def test_delta_t_in_milliseconds_is_flagged():
    r = run_both(cols_of([[0, 0, 0, 0, 0, -100.0, 0, 7], [0, 0, 0, 0, 0, -0.1, 0, 7]]), P.ScanParams(window_min=-1000.0))
    assert r.status == K.STATUS_DELTA_T_UNITS and math.isnan(r.model_used[0])


def test_delta_t_span_assert_on_a_big_cloud():
    n = 1100
    rows = [[0, 0, 0, 0, 0, -0.5 + (i % 14) * 0.03, 0, 7] for i in range(n)]
    r = run_both(cols_of(rows), P.ScanParams(frames_per_sensor=64, window_min=-5.0))
    assert r.status is None            # span 0.39 s: fine
    rows = [[0, 0, 0, 0, 0, -1.0 + (i % 14) * 0.1, 0, 7] for i in range(n)]
    r = run_both(cols_of(rows), P.ScanParams(frames_per_sensor=64, window_min=-5.0))
    assert r.status == K.STATUS_DELTA_T_UNITS


def test_two_roles_sharing_delta_t_are_selected_independently():
    rows = [[0, 0, 0, 0, 0, -0.1, 0, 0], [0, 0, 0, 0, 0, -0.2, 0, 0], [0, 0, 0, 0, 0, -0.2, 1, 0], [0, 0, 0, 0, 0, -0.3, 1, 0]]
    assert used(rows, k=1) == [True, False, True, False]


def test_missing_field_status():
    cols = cols_of([[0, 0, 0, 0, 0, -0.1, 0, 0]])
    del cols["device_model"]
    r = run_both(cols)
    assert str(r.status).startswith(K.STATUS_MISSING) and "device_model" in str(r.status) and math.isnan(r.model_used[0])
    assert list(r.scan_age) == [0.0]
    cols2 = {"x": np.zeros(2, dtype=np.float32), "y": np.zeros(2, dtype=np.float32)}
    r2 = K.compute_np(cols2, DEFAULT)
    assert str(r2.status).startswith(K.STATUS_MISSING) and len(r2.scan_age) == 2 and all(math.isnan(v) for v in r2.scan_age)


def test_unusable_role_value_is_ignored_not_an_error():
    r = run_both(cols_of([[0, 0, 0, 0, 0, -0.1, math.inf, 0], [0, 0, 0, 0, 0, -0.1, 1, 0]]))
    assert r.status is None and list(r.model_used) == [0.0, 1.0]


# ---- scan_age


def test_scan_age_is_the_rank_among_the_sensors_distinct_delta_t():
    d = [0.0, -0.05, -0.05, -0.1, -0.5]
    rows = [[0, 0, 0, 0, 0, v, 2, 0] for v in d] + [[0, 0, 0, 0, 0, v, 7, 0] for v in (-0.07, -0.01)]
    r = run_both(cols_of(rows))
    assert list(r.scan_age) == [0, 1, 1, 2, 3, 1, 0]
    assert r.scans_per_role == {2: 4, 7: 2}


def test_scan_age_uses_exact_float32_equality_and_ignores_latency():
    a = f32(-0.1)
    b = float(np.nextafter(np.float32(a), np.float32(0.0)))
    rows = [[0, 0, 0, 0, 0, v, 0, 7] for v in (0.0, a, b)]                  # 0.0 is cut by the latency, still scan 0
    assert list(run_both(cols_of(rows)).scan_age) == [0, 2, 1]


def test_scan_age_is_nan_without_delta_t_or_role():
    rows = [[0, 0, 0, 0, 0, math.nan, 0, 0], [0, 0, 0, 0, 0, -0.1, math.nan, 0], [0, 0, 0, 0, 0, -0.1, 0, 0]]
    got = list(run_both(cols_of(rows)).scan_age)
    assert math.isnan(got[0]) and math.isnan(got[1]) and got[2] == 0


def test_signed_zero_is_one_scan():
    rows = [[0, 0, 0, 0, 0, 0.0, 0, 0], [0, 0, 0, 0, 0, -0.0, 0, 0]]
    assert list(run_both(cols_of(rows)).scan_age) == [0, 0]


# ------------------------------------------------------------------------------------------------ equivalence


def _random_cloud(rng: random.Random):
    n = rng.choice([0, 1, 2, 5, 20, 60])
    pool = [0.0, -0.0, -0.01, -0.02, -0.04, -0.08, -0.1, -0.2, -0.3, -0.45, -0.6, -0.61, 0.05, f32(-0.08), f32(-0.01), math.nan]
    gens_set = rng.choice([[0], [5], [7], [5, 7], [0, 7], [3], [3, 4], [5, math.nan], [7, 7.5]])
    rows = []
    for _ in range(n):
        vr = rng.choice([0.0, 12.5, -49.9, 50.0, -50.0, 50.5, 80.0, math.nan]) if rng.random() < 0.4 else rng.uniform(-20, 20)
        rows.append([rng.uniform(-50, 50), rng.uniform(-30, 30), rng.uniform(-1, 3), vr,
                     math.nan if rng.random() < 0.03 else rng.uniform(-30, 30), rng.choice(pool),
                     rng.choice([0, 1, 2, 3, 4, 1.5, math.nan, 7]), rng.choice(gens_set)])
    cols = cols_of(rows) if rows else cols_of([])
    if rows and rng.random() < 0.3:
        cols["extra"] = np.array([rng.choice([1.0, math.nan]) for _ in rows], dtype=np.float32)
    return cols


def test_numpy_and_pure_python_agree_on_200_random_clouds():
    rng = random.Random(1234)
    for i in range(200):
        cols = _random_cloud(rng)
        p = P.ScanParams(frames_per_sensor=rng.randint(1, 8))
        rn = K.compute_np(cols, p)
        rp = K.compute_py(py_cols(cols), p)
        assert same(rn.scan_age, rp.scan_age), i
        assert same(rn.model_used, rp.model_used), i
        assert (rn.status, rn.gen, rn.latency_s, rn.scans_per_role, rn.eligible_per_role) == \
               (rp.status, rp.gen, rp.latency_s, rp.scans_per_role, rp.eligible_per_role), i


def test_compute_dispatches_on_the_column_type_and_the_numpy_switch():
    cols = cols_of([[0, 0, 0, 0, 0, -0.1, 0, 0], [0, 0, 0, 0, 0, -0.2, 0, 0]])
    prev = vec.set_enabled(True)
    try:
        assert vec.is_array(K.compute(cols, DEFAULT).scan_age)
        assert isinstance(K.compute(py_cols(cols), DEFAULT).scan_age, array)
        vec.set_enabled(False)
        assert isinstance(K.compute(cols, DEFAULT).scan_age, array)
    finally:
        vec.set_enabled(prev)


def test_failed_result_is_nan_columns_with_a_status():
    for np_mode in (True, False):
        r = K.failed(3, np_mode, "kernel_error: boom")
        assert r.failed and r.status == "kernel_error: boom" and len(r.scan_age) == 3
        assert all(math.isnan(v) for v in r.scan_age) and all(math.isnan(v) for v in r.model_used)


# ------------------------------------------------------------------------------------------------ params


def test_params_default_and_manifest_value():
    d = P.params_for({})
    assert (d.frames_per_sensor, d.k_source, d.note) == (6, "assumed (model default)", None)
    assert P.params_for(None).frames_per_sensor == 6
    assert P.params_for({"source": {"radar_accumulation": {}}}).k_source == P.SOURCE_DEFAULT
    m = P.params_for({"source": {"radar_accumulation": {"voxelizer_frames_per_sensor": 12}}})
    assert (m.frames_per_sensor, m.k_source, m.note) == (12, P.SOURCE_MANIFEST, None)
    assert P.params_for({"source": {"radar_accumulation": {"voxelizer_frames_per_sensor": 8.0}}}).frames_per_sensor == 8


@pytest.mark.parametrize("bad", [0, -3, 65, 8.5, "6", True, [6], math.nan])
def test_params_malformed_falls_back_with_a_note(bad):
    p = P.params_for({"source": {"radar_accumulation": {"voxelizer_frames_per_sensor": bad}}})
    assert p.frames_per_sensor == 6 and p.k_source == P.SOURCE_DEFAULT and p.note and "frames_per_sensor" in p.note


def test_params_non_object_sections():
    assert P.params_for({"source": {"radar_accumulation": 12}}).note
    assert P.params_for({"source": "x"}).note is None


def test_params_key_changes_with_k_and_window_and_labels():
    base = P.ScanParams()
    assert base.key() != P.ScanParams(frames_per_sensor=12).key()
    assert base.key() != P.ScanParams(window_min=-0.3).key()
    assert base.key()[0] == P.KERNEL_VERSION
    assert base.k_label == "6 (assumed (model default))"
    assert P.params_for({"source": {"radar_accumulation": {"voxelizer_frames_per_sensor": 12}}}).k_label.startswith("12 (manifest")


# ------------------------------------------------------------------------------------------------ reference guard

_VOX = ("xtorch_usecases", "src", "xtorch_usecases", "multimodal", "components", "radar", "nn", "voxelizers",
        "radar_pypillars_voxelizer.py")
_DEFS = ("xtorch_common", "src", "xtorch_common", "datasets", "alliance", "definitions.py")


def _reference(*parts):
    root = reference_root()
    path = os.path.join(root, *parts) if root else None
    if not path or not os.path.isfile(path):
        pytest.skip("no reference project configured (config/reference_project.local.toml): static guard skipped")
    with open(path, encoding="utf-8") as fh:             # read only
        return fh.read()


def test_reference_voxelizer_still_has_the_anchors_of_the_replica():
    src = _reference(*_VOX)
    for anchor in ("self._accumulation_num_frames = RADAR_ACCUMULATION_FRAMES_PER_SENSOR", "k = min(self._accumulation_num_frames",
                   "delta_t <= latency", "<= max_abs_radial_velocity", "max_abs_radial_velocity = 50.0",
                   "sensor_generation = 7", "torch.isnan(points).any(dim=-1)", "delta_t_valid > -1.0", "torch.topk(sensor_delta_t_unique, k=k)",
                   "delta_t >= self._accumulation_window.min", "delta_t <= self._accumulation_window.max"):
        assert anchor in src, f"reference voxelizer changed: {anchor!r} not found; re-check radar_scans/kernel.py"


def test_reference_constants_match_params():
    src = _reference(*_DEFS)
    frames = re.search(r"RADAR_ACCUMULATION_FRAMES_PER_SENSOR: Final\[int\] = (\d+)", src)
    window = re.search(r"RADAR_ACCUMULATION_WINDOW_SECONDS: ValueRange = ValueRange\(min=(-?[\d.]+), max=(-?[\d.]+)\)", src)
    assert frames is not None and window is not None, "reference constants moved"
    assert frames.group(1) == str(P.DEFAULT_FRAMES)
    assert window.groups() == (str(P.WINDOW_S[0]), str(P.WINDOW_S[1]))
    lut = dict(re.findall(r"Bosch_Gen(\d): (-?[\d.]+)", src))
    assert {int(g): float(v) for g, v in lut.items()} == {g: v for g, v in P.LATENCY_S if g}


_VOX_DEFS = ("xtorch", "src", "xtorch", "nn", "encoders", "voxelizers", "definitions.py")


def test_reference_point_tensor_layout_matches_model_point_fields():
    """The validity check covers exactly the point tensor of the model: its index order and the loaded fields are pinned."""
    cls = re.search(r"class RadarPointFeatureIndex\(.*?(?=\n\n\n|\Z)", _reference(*_VOX_DEFS), re.S)
    assert cls is not None, "RadarPointFeatureIndex moved"
    idx = dict(re.findall(r"^    ([A-Z_0-9]+) = (\d+)(?:\s|$)", cls.group(0), re.M))
    assert [idx[n] for n in ("RADIAL_VELOCITY_OVER_GROUND", "RCS", "DELTA_T", "SENSOR_ID", "SENSOR_GENERATION",
                              "NUMBER_OF_FEATURES")] == ["3", "4", "5", "6", "7", "8"], "RadarPointFeatureIndex changed"
    assert re.search(r"X = Position3DIndex\.X\n\s+Y = Position3DIndex\.Y\n\s+Z = Position3DIndex\.Z", cls.group(0))
    block = re.search(r"RADAR_FEATURES_TO_LOAD: Final\[tuple\[str, \.\.\.\]\] = \((.*?)\n\)", _reference(*_DEFS), re.S)
    assert block is not None, "RADAR_FEATURES_TO_LOAD moved"
    loaded = tuple(re.findall(r'"(\w+)"', block.group(1)))
    assert loaded == P.MODEL_POINT_FIELDS[3:], loaded
    assert P.MODEL_POINT_FIELDS[:3] == ("x", "y", "z") and len(P.MODEL_POINT_FIELDS) == int(idx["NUMBER_OF_FEATURES"])


def test_params_for_treats_a_null_k_like_an_absent_key():
    p = P.params_for({"source": {"radar_accumulation": {"voxelizer_frames_per_sensor": None, "status": "no radar voxelizer in this model"}}})
    assert p.frames_per_sensor == 6 and p.k_source == P.SOURCE_DEFAULT and "malformed" not in str(p.note)
    assert "no radar voxelizer" in str(p.note)
    q = P.params_for({"source": {"radar_accumulation": {"voxelizer_frames_per_sensor": None}}})
    assert q.note is None and q.frames_per_sensor == 6
