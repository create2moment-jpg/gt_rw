"""Radar scan columns in the sensor player: derived fields, filters, box statistics and context, track rows, the radar attribute
features, the hint, the manifest parameter k, the on / off switch and fault isolation. Synthetic fixture runs only."""
from __future__ import annotations

import collections
import functools
import http.client
import json
import math
import os
import struct
import threading
from typing import Any

import helpers
import pytest
from gtdebug_backend import det3d_track_history as TH
from gtdebug_backend.analysis import params_from_query
from gtdebug_backend.ext import player
from gtdebug_backend.radar_attrs import features as FT
from gtdebug_backend.radar_scans import kernel as K
from gtdebug_backend.radar_scans import params as P
from gtdebug_backend.sensors import hints as H
from gtdebug_backend.sensors import stats as ST
from gtdebug_backend.sensors import vec
from gtdebug_backend.sensors.derived import FRAME_CTX_CACHE, FrameContext, derived_names, scan_config
from gtdebug_backend.sensors.points import load_cloud
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import Store

SEQ = "seq_0001"
SENS_ARGS = dict(seed=11, n_seq=1, n_frames=12, images=False, quiet=True, sensors=True)


@pytest.fixture(scope="module")
def runs_dir() -> str:
    return helpers.fixture_runs({"sens": SENS_ARGS})


@pytest.fixture(scope="module")
def run(runs_dir):
    return Store(runs_dir).get("sens")


@pytest.fixture(autouse=True)
def _fresh_contexts():
    FRAME_CTX_CACHE.clear()
    yield
    FRAME_CTX_CACHE.clear()


@pytest.fixture()
def disabled(monkeypatch):
    off = {**scan_config(), "enabled": False}
    monkeypatch.setattr("gtdebug_backend.sensors.derived.scan_config", lambda: off)
    monkeypatch.setattr("gtdebug_backend.sensors.stats.scan_config", lambda: off)
    monkeypatch.setattr("gtdebug_backend.ext.player.scan_config", lambda: off)
    monkeypatch.setattr("gtdebug_backend.ext.player.scans_enabled", lambda: False)


class Srv:
    def __init__(self, runs: str, tmp: str) -> None:
        self.srv = make_server(App(runs, os.path.join(tmp, "sessions"), os.path.join(helpers.WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def get(self, path: str, status: int = 200) -> Any:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        c.request("GET", "/api/x/player" + path)
        r = c.getresponse()
        data = r.read()
        c.close()
        assert r.status == status, data[:300]
        return data if r.getheader("Content-Type") == "application/octet-stream" else json.loads(data)

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def server(runs_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("GTWB_PLAYER_WARM", "0")
    s = Srv(runs_dir, str(tmp_path))
    yield s
    s.close()


def ccol(cloud, name) -> Any:
    c = cloud.col(name)
    assert c is not None, name
    return c


def dcol(fc, name) -> Any:
    c = fc.derived("radar", name)
    assert c is not None, name
    return c


def radar_cloud(run, index=4) -> Any:
    cloud = load_cloud(run, SEQ, index, "radar")
    assert cloud is not None
    return cloud


def brute_force(cloud, k=6):
    """The filter again, written differently (plain loops over rows), to check the kernel on a real fixture frame."""
    n = cloud.k
    col = lambda name: [float(ccol(cloud, name)[i]) for i in range(n)]  # noqa: E731
    dt, role, gen, vr = col("delta_t"), col("device_role"), col("device_model"), col("radial_velocity_over_ground")
    model_in = ("x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model")
    ok = [all(not math.isnan(float(ccol(cloud, nm)[i])) for nm in model_in) for i in range(n)]
    g = sorted({int(gen[i]) for i in range(n) if ok[i]})
    lat = {0: 0.0, 5: -0.08, 7: -0.01}[g[0] if len(g) == 1 else 7]
    keep: dict[float, set] = {}
    for r in {role[i] for i in range(n) if ok[i]}:
        ds = sorted({dt[i] for i in range(n) if ok[i] and role[i] == r and dt[i] <= lat + 1e-7}, reverse=True)
        keep[r] = set(ds[:k])
    return [1.0 if ok[i] and dt[i] in keep.get(role[i], ()) and abs(vr[i]) <= 50 and -0.6 <= dt[i] <= 0 else 0.0 for i in range(n)]


# ------------------------------------------------------------------------------------------------ derived columns


def test_columns_are_listed_after_the_other_radar_fields_and_only_for_radar(run):
    fc = FrameContext(run, SEQ, 4)
    names = fc.derived_names("radar")
    assert names[-2:] == ["scan_age", "model_used"]
    assert "scan_age" not in fc.derived_names("lidar") and "model_used" not in derived_names("lidar")


def test_scan_age_and_model_used_match_an_independent_reimplementation(run):
    for i in (0, 4, 9):
        fc = FrameContext(run, SEQ, i)
        c = fc.clouds["radar"]
        age, used = dcol(fc, "scan_age"), dcol(fc, "model_used")
        assert [float(u) for u in used] == [float(u) for u in brute_force(c)]
        by_role = collections.defaultdict(set)
        for j in range(c.k):
            by_role[float(ccol(c, "device_role")[j])].add(float(ccol(c, "delta_t")[j]))
        for j in range(c.k):
            same_or_newer = {d for d in by_role[float(ccol(c, "device_role")[j])] if d > float(ccol(c, "delta_t")[j])}
            assert float(age[j]) == len(same_or_newer)


def test_stdlib_and_numpy_paths_give_the_same_columns(run):
    prev = vec.enabled()
    try:
        out = []
        for on in (False, True):
            vec.set_enabled(on)
            FRAME_CTX_CACHE.clear()
            fc = FrameContext(run, SEQ, 5)
            out.append({n: [float(v) for v in dcol(fc, n)] for n in ("scan_age", "model_used")})
        for n in out[0]:
            assert all((math.isnan(a) and math.isnan(b)) or a == b for a, b in zip(out[0][n], out[1][n], strict=True)), n
    finally:
        vec.set_enabled(prev)


def test_fixture_is_gen5_with_nine_scans_and_the_newest_two_are_cut(run):
    fc = FrameContext(run, SEQ, 4)
    res = fc.scan_result("radar")
    assert res.status is None and res.gen == 5 and set(res.scans_per_role.values()) == {9}
    age, used = dcol(fc, "scan_age"), dcol(fc, "model_used")
    dt = ccol(fc.clouds["radar"], "delta_t")
    assert all(float(dt[j]) <= -0.0799 for j in range(len(used)) if used[j])           # nothing newer than the Gen5 latency
    assert {int(a) for a, u in zip(age, used, strict=True) if u} <= set(range(9)) and any(float(u) == 0 for u in used)
    assert max(float(a) for a in age) == 8


def test_persistent_key_follows_k_window_latency_and_kernel_version(run, monkeypatch):
    fc = FrameContext(run, SEQ, 4)
    a = fc._cols_key("radar", "scans", True)
    assert a != fc._cols_key("radar", "scans", False)
    monkeypatch.setattr(P, "KERNEL_VERSION", "other")
    assert FrameContext(run, SEQ, 4)._cols_key("radar", "scans", True) != a                  # kernel version
    monkeypatch.undo()
    fc2 = FrameContext(run, SEQ, 4)
    fc2._scan_params = P.ScanParams(frames_per_sensor=3)
    assert fc2._cols_key("radar", "scans", True) != a                                          # k
    fc3 = FrameContext(run, SEQ, 4)
    fc3._scan_params = P.ScanParams(window_min=-0.5)
    assert fc3._cols_key("radar", "scans", True) != a                                          # window
    fc4 = FrameContext(run, SEQ, 4)
    fc4._scan_params = P.ScanParams(latency_s=((0, 0.0), (5, -0.1), (7, -0.01)))
    assert fc4._cols_key("radar", "scans", True) != a                                          # latency table
    assert fc._cols_key("radar", "geo", True) == FrameContext(run, SEQ, 4)._cols_key("radar", "geo", True)   # others unchanged


# ------------------------------------------------------------------------------------------------ routes


def test_points_route_sends_the_columns_and_where_filters_on_model_used(server):
    data = server.get(f"/runs/sens/frames/{SEQ}/4/points?sensor=radar&format=bin")
    hl = struct.unpack("<I", data[4:8])[0]
    hdr = json.loads(data[8:8 + hl])
    assert "scan_age" in hdr["columns"] and "model_used" in hdr["columns"]
    assert hdr["units"][hdr["columns"].index("scan_age")] == "scans"
    h = server.get(f"/runs/sens/frames/{SEQ}/4/stats/hist?sensor=radar&field=scan_age&bins=9&where=model_used:1:1")
    allh = server.get(f"/runs/sens/frames/{SEQ}/4/stats/hist?sensor=radar&field=scan_age&bins=9")
    assert h["n"] > 0 and h["summary"]["max"] <= 8 and sum(h["counts"]) < sum(allh["counts"])
    g = server.get(f"/runs/sens/frames/{SEQ}/4/stats/hist?sensor=radar&field=rcs&group=model_used")
    assert set(g["groups"]) == {"0", "1"}
    fields = server.get("/runs/sens/sensors")["derived"]
    assert {"scan_age", "model_used"} <= {d["name"] for d in fields}


def test_point_and_box_routes_and_context(server):
    p = server.get(f"/runs/sens/frames/{SEQ}/4/point?sensor=radar&i=0")
    assert {"scan_age", "model_used"} <= {d["name"] for d in p["derived"]}
    b = server.get(f"/runs/sens/frames/{SEQ}/4/box?kind=gt&id=0")
    sup = b["stats"]["sensors"]["radar"]["scan_support"]
    assert sup["available"] and sup["k"] == 6 and sup["k_source"] == "assumed (model default)" and sup["status"] is None
    assert sup["label"].startswith("passes the model's radar scan / validity filter") and "not replicated" in sup["label"]
    assert sup["used"] + sup["unused"] == sup["points"] and sum(r["used"] + r["unused"] for r in sup["rows"]) == sup["points"]
    assert set(sup["scans_per_role"].values()) == {9}
    assert b["context"]["radar_used_points"] == sup["used"] and b["context"]["radar_old_share"] == sup["old_share"]
    rows = server.get(f"/runs/sens/frames/{SEQ}/4/boxes?kind=gt")["rows"]
    assert all("radar_used_pts" in r and "used_share" in r for r in rows)
    assert any(r["used_share"] is not None for r in rows)
    old = {"radar_points", "radar_scans", "doppler_consistent_frac", "static_frac", "radar_points_raw_gate"}
    assert old <= set(b["context"])                                                        # existing keys unchanged


def test_box_summary_counts_by_scan_age_and_role(run):
    fc = FrameContext(run, SEQ, 4)
    st = ST.box_stats(fc, fc.gts[0], "gt", with_indices=True)["sensors"]["radar"]
    sup, idxs = st["scan_support"], st["indices"]
    age, used, role = dcol(fc, "scan_age"), dcol(fc, "model_used"), ccol(fc.clouds["radar"], "device_role")
    want: dict = collections.Counter((int(age[i]), int(role[i]), bool(used[i])) for i in idxs)
    got = {(r["scan_age"], r["role"], True): r["used"] for r in sup["rows"] if r["used"]} | \
          {(r["scan_age"], r["role"], False): r["unused"] for r in sup["rows"] if r["unused"]}
    assert got == dict(want)
    assert sup["fresh_share"] == pytest.approx(sum(1 for i in idxs if age[i] <= 1) / len(idxs))
    assert sup["old_share"] == pytest.approx(sum(1 for i in idxs if age[i] >= 3) / len(idxs))


def test_track_rows_carry_the_used_counts(run):
    p = params_from_query({}, run.key)
    counts = collections.Counter(d["track_id"] for i in run.seq_frames[SEQ] for d in run.frame(SEQ, i)["detections"]
                                 if d.get("track_id", -1) >= 0 and d["score"] >= p.score_thr)
    h = TH.track_history(run, SEQ, counts.most_common(1)[0][0], run.seq_frames[SEQ][3], p)
    rows = [r for r in h["frames"] if r["present"] and r.get("radar_points")]
    assert rows and all("radar_used_pts" in r and "used_share" in r for r in rows)
    assert all(0 <= r["radar_used_pts"] <= r["radar_points"] for r in rows)
    fc = FrameContext(run, SEQ, rows[0]["index"])
    d = next(x for x in fc.dets if x["id"] == rows[0]["det_id"])
    assert rows[0]["radar_used_pts"] == ST.box_context(ST.box_stats(fc, d, "det"))["radar_used_points"]


# ------------------------------------------------------------------------------------------------ the hint


def _ctx(**kw):
    base = {"radar_points": 5, "radar_used_points": 4, "radar_old_share": 0.8}
    base.update(kw)
    return base


@helpers.needs_knowledge
def test_old_scan_support_hint_fires_and_stays_quiet():
    kb = H.load(helpers.WS)["kb"]
    assert H.load(helpers.WS)["problems"] == []
    entry = next(e for e in kb["entries"] if e["id"] == "R-B-OLD-SCAN-SUPPORT")
    assert entry["scope"] == "box" and entry["confidence"] == "low" and entry["title"].startswith("Hypothesis:")
    ids = lambda **kw: {h["id"] for h in H.evaluate(kb, _ctx(**kw), "box", None)}  # noqa: E731
    assert "R-B-OLD-SCAN-SUPPORT" in ids()
    assert "R-B-OLD-SCAN-SUPPORT" in ids(radar_old_share=0.6, radar_points=3)
    assert "R-B-OLD-SCAN-SUPPORT" not in ids(radar_old_share=0.59)
    assert "R-B-OLD-SCAN-SUPPORT" not in ids(radar_points=2)
    assert "R-B-OLD-SCAN-SUPPORT" in ids(radar_used_points=None)                   # gated on the old share only
    assert "R-B-OLD-SCAN-SUPPORT" not in ids(radar_old_share=None)


# ------------------------------------------------------------------------------------------------ k from the manifest


def _run_with_source(runs_dir, tmp_name, source_patch):
    d = helpers.private_copy(os.path.join(runs_dir, "sens"), tmp_name)
    path = os.path.join(d, "manifest.json")
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    m.setdefault("source", {}).update(source_patch)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(m, fh)
    return Store(os.path.dirname(d)).get(tmp_name)


def test_k_from_the_manifest_changes_the_used_set_and_is_labelled(runs_dir, run):
    r3 = _run_with_source(runs_dir, "k3", {"radar_accumulation": {"voxelizer_frames_per_sensor": 3}})
    fc = FrameContext(r3, SEQ, 4)
    base = FrameContext(run, SEQ, 4)
    assert fc.scan_params.frames_per_sensor == 3 and fc.scan_params.k_source == P.SOURCE_MANIFEST
    assert sum(float(v) for v in dcol(fc, "model_used")) < sum(float(v) for v in dcol(base, "model_used"))
    c = fc.clouds["radar"]
    used = dcol(fc, "model_used")
    for role in {float(ccol(c, "device_role")[j]) for j in range(c.k)}:
        scans = {float(ccol(c, "delta_t")[j]) for j in range(c.k) if used[j] and float(ccol(c, "device_role")[j]) == role}
        assert len(scans) <= 3
    sup = ST.box_stats(fc, fc.gts[0], "gt")["sensors"]["radar"]["scan_support"]
    assert sup["k"] == 3 and sup["k_label"].startswith("3 (manifest")


def test_malformed_manifest_k_falls_back_with_a_note(runs_dir):
    r = _run_with_source(runs_dir, "kbad", {"radar_accumulation": {"voxelizer_frames_per_sensor": "six"}})
    fc = FrameContext(r, SEQ, 4)
    sup = ST.box_stats(fc, fc.gts[0], "gt")["sensors"]["radar"]["scan_support"]
    assert sup["k"] == 6 and sup["k_source"] == "assumed (model default)" and "frames_per_sensor" in str(sup["k_note"])


# ------------------------------------------------------------------------------------------------ switch and faults


def test_switch_off_removes_the_columns_and_the_hint_inputs(run, disabled, server):
    fc = FrameContext(run, SEQ, 4)
    assert "scan_age" not in fc.derived_names("radar") and fc.derived("radar", "scan_age") is None
    st = ST.box_stats(fc, fc.gts[0], "gt")
    assert st["sensors"]["radar"]["scan_support"] is None
    ctx = ST.box_context(st)
    assert ctx["radar_used_points"] is None and ctx["radar_old_share"] is None and ctx["radar_points"] is not None
    fields = server.get("/runs/sens/sensors")["derived"]
    assert not {"scan_age", "model_used"} & {d["name"] for d in fields}
    data = server.get(f"/runs/sens/frames/{SEQ}/4/points?sensor=radar&format=json&max=3")
    assert "scan_age" not in data["columns"] and "range_m" in data["columns"]
    row = server.get(f"/runs/sens/frames/{SEQ}/4/boxes?kind=gt")["rows"][0]
    assert row["radar_used_pts"] is None and row["used_share"] is None


def test_a_kernel_exception_gives_nan_columns_and_a_status_and_nothing_else_breaks(run, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("simulated kernel bug")
    monkeypatch.setattr("gtdebug_backend.sensors.derived.scan_kernel.compute", boom)
    fc = FrameContext(run, SEQ, 4)
    age = dcol(fc, "scan_age")
    assert len(age) == fc.clouds["radar"].k and all(math.isnan(float(v)) for v in age)
    res = fc.scan_result("radar")
    assert res.failed and str(res.status).startswith("kernel_error: RuntimeError")
    assert all(math.isfinite(float(v)) for v in dcol(fc, "range_m"))            # the other columns are fine
    st = ST.box_stats(fc, fc.gts[0], "gt")
    sup = st["sensors"]["radar"]["scan_support"]
    assert sup["available"] is False and "kernel_error" in str(sup["status"]) and sup["used_share"] is None
    assert st["radar_points"] is not None and st["sensors"]["radar"]["doppler"]["n"] >= 0
    ctx = ST.box_context(st)
    assert ctx["radar_used_share"] is None and ctx["radar_points"] == st["radar_points"]


def test_stdlib_path_survives_a_kernel_exception_too(run, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("simulated kernel bug")
    prev = vec.set_enabled(False)
    try:
        monkeypatch.setattr("gtdebug_backend.sensors.derived.scan_kernel.compute", boom)
        fc = FrameContext(run, SEQ, 4)
        cols = fc.derived_columns("radar")
        assert all(math.isnan(v) for v in cols["scan_age"]) and "range_m" in cols
    finally:
        vec.set_enabled(prev)


def test_a_cloud_without_delta_t_is_unavailable_not_an_error(run):
    cloud = radar_cloud(run)
    cols = {k: v for k, v in cloud.cols.items() if k != "delta_t"}
    res = K.compute(K.model_columns(type("C", (), {"names": [n for n in cloud.names if n != "delta_t"], "cols": cols})), P.ScanParams())
    assert str(res.status).startswith(K.STATUS_MISSING) and all(math.isnan(float(v)) for v in res.model_used)


# ------------------------------------------------------------------------------------------------ radar attribute features


def test_radar_attribute_box_features_include_used_and_fresh_share(run):
    np = pytest.importorskip("numpy")
    assert FT.BOX_FEATURES[-2:] == ("used_share", "fresh_share") and {"used_share", "fresh_share"} <= set(FT.SEPARABLE_FEATURES)
    cloud = radar_cloud(run)
    cfg = {"corridor_half_width_m": 2.0, "fov_half_deg": 55.8, **FT.scan_cfg(run)}
    sc, status = FT.scan_cols(np, run, cloud, cfg)
    assert status is None and set(sc) == {"scan_age", "model_used"}
    fmat = np.zeros((cloud.k, 0), dtype=np.float32)
    cols = {"vr": np.asarray(ccol(cloud, "radial_velocity_over_ground"), dtype=np.float64), **sc}
    idx = np.arange(cloud.k)
    feats, _ = FT.box_values(np, cloud, idx, {"center": [10.0, 0.0, 0.0]}, fmat, cols, cfg, None)
    f = dict(zip(FT.BOX_FEATURES, feats, strict=True))
    assert f["used_share"] == pytest.approx(float(np.mean(sc["model_used"])), abs=1e-4)
    assert f["fresh_share"] == pytest.approx(float(np.mean(sc["scan_age"] <= 1)), abs=1e-4)
    feats0, _ = FT.box_values(np, cloud, idx, {"center": [10.0, 0.0, 0.0]}, fmat, {"vr": cols["vr"]}, cfg, None)
    assert dict(zip(FT.BOX_FEATURES, feats0, strict=True))["used_share"] is None             # unavailable, not an error


def test_radar_attribute_features_are_unavailable_when_switched_off_or_failing(run, monkeypatch):
    np = pytest.importorskip("numpy")
    cloud = radar_cloud(run)
    assert FT.scan_cols(np, run, cloud, {"scan_enabled": False}) == ({}, None)
    monkeypatch.setattr(FT.scan_kernel, "compute_np", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("x")))
    cols, status = FT.scan_cols(np, run, cloud, {"scan_enabled": True})
    assert cols == {} and str(status).startswith("kernel_error: ValueError")


def test_player_module_has_no_direct_dependency_on_the_scan_package():
    with open(player.__file__, encoding="utf-8") as fh:
        assert "radar_scans" not in fh.read()


def test_field_aliases_of_the_scan_package_agree_with_the_field_catalogue():
    from gtdebug_backend.sensors import fields as F
    for alias, target in P.FIELD_ALIASES.items():
        assert F.canonical(alias) == target
    assert set(P.MODEL_POINT_FIELDS) <= set(F.KNOWN_FIELDS) | {"x", "y", "z"}


def test_toggling_the_switch_on_a_cached_stdlib_context_is_safe(run, monkeypatch):
    prev = vec.set_enabled(False)
    try:
        fc = FrameContext(run, SEQ, 4)
        assert "scan_age" in fc.derived_columns("radar")
        off = {**scan_config(), "enabled": False}
        monkeypatch.setattr("gtdebug_backend.sensors.derived.scan_config", lambda: off)
        cols = fc.derived_columns("radar")
        assert "scan_age" not in cols and "model_used" not in cols and "range_m" in cols
        monkeypatch.undo()
        assert "scan_age" in fc.derived_columns("radar")
    finally:
        vec.set_enabled(prev)


def _record(saved: list, _tier: Any, _key: Any, **kw: Any) -> None:
    saved.append(kw.get("cols") or {})


def test_a_failed_kernel_result_is_not_persisted_on_either_path(run, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("simulated kernel bug")
    monkeypatch.setattr("gtdebug_backend.sensors.derived.scan_kernel.compute", boom)
    for np_on in (False, True):
        prev = vec.set_enabled(np_on)
        try:
            fc = FrameContext(run, SEQ, 4)
            saved: list[Any] = []
            monkeypatch.setattr(fc, "_persist", functools.partial(_record, saved))
            fc.derived_columns("radar")
            assert not any("scan_age" in c or "model_used" in c for c in saved)
        finally:
            vec.set_enabled(prev)


def test_box_summary_surfaces_a_no_valid_points_status():
    info = K.ScanResult(None, None, K.STATUS_NO_VALID)
    import array
    age = array.array("f", [0.0, 1.0])
    used = array.array("f", [0.0, 0.0])
    from gtdebug_backend.radar_scans import boxes as B
    s = B.box_scan_summary([0, 1], age, used, array.array("f", [0.0, 0.0]), info, P.ScanParams())
    assert s["status"] == K.STATUS_NO_VALID and s["used"] == 0 and s["used_share"] == 0.0


def test_run_list_row_carries_the_voxelizer_scans_per_sensor(run):
    base = run.summary_row()
    assert (base["radar_frames_per_sensor"], base["radar_frames_overridden"]) == (None, False)         # no record: unknown
    src = run.manifest.setdefault("source", {})
    try:
        src["radar_accumulation"] = {"voxelizer_frames_per_sensor": 3, "model_default": 6}
        row = run.summary_row()
        assert (row["radar_frames_per_sensor"], row["radar_frames_overridden"]) == (3, True)
        src["radar_accumulation"] = {"voxelizer_frames_per_sensor": 6, "model_default": 6}
        assert run.summary_row()["radar_frames_overridden"] is False
        src["radar_accumulation"] = {"voxelizer_frames_per_sensor": "x", "model_default": 6}
        assert run.summary_row()["radar_frames_per_sensor"] is None
    finally:
        src.pop("radar_accumulation", None)
