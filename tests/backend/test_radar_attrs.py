"""Radar attribute analysis (W40): the debug-column seam in the sensor player, box statistics, the background job, separability,
hypotheses, the extension routes. Procedural fixtures only (tools/synth/radar_attrs_synth.py)."""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
from typing import Any

import helpers
import pytest
import radar_attrs_helpers as RH
from gtdebug_backend.jobs.core import manager
from gtdebug_backend.jobs.kinds import run_signature
from gtdebug_backend.radar_attrs import features as FT
from gtdebug_backend.radar_attrs import job as JOB
from gtdebug_backend.radar_attrs import presets as PR
from gtdebug_backend.radar_attrs import separability as SEP
from gtdebug_backend.sensors import vec
from gtdebug_backend.sensors.derived import frame_context
from gtdebug_backend.sensors.points import load_cloud
from gtdebug_backend.sensors.stats import box_stats
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import Store
from gtdebug_backend.studies.stats import auroc as ref_auroc
from gtdebug_backend.writer import write_tensor_bundle

SEQ = "seq_0001"
DEBUG = ["radial_velocity", "signal_to_noise_ratio", "azimuth_angle_quality", "elevation_angle_quality",
         "radial_distance_and_velocity_quality", "radial_velocity_range_min", "radial_velocity_range_max"]


class Srv:
    def __init__(self, runs: str, tmp: str) -> None:
        self.srv = make_server(App(runs, os.path.join(tmp, "sessions"), os.path.join(helpers.WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def call(self, method: str, path: str, body: Any = None, headers: dict | None = None) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        data = None if body is None else json.dumps(body)
        c.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, (json.loads(raw) if "json" in (r.getheader("Content-Type") or "") and raw else raw)

    def get(self, path: str) -> tuple[int, Any]:
        return self.call("GET", path)

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture(scope="module")
def runs_dir() -> str:
    return RH.radar_runs()


@pytest.fixture(scope="module")
def store(runs_dir):
    return Store(runs_dir)


@pytest.fixture()
def server(runs_dir, tmp_path):
    s = Srv(runs_dir, str(tmp_path))
    yield s
    s.close()


@pytest.fixture()
def fresh_jobs():
    """A private job manager per test (results of other tests never answer this one)."""
    from gtdebug_backend.jobs.core import JobManager, set_manager
    prev = set_manager(JobManager(register=False))
    yield
    set_manager(prev)


def rewrite_tensors(run_dir: str, seq: str, index: int, edit) -> None:
    """Change the tensors of one frame: ``edit({name: (dtype, shape, bytes)})`` may alter the dict in place."""
    base = os.path.join(run_dir, "tensors", seq, f"{index:06d}")
    with open(base + ".idx.json", encoding="utf-8") as fh:
        idx = json.load(fh)["tensors"]
    with open(base + ".bin", "rb") as fh:
        blob = fh.read()
    t = {n: (e["dtype"], e["shape"], blob[e["offset"]:e["offset"] + e["nbytes"]]) for n, e in idx.items()}
    edit(t)
    write_tensor_bundle(base + ".bin", base + ".idx.json", [(n, d, s, b) for n, (d, s, b) in t.items()])


# ------------------------------------------------------------------------------------------------ P1: the seam


def test_debug_columns_join_the_points_and_the_player_lists_them(store, server):
    run = store.get("ra")
    c = load_cloud(run, SEQ, 3, "radar")
    assert c is not None and set(c.debug_names) == set(DEBUG) and c.debug_note is None
    assert c.names == ["x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model"]
    assert all(len(c.cols[n]) == c.k for n in DEBUG)
    st, doc = server.get(f"/api/x/player/runs/ra/frames/{SEQ}/3/points?sensor=radar&format=json&max=20")
    assert st == 200
    kinds = dict(zip(doc["available"], doc["available_kinds"], strict=True))
    assert all(kinds[n] == "debug" for n in DEBUG) and kinds["rcs"] == "raw"
    st, summ = server.get(f"/api/x/player/runs/ra/frames/{SEQ}/3/summary")
    assert set(summ["sensors"]["radar"]["debug_fields"]) == set(DEBUG)


def test_debug_fields_work_in_hist_scatter_where_and_group_by(server):
    base = f"/api/x/player/runs/ra/frames/{SEQ}/5/stats"
    st, h = server.get(f"{base}/hist?sensor=radar&field=signal_to_noise_ratio&bins=10")
    assert st == 200 and h["n"] > 0 and sum(h["counts"]) == h["n"]
    st, sc = server.get(f"{base}/scatter?sensor=radar&x=range_m&y=signal_to_noise_ratio&group=azimuth_angle_quality")
    assert st == 200 and sc
    st, filtered = server.get(f"{base}/hist?sensor=radar&field=rcs&where=signal_to_noise_ratio:15:")
    st0, unfiltered = server.get(f"{base}/hist?sensor=radar&field=rcs")
    assert st == 200 and st0 == 200 and filtered != unfiltered
    st, _grouped = server.get(f"{base}/hist?sensor=radar&field=rcs&group=radial_distance_and_velocity_quality")
    assert st == 200
    st, p = server.get(f"/api/x/player/runs/ra/frames/{SEQ}/5/point?sensor=radar&i=0")
    assert st == 200 and {d["name"] for d in p["debug"]} == set(DEBUG) and p["debug_label"].startswith("debug fields")


def test_a_run_without_debug_data_is_unchanged(store, server):
    run = store.get("ra_nodebug")
    c = load_cloud(run, SEQ, 3, "radar")
    assert c is not None and c.debug_names == () and c.debug_note is None
    _st, summ = server.get(f"/api/x/player/runs/ra_nodebug/frames/{SEQ}/3/summary")
    assert "debug_fields" not in summ["sensors"]["radar"] and "debug_note" not in summ["sensors"]["radar"]
    _st, p = server.get(f"/api/x/player/runs/ra_nodebug/frames/{SEQ}/3/point?sensor=radar&i=0")
    assert "debug" not in p
    fc = frame_context(run, SEQ, 3)
    assert "radar_attrs" not in box_stats(fc, fc.gts[0], "gt")["sensors"]["radar"]


def test_a_k_mismatch_or_a_missing_tensor_adds_no_columns_and_never_raises(runs_dir, tmp_path):
    d = helpers.private_copy(os.path.join(runs_dir, "ra_two"), "x1")
    rewrite_tensors(d, SEQ, 4, lambda t: t.update({"s0.radar.debug": ("f32", [1, 7], t["s0.radar.debug"][2][:28])}))   # K mismatch
    rewrite_tensors(d, SEQ, 5, lambda t: t.pop("s0.radar.debug"))                                                       # missing
    run = Store(os.path.dirname(d)).get("x1")
    bad = load_cloud(run, SEQ, 4, "radar")
    assert bad is not None and bad.debug_names == () and "not merged" in (bad.debug_note or "")
    gone = load_cloud(run, SEQ, 5, "radar")
    assert gone is not None and gone.debug_names == () and "missing" in (gone.debug_note or "")
    ok = load_cloud(run, SEQ, 6, "radar")
    assert ok is not None and len(ok.debug_names) == 7
    srv = Srv(os.path.dirname(d), str(tmp_path))
    try:
        for i in (4, 5):
            st, doc = srv.get(f"/api/x/player/runs/x1/frames/{SEQ}/{i}/points?sensor=radar&format=json&max=5")
            assert st == 200 and "signal_to_noise_ratio" not in doc["available"]
            st, summ = srv.get(f"/api/x/player/runs/x1/frames/{SEQ}/{i}/summary")
            assert st == 200 and "debug_note" in summ["sensors"]["radar"]
        st, s = srv.get("/api/x/player/runs/x1/sensors")
        assert st == 200 and s["sensors"][0]["debug_first_frame"]["shape"][1] == 7
    finally:
        srv.close()


def test_a_points_column_wins_a_name_clash(runs_dir):
    d = helpers.private_copy(os.path.join(runs_dir, "ra_two"), "x2")
    mp = os.path.join(d, "manifest.json")
    with open(mp, encoding="utf-8") as fh:
        m = json.load(fh)
    radar = next(s for s in m["model"]["sensors"] if s["id"] == "radar")
    radar["debug_fields"] = ["rcs", *radar["debug_fields"][1:]]
    with open(mp, "w", encoding="utf-8") as fh:
        json.dump(m, fh)
    run = Store(os.path.dirname(d)).get("x2")
    c = load_cloud(run, SEQ, 3, "radar")
    assert c is not None and "rcs" not in c.debug_names
    ref = load_cloud(Store(runs_dir).get("ra_two"), SEQ, 3, "radar")
    assert ref is not None and list(c.cols["rcs"]) == list(ref.cols["rcs"])


def test_box_stats_radar_attrs_has_the_planted_values(store):
    """Fixed expectations of the fixture (seed 1, seq_0001 frame 6, the lead car track 1: 7 points, strong SNR, quality (3, 3, 2))."""
    run = store.get("ra")
    fc = frame_context(run, SEQ, 6)
    box = next(g for g in fc.gts if g["track_id"] == 1)
    s = box_stats(fc, box, "gt")["sensors"]["radar"]["radar_attrs"]
    assert set(s) == set(DEBUG)
    snr = s["signal_to_noise_ratio"]
    assert snr["n"] == 7 and snr["nan_share"] == 0.0
    assert snr["median"] == pytest.approx(22.01, abs=0.01) and snr["p10"] == pytest.approx(19.65, abs=0.01)
    assert snr["p90"] == pytest.approx(25.43, abs=0.01)
    az = s["azimuth_angle_quality"]
    assert (az["median"], az["p10"], az["p90"]) == (2.0, 2.0, 3.0)


# ------------------------------------------------------------------------------------------------ separability maths


def test_auroc_ks_and_integer_detection():
    np = FT.require_numpy()
    rg = np.random.default_rng(3)
    a, b = rg.normal(1.0, 1.0, 400), rg.normal(0.0, 1.0, 300)
    assert SEP.auroc(np, a, b) == pytest.approx(ref_auroc(a.tolist(), b.tolist()), abs=1e-12)
    ai, bi = np.round(a), np.round(b)                                                   # many ties
    assert SEP.auroc(np, ai, bi) == pytest.approx(ref_auroc(ai.tolist(), bi.tolist()), abs=1e-12)
    assert SEP.auroc(np, a, a) == pytest.approx(0.5, abs=0.01) and SEP.ks(np, a, a) == 0.0
    assert SEP.ks(np, np.array([0.0, 1.0]), np.array([5.0, 6.0])) == 1.0
    assert SEP.auroc(np, a[:0], b) is None
    assert SEP.is_integer_valued(np, np.array([0.0, 1.0, 3.0, np.nan])) and not SEP.is_integer_valued(np, a)


def test_distribution_uses_one_bin_per_value_for_integer_flags():
    np = FT.require_numpy()
    d = SEP.distribution(np, {"A": np.array([0.0, 0.0, 1.0]), "B": np.array([3.0, 3.0, 2.0, 3.0])})
    assert d is not None and d["integer"] and d["values"] == [0.0, 1.0, 2.0, 3.0]
    assert d["groups"]["A"]["hist"] == [2, 1, 0, 0] and d["groups"]["B"]["hist"] == [0, 0, 1, 3]
    assert d["groups"]["B"]["cdf"][-1] == 1.0


# ------------------------------------------------------------------------------------------------ the job


def summarize(store, run_key: str, body: dict | None = None, s: dict | None = None) -> dict:
    run = store.get(run_key)
    o = {"sensor": "radar", "dist_thr": 2.0, "score_thr": 0.3, "a": "", "b": "", "where": "", "selection": [], **(body or {})}
    spec = JOB.RadarAttrsSpec(run, o, list(body.get("selection", []) if body else []), run_signature(run), s)
    job = manager().submit(spec)
    assert manager().wait(job, 300), "radar attribute job did not finish"
    assert job.state == "done", job.error
    got = manager().lookup(spec)
    assert got is not None
    return got[0]


def test_vegetation_is_separated_by_snr_and_quality_and_spray_by_point_count(store, fresh_jobs):
    doc = summarize(store, "ra")
    assert doc["mode"] == "gt" and doc["params"]["a"] == "FP:pedestrian" and doc["params"]["b"] == "TP:pedestrian"
    by = {r["attr"]: r for r in doc["separability"]["ranking"]}
    assert by["signal_to_noise_ratio"]["sep"] >= 0.9 and by["signal_to_noise_ratio"]["direction"] == "B higher"
    assert by["radial_distance_and_velocity_quality"]["sep"] >= 0.9 and by["count_cv"]["sep"] >= 0.9
    assert by["signal_to_noise_ratio"]["kind"] == "debug" and by["rcs"]["model_input"] is True
    assert "z" not in by
    assert "signal_to_noise_ratio" in doc["dataset_candidates"] and "rcs" not in doc["dataset_candidates"]
    rows = [r for r in doc["separability"]["rows"] if r["attr"] == "signal_to_noise_ratio"]
    assert {r["bin"] for r in rows} >= {"all", "0-20", "20-40", "40-80", "80+"}
    q = doc["dist"]["points"]["azimuth_angle_quality"]                     # a flag: one bin per value (point level)
    assert q["integer"] and q["values"] == [0.0, 1.0, 2.0, 3.0]
    spray = summarize(store, "ra", {"a": "FP:car", "b": "TP:car"})
    sp = {r["attr"]: r for r in spray["separability"]["ranking"]}
    assert sp["n_pts"]["sep"] >= 0.9 and sp["n_pts"]["direction"] == "B higher"


def test_hypotheses_recover_the_planted_false_positives_without_flagging_real_pedestrians(store, fresh_jobs):
    doc = summarize(store, "ra")
    pre = {p["id"]: p for p in doc["presets"]}
    assert all(p["label_note"].startswith("hypothesis") and p["applicable"] for p in pre.values())
    veg = pre["vegetation_like"]["headline"]
    assert veg["target"]["group"] == "FP:pedestrian" and veg["target"]["n"] > 100
    assert veg["target"]["rate"] >= 0.9 and veg["control"]["group"] == "TP:pedestrian" and veg["control"]["rate"] <= 0.1
    spray = pre["spray_few_points"]
    assert spray["hits"]["FP:car"]["rate"] >= 0.9 and spray["headline"]["control"]["rate"] <= 0.1
    assert pre["spray_weak"]["hits"]["FP:car"]["rate"] >= 0.3 and pre["spray_weak"]["headline"]["control"]["rate"] <= 0.1
    assert "signal_to_noise_ratio" in pre["vegetation_like"]["where"]       # relative to the TP pedestrians, never a fixed dB value


def test_fewer_than_five_sequences_give_no_interval(store, fresh_jobs):
    two = summarize(store, "ra_two")
    assert two["separability"]["ci"]["available"] is False and two["separability"]["ci"]["reason"].startswith("n/a")
    assert all(r["ci"] is None for r in two["separability"]["rows"])
    six = summarize(store, "ra")
    assert six["separability"]["ci"]["available"] is True
    lo, hi = next(r for r in six["separability"]["ranking"] if r["attr"] == "signal_to_noise_ratio")["ci"]
    assert 0.0 <= lo <= hi <= 0.2                                           # AUROC(FP vs TP) is low: TP pedestrians are stronger


def test_without_ground_truth_the_groups_are_selection_other_and_background(store, fresh_jobs):
    sel = [{"seq": q, "start_index": 0, "end_index": 39, "track_id": 10} for q in ("seq_0001", "seq_0002", "seq_0003")]
    doc = summarize(store, "ra_nogt", {"selection": sel})
    ids = {g["id"] for g in doc["groups"]}
    assert doc["mode"] == "nogt" and ids == {"selection", "other", "bg"}
    assert doc["params"]["a"] == "selection" and doc["params"]["b"] == "other"
    by = {r["attr"]: r for r in doc["separability"]["ranking"]}
    assert by["signal_to_noise_ratio"]["sep"] >= 0.8
    assert {p["id"]: p for p in doc["presets"]}["vegetation_like"]["target"] == "selection"
    nosel = summarize(store, "ra_nogt")
    assert {g["id"] for g in nosel["groups"]} == {"other", "bg"} and nosel["params"]["a"] == "other"


def test_the_background_group_compares_by_point(store, fresh_jobs):
    doc = summarize(store, "ra", {"a": "FP:pedestrian", "b": "bg"})
    assert doc["params"]["unit"] == "points" and any("point-level" in n for n in doc["notes"])
    assert doc["separability"]["ranking"]


def test_a_run_without_debug_fields_says_so_and_still_analyses_the_points(store, fresh_jobs):
    doc = summarize(store, "ra_nodebug")
    assert any("no capture-only radar debug fields" in n for n in doc["notes"])
    assert not [f for f in doc["fields"] if f["kind"] == "debug"] and doc["dataset_candidates"] == []
    assert any(r["attr"] == "rcs" for r in doc["separability"]["ranking"])


def test_the_result_is_cached_and_a_changed_run_misses(store, runs_dir, fresh_jobs):
    run = store.get("ra_two")
    o = {"sensor": "radar", "dist_thr": 2.0, "score_thr": 0.3, "a": "", "b": "", "where": "", "selection": []}
    spec = JOB.RadarAttrsSpec(run, o, [], run_signature(run))
    assert manager().lookup(spec) is None
    summarize(store, "ra_two")
    again = JOB.RadarAttrsSpec(run, o, [], run_signature(run))
    assert manager().lookup(again) is not None and again.key == spec.key
    other = JOB.RadarAttrsSpec(run, {**o, "where": "n_pts:3:"}, [], run_signature(run))
    assert other.key != spec.key and other.unit_key == spec.unit_key             # a new question re-merges, it does not re-scan
    d = helpers.private_copy(os.path.join(runs_dir, "ra_two"), "x3")
    rewrite_tensors(d, SEQ, 2, lambda t: t.pop("s0.radar.debug"))
    changed = Store(os.path.dirname(d)).get("x3")
    assert JOB.RadarAttrsSpec(changed, o, [], run_signature(changed)).key != spec.key


def test_one_failing_sequence_is_an_error_entry_not_a_failed_job(store, monkeypatch, fresh_jobs):
    real = FT.scan_sequence

    def flaky(run, seq, cfg, selection):
        if seq == "seq_0002":
            raise RuntimeError("simulated unreadable sequence")
        return real(run, seq, cfg, selection)
    monkeypatch.setattr(FT, "scan_sequence", flaky)
    doc = summarize(store, "ra_two")
    assert doc["errors"] == [{"seq": "seq_0002", "error": "RuntimeError: simulated unreadable sequence"}]
    assert doc["sequences"] == ["seq_0001"] and doc["groups"]


def test_a_run_without_a_radar_sensor_is_a_clear_bad_request(runs_dir, server):
    st, body = server.call("POST", "/api/x/radar_attrs/runs/ra/summary", {"sensor": "lidar"})
    assert st == 400 and "no radar sensor" in body["error"]["message"]


def test_numpy_is_required_with_a_clear_error(monkeypatch):
    monkeypatch.setattr(vec, "_enabled", False)
    with pytest.raises(RuntimeError, match="needs numpy"):
        FT.require_numpy()


def test_the_settings_are_declared_and_valid():
    from gtdebug_backend.settings.registry import SettingsRegistry
    reg = SettingsRegistry(helpers.WS)
    schema = reg.schema()
    mine = {k for k in schema if k.startswith("radar_attrs.")}
    assert {"radar_attrs.points_per_group", "radar_attrs.road_band_m", "radar_attrs.range_bins", "radar_attrs.bootstrap_n",
            "radar_attrs.exclude_fields", "radar_attrs.veg_static_share"} <= mine
    assert not [e for e in reg.errors if "radar_attrs" in json.dumps(e)]
    assert set(JOB.settings_values()) == {k.split(".", 1)[1] for k in mine}


# ------------------------------------------------------------------------------------------------ the routes


def test_catalogue_summary_points_and_track_routes(server):
    st, cat = server.get("/api/x/radar_attrs/runs/ra/catalogue")
    assert st == 200 and cat["has_debug"] and cat["sensors"][0]["id"] == "radar" and "rcs" in cat["model_input_fields"]
    st, none = server.get("/api/x/radar_attrs/runs/ra_nodebug/catalogue")
    assert st == 200 and not none["has_debug"]
    st, nf = server.get("/api/x/radar_attrs/runs/ra/points?x=range_m&y=signal_to_noise_ratio")
    assert st == 404 and "summary" in nf["error"]["message"]
    body = {"wait": 0, "force": True}
    st, _pending = server.call("POST", "/api/x/radar_attrs/runs/ra_two/summary", body)
    assert st in (200, 202)                                                    # 202 while the job runs in the background
    deadline = time.time() + 300
    doc: Any = None
    while time.time() < deadline:
        st, doc = server.call("POST", "/api/x/radar_attrs/runs/ra_two/summary", {"wait": 5})
        if st == 200:
            break
        assert st == 202 and doc["status"] == "pending" and doc["job"]["kind"] == "radar_attrs"
    assert st == 200 and doc["run"] == "ra_two" and doc["label"].startswith("hypothesis")
    st, pts = server.get("/api/x/radar_attrs/runs/ra_two/points?x=range_m&y=signal_to_noise_ratio&unit=boxes&max=50")
    assert st == 200 and set(pts["groups"]) >= {"TP:car", "FP:pedestrian"} and len(pts["groups"]["TP:car"][0]) == 5
    assert all(len(v) <= 50 for v in pts["groups"].values())
    st, tr = server.get("/api/x/radar_attrs/runs/ra_two/track?seq=seq_0001&track=10")
    assert st == 200 and tr["frames"] and len(tr["features"]["n_pts"]) == len(tr["frames"]) == len(tr["fields"]["signal_to_noise_ratio"])
    assert all(g.startswith("FP") for g in tr["groups"])
    st, _bad = server.get("/api/x/radar_attrs/runs/ra_two/track?seq=seq_0001")
    assert st == 400
    st, _bad = server.call("POST", "/api/x/radar_attrs/runs/ra_two/summary", {"where": "snr"})
    assert st == 400


def test_post_requests_from_another_origin_are_refused(server):
    st, body = server.call("POST", "/api/x/radar_attrs/runs/ra_two/summary", {"wait": 0},
                           {"Origin": "http://attacker.example", "Host": f"127.0.0.1:{server.port}"})
    assert st == 403 and "cross-origin" in body["error"]["message"]
    st, _ = server.call("POST", "/api/x/radar_attrs/runs/ra_two/summary", {"wait": 0},
                        {"Origin": f"http://127.0.0.1:{server.port}"})
    assert st in (200, 202)


def test_presets_apply_where_syntax_and_report_missing_columns():
    np = FT.require_numpy()
    t = {"cols": {"n_pts": np.array([1.0, 5.0, np.nan])}, "seq": np.array([0, 0, 0])}
    mask = PR.hit_mask(np, t, "n_pts:2:")
    assert mask is not None and mask.tolist() == [False, True, False]
    assert PR.hit_mask(np, t, "nope:1:") is None


def test_the_aeb_scenarios_get_debug_quality_fields_only_on_request(tmp_path):
    """tools/synth/aeb_scenarios.py: opt-in; the points, the frames and so every AEB result are the same with or without it."""
    import aeb_scenarios as AS
    plain = AS.generate(str(tmp_path / "a" / "aeb_veg"), "known_negative_vegetation_ped")
    dbg = AS.generate(str(tmp_path / "b" / "aeb_veg"), "known_negative_vegetation_ped", debug=True)
    a, b = Store(str(tmp_path / "a")).get("aeb_veg"), Store(str(tmp_path / "b")).get("aeb_veg")
    ca, cb = load_cloud(a, "seq_0001", 20, "radar"), load_cloud(b, "seq_0001", 20, "radar")
    assert ca is not None and cb is not None and ca.debug_names == () and set(cb.debug_names) == set(AS.DEBUG_FIELDS)
    assert all(list(ca.cols[n]) == list(cb.cols[n]) for n in ca.names)
    assert a.frame("seq_0001", 20) == b.frame("seq_0001", 20)
    # the planted cause: the vegetation-like pedestrian's points carry poor quality flags
    veg = [i for i in range(cb.k) if abs(float(cb.cols["y"][i]) - 2.2) < 0.6]
    assert len(veg) == 3 and {float(cb.cols["azimuth_angle_quality"][i]) for i in veg} == {0.0}
    assert plain != dbg


# ------------------------------------------------------------------------------------------------ review fixes


def test_scatter_points_are_found_with_the_default_and_resolved_questions_and_a_selection(server):
    """M1: the tab sends the question of its summary request to GET points (not the resolved a / b); a selection travels as JSON."""
    st, _ = server.call("POST", "/api/x/radar_attrs/runs/ra_two/summary", {"sensor": "radar", "where": "  n_pts:2:  ", "wait": 120})
    assert st == 200
    q = "x=range_m&y=signal_to_noise_ratio&unit=boxes"
    st, pts = server.get(f"/api/x/radar_attrs/runs/ra_two/points?{q}&sensor=radar&where=n_pts:2:")
    assert st == 200 and pts["groups"]
    st, pts = server.get(f"/api/x/radar_attrs/runs/ra_two/points?{q}&sensor=radar&where=%20n_pts:2:%20")
    assert st == 200                                                           # whitespace does not change the question
    st, _ = server.get(f"/api/x/radar_attrs/runs/ra_two/points?{q}&sensor=radar&where=n_pts:2:&a=FP:pedestrian&b=TP:pedestrian")
    assert st == 404                                                           # a different question: not computed yet
    sel = [{"seq": "seq_0001", "start_index": 0, "end_index": 39, "track_id": 10}]
    st, _ = server.call("POST", "/api/x/radar_attrs/runs/ra_nogt/summary", {"selection": sel, "wait": 120})
    assert st == 200
    import urllib.parse
    js = urllib.parse.quote(json.dumps(sel))
    st, pts = server.get(f"/api/x/radar_attrs/runs/ra_nogt/points?{q}&selection={js}")
    assert st == 200 and "selection" in pts["groups"]
    st, _ = server.get(f"/api/x/radar_attrs/runs/ra_nogt/points?{q}")
    assert st == 404
    st, _ = server.get(f"/api/x/radar_attrs/runs/ra_nogt/points?{q}&selection=%5Bnot-json")
    assert st == 400


def test_dataset_candidates_need_a_stable_interval(store, fresh_jobs):
    """M2: with fewer than 5 sequences the interval is n/a (stable None): no candidate is recommended."""
    two = summarize(store, "ra_two")
    assert any(r["sep"] >= 0.7 and r["kind"] == "debug" for r in two["separability"]["ranking"])
    assert two["dataset_candidates"] == []
    assert "signal_to_noise_ratio" in summarize(store, "ra")["dataset_candidates"]


def test_the_point_sample_is_uniform_over_time_not_biased_to_late_frames():
    """M3: a reservoir sample keeps early and late rows alike (the old thinning favoured the frames added last)."""
    np = FT.require_numpy()
    rng = np.random.default_rng(5)
    smp = FT._Samples(np, 1000, rng)
    for frame in range(400):
        smp.add(np.column_stack([np.full(100, float(frame)), np.arange(100.0)]))
    a = smp.result()
    assert a.shape[0] == 1000
    assert abs(float(a[:, 0].mean()) - 199.5) < 20                              # uniform: mean 199.5, sd about 3.6
    assert abs(float((a[:, 0] < 200).mean()) - 0.5) < 0.06
    again = FT._Samples(np, 1000, np.random.default_rng(5))
    for frame in range(400):
        again.add(np.column_stack([np.full(100, float(frame)), np.arange(100.0)]))
    assert (again.result() == a).all()                                          # deterministic for a seed


def test_where_filters_the_scatter_rows_and_a_point_level_comparison_says_it_ignores_it(store, server, fresh_jobs):
    """M4."""
    doc = summarize(store, "ra", {"where": "n_pts:6:"})
    cols = doc["scatter"]["box_cols"]
    ip = cols.index("n_pts")
    rows = [r for g in doc["scatter"]["boxes"].values() for r in g]
    assert rows and all(r[ip] is not None and r[ip] >= 6 for r in rows)
    assert not any("applies to the box tables only" in n for n in doc["notes"])
    pt = summarize(store, "ra", {"a": "FP:pedestrian", "b": "bg", "where": "n_pts:6:"})
    assert pt["params"]["unit"] == "points" and any("applies to the box tables only" in n for n in pt["notes"])


def test_a_debug_radial_velocity_enables_the_derived_doppler_residual(runs_dir, server):
    """m1: the merged debug columns feed the derived physics (documented): the residual exists only with the debug Doppler."""
    q = f"/frames/{SEQ}/5/points?sensor=radar&format=json&fields=ego_comp_residual_mps,ego_doppler_mps&max=2000"
    st, with_dbg = server.get(f"/api/x/player/runs/ra{q}")
    st2, without = server.get(f"/api/x/player/runs/ra_nodebug{q}")
    assert st == 200 and st2 == 200
    vals = [r[with_dbg["columns"].index("ego_comp_residual_mps")] for r in with_dbg["rows"]]
    assert any(v is not None for v in vals)
    nvals = [r[without["columns"].index("ego_comp_residual_mps")] for r in without["rows"]] if "ego_comp_residual_mps" in without["columns"] else []
    assert all(v is None for v in nvals)


def test_a_debug_name_equal_to_a_derived_field_is_skipped_with_one_note(runs_dir):
    d = helpers.private_copy(os.path.join(runs_dir, "ra_two"), "x4")
    mp = os.path.join(d, "manifest.json")
    with open(mp, encoding="utf-8") as fh:
        m = json.load(fh)
    radar = next(s for s in m["model"]["sensors"] if s["id"] == "radar")
    radar["debug_fields"] = ["ego_doppler_mps", *radar["debug_fields"][1:]]
    with open(mp, "w", encoding="utf-8") as fh:
        json.dump(m, fh)
    c = load_cloud(Store(os.path.dirname(d)).get("x4"), SEQ, 3, "radar")
    assert c is not None and "ego_doppler_mps" not in c.debug_names and len(c.debug_names) == 6
    assert c.debug_note is not None and c.debug_note.count("ego_doppler_mps") == 1


def test_aliased_debug_names_are_sent_when_asked_for(server):
    """m2: fields=snr,v_r finds the canonical columns."""
    st, doc = server.get(f"/api/x/player/runs/ra/frames/{SEQ}/3/points?sensor=radar&format=json&fields=snr,rcs&max=5")
    assert st == 200 and "signal_to_noise_ratio" in doc["columns"] and "rcs" in doc["columns"]


def test_a_multi_frame_query_counts_nan_for_a_frame_without_the_debug_tensor(runs_dir, tmp_path):
    """m3: one frame of the sequence has no debug tensor (or a K mismatch): the sequence-wide histogram still works."""
    d = helpers.private_copy(os.path.join(runs_dir, "ra_two"), "x5")
    rewrite_tensors(d, SEQ, 7, lambda t: t.pop("s0.radar.debug"))
    rewrite_tensors(d, SEQ, 8, lambda t: t.update({"s0.radar.debug": ("f32", [1, 7], t["s0.radar.debug"][2][:28])}))
    srv = Srv(os.path.dirname(d), str(tmp_path))
    try:
        st, h = srv.get(f"/api/x/player/runs/x5/frames/{SEQ}/3/stats/hist?sensor=radar&field=signal_to_noise_ratio&scope=seq&max_frames=40")
        assert st == 200 and h["frames"] == 40 and h["n"] > 0 and h["nan"] > 0
        st, _sc = srv.get(f"/api/x/player/runs/x5/frames/{SEQ}/3/stats/scatter?sensor=radar&x=range_m&y=signal_to_noise_ratio&scope=seq&max_frames=40")
        assert st == 200
    finally:
        srv.close()


def test_a_track_is_looked_up_in_one_id_namespace(server):
    """m4: detection track ids and ground-truth track ids are different namespaces; kind selects one."""
    st, det = server.get("/api/x/radar_attrs/runs/ra_two/track?seq=seq_0001&track=10&kind=det")
    st2, gt = server.get("/api/x/radar_attrs/runs/ra_two/track?seq=seq_0001&track=10&kind=gt")
    assert st == 200 and st2 == 200 and det["kind"] == "det" and gt["kind"] == "gt"
    assert det["frames"] and all(g.startswith("FP") or g.startswith("TP") for g in det["groups"])
    assert all(g.startswith(("TP", "FN")) or not g for g in gt["groups"])
    assert det["groups"] != gt["groups"] or not gt["frames"]
    st, _bad = server.get("/api/x/radar_attrs/runs/ra_two/track?seq=seq_0001&track=10&kind=x")
    assert st == 400


def test_integer_valued_fields_keep_a_real_value_as_the_box_median():
    """m5: the lower median of a flag is a flag value (0 / 1 / 2), a float field keeps the ordinary median."""
    np = FT.require_numpy()
    sub = np.array([[0.0, 1.5], [1.0, 2.5], [1.0, 3.5], [0.0, 4.5]], dtype=np.float32)
    med = FT._medians(np, sub)
    assert float(med[0]) == 0.0 and float(med[1]) == pytest.approx(3.0)
    nan_col = np.array([[np.nan, 1.5], [np.nan, 2.5]], dtype=np.float32)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m2 = FT._medians(np, nan_col)
    assert np.isnan(m2[0]) and float(m2[1]) == pytest.approx(2.0)


def test_the_merge_caps_rows_over_the_whole_run(store):
    """m6: points_per_group and max_box_rows bound the merged tables (all sequences), not only each sequence."""
    run = store.get("ra")
    s = {**JOB.settings_values(), "max_box_rows": 60, "points_per_group": 250}
    o = {"sensor": "radar", "dist_thr": 2.0, "score_thr": 0.3, "a": "", "b": "", "where": "", "selection": []}
    cfg = JOB.unit_config(run, o, JOB.settings_values())
    units = [JOB.scan_one(run, q, cfg, []) for q in run.seq_frames]
    assert sum(len(u["groups"]["TP:pedestrian"]["rows"]) for u in units) > 60       # the whole-run cap really binds
    doc = JOB.merge_units(run, o, s, units)
    g = {x["id"]: x for x in doc["groups"]}
    assert all(x["n_rows"] <= 60 for x in doc["groups"]) and g["TP:pedestrian"]["n_rows"] == 60
    assert doc["separability"]["ranking"][0]["n_a"] <= 60 and doc["separability"]["ranking"][0]["n_b"] <= 60


def test_malformed_selections_are_dropped_or_refused_not_server_errors():
    from gtdebug_backend.radar_attrs.groups import normalize_selection
    assert normalize_selection([{"seq": "s", "start_index": float("inf")}]) == []
    import pytest
    from gtdebug_backend.ext import radar_attrs as ext
    from gtdebug_backend.store import BadRequest
    with pytest.raises(BadRequest):
        ext._body(b"[" * 100_000 + b"]" * 100_000)
