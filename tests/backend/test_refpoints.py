"""Reference-point distribution: grouping (all / learned / tracked / memory idle / radar), histogram bins and cells, the parked-radar
exclusion and its switch, the score filter, exact moments and interpolated percentiles, FOV shares, the frame cap, the job layer (progress,
cache, cancellation, content key), a slimmed run and the HTTP routes with the feature switch."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import threading
import time
from typing import Any

import helpers
import numpy as np
import pytest
import refpoints_helpers as H
from gtdebug_backend import ext
from gtdebug_backend.jobs import JobManager
from gtdebug_backend.jobs import core as JC
from gtdebug_backend.refpoints import aggregate as AG
from gtdebug_backend.refpoints import job as JOB
from gtdebug_backend.server import App, make_server
from gtdebug_backend.settings import registry as R
from gtdebug_backend.store import Store

WS = helpers.WS
S = JOB.settings_values()
F = H.FRAMES


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> str:
    d = str(tmp_path_factory.mktemp("refpoints_runs"))
    H.make_run(d, "rp")
    H.make_run(d, "rp_slim", with_tensors=False)
    H.make_run(d, "rp_noradar", radar=False)
    H.make_run(d, "rp_long", frames=12)
    return d


@pytest.fixture(scope="module")
def store(runs) -> Store:
    return Store(runs)


@pytest.fixture()
def reg(tmp_path):
    prev = R.set_registry(R.SettingsRegistry(WS, env={}, user_file=str(tmp_path / "u.toml")))
    yield R.registry()
    R.set_registry(prev)


def _doc(run, score_min: float | None = None, parked: bool = False, s: dict | None = None, cap: int | None = None) -> dict:
    """The document computed directly, no job layer."""
    spec = JOB.RefPointsSpec(run, score_min, parked, {**S, **(s or {})})
    return JOB.merge_chunks(run, spec.cfg, spec.frames_total, spec.frames_used,
                            [JOB.scan_chunk(run, u.seq or "", u.frames or (), spec.cfg) for u in spec.units], cap)


def _n(doc: dict, gid: str, scope: str = JOB.RUN_SCOPE) -> int:
    return doc["scopes"][scope][gid]["n"]


def _cells(d: dict, grid: dict) -> dict[tuple[float, float], int]:
    ny = grid["ny"]
    return {(grid["x"][0] + i // ny * grid["bin_m"], grid["y"][0] + i % ny * grid["bin_m"]): c for i, c in zip(d["bev"]["i"], d["bev"]["c"], strict=True)}


# ------------------------------------------------------------------------------------------------ grouping and bins


def test_groups_by_slot_kind_and_active_track(store):
    doc = _doc(store.get("rp"))
    assert [g["id"] for g in doc["groups"]] == ["all", "learned", "tracked", "tracked_any", "memory_idle", "radar"]
    # per frame: 3 unparked radar, 8 learned, 2 tracked + 2 idle memory (the idle ones sit at the origin: they are valid points)
    assert (_n(doc, "radar"), _n(doc, "learned"), _n(doc, "tracked"), _n(doc, "memory_idle")) == (3 * 2 * F, 8 * 2 * F, 2 * 2 * F, 2 * 2 * F)
    assert _n(doc, "tracked_any") == 2 * 2 * F                  # the two memory tracks; no learned / radar slot has a track here
    assert _n(doc, "all") == 15 * 2 * F                      # 16 slots minus the parked radar slot
    assert _n(doc, "learned", "sa") == 8 * F
    assert doc["frames"]["with_ref"] == 2 * F and doc["no_tensors"] is False and doc["notes"] == []


def test_bev_cells_and_1d_histograms(store):
    doc = _doc(store.get("rp"))
    grid = doc["grid"]
    cells = _cells(doc["scopes"]["sa"]["learned"], grid)
    assert cells == {(20.0 + k, 2.0): F for k in range(8)}   # one cell per learned slot, every frame
    h = doc["scopes"]["sa"]["learned"]["hist"]
    gx = grid["hists"]["x"]
    assert sum(h["x"]["counts"]) == 8 * F and h["x"]["under"] == h["x"]["over"] == 0
    assert h["x"]["counts"][int(20 - gx["lo"])] == F and h["y"]["counts"][int(2 - grid["hists"]["y"]["lo"])] == 8 * F
    assert h["z"]["counts"][int((0.5 + 5) / 0.25)] == 8 * F
    assert h["az"]["counts"][int((np.degrees(np.arctan2(2, 20)) + 180) // 2)] >= F        # the nearest learned slot
    assert sum(h["range"]["counts"]) == 8 * F
    assert len(grid["hists"]) == 5 and grid["nx"] == 288 and grid["ny"] == 96 and grid["x"] == [-96.0, 192.0]    # radar_detection_range


def test_moments_are_exact_and_percentiles_interpolate_within_a_bin(store):
    st = _doc(store.get("rp"))["scopes"]["sa"]["learned"]["stats"]
    xs = np.array([20.0 + k for k in range(8)])
    assert st["x"]["mean"] == pytest.approx(xs.mean()) and st["x"]["std"] == pytest.approx(xs.std())
    assert st["y"]["mean"] == pytest.approx(2.0) and st["y"]["std"] == pytest.approx(0.0, abs=1e-6)
    assert st["z"]["mean"] == pytest.approx(0.5)
    r = np.hypot(xs, 2.0)
    assert st["range"]["mean"] == pytest.approx(r.mean())
    for key, q in (("p5", 5), ("p50", 50), ("p95", 95)):
        assert abs(st["range"][key] - np.percentile(r, q)) <= 1.0          # bin width
        assert abs(st["x"][key] - np.percentile(xs, q)) <= 1.0
    assert st["x"]["p5"] <= st["x"]["p50"] <= st["x"]["p95"]


def test_the_empty_group_has_no_stats(store):
    doc = _doc(store.get("rp"), score_min=0.99)
    assert _n(doc, "all") == 0 and doc["scopes"]["sa"]["all"]["stats"]["x"] is None and doc["scopes"]["sa"]["all"]["bev"] == {"i": [], "c": []}
    assert doc["scopes"]["sa"]["all"]["fov"]["fc1"]["share"] is None


def test_hist_percentile_edges():
    c = np.array([2, 0, 4, 0, 1], dtype=np.int64)       # nb = 3 bins of width 1 from 0: 2 under, 0 / 4 / 0 inside, 1 over
    assert AG.hist_percentile(c, 0.0, 1.0, 0.1) == 0.0                 # inside the underflow: the lower grid edge
    assert AG.hist_percentile(c, 0.0, 1.0, 1.0) == 3.0                 # inside the overflow: the upper edge
    assert AG.hist_percentile(c, 0.0, 1.0, 0.5) == pytest.approx(1.0 + (3.5 - 2.0) / 4)
    assert AG.hist_percentile(np.zeros(5, dtype=np.int64), 0.0, 1.0, 0.5) is None


def test_points_outside_the_grid_are_counted_not_lost(store):
    g = AG.Grid(0.0, 10.0, -5.0, 5.0, -2.0, 2.0, 1.0)
    a = AG.Acc(g, {})
    a.add_points(np.array([[1.5, 0.5, 0.0], [20.0, 0.0, 0.0], [-3.0, 0.0, 9.0]], dtype=np.float32), {})
    d = a.detail()
    assert d["n"] == 3 and d["outside"] == 2 and d["bev"]["c"] == [1]
    assert d["hist"]["x"]["over"] == 1 and d["hist"]["x"]["under"] == 1 and d["hist"]["z"]["over"] == 1


# ------------------------------------------------------------------------------------------------ filters


def test_parked_radar_slots_are_left_out_unless_asked(store):
    run = store.get("rp")
    assert _n(_doc(run), "radar") == 3 * 2 * F
    d = _doc(run, parked=True)
    assert _n(d, "radar") == 4 * 2 * F and _n(d, "all") == 16 * 2 * F
    assert _cells(d["scopes"]["sa"]["radar"], d["grid"])[(0.0, 0.0)] >= F        # the parked slot sits at the origin
    assert (0.0, 0.0) not in _cells(_doc(run)["scopes"]["sa"]["radar"], d["grid"])


def test_score_filter_uses_the_final_layer(store):
    doc = _doc(store.get("rp"), score_min=0.5)
    # radar 0.9 (3 unparked), learned 0.9 for the first two slots, tracked 0.8, idle 0.2 -> only the first two kinds survive
    assert (_n(doc, "radar", "sa"), _n(doc, "learned", "sa"), _n(doc, "tracked", "sa"), _n(doc, "memory_idle", "sa")) == (3 * F, 2 * F, 2 * F, 0)
    assert _n(doc, "all", "sa") == 7 * F and doc["params"]["score_min"] == 0.5
    assert _n(_doc(store.get("rp"), score_min=0.0), "all") == 15 * 2 * F                  # 0 keeps every score


def test_fov_share_per_sector(store):
    d = _doc(store.get("rp"))["scopes"]["sa"]
    rad = d["radar"]["fov"]                                        # (10, 0), (11, 0) ahead; (-10, 0) behind
    assert rad["fc1"]["n"] == 2 * F and rad["radar-only"]["n"] == F
    assert rad["fc1"]["share"] == pytest.approx(2 / 3) and rad["radar-only"]["share"] == pytest.approx(1 / 3)
    assert d["learned"]["fov"]["fc1"]["share"] == 1.0 and d["learned"]["fov"]["radar-only"]["share"] == 0.0


def test_a_missing_tensor_is_reported_not_fatal(store, tmp_path):
    d = str(tmp_path / "r")
    H.make_run(d, "rp", frames=3)
    for i in range(3):                                            # drop the track ids of every frame: only 'all' keeps the memory slots
        bp = os.path.join(d, "rp", "tensors", "sa", f"{i:06d}")
        from gtdebug_backend.writer import write_tensor_bundle
        write_tensor_bundle(bp + ".bin", bp + ".idx.json", [t for t in H.tensors("sa", i) if t[0] != "q.track_id"])
    doc = _doc(Store(d).get("rp"))
    assert doc["frames"]["no_track"] == 3 and _n(doc, "tracked", "sa") == 0 and _n(doc, "all", "sa") == 15 * 3
    assert any("q.track_id" in n for n in doc["notes"])


# ------------------------------------------------------------------------------------------------ run shapes


def test_no_radar_group_means_no_radar_group_entry(store):
    run = store.get("rp_noradar")
    assert not JOB.status(run)["has_radar"] and "radar" not in [g["id"] for g in _doc(run)["groups"]]


def test_a_slimmed_run_has_no_tensors(store):
    run = store.get("rp_slim")
    assert JOB.probe(run) is False and JOB.status(run)["tensors"] is False
    doc = _doc(run)
    assert doc["no_tensors"] is True and doc["frames"]["no_ref"] == 2 * F and any("q.ref_point" in n for n in doc["notes"])
    assert JOB.RefPointsSpec(run, None, False, S).persist_result(doc) is False


def test_the_frame_cap_samples_with_a_stride(store):
    run = store.get("rp_long")                                      # 2 x 12 frames
    doc = _doc(run, s={"max_frames": 6})
    assert doc["params"]["stride"] == 4 and doc["frames"]["used"] == 6 and _n(doc, "learned", "sa") == 8 * 3     # frames 0, 4, 8
    assert any("every 4. frame" in n for n in doc["notes"])
    assert _doc(run, s={"max_frames": 0})["frames"]["used"] == 24


def test_slice_doc_gives_one_scope_and_the_run_as_reference(store):
    doc = _doc(store.get("rp"))
    run_view = JOB.slice_doc(doc, None)
    assert "scopes" not in run_view and run_view["scope"] is None and run_view["detail"]["learned"]["n"] == 8 * 2 * F and "reference" not in run_view
    sa = JOB.slice_doc(doc, "sa")
    assert sa["scope"] == "sa" and sa["detail"]["learned"]["n"] == 8 * F and "bev" in sa["detail"]["learned"]
    assert sa["reference"]["learned"]["n"] == 8 * 2 * F and "bev" not in sa["reference"]["learned"]
    assert [o["seq"] for o in sa["overview"]] == ["sa", "sb"] and sa["overview"][1]["groups"]["learned"]["stats"]["x"]["mean"] > \
        sa["overview"][0]["groups"]["learned"]["stats"]["x"]["mean"]               # sb is shifted forward
    json.dumps(sa)


# ------------------------------------------------------------------------------------------------ the job layer


def _manager() -> JobManager:
    return JobManager(concurrent=2, register=False)


def test_job_result_equals_the_direct_document_and_is_cached(store, monkeypatch):
    run = store.get("rp")
    monkeypatch.setattr(JC, "chunk_frames", lambda: 4)
    calls: list[str] = []
    real = JOB.scan_chunk
    monkeypatch.setattr(JOB, "scan_chunk", lambda r, s, f, c: (calls.append(f"{s}{f[0]}"), real(r, s, f, c))[1])
    m = _manager()
    out = m.serve(JOB.RefPointsSpec(run, None, False, S), wait_s=30.0)
    assert out.done and calls == ["sa0", "sa4", "sb0", "sb4"]
    assert out.value["scopes"] == _doc(run)["scopes"]
    n = len(calls)
    again = m.serve(JOB.RefPointsSpec(run, None, False, S), wait_s=0.0)
    assert again.done and again.tier == "ram" and len(calls) == n               # cached by the content key
    assert m.serve(JOB.RefPointsSpec(run, 0.5, False, S), wait_s=30.0).done and len(calls) > n    # another score filter is another key


def test_content_key_depends_on_every_parameter(store):
    run = store.get("rp")
    keys = {JOB.RefPointsSpec(run, a, b, {**S, **c}).key for a, b, c in
            [(None, False, {}), (0.3, False, {}), (0.5, False, {}), (None, True, {}), (None, False, {"bin_m": 2.0}), (None, False, {"max_frames": 4})]}
    assert len(keys) == 6
    assert JOB.RefPointsSpec(run, None, False, S).key == JOB.RefPointsSpec(run, None, False, S).key


def test_progress_and_cancel(store, monkeypatch):
    run = store.get("rp_long")
    monkeypatch.setattr(JC, "chunk_frames", lambda: 3)
    gate, entered = threading.Event(), threading.Event()
    real = JOB.scan_chunk
    seen = {"n": 0}

    def slow(r, s, f, c):
        seen["n"] += 1
        if seen["n"] == 3:
            entered.set()
            assert gate.wait(30)
        return real(r, s, f, c)
    monkeypatch.setattr(JOB, "scan_chunk", slow)
    m = _manager()
    spec = JOB.RefPointsSpec(run, None, False, S)
    out = m.serve(spec, wait_s=0.0)
    assert not out.done and out.job is not None
    assert entered.wait(30)
    pub = out.job.public()
    assert pub["kind"] == "refpoints" and pub["progress"]["total"] == 8 and pub["progress"]["done"] == 2
    m.cancel(out.job.id)
    gate.set()
    assert m.wait(out.job, 30)
    assert out.job.state == "cancelled" and seen["n"] <= 4                      # stopped at the next frame checkpoint, not run to the end
    assert m.lookup(JOB.RefPointsSpec(run, None, False, S)) is None             # no result of a cancelled job


def test_a_damaged_frame_is_counted_and_the_rest_goes_on(store, monkeypatch):
    run = store.get("rp")
    real = AG.frame_groups

    def flaky(r, s, i, c):
        if s == "sa" and i == 2:
            raise ValueError("bad frame")
        return real(r, s, i, c)
    monkeypatch.setattr(AG, "frame_groups", flaky)
    doc = _doc(run)
    assert doc["frames"]["bad"] == 1 and _n(doc, "learned", "sa") == 8 * (F - 1) and any("bad frame" in n for n in doc["notes"])


# ------------------------------------------------------------------------------------------------ routes


class _Server:
    def __init__(self, runs: str, tmp_path) -> None:
        self.srv = make_server(App(runs, str(tmp_path / "sessions"), os.path.join(WS, "frontend")), "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def get(self, path: str) -> tuple[int, Any]:
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, json.loads(body or b"null") if "json" in (r.getheader("Content-Type") or "") else body

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def srv(runs, tmp_path, monkeypatch):
    monkeypatch.setattr(JOB, "settings_values", lambda: dict(S))
    r = str(tmp_path / "runs")
    for k in ("rp", "rp_slim"):
        shutil.copytree(os.path.join(runs, k), os.path.join(r, k))
    s = _Server(r, tmp_path)
    yield s
    s.close()


def _data(s: _Server, q: str) -> tuple[int, Any]:
    for _ in range(60):
        st, body = s.get(f"/api/x/refpoints/data?{q}&wait=5")
        if st != 202:
            return st, body
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_routes(srv):
    st, info = srv.get("/api/x/refpoints")
    assert st == 200 and info["enabled"] is True and info["routes"]
    st, body = srv.get("/api/x/refpoints/status?run=rp")
    assert st == 200 and body["tensors"] is True and body["has_radar"] is True and body["frames_total"] == 2 * F
    st, body = _data(srv, "run=rp&seq=sb&score_min=0.5")
    assert st == 200 and body["scope"] == "sb" and body["detail"]["learned"]["n"] == 2 * F and body["params"]["score_min"] == 0.5
    st, body = _data(srv, "run=rp&include_parked=1")
    assert st == 200 and body["detail"]["radar"]["n"] == 4 * 2 * F
    st, body = srv.get("/api/x/refpoints/data?run=rp_slim")                    # answered at once, no job
    assert st == 200 and body["no_tensors"] is True


def test_route_errors(srv):
    assert srv.get("/api/x/refpoints/data")[0] == 400
    assert srv.get("/api/x/refpoints/data?run=nope")[0] == 404
    assert srv.get("/api/x/refpoints/data?run=rp&seq=zzz")[0] == 404
    assert srv.get("/api/x/refpoints/data?run=rp&score_min=abc")[0] == 400
    assert srv.get("/api/x/refpoints/data?run=rp&score_min=2")[0] == 400
    assert srv.get("/api/x/refpoints/bogus")[0] == 404


def test_the_switch_turns_the_routes_off(srv, monkeypatch):
    monkeypatch.setattr(JOB, "settings_values", lambda: {**S, "enabled": False})
    st, info = srv.get("/api/x/refpoints")
    assert st == 200 and info["enabled"] is False and info["routes"] == []
    assert srv.get("/api/x/refpoints/status?run=rp")[0] == 404 and srv.get("/api/x/refpoints/data?run=rp")[0] == 404


def test_settings_are_declared_with_defaults(reg):
    assert reg.get("refpoints.enabled") is True and reg.get("refpoints.bin_m") == 1.0 and reg.get("refpoints.max_frames") == 4000
    assert "refpoints" in ext.EXTENSIONS and ext.get("refpoints") is not None


# ------------------------------------------------------------------------------------------------ review fixes


def test_azimuth_180_is_a_regular_bin_never_overflow():
    g = AG.Grid(-10.0, 10.0, -10.0, 10.0, -1.0, 1.0, 1.0)
    a = AG.Acc(g, {"rear": (170.0, -170.0)})
    a.add_points(np.array([[-5.0, 0.0, 0.0], [-7.0, 0.0, 0.0]], dtype=np.float32), {"rear": (170.0, -170.0)})
    h = a.hist_json("az")
    assert h["over"] == 0 and h["under"] == 0 and h["counts"][0] == 2 and a.fov["rear"] == 2


def test_tracked_any_includes_learned_slots_with_a_track(store, tmp_path):
    d = str(tmp_path / "r")
    H.make_run(d, "rp", frames=2)
    from gtdebug_backend.writer import write_tensor_bundle
    for s in H.SEQS:
        for i in range(2):
            bp = os.path.join(d, "rp", "tensors", s, f"{i:06d}")
            t = [(n, dt, sh, ([-1] * 4 + [3] + [-1] * 7 + H.TRACKS) if n == "q.track_id" else v) for n, dt, sh, v in H.tensors(s, i)]
            write_tensor_bundle(bp + ".bin", bp + ".idx.json", t)
    doc = _doc(Store(d).get("rp"))
    assert _n(doc, "tracked", "sa") == 2 * 2 and _n(doc, "tracked_any", "sa") == 3 * 2


def test_unknown_slot_type_codes_fall_back_to_the_profile_kind(tmp_path):
    d = str(tmp_path / "r")
    H.make_run(d, "rp", frames=1)
    from gtdebug_backend.writer import write_tensor_bundle
    for s in H.SEQS:
        bp = os.path.join(d, "rp", "tensors", s, "000000")
        t = [(n, dt, sh, ([9] * 4 + [0] * 8 + [1] * 4) if n == "q.slot_type" else v) for n, dt, sh, v in H.tensors(s, 0)]
        write_tensor_bundle(bp + ".bin", bp + ".idx.json", t)
    assert _n(_doc(Store(d).get("rp")), "radar", "sa") == 3             # code 9 is unknown: the slot group says radar


def test_parked_longer_than_the_radar_group_and_a_mismatched_score_shape(tmp_path):
    from gtdebug_backend.writer import write_tensor_bundle
    d = str(tmp_path / "r")
    H.make_run(d, "rp", frames=2)
    for s in H.SEQS:
        for i in range(2):
            bp = os.path.join(d, "rp", "tensors", s, f"{i:06d}")
            t = []
            for n, dt, sh, v in H.tensors(s, i):
                if n == "r.prop.parked":
                    sh, v = [8], [0, 0, 0, 1, 1, 1, 1, 1]               # longer than the 4 radar slots: the rest is ignored
                if n == "q.layer.score" and s == "sb":
                    sh, v = [2, 5], [0.9] * 10                          # not [L, N]
                t.append((n, dt, sh, v))
            write_tensor_bundle(bp + ".bin", bp + ".idx.json", t)
    run = Store(d).get("rp")
    doc = _doc(run)
    assert _n(doc, "radar", "sa") == 3 * 2 and _n(doc, "learned", "sa") == 8 * 2
    doc = _doc(run, score_min=0.5)
    assert doc["frames"]["no_score"] == 2 and _n(doc, "all", "sb") == 0 and _n(doc, "all", "sa") > 0 and any("usable q.layer.score" in n for n in doc["notes"])


def test_merge_streams_sequences_and_caps_the_stored_heatmaps(store):
    run = store.get("rp")
    full = _doc(run)
    assert all("bev" in full["scopes"][s]["learned"] for s in H.SEQS) and all(o["heatmap"] for o in full["overview"])
    capped = _doc(run, cap=1)                                           # the first sequence fits, the second does not
    assert "bev" in capped["scopes"]["sa"]["learned"] and "bev" not in capped["scopes"]["sb"]["learned"]
    assert [o["heatmap"] for o in capped["overview"]] == [True, False] and "bev" in capped["scopes"][JOB.RUN_SCOPE]["learned"]
    assert capped["scopes"]["sb"]["learned"]["stats"] == full["scopes"]["sb"]["learned"]["stats"]
    assert any("no heatmap" in n for n in capped["notes"])


def test_the_dense_memory_estimate_refuses_a_huge_grid(store, monkeypatch):
    monkeypatch.setattr(JOB, "MAX_DENSE_BYTES", 1000)
    with pytest.raises(ValueError, match=r"refpoints\.bin_m"):
        JOB.RefPointsSpec(store.get("rp"), None, False, S)


def test_score_is_validated_before_the_no_tensors_answer(srv):
    assert srv.get("/api/x/refpoints/data?run=rp_slim&score_min=abc")[0] == 400


def test_reads_do_not_fill_the_interactive_tensor_cache(runs):
    from gtdebug_backend.store import TENSOR_CACHE
    run = Store(runs).get("rp_long")
    before = len(TENSOR_CACHE)
    JOB.scan_chunk(run, "sa", (0, 1, 2), JOB.RefPointsSpec(run, 0.5, False, S).cfg)
    assert len(TENSOR_CACHE) == before


def test_merge_refuses_chunks_of_a_sequence_that_are_not_contiguous(store):
    run = store.get("rp_long")
    spec = JOB.RefPointsSpec(run, None, False, {**S, "max_frames": 0})
    chunks = [JOB.scan_chunk(run, u.seq or "", u.frames or (), spec.cfg) for u in spec.units]
    assert len(chunks) == 2
    a, b = chunks
    with pytest.raises(ValueError, match="not contiguous"):
        JOB.merge_chunks(run, spec.cfg, 24, 24, [a, b, a])


def test_tracked_any_is_offered_only_with_memory_slots(store):
    assert "tracked_any" in [g["id"] for g in JOB.groups_of(store.get("rp"))]
    from types import SimpleNamespace

    from gtdebug_backend.refpoints.aggregate import available_groups
    r = SimpleNamespace(profile={"slot_groups": [{"kind": "learned", "count": 8, "start": 0, "id": "learned"}]})
    assert available_groups(r) == ["all", "learned"]
