"""W19 live what-if replay: synthetic engine (planted-cause expectations), the /api/x/live contract over HTTP, the
proxy to a model server (localhost only, no redirects) and graceful errors for unsupported interventions."""
import http.client
import http.server
import json
import math
import os
import threading
import unittest

from helpers import fixture_runs, needs_capture, synth_profile_runs, tmpdir
from gtdebug_backend.analysis import analyze_frame, params_from_query
from gtdebug_backend.live import SessionStore, protocol as P
from gtdebug_backend.live import proxy
from gtdebug_backend.live.synthetic import SyntheticEngine
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import Store

WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_runs: dict = {}
_lock = threading.Lock()


def live_runs() -> dict:
    """runs/x: synthetic explain run (seed 21, variant b, 1 sequence x 16 frames, planted FP causes); shared fixture
    cache (READ-ONLY)."""
    with _lock:
        if not _runs:
            _runs["runs_dir"] = fixture_runs({"x": dict(seed=21, variant="b", n_seq=1, n_frames=16, images=False,
                                                         quiet=True, profile="explain", explain=True)})
        return dict(_runs)


def planted(run, cause):
    return [x for x in run.manifest["synthetic"]["planted_causes"] if x["cause"] == cause]


def det_of(res, slot, key="detections"):
    src = res if key == "detections" else res["baseline"]
    return next((d for d in src["detections"] if d["slot"] == slot), None)


class SyntheticEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = Store(live_runs()["runs_dir"])
        cls.R = cls.store.get("x")
        cls.eng = SyntheticEngine(cls.store)
        cls.ss = SessionStore({"synthetic": cls.eng})

    def open(self, x=None, **kw):
        body = {"run": "x", "seq": "seq_0001"}
        body.update(kw if kw else {"frame": x["index"]})
        return self.ss.create(body, frames_of=self.eng.frames_of)["id"]

    def go(self, sid, ivs, watch=()):
        return self.ss.intervene(sid, {"interventions": ivs, "watch": list(watch)})

    def test_baseline_reproduces_the_bundle(self):
        """No intervention: output detections = the frame's detections above threshold, with the backend's metric
        matching status; empty diff."""
        p = params_from_query({})
        for idx in (0, 5, 11):
            sid = self.open(frame=idx)
            r = self.ss.baseline(sid, {})
            fr = self.R.frame("seq_0001", idx)
            want = {d["query"]: d for d in fr["detections"] if d["score"] >= 0.3}
            got = {d["slot"]: d for d in r["detections"]}
            self.assertEqual(set(got), set(want))
            ana = {a["id"]: a["status"] for a in analyze_frame(self.R, "seq_0001", idx, p)["det"]}
            for s, d in got.items():
                self.assertAlmostEqual(d["score"], want[s]["score"], places=3)
                self.assertEqual(d["det_id"], want[s]["id"])
                self.assertEqual(d["status"], ana[want[s]["id"]], (idx, s))
            self.assertEqual(sum(r["diff"]["n"].values()), 0)
            self.assertEqual(r["api_version"], P.API_VERSION)

    def test_fewer_queries_drop_their_detections(self):
        """disable_slots (fewer learned queries): the switched-off slots leave the output; the rest keep going."""
        sid = self.open(frame=4)
        base = self.ss.baseline(sid, {})
        learned = next(g for g in self.R.profile["slot_groups"] if g["kind"] == "learned")
        keep = learned["count"] // 2
        off = set(range(learned["start"] + keep, learned["start"] + learned["count"]))
        r = self.go(sid, [{"op": "disable_slots", "group": learned["id"], "keep": keep}])
        slots = {d["slot"] for d in r["detections"]}
        self.assertFalse(slots & off)
        self.assertEqual(slots, {d["slot"] for d in base["detections"] if d["slot"] not in off} & slots)
        self.assertTrue(any(x.get("op") == "disable_slots" for x in r.get("records", [])), r.get("records"))

    def test_identity_interventions_change_nothing(self):
        sid = self.open(frame=4)
        r = self.go(sid, [{"op": "scale_input", "target": "lidar", "scale": 1.0}, {"op": "score_threshold", "value": 0.3}])
        self.assertEqual(sum(r["diff"]["n"].values()), 0)

    def test_drop_radar_kills_radar_ghost(self):
        xs = planted(self.R, "radar_ghost")
        self.assertTrue(xs)
        for x in xs:
            for slots in ([x["slot"]], None):
                sid = self.open(x)
                r = self.go(sid, [{"op": "drop_input", "target": "radar", "slots": slots}], [x["slot"]])
                self.assertIsNotNone(det_of(r, x["slot"], "baseline"))
                self.assertIsNone(det_of(r, x["slot"]), (x, slots))
                self.assertIn(x["slot"], [e["slot"] for e in r["diff"]["vanished"]])
                self.assertLess(r["slots"][str(x["slot"])]["new"][-1]["score"], 0.05)
            # dropping lidar instead leaves the radar ghost alive
            r = self.go(self.open(x), [{"op": "drop_input", "target": "lidar", "slots": [x["slot"]]}])
            self.assertIsNotNone(det_of(r, x["slot"]))

    def test_drop_camera_kills_camera_only(self):
        for x in planted(self.R, "camera_only"):
            r = self.go(self.open(x), [{"op": "drop_input", "target": "camera_all", "slots": [x["slot"]]}])
            self.assertIsNone(det_of(r, x["slot"]), x)
            r = self.go(self.open(x), [{"op": "drop_input", "target": "radar", "slots": [x["slot"]]}])
            self.assertIsNotNone(det_of(r, x["slot"]), x)

    def test_clear_memory_kills_carryover(self):
        xs = planted(self.R, "memory_carryover")
        self.assertTrue(xs)
        for x in xs:
            r = self.go(self.open(x), [{"op": "clear_memory"}], [x["slot"]])
            self.assertIsNone(det_of(r, x["slot"]), x)
            self.assertFalse(r["slots"][str(x["slot"])]["kept_new"])
            r = self.go(self.open(x), [{"op": "reset_memory_slot", "slots": [x["slot"]]}])
            self.assertIsNone(det_of(r, x["slot"]), x)

    def test_no_boost_on_previous_frame_kills_carryover(self):
        """Range session [t-1, t]: without the active-track boost the dipped slot is not kept at t-1, so the carry-over
        FP at t loses its memory (temporal propagation)."""
        for x in planted(self.R, "memory_carryover"):
            sid = self.open(frames=[x["index"] - 1, x["index"]], focus=x["index"])
            r = self.go(sid, [{"op": "memory", "boost": False}], [x["slot"]])
            self.assertIsNone(det_of(r, x["slot"]), x)
            self.assertEqual(len(r["sequence"]), 1)
            self.assertEqual(r["sequence"][0]["index"], x["index"] - 1)

    def test_move_query_onto_gt_matches(self):
        xs = planted(self.R, "localization")
        self.assertTrue(xs)
        for x in xs:
            fr = self.R.frame(x["seq_id"], x["index"])
            d0 = next(d for d in fr["detections"] if d["query"] == x["slot"])
            g = min((g for g in fr["gt"] if g["cls"] == d0["cls"] and not g["ignore"]),
                    key=lambda g: math.dist(g["center"][:2], d0["center"][:2]))
            r = self.go(self.open(x), [{"op": "move_ref", "slot": x["slot"], "xyz": g["center"]}], [x["slot"]])
            self.assertEqual(det_of(r, x["slot"], "baseline")["status"], "FP")
            n = det_of(r, x["slot"])
            self.assertEqual((n["status"], n["gt_id"]), ("TP", g["id"]), x)
            self.assertIn(g["id"], [c["id"] for c in r["diff"]["gt_changes"] if c["status_new"] == "TP"])
            self.assertEqual(r["records"][0]["op"], "move_ref")
            self.assertTrue(r["records"][0]["snap"])

    def test_inject_query(self):
        x = planted(self.R, "localization")[0]
        fr = self.R.frame(x["seq_id"], x["index"])
        d0 = next(d for d in fr["detections"] if d["query"] == x["slot"])
        g = min((g for g in fr["gt"] if g["cls"] == d0["cls"]), key=lambda g: math.dist(g["center"][:2], d0["center"][:2]))
        sid = self.open(x)
        base = self.ss.baseline(sid, {})
        gstat = {gg["id"]: gg["status"] for gg in base["gt"]}
        self.assertEqual(gstat[g["id"]], "FN")
        r = self.go(sid, [{"op": "inject_query", "xyz": g["center"]}])
        rec = r["records"][0]
        learned = P.learned_slots(r_info(self.R))
        self.assertIn(rec["slot"], learned)
        scores = self.R.tensor("seq_0001", x["index"], "q.layer.score")
        N = self.R.num_slots
        final = list(scores.data[3 * N:4 * N])
        self.assertEqual(rec["slot"], min(learned, key=lambda s: (final[s], s)))  # lowest-score learned slot
        self.assertEqual(det_of(r, rec["slot"])["status"], "TP")
        self.assertEqual(r["diff"]["appeared"][0]["slot"], rec["slot"])
        # empty space: nothing appears
        r = self.go(sid, [{"op": "inject_query", "xyz": [150.0, 40.0, 0.8]}])
        self.assertEqual(r["diff"]["n"]["appeared"], 0)
        # on an existing TP: duplicate suppressed below threshold
        tp = next(d for d in base["detections"] if d["status"] == "TP" and d["score"] > 0.8)
        r = self.go(sid, [{"op": "inject_query", "xyz": tp["center"]}])
        self.assertEqual(r["diff"]["counts"]["fp"]["delta"], 0)
        self.assertEqual(r["records"][0]["suppressed_by"], tp["slot"])

    def test_block_attention_late_rise(self):
        xs = [x for x in planted(self.R, "late_selfattn") if x.get("partner_slot", -1) >= 0]
        self.assertTrue(xs)
        killed = 0
        for x in xs:
            r = self.go(self.open(x), [{"op": "block_attention", "pairs": [[x["slot"], x["partner_slot"]]]}], [x["slot"]])
            lay = r["slots"][str(x["slot"])]
            self.assertLess(lay["new"][-1]["score"], lay["base"][-1]["score"])
            self.assertAlmostEqual(lay["new"][0]["score"], lay["base"][0]["score"], delta=0.02)  # rise is in the last layer
            killed += det_of(r, x["slot"]) is None
        self.assertGreaterEqual(killed, len(xs) * 0.8)

    def test_post_processing(self):
        sid = self.open(frame=6)
        base = self.ss.baseline(sid, {})
        r = self.go(sid, [{"op": "score_threshold", "value": 0.6}])
        self.assertEqual(r["counts"]["detections"], sum(1 for d in base["detections"] if d["score"] >= 0.6))
        self.assertTrue(all(e["score_base"] < 0.6 for e in r["diff"]["vanished"]))
        self.assertIn("post-processing only", " ".join(r["notes"]))
        r = self.go(sid, [{"op": "top_k", "value": 5}])
        self.assertEqual(r["counts"]["detections"], 5)
        self.assertEqual(r["funnel"]["top_k"], 5)
        r = self.go(sid, [{"op": "memory", "size": 64}])
        self.assertEqual(r["memory"]["kept"], 64)
        self.assertEqual(r["diff"]["memory"]["n_removed"], self.R.num_memory - 64)

    def test_stride_ego_calibration(self):
        sid = self.open(frames=[4, 12], focus=12)
        r1 = self.go(sid, [{"op": "stride", "value": 1}])
        self.assertEqual(sum(r1["diff"]["n"].values()), 0)
        r = self.go(sid, [{"op": "stride", "value": 4}])
        self.assertEqual([s["index"] for s in r["sequence"]], [4, 8])
        self.assertIn("Hz equivalent", r["notes"][-1])
        mem0 = self.R.memory_start
        changed = [e["slot"] for e in r["diff"]["score_changed"]]
        self.assertTrue(changed)
        self.assertTrue(all(s >= mem0 for s in changed))  # only memory slots feel the stride
        r = self.go(sid, [{"op": "ego_perturb", "translation": [1.5, 0.0, 0.0], "yaw_deg": 1.0}])
        self.assertTrue(all(e["slot"] >= mem0 for e in r["diff"]["score_changed"] + r["diff"]["moved"]))
        self.assertGreater(r["diff"]["n"]["score_changed"] + r["diff"]["n"]["moved"], 0)
        r = self.go(sid, [{"op": "calib_perturb", "target": "lidar", "rotation_deg": [0, 0, 1.5]}])
        self.assertGreater(r["diff"]["n"]["score_changed"], 0)
        self.assertTrue(all(e["delta"] <= 0.02 for e in r["diff"]["score_changed"]))  # misalignment only removes evidence

    def test_unsupported_and_bad_interventions(self):
        sid = self.open(frame=3)
        with self.assertRaises(P.InterventionError):
            self.go(sid, [{"op": "teleport"}])
        with self.assertRaises(P.InterventionError):
            self.go(sid, [{"op": "drop_input", "target": "sonar"}])
        with self.assertRaises(P.InterventionError):
            self.go(sid, [{"op": "stride", "value": 2}])  # needs a range session
        with self.assertRaises(P.UnsupportedIntervention) as cm:
            self.go(sid, [{"op": "memory", "size": 10_000}])
        self.assertIn("static", cm.exception.reason)
        pr = synth_profile_runs()
        st = Store(pr["runs_dir"])
        eng = SyntheticEngine(st)
        ss = SessionStore({"synthetic": eng})
        s2 = ss.create({"run": pr["nontemporal"], "seq": "seq_0001", "frame": 2}, frames_of=eng.frames_of)["id"]
        for iv, why in (({"op": "clear_memory"}, "temporal memory"), ({"op": "drop_input", "target": "radar"}, "no radar")):
            with self.assertRaises(P.UnsupportedIntervention) as cm:
                ss.intervene(s2, {"interventions": [iv]})
            self.assertIn(why, cm.exception.reason)

    def test_history_undo_compare_export_sweep(self):
        x = planted(self.R, "radar_ghost")[0]
        sid = self.open(x)
        a = self.go(sid, [{"op": "drop_input", "target": "radar", "slots": [x["slot"]]}])
        b = self.go(sid, [{"op": "drop_input", "target": "lidar", "slots": [x["slot"]]}])
        h = self.ss.history(sid)["history"]
        self.assertEqual([e["id"] for e in h], [a["history_id"], b["history_id"]])
        c = self.ss.compare(sid, a["history_id"], b["history_id"])
        self.assertIn(x["slot"], [e["slot"] for e in c["diff"]["appeared"]])  # radar-dropped (a) -> lidar-dropped (b)
        ex = self.ss.export(sid)
        self.assertEqual(ex["kind"], "gtdebug.live.session")
        self.assertEqual(len(ex["history"]), 2)
        json.dumps(ex)
        u = self.ss.undo(sid)
        self.assertEqual(u["undone"], b["history_id"])
        self.assertEqual(len(self.ss.history(sid)["history"]), 1)
        sw = self.ss.sweep(sid, {"slot": x["slot"], "variants": [
            {"label": "baseline", "interventions": []},
            {"label": "drop radar", "interventions": [{"op": "drop_input", "target": "radar", "slots": [x["slot"]]}]},
            {"label": "drop lidar", "interventions": [{"op": "drop_input", "target": "lidar", "slots": [x["slot"]]}]}]})
        sc = {r["label"]: r["slot"]["score_new"] for r in sw["rows"]}
        self.assertLess(sc["drop radar"], 0.05)
        self.assertGreater(sc["drop lidar"], 0.3)
        self.assertEqual(len(self.ss.history(sid)["history"]), 1)  # sweeps are not stored


def r_info(run):
    from gtdebug_backend.live.synthetic import run_info
    return run_info(run)


# ---------------------------------------------------------------------------------------------------- HTTP / proxy
class _Http:
    def __init__(self, port):
        self.port = port

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, (json.loads(raw) if raw else None)


class LiveApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = App(live_runs()["runs_dir"], os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.h = _Http(cls.srv.server_address[1])

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def test_contract(self):
        st, info = self.h.req("GET", "/api/x/live/")
        self.assertEqual(st, 200)
        self.assertEqual(info["api_version"], P.API_VERSION)
        self.assertIn("inject_query", info["ops"])
        self.assertIn("synthetic", info["engines"])
        self.assertIn("model", info["engines"])
        st, s = self.h.req("POST", "/api/x/live/sessions", {"run": "x", "seq": "seq_0001", "frames": [2, 5], "focus": 5})
        self.assertEqual(st, 200, s)
        self.assertEqual((s["engine"], s["focus"], s["frames"]), ("synthetic", 5, [2, 3, 4, 5]))
        for k in ("num_slots", "feature_maps", "slot_groups", "memory_size", "score_threshold"):
            self.assertIn(k, s["model"])
        sid = s["id"]
        st, b = self.h.req("GET", f"/api/x/live/sessions/{sid}/baseline")
        self.assertEqual(st, 200)
        st, r = self.h.req("POST", f"/api/x/live/sessions/{sid}/intervene",
                           {"interventions": [{"op": "drop_input", "target": "radar"}], "watch": [0], "label": "no radar"})
        self.assertEqual(st, 200, r)
        for k in ("detections", "gt", "counts", "funnel", "memory", "baseline", "diff", "slots", "records", "params",
                  "interventions", "history_id", "timing_ms", "notes"):
            self.assertIn(k, r)
        for k in ("appeared", "vanished", "moved", "score_changed", "matching_changed", "gt_changes", "counts", "n"):
            self.assertIn(k, r["diff"])
        self.assertEqual(len(r["slots"]["0"]["new"]), self.app.store.get("x").num_layers)
        self.assertLess(r["timing_ms"], 1000)
        st, hist = self.h.req("GET", f"/api/x/live/sessions/{sid}/history")
        self.assertEqual(hist["history"][0]["label"], "no radar")
        st, e = self.h.req("GET", f"/api/x/live/sessions/{sid}/history/{r['history_id']}")
        self.assertEqual(e["history_id"], r["history_id"])
        st, ex = self.h.req("GET", f"/api/x/live/sessions/{sid}/export")
        self.assertEqual((st, ex["kind"]), (200, "gtdebug.live.session"))
        st, u = self.h.req("POST", f"/api/x/live/sessions/{sid}/undo", {})
        self.assertEqual(st, 200)
        st, u = self.h.req("POST", f"/api/x/live/sessions/{sid}/undo", {})
        self.assertEqual((st, u["error"]["code"]), (409, "conflict"))
        st, d = self.h.req("DELETE", f"/api/x/live/sessions/{sid}")
        self.assertEqual(st, 200)
        st, d = self.h.req("GET", f"/api/x/live/sessions/{sid}")
        self.assertEqual(st, 404)

    def test_errors(self):
        st, s = self.h.req("POST", "/api/x/live/sessions", {"run": "x", "seq": "seq_0001", "frame": 3})
        sid = s["id"]
        st, e = self.h.req("POST", f"/api/x/live/sessions/{sid}/intervene", {"interventions": [{"op": "nope"}]})
        self.assertEqual((st, e["error"]["code"]), (400, "bad_intervention"))
        st, e = self.h.req("POST", f"/api/x/live/sessions/{sid}/intervene", {"interventions": [{"op": "memory", "size": 99999}]})
        self.assertEqual((st, e["error"]["code"]), (422, "unsupported_intervention"))
        self.assertEqual(e["error"]["details"]["op"], "memory")
        st, e = self.h.req("POST", "/api/x/live/sessions", {"run": "x", "seq": "nope", "frame": 3})
        self.assertEqual(st, 404)
        st, e = self.h.req("POST", "/api/x/live/sessions", {"run": "x", "seq": "seq_0001", "frame": 999})
        self.assertEqual(st, 404)
        st, e = self.h.req("POST", "/api/x/live/sessions", {"run": "x", "seq": "seq_0001", "frame": 3, "engine": "gpu"})
        self.assertEqual(st, 400)
        st, e = self.h.req("GET", "/api/x/live/sessions/..%2Fetc/history")
        self.assertIn(st, (400, 403, 404))

    @needs_capture
    def test_proxy_to_model_server(self):
        """engine "model": every call is forwarded to the model server (here an in-process gtdebug_live server whose
        engine is the synthetic one); the backend only talks to the configured loopback URL."""
        import sys
        cap = os.path.join(WS, "adapters", "capture")
        if cap not in sys.path:
            sys.path.insert(0, cap)  # the model server's safety module reuses gtdebug_capture
        from gtdebug_live.server import LiveServer

        class FakeModel(SyntheticEngine):
            name = "model"

        eng = FakeModel(self.app.store)
        ls = LiveServer(SessionStore({"model": eng}), frames_of=eng.frames_of)
        _t, port = ls.serve_background("127.0.0.1", 0)
        st_ = self.app.ext_state.setdefault("live", {})
        try:
            st_["config"] = {"model_server_url": f"http://127.0.0.1:{port}"}
            st, hl = self.h.req("GET", "/api/x/live/health")
            self.assertTrue(hl["ok"], hl)
            st, s = self.h.req("POST", "/api/x/live/sessions", {"engine": "model", "run": "x", "seq": "seq_0001", "frame": 2})
            self.assertEqual(st, 200, s)
            self.assertEqual(s["engine"], "model")
            st, r = self.h.req("POST", f"/api/x/live/sessions/{s['id']}/intervene", {"interventions": [{"op": "clear_memory"}]})
            self.assertEqual((st, r["engine"]), (200, "model"))
            st, e = self.h.req("POST", f"/api/x/live/sessions/{s['id']}/intervene", {"interventions": [{"op": "x"}]})
            self.assertEqual((st, e["error"]["code"]), (400, "bad_intervention"))
            st, lst = self.h.req("GET", "/api/x/live/sessions")
            self.assertIn(s["id"], [x["id"] for x in lst["sessions"]])
            # non-localhost URL refused before any connection
            st_["config"] = {"model_server_url": "http://10.1.2.3:8790"}
            st, e = self.h.req("POST", f"/api/x/live/sessions/{s['id']}/intervene", {"interventions": []})
            self.assertEqual((st, e["error"]["code"]), (403, "live_refused"))
            st, hl = self.h.req("GET", "/api/x/live/health")
            self.assertFalse(hl["ok"])
            # nothing listening -> 503
            st_["config"] = {"model_server_url": "http://127.0.0.1:9"}
            st, e = self.h.req("POST", "/api/x/live/sessions", {"engine": "model", "run": "x", "seq": "seq_0001", "frame": 2})
            self.assertEqual((st, e["error"]["code"]), (503, "live_unavailable"))
        finally:
            st_.pop("config", None)
            ls.shutdown()

    def test_proxy_refuses_redirects(self):
        hits = []

        class Redirect(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                hits.append(self.path)
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:9/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Redirect)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            cfg = {"live": {"model_server_url": f"http://127.0.0.1:{srv.server_address[1]}", "timeout_s": 5},
                   "valid": True, "error": None, "path": ""}
            with self.assertRaises(proxy.Upstream) as cm:
                proxy.request(cfg, "GET", ["health"])
            self.assertEqual(cm.exception.status, 302)
            self.assertEqual(hits, ["/v1/health"])
        finally:
            srv.shutdown()
            srv.server_close()


class ProxyConfigTests(unittest.TestCase):
    def test_validate_url(self):
        ok = ["http://127.0.0.1:8790", "http://localhost:1", "https://[::1]:8790", "http://127.0.0.2"]
        bad = ["http://10.0.0.1:8790", "http://gpu-host:8790", "ftp://127.0.0.1", "http://user:pw@127.0.0.1:8790",
               "http://127.0.0.1:8790/?x=1", "", None, "http://"]
        for u in ok:
            self.assertTrue(proxy.validate_url(u)[0], u)
        for u in bad:
            self.assertFalse(proxy.validate_url(u)[0], u)
        self.assertTrue(proxy.validate_url("http://gpu-host:8790", allow_remote=True)[0])
        self.assertFalse(proxy.validate_url("http://u:p@gpu-host:8790", allow_remote=True)[0])

    def test_config_file(self):
        d = tmpdir()
        p = os.path.join(d, "live.toml")
        with open(p, "w") as f:
            f.write('[live]\nmodel_server_url = "http://192.168.1.5:8790"\n')
        st = {"config_path": p}
        cfg = proxy.load_config(WS, st)
        self.assertFalse(cfg["valid"])
        self.assertIn("allow_remote", cfg["error"])
        with self.assertRaises(proxy.LiveRefused):
            proxy.request(cfg, "GET", ["health"])
        with open(p, "w") as f:
            f.write('[live]\nmodel_server_url = "http://192.168.1.5:8790"\nallow_remote = true\n')
        os.utime(p, (1, 1))
        self.assertTrue(proxy.load_config(WS, st)["valid"])
        # the shipped config is valid and loopback
        cfg = proxy.load_config(WS, {})
        self.assertTrue(cfg["valid"], cfg)
        self.assertFalse(cfg["live"]["allow_remote"])

    def test_path_segments_are_checked(self):
        cfg = {"live": {"model_server_url": "http://127.0.0.1:9"}, "valid": True, "error": None, "path": ""}
        for seg in ("..", "a/b", ""):
            with self.assertRaises(proxy.LiveRefused):
                proxy.request(cfg, "GET", ["sessions", seg])


if __name__ == "__main__":
    unittest.main()
