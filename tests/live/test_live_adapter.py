"""adapters/live (gtdebug.live/1): protocol validation and diff, engine-agnostic sessions, the stdlib server (localhost
only, Host-header guard, output root), the weights-unchanged guard and the model engine's pure planning, all with fakes
(no torch)."""
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from gtdebug_capture.explain.attrib import ParameterChangedError
from gtdebug_capture.safety import SafetyError
from gtdebug_live import protocol as P
from gtdebug_live import model_engine as ME
from gtdebug_live.routes import dispatch
from gtdebug_live.safety import OutputRoot, WeightGuard, check_bind_host, is_loopback
from gtdebug_live.server import LiveServer
from gtdebug_live.sessions import MAX_SESSIONS, SessionError, SessionStore, parse_spec

N, L = 10, 2


def info(temporal=True, radar=True, self_attention=True):
    fms = [{"id": "cam_a", "group": "camera"}, {"id": "lidar_s4", "group": "lidar"}]
    if radar:
        fms.append({"id": "radar", "group": "radar"})
    groups = [{"id": "radar", "kind": "radar", "start": 0, "count": 2}, {"id": "learned", "kind": "learned", "start": 2, "count": 6}]
    if temporal:
        groups.append({"id": "memory", "kind": "memory", "start": 8, "count": 2})
    return P.model_info(num_slots=N, num_layers=L, classes=["car", "ped"], feature_maps=fms, slot_groups=groups,
                        memory_start=8 if temporal else N, memory_size=2 if temporal else 0, temporal=temporal,
                        self_attention=self_attention, score_threshold=0.3, top_k=N,
                        bev_range={"x": [-50, 100], "y": [-40, 40], "z": [-5, 5]})


BASE = [0.05, 0.6, 0.9, 0.2, 0.01, 0.4, 0.7, 0.02, 0.55, 0.35]
GT = [{"id": 0, "cls": 0, "center": [10.0, 0.0, 0.0]}, {"id": 1, "cls": 0, "center": [30.0, 5.0, 0.0]},
      {"id": 2, "cls": 1, "center": [60.0, -5.0, 0.0], "ignore": True}]


def state(scores, centers=None, active=None):
    centers = centers or [[10.0 * n, 0.0, 0.0] for n in range(N)]
    return {"scores": list(scores), "layer_scores": [[s * 0.5 for s in scores], list(scores)], "centers": centers,
            "sizes": [[4, 2, 1.5]] * N, "yaws": [0.0] * N, "cls": [0] * N, "active": active or [False] * 8 + [True, True],
            "gt": GT, "det_ids": {n: 100 + n for n in range(N)}, "records": [], "notes": []}


class FakeEngine:
    """scale_input to 0 multiplies the slot scores by 0.1; inject sets the lowest learned slot to 0.8."""

    name = "fake"

    def __init__(self):
        self.closed = []
        self.calls = 0

    def describe(self):
        return {"engine": self.name}

    def open(self, spec):
        if spec["run"] != "r":
            raise SessionError("unknown run", 404, "not_found")
        return NS(info=info(), unsupported={"calib_perturb": "fake engine cannot"}, notes=["fake"], spec=spec)

    def close(self, ctx):
        self.closed.append(ctx.spec["focus"])

    def evaluate(self, ctx, frame, norm, params):
        self.calls += 1
        s = list(BASE)
        recs = []
        for n in norm:
            if n["op"] == "scale_input":
                for k in (n["slots"] if n["slots"] is not None else range(N)):
                    s[k] *= 0.1 + 0.9 * n["scale"]
            if n["op"] == "inject_query":
                r = min(P.learned_slots(ctx.info), key=lambda k: (s[k], k))
                s[r] = 0.8
                recs.append({"op": "inject_query", "slot": r})
        st = state(s)
        st["records"] = recs
        st["frame"] = frame
        return st


class ProtocolTests(unittest.TestCase):
    def test_every_op_normalises(self):
        ivs = [{"op": "drop_input", "target": "radar", "slots": [1, 1]}, {"op": "scale_input", "target": "lidar_s4", "scale": 0.5},
               {"op": "clear_memory"}, {"op": "reset_memory_slot", "slots": [8]}, {"op": "move_ref", "slot": 3, "xyz": [5, 1]},
               {"op": "inject_query", "xyz": [20, 2, 0.8], "cls": 1}, {"op": "score_threshold", "value": 0.5},
               {"op": "top_k", "value": 3}, {"op": "memory", "size": 1, "boost": False}, {"op": "stride", "value": 2},
               {"op": "ego_perturb", "translation": [0.5, 0, 0], "yaw_deg": 1}, {"op": "calib_perturb", "target": "camera_all", "rotation_deg": [0, 0, 1]},
               {"op": "block_attention", "pairs": [[2, 3]], "symmetric": False}]
        out = P.normalize(ivs, info(), has_range=True)
        self.assertEqual([n["op"] for n in out][:2], ["scale_input", "scale_input"])
        self.assertEqual(out[0]["slots"], [1])
        self.assertEqual(out[0]["maps"], [2])
        self.assertEqual(out[0]["scope"], "focus")   # slot-targeted
        self.assertEqual(out[1]["scope"], "all")     # global input drop applies to every replayed frame
        self.assertEqual(out[4]["xyz"], [5.0, 1.0, 0.0])
        self.assertEqual(out[6]["scope"], "post")
        self.assertEqual(out[11]["maps"], [0])
        for n in out:
            self.assertIsInstance(P.describe(n), str)
        p = P.post_params(out, info())
        self.assertEqual((p["score_threshold"], p["top_k"], p["memory_size"], p["memory_boost"], p["stride"]), (0.5, 3, 1, False, 2))
        self.assertEqual(len(P.replay_ops(out)), len(out) - 2)

    def test_errors(self):
        bad = [({"op": "nope"}, P.InterventionError), ({"op": "drop_input", "target": "sonar"}, P.InterventionError),
               ({"op": "drop_input", "target": "radar", "slots": [99]}, P.InterventionError),
               ({"op": "reset_memory_slot", "slots": [3]}, P.InterventionError),
               ({"op": "memory", "size": 3}, P.UnsupportedIntervention), ({"op": "memory"}, P.InterventionError),
               ({"op": "stride", "value": 2}, P.InterventionError), ({"op": "move_ref", "slot": 1, "xyz": [500, 0, 0]}, P.InterventionError),
               ({"op": "block_attention", "pairs": [[2, 2]]}, P.InterventionError), ({"op": "top_k", "value": 0}, P.InterventionError),
               ({"op": "score_threshold", "value": float("nan")}, P.InterventionError),
               ({"op": "ego_perturb", "translation": [9, 0, 0]}, P.InterventionError),
               ({"op": "calib_perturb", "target": "lidar", "rotation_deg": [0, 0, 30]}, P.InterventionError),
               ("x", P.InterventionError)]
        for iv, exc in bad:
            with self.assertRaises(exc, msg=iv):
                P.normalize([iv], info())
        with self.assertRaises(P.InterventionError):
            P.normalize([{"op": "top_k", "value": 2}, {"op": "top_k", "value": 3}], info())
        with self.assertRaises(P.InterventionError):
            P.normalize([{"op": "clear_memory"}] * 40, info())
        with self.assertRaises(P.InterventionError):
            P.normalize({"op": "clear_memory"}, info())

    def test_unsupported_names_the_reason(self):
        with self.assertRaises(P.UnsupportedIntervention) as cm:
            P.normalize([{"op": "clear_memory"}], info(temporal=False))
        self.assertIn("temporal memory", cm.exception.reason)
        with self.assertRaises(P.UnsupportedIntervention) as cm:
            P.normalize([{"op": "drop_input", "target": "radar"}], info(radar=False))
        self.assertIn("no radar feature map", cm.exception.reason)
        with self.assertRaises(P.UnsupportedIntervention) as cm:
            P.normalize([{"op": "block_attention", "pairs": [[1, 2]]}], info(self_attention=False))
        with self.assertRaises(P.UnsupportedIntervention) as cm:
            P.normalize([{"op": "calib_perturb", "target": "lidar"}], info(), ME.MODEL_UNSUPPORTED)
        self.assertEqual(cm.exception.op, "calib_perturb")
        self.assertIn("encoder", cm.exception.reason)

    def test_match_summary_diff(self):
        inf = info()
        params = P.post_params([], inf)
        base = P.summarize(state(BASE), inf, params)
        self.assertEqual([d["slot"] for d in base["detections"]], [2, 6, 1, 8, 5, 9])
        st = {d["slot"]: d["status"] for d in base["detections"]}
        self.assertEqual(st[1], "TP")   # slot 1 at x=10 matches GT 0
        self.assertEqual(st[2], "FP")   # x=20: no GT
        self.assertEqual(st[8], "FP")   # x=80
        self.assertEqual({g["id"]: g["status"] for g in base["gt"]}, {0: "TP", 1: "FN", 2: "IGNORED"})
        self.assertEqual(base["memory"]["kept"], 2)
        new_scores = list(BASE)
        new_scores[1] = 0.05                     # TP vanishes
        new_scores[3] = 0.65                     # slot 3 (x = 30) appears, takes GT 1
        cen = [[10.0 * n, 0.0, 0.0] for n in range(N)]
        cen[3] = [30.0, 4.0, 0.0]
        cen[6] = [61.0, 0.0, 0.0]                # moved 1 m
        new_scores[6] = 0.75
        new = P.summarize(state(new_scores, cen), inf, params)
        d = P.diff(base, new)
        self.assertEqual([e["slot"] for e in d["appeared"]], [3])
        self.assertEqual([e["slot"] for e in d["vanished"]], [1])
        self.assertEqual([e["slot"] for e in d["moved"]], [6])
        self.assertEqual([e["slot"] for e in d["score_changed"]], [6])
        self.assertEqual(d["counts"]["tp"], {"base": 1, "new": 1, "delta": 0})
        self.assertEqual(sorted((g["id"], g["status_new"]) for g in d["gt_changes"]), [(0, "FN"), (1, "TP")])
        self.assertEqual(sum(P.diff(base, base)["n"].values()), 0)
        self.assertEqual(P.watch_slots([5], d, [{"slot": 7}])[:3], [5, 7, 3])

    def test_memory_keep_boost(self):
        keep, by = P.memory_keep([0.9, 0.1, 0.5, 0.2], [False, True, False, False], 2, True)
        self.assertEqual((keep, by), ({0, 1}, {1}))
        keep, by = P.memory_keep([0.9, 0.1, 0.5, 0.2], [False, True, False, False], 2, False)
        self.assertEqual((keep, by), ({0, 2}, set()))


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.eng = FakeEngine()
        self.ss = SessionStore({"fake": self.eng})

    def test_spec(self):
        self.assertEqual(parse_spec({"run": "r", "seq": "s", "frame": 3})["frames"], [3])
        s = parse_spec({"run": "r", "seq": "s", "frames": [2, 5]}, [0, 1, 2, 3, 5, 9])
        self.assertEqual((s["frames"], s["focus"]), ([2, 3, 5], 5))
        for b in ({"run": "r", "seq": "s"}, {"run": "r", "seq": "s", "frames": [5, 2]}, {"seq": "s", "frame": 1},
                  {"run": "r", "seq": "s", "frames": [0, 3], "focus": 9}, {"run": "r", "seq": "s", "frames": [0, 999]}):
            with self.assertRaises(SessionError, msg=b):
                parse_spec(b)
        with self.assertRaises(SessionError):
            parse_spec({"run": "r", "seq": "s", "frame": 4}, [0, 1, 2])

    def test_flow(self):
        s = self.ss.create({"run": "r", "seq": "s", "frame": 0})
        self.assertEqual(s["engine"], "fake")
        self.assertIn("calib_perturb", s["unsupported"])
        sid = s["id"]
        b = self.ss.baseline(sid, {})
        self.assertEqual(sum(b["diff"]["n"].values()), 0)
        r = self.ss.intervene(sid, {"interventions": [{"op": "drop_input", "target": "radar", "slots": [1]}], "watch": [1]})
        self.assertEqual([e["slot"] for e in r["diff"]["vanished"]], [1])
        self.assertEqual(r["slots"]["1"]["new"][-1]["score"], 0.06)
        self.assertEqual(r["history_id"], "h1")
        r2 = self.ss.intervene(sid, {"interventions": [{"op": "inject_query", "xyz": [30, 5, 0]}]})
        self.assertEqual(r2["records"][0]["slot"], 4)
        calls = self.eng.calls
        r3 = self.ss.intervene(sid, {"interventions": [{"op": "score_threshold", "value": 0.65}]})
        self.assertEqual(self.eng.calls, calls)  # post-processing only: no replay
        self.assertEqual(r3["counts"]["detections"], 2)
        c = self.ss.compare(sid, "h1", "h2")
        self.assertIn(4, [e["slot"] for e in c["diff"]["appeared"]])
        self.assertIn(1, [e["slot"] for e in c["diff"]["appeared"]])
        with self.assertRaises(P.UnsupportedIntervention):
            self.ss.intervene(sid, {"interventions": [{"op": "calib_perturb", "target": "lidar"}]})
        ex = self.ss.export(sid)
        self.assertEqual(len(ex["history"]), 3)
        json.dumps(ex)
        self.assertEqual(self.ss.undo(sid)["undone"], "h3")
        self.ss.undo(sid)
        self.ss.undo(sid)
        with self.assertRaises(SessionError) as cm:
            self.ss.undo(sid)
        self.assertEqual(cm.exception.status, 409)
        sw = self.ss.sweep(sid, {"slot": 1, "variants": [{"label": "b", "interventions": []},
                                                         {"label": "r", "interventions": [{"op": "drop_input", "target": "radar", "slots": [1]}]}]})
        self.assertEqual([r["slot"]["score_new"] for r in sw["rows"]], [0.6, 0.06])
        self.assertEqual(self.ss.history(sid)["history"], [])
        with self.assertRaises(SessionError):
            self.ss.intervene(sid, {"frame": 7, "interventions": []})
        self.ss.delete(sid)
        with self.assertRaises(SessionError):
            self.ss.get(sid)

    def test_eviction_closes(self):
        for i in range(MAX_SESSIONS + 2):
            self.ss.create({"run": "r", "seq": "s", "frame": i})
        self.assertEqual(len(self.ss.sessions), MAX_SESSIONS)
        self.assertEqual(self.eng.closed, [0, 1])

    def test_routes(self):
        sid = dispatch(self.ss, "POST", ["sessions"], {}, b'{"run": "r", "seq": "s", "frame": 1}')["id"]
        r = dispatch(self.ss, "POST", ["sessions", sid, "intervene"], {}, json.dumps({"interventions": [{"op": "clear_memory"}]}).encode())
        self.assertEqual(r["interventions"][0]["op"], "clear_memory")
        self.assertEqual(dispatch(self.ss, "GET", ["sessions", sid, "baseline"], {"frame": ["1"]}, None)["frame"]["index"], 1)
        self.assertIn("ops", dispatch(self.ss, "GET", [], {}, None))
        for m, parts, body in (("GET", ["nope"], None), ("PUT", ["sessions"], None), ("GET", ["sessions", sid, "zzz"], None),
                               ("POST", ["sessions"], b"{bad"), ("GET", ["sessions", sid, "compare"], None),
                               ("POST", ["sessions", sid, "export", "save"], None)):
            with self.assertRaises(SessionError, msg=parts):
                dispatch(self.ss, m, parts, {}, body)


class ServerSafetyTests(unittest.TestCase):
    def test_bind_host(self):
        for h in ("127.0.0.1", "localhost", "::1", "127.1.2.3"):
            check_bind_host(h)
            self.assertTrue(is_loopback(h))
        for h in ("0.0.0.0", "192.168.1.5", "gpu-host", "", "::"):
            with self.assertRaises(SafetyError, msg=h):
                check_bind_host(h)
        self.assertEqual(check_bind_host("0.0.0.0", allow_remote_bind=True), "0.0.0.0")
        srv = LiveServer(SessionStore({"fake": FakeEngine()}))
        with self.assertRaises(SafetyError):
            srv.bind("0.0.0.0", 0)
        self.assertIsNone(srv.httpd)

    def test_handle_host_header_and_errors(self):
        srv = LiveServer(SessionStore({"fake": FakeEngine()}))
        st, body = srv.handle("GET", "/v1/health", {"Host": "evil.example:8790"}, None)
        self.assertEqual(st, 403)
        st, body = srv.handle("GET", "/v1/health", {"Host": "127.0.0.1:8790"}, None)
        self.assertEqual((st, json.loads(body)["api_version"]), (200, P.API_VERSION))
        st, body = srv.handle("GET", "/v1/health", {"Host": "[::1]:8790"}, None)
        self.assertEqual(st, 200)
        st, body = srv.handle("GET", "/elsewhere", {"Host": "localhost"}, None)
        self.assertEqual(st, 404)
        st, body = srv.handle("POST", "/v1/sessions", {"Host": "localhost"}, b'{"run": "zz", "seq": "s", "frame": 1}')
        self.assertEqual(st, 404)
        st, body = srv.handle("POST", "/v1/sessions", {"Host": "localhost"}, b'{"run": "r", "seq": "s", "frame": 1}')
        sid = json.loads(body)["id"]
        st, body = srv.handle("POST", f"/v1/sessions/{sid}/intervene", {"Host": "localhost"},
                              b'{"interventions": [{"op": "calib_perturb", "target": "lidar"}]}')
        e = json.loads(body)["error"]
        self.assertEqual((st, e["code"], e["details"]["op"]), (422, "unsupported_intervention", "calib_perturb"))
        allowed = LiveServer(SessionStore({"fake": FakeEngine()}), allow_remote=True)
        self.assertEqual(allowed.handle("GET", "/v1/health", {"Host": "gpu-host:8790"}, None)[0], 200)

    def test_socket_roundtrip_and_output_root(self):
        with tempfile.TemporaryDirectory() as d:
            root = OutputRoot(Path(d) / "out")
            srv = LiveServer(SessionStore({"fake": FakeEngine()}), output_root=root)
            _t, port = srv.serve_background("127.0.0.1", 0)
            try:
                self.assertEqual(srv.httpd.server_address[0], "127.0.0.1")

                def req(m, p, b=None):
                    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                    c.request(m, p, body=json.dumps(b).encode() if b is not None else None)
                    r = c.getresponse()
                    out = (r.status, json.loads(r.read()))
                    c.close()
                    return out

                st, s = req("POST", "/v1/sessions", {"run": "r", "seq": "s", "frame": 2})
                self.assertEqual(st, 200)
                st, r = req("POST", f"/v1/sessions/{s['id']}/intervene", {"interventions": [{"op": "drop_input", "target": "lidar"}]})
                self.assertEqual(st, 200)
                st, sv = req("POST", f"/v1/sessions/{s['id']}/export/save", {})
                self.assertEqual(st, 200)
                p = Path(d) / "out" / sv["saved"]
                self.assertTrue(p.is_file())
                self.assertEqual(json.loads(p.read_text())["kind"], "gtdebug.live.session")
            finally:
                srv.shutdown()

    def test_output_root_guard(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / "ws"
            ref = Path(d) / "ref"
            (ws / "artifacts").mkdir(parents=True)
            ref.mkdir()
            root = OutputRoot(ws / "artifacts" / "live", reference=ref, workspace_root=ws)
            for rel in ("../escape.json", "a/../../x.json", "/abs.json", "C:/x.json", "", "..\\x.json"):
                with self.assertRaises(SafetyError, msg=rel):
                    root.path(rel)
            self.assertTrue(root.write_json("exports/a.json", {"x": 1}).is_file())
            with self.assertRaises(SafetyError):
                OutputRoot(ref / "live", reference=ref, workspace_root=ws)      # inside the reference
            with self.assertRaises(SafetyError):
                OutputRoot(Path(d) / "elsewhere", reference=ref, workspace_root=ws)  # outside the workspace


class FakeModule:
    def __init__(self):
        self.w = {"layer.weight": (1.0, 2.0), "bn.running_mean": (0.0, 0.0)}
        self.grads = []


class WeightGuardTests(unittest.TestCase):
    def guard(self, m):
        return WeightGuard(m, fingerprint=lambda mod: dict(mod.w), grads=lambda mod: list(mod.grads))

    def test_unchanged_passes_changed_aborts_for_good(self):
        m = FakeModule()
        g = self.guard(m)
        self.assertEqual(g.check()["weights_unchanged"], True)
        m.w["bn.running_mean"] = (0.1, 0.1)   # e.g. BatchNorm statistics updated by a training-mode replay
        with self.assertRaises(ParameterChangedError):
            g.check("intervention")
        m.w["bn.running_mean"] = (0.0, 0.0)
        with self.assertRaises(ParameterChangedError):  # stays broken: restart required
            g.check()

    def test_gradients_abort(self):
        m = FakeModule()
        g = self.guard(m)
        m.grads = ["layer.weight"]
        with self.assertRaises(ParameterChangedError):
            g.check()


class ModelEnginePureTests(unittest.TestCase):
    def test_geometry_helpers(self):
        self.assertEqual(ME.normalise_xyz([0, 0, 0], [-50, -40, -5], [150, 80, 10]), [50 / 150, 0.5, 0.5])
        m = ME.perturbation_matrix([1, 2, 0], 90)
        self.assertAlmostEqual(m[0][0], 0.0, places=9)
        self.assertEqual(m[0][3], 1)
        a = ME.perturbation_matrix([1, 0, 0], 0)
        c = ME.compose_rel_poses([a, a, a])
        self.assertEqual(c[0][3], 3.0)
        self.assertEqual(ME.replay_frames([0, 1, 2, 3, 4, 5, 6], 6, 2, False), [0, 2, 4, 6])
        self.assertEqual(ME.replay_frames([0, 1, 2, 3], 3, 1, False), [3])
        self.assertEqual(ME.replay_frames([2, 3, 4], 4, 1, True), [2, 3, 4])
        self.assertTrue(ME.needs_sequence(P.normalize([{"op": "drop_input", "target": "lidar"}], info())))
        self.assertFalse(ME.needs_sequence(P.normalize([{"op": "drop_input", "target": "lidar", "slots": [1]}], info())))

    def test_plan(self):
        norm = P.normalize([{"op": "inject_query", "xyz": [20, 2, 0]}, {"op": "inject_query", "xyz": [25, 2, 0]},
                            {"op": "move_ref", "slot": 3, "xyz": [5, 1, 0]}, {"op": "move_ref", "slot": 9, "xyz": [5, 1, 0]},
                            {"op": "block_attention", "pairs": [[2, 6]]}, {"op": "clear_memory"},
                            {"op": "drop_input", "target": "radar", "slots": [1]}, {"op": "ego_perturb", "yaw_deg": 2}], info())
        p = ME.plan_replay(norm, info(), is_focus=True, base_scores=BASE, num_query=6, learned_start=2)
        inj = [r["slot"] for r in p["records"] if r["op"] == "inject_query"]
        self.assertEqual(inj, [4, 7])  # the two lowest-score learned slots (0.01, 0.02); slot 3 is moved, not replaced
        self.assertEqual(p["embed_moves"].keys(), {2, 5, 1})  # learned index = slot - learned_start; memory slot 9 has none
        self.assertIn(9, p["moves"])
        self.assertEqual(sorted(p["blocked"]), [(2, 6), (6, 2)])
        self.assertTrue(p["zero_all_memory"])
        self.assertEqual(p["cleared"], {8, 9})
        self.assertIsNotNone(p["ego"])
        q = ME.plan_replay(norm, info(), is_focus=False, base_scores=BASE, num_query=6, learned_start=2)
        self.assertEqual((q["moves"], q["blocked"], q["scale"], q["ego"]), ({}, [], [], None))  # focus-only ops skipped
        single = ME._single_attrib_row(ME.plan_replay(P.normalize([{"op": "drop_input", "target": "lidar", "slots": [5]}], info()),
                                                      info(), is_focus=True, base_scores=BASE, num_query=6, learned_start=2))
        self.assertEqual((single["slot"], single["spec"]["maps"], single["spec"]["global"]), (5, [1], False))
        self.assertIsNone(ME._single_attrib_row(p))

    def test_state_from_raw(self):
        raw = {"layer_score": [[0.1] * N, BASE], "layer_center": [[[0, 0, 0]] * N] * 2, "layer_size": [[[4, 2, 1]] * N] * 2,
               "layer_yaw": [[0.0] * N] * 2, "layer_cls": [[0] * N] * 2, "track_id": [-1] * 8 + [3, 4]}
        st = ME.state_from_raw(raw, GT, cleared={9})
        self.assertEqual(st["scores"], BASE)
        self.assertEqual(st["active"][8:], [True, False])
        self.assertEqual(len(st["gt"]), 3)

    def test_engine_with_fakes_guards_every_replay(self):
        """ModelEngine.evaluate with a fake replay: the weight guard runs after every replay and a weight change makes
        the request fail with code weights_changed (and every later one)."""
        mod = FakeModule()
        guard = WeightGuard(mod, fingerprint=lambda m: dict(m.w), grads=lambda m: [])

        class Eng(ME.ModelEngine):
            def _replay(self, cached, plan, memory=None, rel_override=None):
                if plan["zero_all_memory"]:
                    mod.w["layer.weight"] = (9.0, 9.0)  # a buggy hook that writes a parameter in place
                raw = {"layer_score": [[s * 0.5 for s in BASE], BASE], "layer_center": [[[10.0 * n, 0, 0] for n in range(N)]] * 2,
                       "layer_size": [[[4, 2, 1]] * N] * 2, "layer_yaw": [[0.0] * N] * 2, "layer_cls": [[0] * N] * 2,
                       "track_id": [-1] * N}
                return {"raw": raw, "guard": self.guard.check("replay")}, None

        head = NS(_fusion_head=NS(_num_query=6))
        eng = Eng(run_id="gt", module=None, head=head, hooks=None, args=None, config=None, info=info(), guard=guard)
        eng.cache.frames[("s", 0)] = {"inp": None, "mem": None, "gt": GT, "base_scores": BASE}
        ss = SessionStore({"model": eng})
        srv = LiveServer(ss)
        with self.assertRaises(SessionError):
            ss.create({"run": "other", "seq": "s", "frame": 0})
        st, body = srv.handle("POST", "/v1/sessions", {"Host": "localhost"}, b'{"run": "gt", "seq": "s", "frame": 0}')
        self.assertEqual(st, 200, body)
        sid = json.loads(body)["id"]
        st, body = srv.handle("POST", f"/v1/sessions/{sid}/intervene", {"Host": "localhost"},
                              b'{"interventions": [{"op": "inject_query", "xyz": [30, 5, 0]}]}')
        r = json.loads(body)
        self.assertEqual(st, 200, body)
        self.assertTrue(r["guard"]["weights_unchanged"])
        self.assertEqual(r["records"][0]["slot"], 4)
        st, body = srv.handle("POST", f"/v1/sessions/{sid}/intervene", {"Host": "localhost"}, b'{"interventions": [{"op": "clear_memory"}]}')
        self.assertEqual((st, json.loads(body)["error"]["code"]), (500, "weights_changed"))
        st, body = srv.handle("POST", f"/v1/sessions/{sid}/intervene", {"Host": "localhost"}, b'{"interventions": [{"op": "top_k", "value": 2}, {"op": "drop_input", "target": "lidar"}]}')
        self.assertEqual(st, 500)
        st, body = srv.handle("POST", f"/v1/sessions/{sid}/intervene", {"Host": "localhost"}, b'{"interventions": [{"op": "calib_perturb", "target": "lidar"}]}')
        self.assertEqual(st, 422)

    def test_no_torch_imported(self):
        """In a fresh process: where torch is installed, another test may have loaded it here."""
        code = "import sys, gtdebug_live.model_engine; sys.exit('torch' in sys.modules)"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        self.assertEqual(subprocess.run([sys.executable, "-B", "-c", code], env=env, timeout=60, check=False).returncode, 0)


if __name__ == "__main__":
    unittest.main()


class FewerQueriesTests(unittest.TestCase):
    """disable_slots: fewer queries for the head run (W19 follow-up)."""

    def test_normalise_group_keep_and_slots(self):
        n = P.normalize([{"op": "disable_slots", "group": "learned", "keep": 4, "slots": [0]}], info())[0]
        self.assertEqual(n["slots"], [0, 6, 7])          # learned 2..7: keep 2..5, off 6, 7; plus radar slot 0
        self.assertEqual(n["scope"], "all")              # every replayed frame runs with fewer queries
        self.assertIn("keeps 4", P.describe(n))
        by_kind = P.normalize([{"op": "disable_slots", "group": "memory", "keep": 0}], info())[0]
        self.assertEqual(by_kind["slots"], [8, 9])
        for iv in ({"op": "disable_slots"}, {"op": "disable_slots", "group": "nope", "keep": 1},
                   {"op": "disable_slots", "group": "learned", "keep": 6},          # keeps every slot: nothing off
                   {"op": "disable_slots", "group": "learned", "keep": 7},          # more than the group has
                   {"op": "disable_slots", "slots": list(range(N))}):               # nothing left on
            with self.assertRaises(P.InterventionError, msg=iv):
                P.normalize([iv], info())

    def test_disabled_slots_are_never_outputs(self):
        st = state(BASE)
        ME.apply_disabled(st, {2, 6})
        self.assertEqual((st["scores"][2], st["layer_scores"][0][6], st["active"][2]), (0.0, 0.0, False))
        out = P.summarize(st, info(), P.post_params([], info()))
        self.assertNotIn(2, [d["slot"] for d in out["detections"]])
        self.assertNotIn(6, [d["slot"] for d in out["detections"]])
        top = P.summarize(st, info(), dict(P.post_params([], info()), top_k=N))
        self.assertEqual(top["funnel"]["top_k"], N - 2)

    def test_plan_masks_and_is_never_batched(self):
        norm = P.normalize([{"op": "disable_slots", "group": "learned", "keep": 3}], info())
        p = ME.plan_replay(norm, info(), is_focus=False, base_scores=BASE, num_query=6, learned_start=2)
        self.assertEqual(p["disabled"], {5, 6, 7})        # scope all: also on the pre-roll frames
        self.assertEqual(p["records"][0]["slots_off"], 3)
        self.assertIsNone(ME._single_attrib_row(p))
        self.assertFalse(ME._noop_plan(p))
