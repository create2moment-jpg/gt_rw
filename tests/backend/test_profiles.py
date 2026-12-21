"""Schema 1.1 / config-agnostic backend (decision 0002): profile resolution, slot groups, rank rules, xattn_w,
non-temporal runs, and the synthetic release / nontemporal profiles."""
import http.client
import json
import os
import threading
import unittest

from helpers import BundleBuilder, det, gt, synth_profile_runs, tmpdir
from gtdebug_backend.analysis import analyze_frame, params_from_query
from gtdebug_backend.lineage import back_lineage, forward_lineage, query_record
from gtdebug_backend.profile import model_profile
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import SchemaError, Store
from gtdebug_backend.summary import run_summary
from gtdebug_backend.tracks import tracks_payload

P0 = params_from_query({})


def runs_dir():
    return os.path.join(tmpdir(), "runs")


# ------------------------------------------------------------------------------------------------ 1.0 defaults
class DefaultResolutionTests(unittest.TestCase):
    def test_1_0_manifest_defaults(self):
        rd = runs_dir()
        b = BundleBuilder(rd, "v10", nl=8, nm=4, layers=2)
        b.manifest_overrides = {"source": {"kind": "synthetic", "config_name": "some_cfg"}}
        b.add_frame("s1", 0, [], [], tensors=[("q.layer.attn_topk_idx", "i32", [2, 12, 1], [0] * 24)])
        b.write()
        r = Store(rd).get("v10")
        pr = r.resolved_profile()
        self.assertEqual(pr["schema_version"], "1.0.0")
        self.assertEqual(pr["slot_groups"], [{"id": "learned", "kind": "learned", "start": 0, "count": 8},
                                             {"id": "memory", "kind": "memory", "start": 8, "count": 4}])
        self.assertEqual(pr["capabilities"], {"temporal_memory": True, "memory_size": 4, "cross_attn_weights": False,
                                              "num_sampling_points": 1, "radar_queries": False,
                                              "camera_heads": False, "subclasses": False, "self_attention": True})
        self.assertEqual((pr["config_name"], pr["task_id"], pr["head_type"]),
                         ("some_cfg", "sparse_detection", "sparse_fusion"))
        self.assertEqual(pr["notes"], [])
        for k in ("slot_groups", "capabilities.temporal_memory", "capabilities.self_attention", "task_id", "notes"):
            self.assertIn(k, pr["defaults_applied"])
        self.assertEqual((r.memory_start, r.num_memory, r.num_slots, r.temporal), (8, 4, 12, True))

    def test_self_attention_default_false_without_tensor(self):
        rd = runs_dir()
        b = BundleBuilder(rd, "v10b", nl=8, nm=4, layers=2)
        b.add_frame("s1", 0, [], [], tensors=[("q.layer.score", "f32", [2, 12], [0.1] * 24)])
        b.write()
        self.assertIs(Store(rd).get("v10b").resolved_profile()["capabilities"]["self_attention"], False)

    def test_pure_function_without_probe(self):
        pr = model_profile({"schema_version": "1.0.0", "model": {"num_learned_queries": 5, "num_memory_tokens": 0}})
        self.assertEqual(pr["slot_groups"], [{"id": "learned", "kind": "learned", "start": 0, "count": 5}])
        self.assertFalse(pr["capabilities"]["temporal_memory"])
        self.assertIsNone(pr["capabilities"]["self_attention"])
        self.assertIn("tracks", pr["unavailable"])


# ------------------------------------------------------------------------------------------------ validation
class ValidationTests(unittest.TestCase):
    def check_bad(self, extra, needle):
        rd = runs_dir()
        b = BundleBuilder(rd, "bad", nl=8, nm=4, layers=2)
        b.model_extra = extra
        b.add_frame("s1", 0, [], [])
        b.write()
        with self.assertRaises(SchemaError) as cm:
            Store(rd).get("bad")
        self.assertIn(needle, str(cm.exception))

    def test_gap_in_groups(self):
        self.check_bad({"slot_groups": [{"id": "learned", "kind": "learned", "start": 0, "count": 8},
                                        {"id": "memory", "kind": "memory", "start": 9, "count": 4}]},
                       "slot_groups[1].start: expected 8")

    def test_memory_count_mismatch(self):
        self.check_bad({"slot_groups": [{"id": "learned", "kind": "learned", "start": 0, "count": 8},
                                        {"id": "memory", "kind": "memory", "start": 8, "count": 3}]},
                       "memory slots 3 != num_memory_tokens 4")

    def test_bad_kind_and_capability(self):
        self.check_bad({"slot_groups": [{"id": "x", "kind": "weird", "start": 0, "count": 12}]}, "kind: expected one of")
        self.check_bad({"capabilities": {"num_sampling_points": 0}}, "num_sampling_points")
        self.check_bad({"capabilities": {"temporal_memory": False}}, "temporal_memory: false but")

    def test_memory_selected_length_follows_memory_size(self):
        rd = runs_dir()
        b = BundleBuilder(rd, "mss", nl=8, nm=4, layers=2)
        b.add_frame("s1", 0, [], [], mss=[0, 1, 2])
        b.write()
        with self.assertRaises(SchemaError) as cm:
            Store(rd).get("mss").frame("s1", 0)
        self.assertIn("expected list of 4 integers", str(cm.exception))


# ------------------------------------------------------------------------------------------------ radar group
NR, NL, NM, L, C = 2, 6, 4, 2, 3
N = NR + NL + NM
RADAR_GROUPS = [{"id": "radar", "kind": "radar", "start": 0, "count": NR},
                {"id": "learned", "kind": "learned", "start": NR, "count": NL},
                {"id": "memory", "kind": "memory", "start": NR + NL, "count": NM}]


def build_radar_run(rd):
    """[radar 0-1 | learned 2-7 | memory 8-11]. Frame 0 keeps slots [1, 3, 0, 2] (radar 1 TP, learned 3 FP)."""
    b = BundleBuilder(rd, "radar", nl=NL, nm=NM, layers=L)
    b.model_extra = {"slot_groups": RADAR_GROUPS, "task_id": "sparse_detection_camera_only",
                     "config_name": "release_temporal_loomy_trifocal",
                     "capabilities": {"radar_queries": True, "self_attention": False}}
    gts = [gt(0, 0, 10, 0), gt(1, 0, 40, 0)]
    b.add_frame("s1", 0, gts, [det(0, 1, 0, 0.9, 10, 0), det(1, 3, 0, 0.6, 80, 20)], mss=[1, 3, 0, 2])
    # frame 1: memory slot 8 <- slot 1 (TP, radar birth); memory slot 9 <- slot 3 (FP) -> carry-over
    b.add_frame("s1", 1, gts, [det(0, 8, 0, 0.9, 10.1, 0), det(1, 9, 0, 0.5, 80, 20)], mss=[8, 9, 10, 11],
                tensors=[("q.slot_type", "u8", [N], [2] * NR + [0] * NL + [1] * NM)])
    b.add_frame("s1", 2, gts, [det(0, 8, 0, 0.9, 10.2, 0)], mss=[8, 9, 10, 11])
    b.write()
    return Store(rd).get("radar")


class RadarSlotGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = build_radar_run(runs_dir())

    def test_profile_and_kinds(self):
        r = self.R
        self.assertEqual((r.memory_start, r.num_memory, r.num_slots), (8, 4, 12))
        self.assertEqual([r.slot_kind(s) for s in (0, 1, 2, 7, 8, 11)],
                         ["radar", "radar", "learned", "learned", "memory", "memory"])
        self.assertEqual(r.profile["task_id"], "sparse_detection_camera_only")
        self.assertTrue(r.profile["capabilities"]["radar_queries"])

    def test_lineage_uses_memory_start(self):
        self.assertEqual(back_lineage(self.R, "s1", 2, 8), [{"seq_id": "s1", "index": 1, "slot": 8},
                                                            {"seq_id": "s1", "index": 0, "slot": 1}])
        self.assertEqual(forward_lineage(self.R, "s1", 0, 1), [{"seq_id": "s1", "index": 1, "slot": 8},
                                                               {"seq_id": "s1", "index": 2, "slot": 8}])
        self.assertEqual(forward_lineage(self.R, "s1", 0, 3)[0], {"seq_id": "s1", "index": 1, "slot": 9})

    def test_query_slot_type(self):
        q = query_record(self.R, "s1", 0, 1)  # no tensors: from slot groups
        self.assertEqual((q["slot_type"], q["slot_group"]), ("radar", "radar"))
        q = query_record(self.R, "s1", 1, 0)  # from q.slot_type code 2
        self.assertEqual(q["slot_type"], "radar")
        self.assertEqual(query_record(self.R, "s1", 1, 9)["slot_type"], "memory")

    def test_carryover_with_radar_prefix(self):
        a = analyze_frame(self.R, "s1", 1, P0)
        codes = {d["id"]: [h["code"] for h in d["hypotheses"]] for d in a["det"]}
        self.assertEqual(a["det"][0]["status"], "TP")
        self.assertIn("temporal_carryover", codes[1])
        ev = [h for h in a["det"][1]["hypotheses"] if h["code"] == "temporal_carryover"][0]["evidence"]
        self.assertEqual((ev["prev_slot"], ev["prev_status"]), (3, "FP"))
        self.assertEqual(a["unavailable_hypotheses"], [])

    def test_tracks_birth_slot_type(self):
        rd = runs_dir()
        b = BundleBuilder(rd, "rt", nl=NL, nm=NM, layers=L)
        b.model_extra = {"slot_groups": RADAR_GROUPS}
        tid = [-1] * N
        tid[1] = 5
        b.add_frame("s1", 0, [gt(0, 0, 10, 0)], [det(0, 1, 0, 0.9, 10, 0, track_id=5)], mss=[1, 2, 3, 4],
                    tensors=[("q.track_id", "i32", [N], tid)])
        tid2 = [-1] * N
        tid2[8] = 5
        b.add_frame("s1", 1, [gt(0, 0, 10, 0)], [det(0, 8, 0, 0.9, 10, 0, track_id=5)], mss=[8, 9, 10, 11],
                    tensors=[("q.track_id", "i32", [N], tid2)])
        b.write()
        t = tracks_payload(Store(rd).get("rt"), "s1", P0)
        self.assertIsInstance(t, list)
        self.assertEqual((t[0]["birth_slot_type"], t[0]["slots"], t[0]["end_reason"]), ("radar", [1, 8], "sequence_end"))


# ------------------------------------------------------------------------------------------------ P > 1, xattn_w
NP, M = 3, 4
NL2, NM2, L2 = 4, 2, 2
N2 = NL2 + NM2


def seq_vals(shape, scale=1.0, mod=None):
    n = 1
    for s in shape:
        n *= s
    return [((i % mod) if mod else i) * scale for i in range(n)]


class MultiPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rd = runs_dir()
        b = BundleBuilder(rd, "mp", nl=NL2, nm=NM2, layers=L2, cameras=("c0", "c1", "c2"))
        b.model_extra = {"capabilities": {"num_sampling_points": NP, "cross_attn_weights": True}}
        b.manifest_overrides = {}
        valid = [0] * (L2 * N2 * NP * 3)
        # last layer, slot 1: point 0 valid in c0, point 2 valid in c2 -> union {c0, c2}
        base = (L2 - 1) * N2 * NP * 3 + 1 * NP * 3
        valid[base + 0 * 3 + 0] = 1
        valid[base + 2 * 3 + 2] = 1
        t = [("q.layer.score", "f32", [L2, N2], [0.9] * (L2 * N2)),
             ("q.layer.sample_point", "f32", [L2, N2, NP, 3], seq_vals([L2, N2, NP, 3])),
             ("q.layer.cam_uv", "f32", [L2, N2, NP, 3, 2], seq_vals([L2, N2, NP, 3, 2], 0.5)),
             ("q.layer.cam_valid", "u8", [L2, N2, NP, 3], valid),
             ("q.layer.sensor_norm", "f32", [L2, N2, NP, M], seq_vals([L2, N2, NP, M], 0.25)),
             ("q.layer.xattn_w", "f32", [L2, N2, NP, M], [1.0 / (NP * M)] * (L2 * N2 * NP * M))]
        b.add_frame("s1", 0, [gt(0, 0, 10, 0)], [det(0, 1, 0, 0.8, 60, 30)], mss=[1, 0], tensors=t)
        # frame 1: 1.0 layout (P = 1) with xattn_w [L, N, M]
        t1 = [("q.layer.sample_point", "f32", [L2, N2, 3], seq_vals([L2, N2, 3])),
              ("q.layer.xattn_w", "f32", [L2, N2, M], [0.25] * (L2 * N2 * M))]
        b.add_frame("s1", 1, [], [], mss=[1, 0], tensors=t1)
        b.write()
        cls.R = Store(rd).get("mp")

    def test_point_axis_shapes(self):
        q = query_record(self.R, "s1", 0, 1)
        self.assertEqual((q["num_sampling_points"], q["point_axis"]), (NP, True))
        l0 = q["layers"][0]
        self.assertEqual(len(l0["sample_point"]), NP)
        self.assertEqual(l0["sample_point"][1], [float(1 * NP * 3 + 3 + k) for k in range(3)])  # (l0, n1, p1)
        self.assertEqual([len(l0["cam_uv"]), len(l0["cam_uv"][0]), len(l0["cam_uv"][0][0])], [NP, 3, 2])
        self.assertEqual([len(l0["cam_valid"]), len(l0["cam_valid"][0])], [NP, 3])
        self.assertEqual([len(l0["sensor_norm"]), len(l0["sensor_norm"][0])], [NP, M])
        self.assertEqual([len(l0["xattn_w"]), len(l0["xattn_w"][0])], [NP, M])
        self.assertAlmostEqual(sum(sum(r) for r in l0["xattn_w"]), 1.0, places=4)
        self.assertEqual(q["layers"][1]["cam_valid"], [[1, 0, 0], [0, 0, 0], [0, 0, 1]])

    def test_p1_layout_and_xattn(self):
        q = query_record(self.R, "s1", 1, 2)
        self.assertEqual((q["num_sampling_points"], q["point_axis"]), (1, False))
        self.assertEqual(q["layers"][0]["sample_point"], [6.0, 7.0, 8.0])
        self.assertEqual(q["layers"][0]["xattn_w"], [0.25] * M)
        self.assertIsNone(q["layers"][0]["cam_uv"])

    def test_fov_border_union_over_points(self):
        a = analyze_frame(self.R, "s1", 0, P0)
        d = a["det"][0]
        self.assertEqual(d["status"], "FP")
        self.assertNotIn("fov_border", [h["code"] for h in d["hypotheses"]])  # valid in 2 cameras (union)
        a = analyze_frame(self.R, "s1", 0, params_from_query({"fov_max_valid": "2"}))
        ev = [h for h in a["det"][0]["hypotheses"] if h["code"] == "fov_border"][0]["evidence"]
        self.assertEqual(ev["valid_cameras"], ["c0", "c2"])


# ------------------------------------------------------------------------------------------------ non-temporal
class NonTemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rd = runs_dir()
        b = BundleBuilder(rd, "nt", nl=6, nm=0, layers=2)
        b.model_extra = {"capabilities": {"temporal_memory": False}}
        gts = [gt(0, 0, 10, 0)]
        b.add_frame("s1", 0, gts, [det(0, 1, 0, 0.9, 10, 0), det(1, 2, 0, 0.6, 80, 20)])
        b.add_frame("s1", 1, gts, [det(0, 1, 0, 0.9, 10, 0), det(1, 2, 0, 0.6, 80, 20)])
        b.write()
        cls.rd, cls.R = rd, Store(rd).get("nt")

    def test_no_tracks_no_lineage_no_carryover(self):
        r = self.R
        self.assertFalse(r.temporal)
        self.assertEqual(tracks_payload(r, "s1", P0),
                         {"tracks": [], "unavailable": "no temporal memory in this model",
                          "capability": "temporal_memory"})
        q = query_record(r, "s1", 1, 2)
        self.assertEqual(q["lineage"], {"back": [], "forward": []})
        self.assertIsNone(q["memory_position"])
        self.assertFalse(q["temporal_memory"])
        a = analyze_frame(r, "s1", 1, P0)
        self.assertNotIn("temporal_carryover", [h["code"] for h in a["det"][1]["hypotheses"]])
        self.assertEqual(a["unavailable_hypotheses"], ["temporal_carryover"])
        s = run_summary(r, P0)
        self.assertEqual(s["fp_hypotheses"]["temporal_carryover"], 0)
        self.assertEqual(s["unavailable_hypotheses"], ["temporal_carryover"])

    def test_memory_selection_rejected(self):
        rd = runs_dir()
        b = BundleBuilder(rd, "nt2", nl=6, nm=0, layers=2)
        b.add_frame("s1", 0, [], [], mss=[0, 1])
        b.write()
        with self.assertRaises(SchemaError):
            Store(rd).get("nt2").frame("s1", 0)


# ------------------------------------------------------------------------------------------------ API
class ProfileApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = synth_profile_runs()
        root = tmpdir()
        cls.srv = make_server(App(cls.runs["runs_dir"], os.path.join(root, "s"), os.path.join(root, "fe")),
                              "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        self.assertEqual(r.status, status, data[:300])
        return json.loads(data)

    def test_runs_entries(self):
        rows = {r["run_id"]: r for r in self.get("/api/runs")}
        rel = rows["synth_release"]
        self.assertEqual((rel["config_name"], rel["task_id"], rel["head_type"], rel["schema_version"]),
                         ("release_temporal_loomy_trifocal", "sparse_detection", "sparse_fusion", "1.1.0"))
        self.assertEqual(set(rel), {"run_id", "manifest_run_id", "created", "source_kind", "capture_level",
                                    "schema_version", "config_name", "task_id", "head_type", "num_sequences",
                                    "num_frames", "radar_frames_per_sensor", "radar_frames_overridden",
                                    "radar_point_filter"})
        self.assertEqual((rel["radar_frames_per_sensor"], rel["radar_frames_overridden"]), (None, False))
        self.assertEqual(self.get("/api/health")["schema_version"], "1.1.0")

    def test_profile_route(self):
        p = self.get("/api/runs/synth_release/profile")
        self.assertEqual([(g["kind"], g["start"], g["count"]) for g in p["slot_groups"]],
                         [("radar", 0, 32), ("learned", 32, 256), ("memory", 288, 64)])
        self.assertEqual(p["capabilities"]["num_sampling_points"], 4)
        self.assertTrue(p["capabilities"]["cross_attn_weights"])
        self.assertEqual(p["defaults_applied"], [])
        p = self.get("/api/runs/synth_nontemporal/profile")
        self.assertFalse(p["capabilities"]["temporal_memory"])
        self.assertEqual(p["unavailable"], ["tracks", "lineage", "temporal_carryover", "xattn_w"])
        self.get("/api/runs/nope/profile", 404)

    def test_tracks_route(self):
        t = self.get("/api/runs/synth_nontemporal/tracks/seq_0001")
        self.assertEqual(t["tracks"], [])
        self.assertEqual(t["unavailable"], "no temporal memory in this model")
        t = self.get("/api/runs/synth_release/tracks/seq_0001")
        self.assertIsInstance(t, list)
        self.assertIn("radar", {x["birth_slot_type"] for x in t})

    def test_queries_route_release(self):
        f = self.get("/api/runs/synth_release/frames/seq_0001/6")
        mem = [d for d in f["detections"] if d["query"] >= 288]
        q = self.get(f"/api/runs/synth_release/queries/seq_0001/6/{mem[0]['query']}")
        self.assertEqual((q["slot_type"], q["num_sampling_points"], q["point_axis"]), ("memory", 4, True))
        last = q["layers"][-1]
        self.assertEqual([len(last["sample_point"]), len(last["sample_point"][0])], [4, 3])
        self.assertEqual([len(last["cam_uv"]), len(last["cam_uv"][0])], [4, 5])
        self.assertEqual([len(last["xattn_w"]), len(last["xattn_w"][0])], [4, 7])
        self.assertAlmostEqual(sum(map(sum, last["xattn_w"])), 1.0, places=3)
        self.assertTrue(q["lineage"]["back"])
        self.get("/api/runs/synth_release/queries/seq_0001/6/352", 404)


# ------------------------------------------------------------------------------------------------ synthetic profiles
class SyntheticProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = synth_profile_runs()
        st = Store(s["runs_dir"])
        cls.rel, cls.nt = st.get(s["release"]), st.get(s["nontemporal"])

    def test_release_shapes(self):
        ix = self.rel.idx("seq_0001", 4)["tensors"]
        exp = {"q.slot_type": [352], "q.track_id": [352], "q.layer.score": [4, 352],
               "q.layer.sample_point": [4, 352, 4, 3], "q.layer.cam_uv": [4, 352, 4, 5, 2],
               "q.layer.cam_valid": [4, 352, 4, 5], "q.layer.sensor_norm": [4, 352, 4, 7],
               "q.layer.xattn_w": [4, 352, 4, 7], "q.layer.attn_topk_idx": [4, 352, 8]}
        for k, shape in exp.items():
            self.assertEqual(ix[k]["shape"], shape, k)
        st = self.rel.tensor("seq_0001", 4, "q.slot_type").data
        self.assertEqual((st[0], st[31], st[32], st[287], st[288]), (2, 2, 0, 0, 1))
        fr = self.rel.frame("seq_0001", 4)
        self.assertEqual((len(fr["detections"]), len(fr["memory_selected_slots"])), (256, 64))
        self.assertTrue(any(fr.get("aux_detections") for fr in (self.rel.frame("seq_0001", i) for i in range(12))))
        aux = next(a for i in range(12) for a in self.rel.frame("seq_0001", i).get("aux_detections") or [])
        self.assertEqual(set(aux), {"head", "camera_id", "cls", "score", "box2d"})
        m = self.rel.manifest["model"]
        self.assertEqual((m["embed_dim"], m["num_layers"], m["capabilities"]["camera_heads"]), (256, 4, True))
        self.assertTrue(any(d["query"] < 32 for i in range(12) for d in self.rel.frame("seq_0001", i)["detections"]
                            if d["score"] >= 0.3))

    def test_nontemporal_shapes(self):
        ix = self.nt.idx("seq_0001", 4)["tensors"]
        self.assertNotIn("q.track_id", ix)
        self.assertNotIn("q.layer.xattn_w", ix)
        self.assertEqual(ix["q.layer.score"]["shape"], [3, 300])
        self.assertEqual(ix["q.layer.sample_point"]["shape"], [3, 300, 3])
        fr = self.nt.frame("seq_0001", 4)
        self.assertIsNone(fr["memory_selected_slots"])
        self.assertEqual(len(fr["detections"]), 100)
        self.assertTrue(all(d["track_id"] == -1 for d in fr["detections"]))
        self.assertEqual(self.nt.manifest["model"]["notes"], [])
        s = run_summary(self.nt, P0)
        self.assertGreater(s["totals"]["tp"], 0)
        self.assertEqual(s["fp_hypotheses"]["temporal_carryover"], 0)

    def test_release_hypotheses_work(self):
        s = run_summary(self.rel, P0)
        self.assertGreater(s["totals"]["tp"], 0)
        for code in ("background", "fov_border", "temporal_carryover", "duplicate"):
            self.assertGreater(s["fp_hypotheses"][code], 0, code)


if __name__ == "__main__":
    unittest.main()
