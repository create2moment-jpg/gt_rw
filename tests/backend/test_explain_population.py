"""W20 FP population search (trace signatures, similarity, clusters, fp_signature materialisation) and W21 trace diff
(alignment across runs, link-by-link diff, ranking) on synthetic explain runs whose FP causes are planted."""
import collections
import hashlib
import http.client
import json
import os
import sqlite3
import threading
import unittest

from helpers import WS, fixture_runs, synth_runs, tmpdir
from test_evidence import store_digest
from explain_helpers import X_ARGS, X_NOGT_ARGS, explain_runs
from gtdebug_backend.analysis import analyze_frame, params_from_query
from gtdebug_backend.evidence.cli import validate
from gtdebug_backend.evidence.domain import MatchConfig
from gtdebug_backend.evidence.materialize import MaterializeRequest, dataset_dir, db_path, materialize, read_manifest
from gtdebug_backend.evidence.stores import duckdb_available, open_query_engine
from gtdebug_backend.explain.diff import FLIPS, align, diff_traces, trace_diff
from gtdebug_backend.explain.signature import SIGNATURE_VERSION, batch_signatures, signature_cache, signature_from_trace
from gtdebug_backend.explain.similarity import (DEFAULT_WEIGHTS, cluster, distance, find_similar, parse_weights,
                                                planted_purity, sig_key, summarize_clusters)
from gtdebug_backend.explain.trace import build_trace
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import BadRequest, NotFound, Store

SEQ = "seq_0001"
XA_ARGS = dict(seed=21, variant="a", n_seq=1, n_frames=16, images=False, quiet=True, profile="explain", sensors=True,
               explain=True)


def variant_a() -> str:
    """explain_runs()'s x and x_nogt plus runs/xa: same seed / scene (seq_0001, 16 frames), variant a (baseline)
    predictions (shared fixture cache, READ-ONLY)."""
    return fixture_runs({"x": X_ARGS, "x_nogt": X_NOGT_ARGS, "xa": XA_ARGS})


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class SignatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = Store(explain_runs()["runs_dir"])
        cls.R = st.get("x")
        cls.p = params_from_query({})
        cls.B = batch_signatures(cls.R, cls.p, WS)
        cls.S = cls.B["signatures"]

    def test_batch_covers_every_fp(self):
        n = sum(1 for s, idxs in self.R.seq_frames.items() for i in idxs
                for d in analyze_frame(self.R, s, i, self.p)["det"] if d["status"] == "FP")
        self.assertEqual(self.B["n"], n)
        self.assertFalse(self.B["errors"])
        self.assertTrue(self.B["explain_captured"])
        self.assertGreater(self.B["kind_counts"]["measured"], self.B["kind_counts"]["hypothesis"])
        self.assertEqual(len({sig_key(s) for s in self.S}), n)

    def test_signature_fields(self):
        for s in self.S:
            self.assertEqual(s["signature_version"], SIGNATURE_VERSION)
            self.assertEqual(s["status"], "FP")
            self.assertIn(s["kind"], ("measured", "hypothesis"))
            ws = [f["weight"] for f in s["factors"]]
            self.assertEqual(ws, sorted(ws, reverse=True))
            if s["factors"]:
                self.assertEqual(s["top_factor"], s["factors"][0]["code"])
                self.assertAlmostEqual(s["factors"][0]["weight_norm"], 1.0, places=3)
            if s["sensor_share"]:
                self.assertAlmostEqual(sum(s["sensor_share"].values()), 1.0, places=2)
                self.assertEqual(s["dominant_sensor"], max(s["sensor_share"], key=lambda g: (s["sensor_share"][g], g)))
            self.assertIsNotNone(s["slot_group"])
            self.assertIsNotNone(s["logit_margin_to_thr"])
            self.assertGreaterEqual(s["track_lifetime_frames"], 1)
        ex = [s for s in self.S if s["sensor_share_source"] == "ablation"]
        self.assertTrue(ex and all(s["ablation_drop"] for s in ex))
        self.assertTrue(any(s["points_in_box"] for s in self.S), "light traces with sensor evidence carry points in the box")
        self.assertTrue(any(s["match_margin"] is not None for s in self.S))
        self.assertTrue(any(s["cross_layer"] for s in self.S))
        self.assertTrue(any(s["ego_speed_m_s"] for s in self.S))

    def test_planted_signatures(self):
        pl = {(x["seq_id"], x["index"], x["det_id"]): x for x in self.R.manifest["synthetic"]["planted_causes"]}
        hit = [s for s in self.S if (s["seq_id"], s["index"], s["det_id"]) in pl]
        self.assertGreater(len(hit), 20)
        ok = sum(1 for s in hit if s["top_factor"] == pl[(s["seq_id"], s["index"], s["det_id"])]["expected_factor"])
        self.assertGreaterEqual(ok / len(hit), 0.9)
        self.assertTrue(all(s["planted_cause"] == pl[(s["seq_id"], s["index"], s["det_id"])]["cause"] for s in hit))
        radar = [s for s in hit if s["planted_cause"] == "radar_ghost"]
        self.assertTrue(radar and sum(s["dominant_sensor"] == "radar" for s in radar) >= 0.9 * len(radar))

    def test_single_trace_matches_batch(self):
        s0 = self.S[0]
        tr = build_trace(self.R, s0["seq_id"], s0["index"], self.p, det_id=s0["det_id"], workspace_root=WS, light=True, sensors=True)
        s1 = signature_from_trace(tr, {"classes": self.R.classes})
        for k in ("top_factor", "factors", "sensor_share", "match_margin", "cross_layer", "slot_group", "points_in_box"):
            self.assertEqual(s1[k], s0[k], k)

    def test_cache_by_content_key(self):
        c = signature_cache()
        v1, m1 = c.get(self.R, self.p, WS)
        v2, m2 = c.get(self.R, self.p, WS)
        self.assertFalse(m1["hit"])
        self.assertTrue(m2["hit"])
        self.assertIs(v1, v2)
        _, m3 = c.get(self.R, params_from_query({"score_thr": "0.4"}), WS)
        self.assertNotEqual(m3["key"], m1["key"])

    def test_no_gt_no_signatures(self):
        b = batch_signatures(Store(explain_runs()["runs_dir"]).get("x_nogt"), self.p, WS)
        self.assertEqual((b["n"], b["has_gt"]), (0, False))
        self.assertIn("no GT", b["label"])

    def test_hypothesis_only_without_explain_tensors(self):
        A = Store(synth_runs()["runs_dir"]).get("synth_a")
        b = batch_signatures(A, self.p, WS)
        self.assertGreater(b["n"], 10)
        self.assertFalse(b["explain_captured"])
        self.assertIn("hypothesis-only", b["label"])
        self.assertTrue(all(not s["explain_captured"] for s in b["signatures"]))
        self.assertGreater(b["kind_counts"]["hypothesis"], b["kind_counts"]["measured"])
        self.assertTrue(all(s["ablation_drop"] is None and not s["match_available"] for s in b["signatures"]))
        cl = cluster(b["signatures"])
        self.assertEqual(sum(len(c["members"]) for c in cl), b["n"])
        self.assertIsNone(summarize_clusters(b["signatures"], cl)["planted"])


class SimilarityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = Store(explain_runs()["runs_dir"]).get("x")
        cls.p = params_from_query({})
        cls.S = batch_signatures(cls.R, cls.p, WS)["signatures"]

    def test_distance_properties(self):
        S = self.S[:30]
        for a in S:
            self.assertAlmostEqual(distance(a, a), 0.0, places=6)
            for b in S[:10]:
                d = distance(a, b)
                self.assertGreaterEqual(d, 0.0)
                self.assertLessEqual(d, 1.0)
                self.assertAlmostEqual(d, distance(b, a), places=9)
        d, comp, vt = distance(S[0], S[1], parts=True)
        self.assertTrue(set(comp) <= set(DEFAULT_WEIGHTS))
        self.assertIn("logit_margin", vt)
        # weights are configurable: only the top-factor part
        w = parse_weights("factors:0,top:1,sensor:0,values:0")
        self.assertIn(distance(S[0], S[1], w), (0.0, 1.0))

    def test_parse_weights(self):
        self.assertEqual(parse_weights(None), DEFAULT_WEIGHTS)
        self.assertEqual(parse_weights("top:0.5")["top"], 0.5)
        for bad in ("nope:1", "top:x", "top:-1", "factors:0,top:0,sensor:0,values:0"):
            with self.assertRaises(BadRequest):
                parse_weights(bad)

    def test_find_similar_recovers_planted_cause(self):
        planted = [s for s in self.S if s["planted_cause"]]
        good = tot = 0
        for t in planted:
            res = find_similar(self.S, t, n=5)
            self.assertNotIn(sig_key(t), [x["key"] for x in res["similar"]])
            ds = [x["distance"] for x in res["similar"]]
            self.assertEqual(ds, sorted(ds))
            self.assertEqual(res["n_total"], len(self.S) - 1)
            top = res["similar"][0]
            self.assertTrue(top["deep_link"]["state"]["selectedDet"] == top["det_id"])
            same = [x for x in res["similar"] if x["planted_cause"]]
            good += sum(1 for x in same if x["planted_cause"] == t["planted_cause"])
            tot += len(same)
            if top["top_factor"] == t["top_factor"]:
                self.assertIn(t["top_factor"], top["shared_factors"])
        self.assertGreaterEqual(good / tot, 0.9)

    def test_cluster_purity_per_planted_cause(self):
        cl = cluster(self.S)
        self.assertEqual(sorted(i for c in cl for i in c["members"]), list(range(len(self.S))))
        P = planted_purity(self.S, cl)
        self.assertIsNotNone(P)
        causes = {x["cause"] for x in P["by_cause"]}
        self.assertGreaterEqual(len(causes), 5)
        for x in P["by_cause"]:
            self.assertGreaterEqual(x["purity"], 0.9, x)
        self.assertGreaterEqual(P["mean_completeness"], 0.8)
        # deterministic, ids stable
        cl2 = cluster(list(self.S))
        self.assertEqual([(c["id"], c["members"]) for c in cl], [(c["id"], c["members"]) for c in cl2])

    def test_cluster_summary(self):
        cl = cluster(self.S)
        out = summarize_clusters(self.S, cl)
        self.assertEqual(out["n_fp"], len(self.S))
        self.assertAlmostEqual(sum(c["share"] for c in out["clusters"]), 1.0, places=2)
        ns = [c["n"] for c in out["clusters"]]
        self.assertEqual(ns, sorted(ns, reverse=True))
        c = out["clusters"][0]
        self.assertEqual([e["why"] for e in c["examples"]], ["highest score", "longest-lived track", "median score", "typical (medoid)"])
        self.assertTrue(all(e["key"] in c["members"] for e in c["examples"]))
        for k in ("classes", "distance_m", "ego", "slot_group", "dominant_sensor", "values", "cohesion"):
            self.assertIn(k, c)
        self.assertEqual(sum(b["n"] for b in c["distance_m"]["bins"]), c["n"])
        # a larger threshold merges more, a tiny one keeps the initial groups
        self.assertLessEqual(len(cluster(self.S, threshold=0.9)), len(cl))
        self.assertGreaterEqual(len(cluster(self.S, threshold=0.01)), len(cl))


class SignatureMaterialisationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = explain_runs()["runs_dir"]
        cls.ev = os.path.join(tmpdir(), "evidence")
        cls.req = lambda self=None, **kw: MaterializeRequest(**{"runs": ["x"], "dataset_version": "xsig", "evidence_dir": cls.ev,
                                                                "runs_dir": cls.runs, "match_configs": [MatchConfig()],
                                                                "signatures": True, **kw})
        cls.rep = materialize(cls.req())
        cls.q = open_query_engine(dataset_dir(cls.ev, "xsig"))

    def test_rows_and_stage(self):
        st = {s["stage"]: s for s in self.rep["stages"]}
        sig = st["sig:x:greedy_center_bev-d2-s0.3-ca"]
        self.assertEqual(sig["status"], "computed")
        n_fp = self.q.execute("SELECT COUNT(*) FROM evaluation_record WHERE model_id = 'x' AND status = 'FP'").rows[0][0]
        self.assertEqual(sig["rows"]["fp_signature"], n_fp)
        self.assertEqual(self.rep["tables"]["fp_signature"], n_fp)
        man = read_manifest(self.ev, "xsig")
        self.assertEqual(man["signatures"]["signature_version"], SIGNATURE_VERSION)
        self.assertIn("sig:x:greedy_center_bev-d2-s0.3-ca", man["signatures"]["stages"])
        self.assertTrue(validate(self.ev, "xsig")["ok"], validate(self.ev, "xsig")["problems"])

    def test_joins(self):
        res = self.q.execute(
            "SELECT s.top_factor, s.cluster_id, f.category, p.score, fs.ego_speed_m_s, s.signature_version, s.kind "
            "FROM fp_signature s JOIN fp_forensics f ON f.eval_key = s.eval_key "
            "JOIN prediction p ON p.pred_key = s.pred_key "
            "JOIN frame_state fs ON fs.seq_id = s.seq_id AND fs.frame_index = s.frame_index")
        self.assertEqual(len(res.rows), self.rep["tables"]["fp_signature"])
        self.assertTrue(all(r[0] and r[1] and r[5] == SIGNATURE_VERSION for r in res.rows))
        # cluster purity holds in the store too
        rows = self.q.execute("SELECT planted_cause, cluster_id, COUNT(*) FROM fp_signature WHERE planted_cause IS NOT NULL "
                              "GROUP BY 1, 2").rows
        by = collections.defaultdict(dict)
        for cause, cid, n in rows:
            by[cause][cid] = n
        cl_planted = collections.Counter()
        for cause, d in by.items():
            for cid, n in d.items():
                cl_planted[cid] += n
        for cause, d in by.items():
            cid = max(d, key=lambda k: (d[k], k))
            self.assertGreaterEqual(d[cid] / cl_planted[cid], 0.9, cause)
        js = json.loads(self.q.execute("SELECT signature_json FROM fp_signature LIMIT 1").rows[0][0])
        self.assertIn("factors", js)

    def test_rerun_is_cached_and_byte_identical(self):
        h0 = (store_digest(self.ev, "xsig"), sha(os.path.join(self.ev, "xsig", "manifest.json")))
        rep = materialize(self.req())
        self.assertEqual(rep["computed_stages"], 0)
        self.assertTrue(all(s["status"] == "cached" for s in rep["stages"]))
        self.assertEqual(h0, (store_digest(self.ev, "xsig"), sha(os.path.join(self.ev, "xsig", "manifest.json"))))
        dry = materialize(self.req(dry_run=True, signature_threshold=0.5))
        st = {s["stage"]: s["status"] for s in dry["stages"]}
        self.assertEqual(st["sig:x:greedy_center_bev-d2-s0.3-ca"], "would_compute")
        self.assertEqual(st["eval:x:greedy_center_bev-d2-s0.3-ca"], "cached")

    def test_without_flag_no_signatures(self):
        ev = os.path.join(tmpdir(), "evidence")
        rep = materialize(MaterializeRequest(runs=["x"], dataset_version="plain", evidence_dir=ev, runs_dir=self.runs))
        self.assertFalse(any(s["stage"].startswith("sig:") for s in rep["stages"]))
        self.assertEqual(rep["tables"]["fp_signature"], 0)
        self.assertNotIn("signatures", read_manifest(ev, "plain"))
        # adding the flag later computes only the signature stage
        rep2 = materialize(MaterializeRequest(runs=["x"], dataset_version="plain", evidence_dir=ev, runs_dir=self.runs, signatures=True))
        self.assertEqual([s["stage"] for s in rep2["stages"] if s["status"] == "computed"], ["sig:x:greedy_center_bev-d2-s0.3-ca"])

    def test_old_store_without_table_validates(self):
        ev = os.path.join(tmpdir(), "evidence")
        materialize(MaterializeRequest(runs=["x"], dataset_version="old", evidence_dir=ev, runs_dir=self.runs,
                                       store="sqlite"))
        conn = sqlite3.connect(db_path(ev, "old"))
        conn.execute("DROP TABLE fp_signature")
        conn.commit()
        conn.close()
        self.assertTrue(validate(ev, "old")["ok"])
        if not duckdb_available():
            return
        materialize(MaterializeRequest(runs=["x"], dataset_version="oldp", evidence_dir=ev, runs_dir=self.runs,
                                       store="duckdb"))
        cat_path = os.path.join(dataset_dir(ev, "oldp"), "parquet", "_catalog.json")
        with open(cat_path, encoding="utf-8") as f:
            cat = json.load(f)
        del cat["tables"]["fp_signature"]
        with open(cat_path, "w", encoding="utf-8") as f:
            json.dump(cat, f)
        self.assertTrue(validate(ev, "oldp")["ok"])


class TraceDiffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = Store(variant_a())
        cls.R, cls.A = st.get("x"), st.get("xa")
        cls.p = params_from_query({})
        cls.pl = [x for x in cls.R.manifest["synthetic"]["planted_causes"] if x["seq_id"] == SEQ]

    def test_identical_runs_have_no_changes(self):
        x = self.pl[0]
        d = trace_diff(self.R, self.R, SEQ, x["index"], self.p, det=x["det_id"])
        self.assertTrue(d["alignment"]["aligned"])
        self.assertEqual(d["alignment"]["b"]["det"], x["det_id"])
        self.assertEqual(d["ranked"], [])
        self.assertEqual(d["what_changed"], [])
        self.assertTrue(all(lk["summary"].endswith("no change") for lk in d["links"]))

    def test_alignment_methods(self):
        # TP -> the B detection matched to the same GT
        fr = self.R.frame(SEQ, 5)
        ana = analyze_frame(self.R, SEQ, 5, self.p)
        tp = next(a for a in ana["det"] if a["status"] == "TP")
        al = align(self.R, self.A, SEQ, 5, self.p, det=tp["id"])
        anb = analyze_frame(self.A, SEQ, 5, self.p)
        gb = next(g for g in anb["gt"] if g["id"] == tp["gt_id"])
        if gb["status"] == "TP":
            self.assertEqual((al["method"], al["b"]["det"]), ("gt_match", gb["det_id"]))
        self.assertEqual(al["gt_a"], tp["gt_id"])
        # GT target
        alg = align(self.R, self.A, SEQ, 5, self.p, gt=tp["gt_id"])
        self.assertEqual(alg["a"]["det"], tp["id"])
        # explicit B detection
        b0 = self.A.frame(SEQ, 5)["detections"][0]["id"]
        self.assertEqual(align(self.R, self.A, SEQ, 5, self.p, det=tp["id"], b_det=b0)["method"], "given")
        # FPs without a GT -> nearest detection / slot of the same class
        for x in self.pl:
            al = align(self.R, self.A, SEQ, x["index"], self.p, det=x["det_id"])
            self.assertIn(al["method"], ("gt_match", "nearest_detection", "nearest_slot", "none"))
            if al["aligned"]:
                self.assertLessEqual(al["dist_m"], al["radius_m"] + 1e-6)
        with self.assertRaises(NotFound):
            align(self.R, self.A, SEQ, 5, self.p, det=9999)
        with self.assertRaises(BadRequest):
            align(self.R, self.A, SEQ, 5, self.p)
        self.assertIsNotNone(fr)

    def test_diff_ranking(self):
        seen_status_change = False
        for x in self.pl:
            d = trace_diff(self.R, self.A, SEQ, x["index"], self.p, det=x["det_id"], workspace_root=WS)
            if not d["alignment"]["aligned"]:
                self.assertIsNone(d["b"])
                continue
            mags = [r["magnitude"] for r in d["ranked"]]
            self.assertEqual(mags, sorted(mags, reverse=True))
            wc = [c["magnitude"] for c in d["what_changed"]]
            self.assertEqual(wc, sorted(wc, reverse=True))
            self.assertEqual(len(d["links"]), 11)
            for lk in d["links"]:
                self.assertTrue(lk["summary"].startswith(lk["title"]))
                self.assertEqual(lk["magnitude"], lk["changes"][0]["magnitude"] if lk["changes"] else 0.0)
                self.assertTrue(all(0 <= c["magnitude"] <= 1 for c in lk["changes"]))
            if d["a"]["status"] != d["b"]["status"]:
                seen_status_change = True
                self.assertEqual(d["ranked"][0]["magnitude"], 1.0)
                oc = next(lk for lk in d["links"] if lk["id"] == "outcome")
                self.assertEqual(next(c for c in oc["changes"] if c["key"] == "status")["magnitude"], FLIPS["status"])
            self.assertIn("Largest change", d["headline"])
        self.assertTrue(seen_status_change, "variant a vs b should differ in status for some planted FP")

    def test_diff_traces_synthetic_change(self):
        x = self.pl[0]
        ta = build_trace(self.R, SEQ, x["index"], self.p, det_id=x["det_id"])
        tb = json.loads(json.dumps(ta))
        tb["status"] = "TP"
        for lk in tb["links"]:
            if lk["id"] == "output":
                lk["data"]["logit_margin_to_thr"] = (lk["data"]["logit_margin_to_thr"] or 0) - 1.0
        links = {lk["id"]: lk for lk in diff_traces(ta, tb)}
        self.assertEqual(links["outcome"]["magnitude"], 1.0)
        ch = next(c for c in links["output"]["changes"] if c["key"] == "logit_margin")
        self.assertAlmostEqual(ch["delta"], -1.0, places=3)
        self.assertAlmostEqual(ch["magnitude"], 0.5, places=3)
        self.assertEqual(links["saw"]["changes"], [])


class PopulationRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runs = variant_a()
        cls.app = App(runs, os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        # W32: signatures / clusters are background jobs; this caller waits for them (bounded wait=, else 202)
        c.request("GET", "/api/x/explain" + path + ("&" if "?" in path else "?") + "wait=280")
        r = c.getresponse()
        data = r.read()
        c.close()
        self.assertEqual(r.status, status, data[:300])
        return json.loads(data)

    def test_routes(self):
        routes = self.get("")["routes"]
        for k in ("runs/{run}/signatures", "runs/{run}/fp-clusters", "runs/{run}/frames/{seq}/{i}/similar",
                  "runs/{run}/frames/{seq}/{i}/diff"):
            self.assertTrue(any(x.startswith(k) for x in routes), k)
        S = self.get("/runs/x/signatures")
        self.assertGreater(S["n"], 10)
        self.assertTrue(self.get("/runs/x/signatures")["cache"]["hit"])
        C = self.get("/runs/x/fp-clusters")
        self.assertEqual(C["n_fp"], S["n"])
        self.assertGreaterEqual(C["planted"]["min_purity"], 0.9)
        self.assertLessEqual(len(self.get("/runs/x/fp-clusters?thr=0.9")["clusters"]), len(C["clusters"]))
        s0 = S["signatures"][0]
        sim = self.get(f"/runs/x/frames/{s0['seq_id']}/{s0['index']}/similar?det={s0['det_id']}&n=5")
        self.assertEqual(len(sim["similar"]), 5)
        self.assertIsNotNone(sim["cluster"])
        one = self.get(f"/runs/x/frames/{s0['seq_id']}/{s0['index']}/signature?det={s0['det_id']}")
        self.assertEqual(one["signature"]["top_factor"], s0["top_factor"])
        d = self.get(f"/runs/x/frames/{s0['seq_id']}/{s0['index']}/diff?run_b=xa&det={s0['det_id']}")
        self.assertEqual(d["run_b"], "xa")
        self.assertEqual(len(d["links"]), 11 if d["alignment"]["aligned"] else 0)
        self.get(f"/runs/x/frames/{SEQ}/2/diff?det=0", 400)
        self.get(f"/runs/x/frames/{SEQ}/2/diff?run_b=nope&det=0", 404)
        self.get(f"/runs/x/frames/{SEQ}/2/diff?run_b=xa&det=0&radius=-1", 400)
        self.get(f"/runs/x/fp-clusters?thr=7", 400)
        self.get(f"/runs/x/fp-clusters?w=bad:1", 400)
        self.get(f"/runs/x/frames/{SEQ}/2/similar?det=0&n=0", 400)


if __name__ == "__main__":
    unittest.main()
