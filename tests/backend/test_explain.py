"""Explain (schema 1.3): synthetic explain tensors, FP backtrace recovery of planted causes, matching / funnel / DN /
contrib views, run internals, graceful degradation (no explain tensors, no GT) and the /api/x/explain routes."""
import collections
import http.client
import json
import math
import os
import threading
import unittest

import make_synthetic_run as msr
import explain_synth as xs
from helpers import WS, synth_runs, tmpdir
from gtdebug_backend.analysis import params_from_query
from gtdebug_backend.explain.common import XF, explain_meta
from gtdebug_backend.explain.contrib import ablation, frame_contrib, slot_contrib
from gtdebug_backend.explain.dn import frame_dn
from gtdebug_backend.explain.factors import compute_factors
from gtdebug_backend.explain.findings import load as load_findings, related
from gtdebug_backend.explain.funnel import frame_funnel, output_stage
from gtdebug_backend.explain.internals import InternalsCache, compute
from gtdebug_backend.explain.matching import Matching, frame_matching
from gtdebug_backend.explain.trace import build_trace
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import NotFound, Store

SEQ = "seq_0001"
_runs: dict = {}


def explain_runs() -> dict:
    """runs/x (explain profile, sensors, GT; seed of synthetic_explain), runs/x_nogt (explain, no GT)."""
    if not _runs:
        runs = os.path.join(tmpdir(), "runs")
        msr.generate(os.path.join(runs, "x"), seed=21, variant="b", n_seq=2, n_frames=16, images=False, quiet=True,
                     profile="explain", sensors=True, explain=True)
        msr.generate(os.path.join(runs, "x_nogt"), seed=22, variant="b", n_seq=1, n_frames=12, images=False, quiet=True,
                     profile="explain", no_gt=True, explain=True)
        _runs["runs_dir"] = runs
    return _runs


def recovery(run, p):
    """(per-cause [n, top1], misses) over the planted FPs (planted detections that are FP under p)."""
    res = collections.defaultdict(lambda: [0, 0])
    miss = []
    for x in run.manifest["synthetic"]["planted_causes"]:
        tr = build_trace(run, x["seq_id"], x["index"], p, det_id=x["det_id"], workspace_root=WS, light=True)
        if tr["status"] != "FP":
            continue
        ok = bool(tr["factors"]) and tr["factors"][0]["code"] == x["expected_factor"]
        res[x["cause"]][0] += 1
        res[x["cause"]][1] += ok
        if not ok:
            miss.append((x, [f["code"] for f in tr["factors"][:3]]))
    return res, miss


class SyntheticExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = Store(explain_runs()["runs_dir"])
        cls.R, cls.N = st.get("x"), st.get("x_nogt")
        cls.p = params_from_query({})

    def test_manifest_schema_13(self):
        m = self.R.manifest
        self.assertEqual(m["schema_version"], "1.3.0")
        self.assertEqual(m["source"]["capture_level"], "explain")
        caps = m["model"]["capabilities"]
        for k in ("explain_logits", "explain_topk", "explain_matching", "explain_dn", "explain_contrib", "explain_attrib"):
            self.assertTrue(caps[k], k)
        ex = m["model"]["explain"]
        names = [t["name"] for t in ex["matching"]["cost_terms"]]
        self.assertIn("box:BoxCost.pos", names)
        self.assertEqual(ex["matching"]["cost_terms"][-1]["kind"], "bias")
        self.assertIn("drop:radar_bev_s8", ex["attrib"]["ablate_names"])
        self.assertNotIn("drop:radar", ex["attrib"]["ablate_names"])  # identical to the single radar map
        self.assertEqual(m["model"]["score_threshold"], 0.3)
        causes = {x["cause"] for x in m["synthetic"]["planted_causes"]}
        self.assertEqual(causes, set(xs.CAUSE_FACTOR))
        nm = self.N.manifest["model"]["capabilities"]
        self.assertFalse(nm["explain_matching"])
        self.assertFalse(nm["explain_dn"])

    def test_tensor_contract(self):
        ix = self.R.idx(SEQ, 5)["tensors"]
        L, N, M = 4, 32 + 896 + 256, 8
        G = self.R.idx(SEQ, 5)["tensors"]["m.gt_rows"]["shape"][0]
        exp = {"q.layer.logits": [L, N, 4], "post.rank": [N], "mem.kept_by_boost": [N], "trk.decision": [N],
               "q.layer.contrib": [L, N, M], "q.layer.contrib_bias": [L, N], "q.layer.sample_oob": [L, N, M],
               "q.layer.sample_feat_stats": [L, N, M, 3], "m.assign": [L, N], "m.cost": [L, 5, N, G], "m.bias": [N]}
        for k, s in exp.items():
            self.assertEqual(ix[k]["shape"], s, k)
        self.assertNotIn("dn.noisy_size", ix)
        self.assertIn("x.base_center", ix)
        nogt = self.N.idx(SEQ, 3)["tensors"]
        self.assertNotIn("m.assign", nogt)
        self.assertNotIn("dn.gt_row", nogt)
        self.assertIn("x.slots", nogt)

    def test_tensor_consistency(self):
        xf = XF(self.R, SEQ, 6, self.p)
        cb, c = xf.t("q.layer.contrib_bias"), xf.t("q.layer.contrib")
        for n in (0, 100, 1000):
            self.assertAlmostEqual(sum(c.block(3, n)) + cb.at(3, n), 1.0, places=4)
        rank = list(xf.t("post.rank").data)
        self.assertEqual(sorted(rank), list(range(xf.N)))
        out = xf.t("post.out_index").data
        for d in xf.fr["detections"]:
            self.assertEqual(out[d["query"]], d["id"])
        keep = [n for n, k in enumerate(xf.t("mem.keep").data) if k]
        self.assertEqual(sorted(keep), sorted(xf.fr["memory_selected_slots"]))
        kb = xf.t("mem.kept_by_boost").data
        self.assertTrue(all(keep_ for keep_, b in zip(xf.t("mem.keep").data, kb) if b))
        M = Matching(xf)
        for l in range(M.L):
            used = [M.assigned(l, n) for n in range(M.N) if M.assigned(l, n) >= 0]
            self.assertEqual(len(used), len(set(used)))
        # cost terms + bias = total
        a = next(n for n in range(M.N) if M.assigned(3, n) >= 0)
        t = M.terms(3, a, M.assigned(3, a))
        self.assertAlmostEqual(sum(t["terms"].values()) + t["bias"], t["total"], delta=0.02 * max(1, abs(t["total"])))

    def test_bundle_checker_passes(self):
        """The capture's own bundle checker (adapters/capture) accepts the synthetic explain run."""
        import sys
        cap = os.path.join(WS, "adapters", "capture")
        if not os.path.isfile(os.path.join(cap, "gtdebug_capture", "explain", "report.py")):
            self.skipTest("capture bundle checker not present")
        sys.path.insert(0, cap)
        try:
            from gtdebug_capture.explain.report import check_bundle
        finally:
            sys.path.remove(cap)
        rep = check_bundle(self.R.path)
        self.assertTrue(rep["ok"], rep["bundle_problems"][:5])

    def test_recovers_planted_causes(self):
        """The trace recovers the planted cause as top factor for >= 90% of planted FPs (and for every cause)."""
        res, miss = recovery(self.R, self.p)
        n = sum(v[0] for v in res.values())
        ok = sum(v[1] for v in res.values())
        self.assertGreaterEqual(n, 30)
        self.assertGreaterEqual(ok / n, 0.9, miss[:5])
        for cause, (k, good) in res.items():
            self.assertGreaterEqual(good / k, 0.75, (cause, miss[:5]))

    def test_recovers_on_generated_artifact_run(self):
        st = Store(os.path.join(WS, "artifacts", "runs"))
        try:
            run = st.get("synthetic_explain")
        except NotFound:
            self.skipTest("artifacts/runs/synthetic_explain not generated")
        res, miss = recovery(run, self.p)
        n = sum(v[0] for v in res.values())
        self.assertGreaterEqual(sum(v[1] for v in res.values()) / n, 0.9, miss[:5])

    def test_trace_chain_and_links(self):
        x = next(x for x in self.R.manifest["synthetic"]["planted_causes"] if x["cause"] == "memory_carryover")
        tr = build_trace(self.R, x["seq_id"], x["index"], self.p, det_id=x["det_id"], workspace_root=WS)
        self.assertEqual([l["id"] for l in tr["links"]], ["outcome", "output", "origin", "layers", "looked", "saw", "talked",
                                                          "matching", "memory", "sensors", "verdict"])
        for l in tr["links"]:
            self.assertIn(l["kind"], ("measured", "hypothesis", "missing"))
            self.assertTrue(l["summary"])
        by = {l["id"]: l for l in tr["links"]}
        self.assertTrue(all(l["kind"] == "measured" for k, l in by.items() if k != "verdict"), [(k, l["kind"]) for k, l in by.items()])
        lin = by["origin"]["data"]["lineage"]
        self.assertTrue(lin["boost_recent"])
        self.assertTrue(lin["gt_matched_along"])
        self.assertEqual(tr["factors"][0]["code"], "memory_carryover")
        self.assertEqual(tr["factors"][0]["basis"], "ablation")
        self.assertTrue(tr["planted"]["recovered"])
        self.assertIn("F-32", [f["id"] for f in tr["findings"]])
        self.assertTrue(tr["next_checks"])
        self.assertIn("sensors", by["sensors"]["data"])

    def test_trace_default_and_slot(self):
        xf = XF(self.R, SEQ, 4, self.p)
        tr = build_trace(self.R, SEQ, 4, self.p, workspace_root=WS)
        fps = sorted((d for d in xf.fr["detections"] if xf.ana_by_det[d["id"]]["status"] == "FP"), key=lambda d: -d["score"])
        self.assertEqual(tr["detection"]["id"], fps[0]["id"])
        undecoded = next(n for n in range(xf.N) if n not in xf.det_by_slot)
        t2 = build_trace(self.R, SEQ, 4, self.p, slot=undecoded, workspace_root=WS)
        self.assertEqual(t2["status"], "NOT_DECODED")
        with self.assertRaises(NotFound):
            build_trace(self.R, SEQ, 4, self.p, det_id=99999)

    def test_matching_duplicate_margin(self):
        x = next(x for x in self.R.manifest["synthetic"]["planted_causes"] if x["cause"] == "localization")
        tr = build_trace(self.R, x["seq_id"], x["index"], self.p, det_id=x["det_id"], workspace_root=WS, light=True)
        mt = next(l for l in tr["links"] if l["id"] == "matching")["data"]
        self.assertEqual(mt["winner_slot"], x["winner_slot"])
        self.assertGreater(mt["margin"]["box"], 0)
        self.assertEqual(mt["margin"]["decided_by"], "box")
        fm = frame_matching(XF(self.R, x["seq_id"], x["index"], self.p))
        self.assertTrue(fm["available"])
        self.assertEqual(len(fm["assignments"]), 4)
        self.assertTrue(fm["matrix"]["slots"])

    def test_funnel_dn_contrib(self):
        xf = XF(self.R, SEQ, 7, self.p)
        f = frame_funnel(xf)
        self.assertTrue(f["measured"])
        st = {s["stage"]: s["n"] for s in f["stages"]}
        self.assertEqual(st["topk"], 256)
        self.assertEqual(f["memory"]["kept"], 256)
        self.assertIn("kept_by_boost", f["memory"])
        o = output_stage(xf, xf.fr["detections"][0]["query"])
        self.assertEqual(o["rank"], 0)
        self.assertIsNotNone(o["class_margin"])
        dn = frame_dn(xf)
        self.assertTrue(dn["available"])
        cars = next(c for c in dn["summary"]["by_class"] if c["cls"] == 0)
        errs = [b["err_m"] for b in cars["bins"] if b["n"] >= 5]
        self.assertGreater(errs[-1], errs[0])  # more noise, more error
        pl = cars["per_layer_err_m"]
        self.assertLess(pl[-1], pl[0])         # later layers denoise
        fc = frame_contrib(xf)
        self.assertTrue(fc["available"])
        sc = slot_contrib(xf, xf.fr["detections"][0]["query"])
        self.assertEqual(sc["kind"], "measured")
        self.assertEqual(len(sc["contrib_bias"]), 4)
        ab = ablation(xf, xf.fr["detections"][0]["query"])
        self.assertTrue(ab["available"])
        learned = next(d["query"] for d in xf.fr["detections"] if 32 <= d["query"] < 928 and d["query"] in [int(v) for v in xf.t("x.slots").data])
        abl = ablation(xf, learned)
        npq = next(a for a in abl["ablations"] if a["name"] == "no_prev_query")
        self.assertFalse(npq["applicable"])

    def test_internals_and_cache(self):
        out = compute(self.R, self.p, WS)
        for k in ("funnel", "scores", "contrib", "oob", "matching", "dn", "memory", "fp_factors", "planted"):
            self.assertIn(k, out)
        self.assertTrue(out["matching"]["available"])
        self.assertTrue(out["dn"]["available"])
        self.assertGreater(out["memory"]["kept_by_boost"], 0)
        self.assertGreaterEqual(out["planted"]["top1_rate"], 0.9)
        cache = InternalsCache()
        a = cache.get(self.R, self.p, WS)
        b = cache.get(self.R, self.p, WS)
        self.assertFalse(a["cache"]["hit"])
        self.assertTrue(b["cache"]["hit"])
        self.assertEqual(a["cache"]["key"], b["cache"]["key"])

    def test_no_gt_explain_run(self):
        tr = build_trace(self.N, SEQ, 5, self.p, workspace_root=WS)
        by = {l["id"]: l for l in tr["links"]}
        self.assertEqual(tr["status"], "UNLABELLED")
        self.assertEqual(by["outcome"]["kind"], "missing")
        self.assertEqual(by["matching"]["kind"], "missing")
        self.assertEqual(by["saw"]["kind"], "measured")  # ablations still captured
        self.assertTrue(tr["factors"])
        out = compute(self.N, self.p, WS)
        self.assertFalse(out["matching"]["available"])
        self.assertEqual(out["matching"]["needs"], "gt")
        self.assertFalse(out["fp_factors"]["available"])


class DegradationTests(unittest.TestCase):
    """Runs without explain tensors (schema 1.1) and without GT still trace, with links marked missing."""

    @classmethod
    def setUpClass(cls):
        cls.A = Store(synth_runs()["runs_dir"]).get("synth_a")
        cls.p = params_from_query({})

    def test_trace_without_explain_tensors(self):
        for i in (3, 9, 15):
            tr = build_trace(self.A, SEQ, i, self.p, workspace_root=WS)
            by = {l["id"]: l for l in tr["links"]}
            self.assertEqual(len(tr["links"]), 11)
            self.assertEqual(by["matching"]["kind"], "missing")
            self.assertIn("explain_matching", [n["flag"] for n in by["matching"]["needs"]])
            self.assertEqual(by["saw"]["kind"], "hypothesis")  # sensor-norm fallback
            self.assertEqual(by["sensors"]["kind"], "missing")
            self.assertEqual(by["layers"]["kind"], "measured")
            self.assertTrue(tr["factors"])
            self.assertTrue(any("explain_" in c for c in tr["next_checks"]))
            for f in tr["factors"]:
                if f["basis"] == "rule":
                    self.assertLessEqual(f["weight"], 0.5)
                    self.assertEqual(f["kind"], "hypothesis")

    def test_views_without_explain_tensors(self):
        xf = XF(self.A, SEQ, 4, self.p)
        self.assertFalse(frame_matching(xf)["available"])
        self.assertEqual(frame_dn(xf)["needs"], "explain_dn")
        self.assertFalse(frame_contrib(xf)["available"])
        f = frame_funnel(xf)
        self.assertFalse(f["measured"])
        self.assertEqual({s["stage"]: s["n"] for s in f["stages"]}["topk"], 256)
        self.assertFalse(ablation(xf, 0)["available"])
        out = compute(self.A, self.p, WS)
        self.assertFalse(out["contrib"]["available"])
        self.assertEqual(out["contrib"]["needs"], "explain_contrib")
        self.assertTrue(out["fp_factors"]["available"])
        self.assertFalse(out["planted"]["available"])

    def test_meta_and_findings(self):
        m = explain_meta(self.A)
        self.assertEqual(m["cost_terms"], [])
        res = load_findings(WS)
        self.assertIn("F-32", res["findings"])
        self.assertEqual([p for p in res["problems"] if "unknown" in p], [])
        rel = related(WS, ["memory_carryover", "radar_driven"])
        self.assertEqual(rel[0]["id"], "F-32")
        self.assertTrue(all(r["ref"].startswith("docs/ground_truth/11_findings.md#f-") for r in rel))

    def test_factor_rules(self):
        p = self.p
        base = {"status": "FP", "score": 0.5, "thr": 0.3, "hyps": []}
        f = compute_factors({**base, "output": {"logit_margin_to_thr": 0.01, "score_threshold": 0.3}}, p)
        self.assertEqual(f[0]["code"], "topk_edge")
        f = compute_factors({**base, "drops": {"radar": 0.45, "camera": 0.03, "lidar": 0.02}}, p)
        self.assertEqual(f[0]["code"], "radar_driven")
        self.assertEqual(f[0]["basis"], "ablation")
        f = compute_factors({**base, "nearest_same": {"id": 3, "dist": 0.5, "cls": 0}, "matching": {"available": False}}, p)
        self.assertEqual(f[0]["code"], "duplicate")
        self.assertEqual(f[0]["kind"], "hypothesis")
        f = compute_factors({**base, "layers": {"cross_layer": 3, "rise": 0.3, "sattn_share": 0.9},
                             "ablation": {"available": True, "ablations": [{"name": "no_self_attn", "score": 0.02}]}}, p)
        self.assertEqual(f[0]["code"], "late_selfattn")
        self.assertEqual(compute_factors({"status": "FP", "score": 0.5, "hyps": []}, p), [])


class ExplainApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runs = explain_runs()["runs_dir"]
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
        c.request("GET", "/api/x/explain" + path)
        r = c.getresponse()
        data = r.read()
        c.close()
        self.assertEqual(r.status, status, data[:300])
        return json.loads(data)

    def test_routes(self):
        self.assertTrue(any(x.startswith("runs/{run}/frames") for x in self.get("")["routes"]))
        caps = self.get("/runs/x/capabilities")
        self.assertTrue(caps["captured"]["explain_attrib"])
        self.assertGreater(caps["planted_causes"], 0)
        tr = self.get("/runs/x/frames/seq_0001/4/trace?score_thr=0.3")
        self.assertEqual(len(tr["links"]), 11)
        d = tr["detection"]["id"]
        self.assertEqual(self.get(f"/runs/x/frames/seq_0001/4/trace?det={d}")["detection"]["id"], d)
        self.assertTrue(self.get("/runs/x/frames/seq_0001/4/matching")["available"])
        self.assertTrue(self.get("/runs/x/frames/seq_0001/4/matching?slots=0,1,2")["matrix"]["slots"])
        self.assertIn("stages", self.get("/runs/x/frames/seq_0001/4/funnel"))
        self.assertTrue(self.get("/runs/x/frames/seq_0001/4/dn")["available"])
        self.assertTrue(self.get("/runs/x/frames/seq_0001/4/contrib")["available"])
        self.assertIn("ablation", self.get(f"/runs/x/frames/seq_0001/4/contrib?slot={tr['slot']}"))
        self.assertTrue(self.get("/runs/x/planted")["planted"])
        self.assertIn("funnel", self.get("/runs/x_nogt/internals"))

    def test_errors(self):
        self.get("/runs/x/frames/seq_0001/4/trace?det=abc", 400)
        self.get("/runs/x/frames/seq_0001/4/trace?det=99999", 404)
        self.get("/runs/x/frames/seq_0001/999/trace", 404)
        self.get("/runs/x/frames/seq_0001/4/contrib?slot=999999", 400)
        self.get("/runs/x/frames/seq_0001/4/bogus", 404)
        self.get("/runs/nope/internals", 404)
