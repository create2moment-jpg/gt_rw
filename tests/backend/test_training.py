"""Training-log parser, loss-balancing analyses (against hand-computed values), profiles, synthetic generator."""
import json
import math
import os
import re
import unittest

from helpers import WS, tmpdir
from gtdebug_backend.training_logs import analysis as A
from gtdebug_backend.training_logs import parser as P
from gtdebug_backend.integ_ref import training_profiles as PR
from gtdebug_backend.ext import training as EXT

T = "multiviewbox3d_embd"


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join("" if v is None else str(v) for v in r) + "\n")


def uw_cols(sub):
    b = f"train_{T}/{sub}"
    return [f"{b}/unweighted_loss", f"{b}/weighted_loss", f"{b}/weighted_loss_no_reg", f"{b}/uncertainty_weight_log_sigma"]


def uw_vals(L, s, W, c):
    nr = W * L / (c * math.exp(2 * s) + 1e-10)
    return [L, nr + W * s, nr, s]


class ParserTests(unittest.TestCase):
    def test_lightning_layout_sparse_rows_and_robustness(self):
        d = tmpdir()
        hdr = ["epoch", "step", "train_total_loss", *uw_cols("d0_loss_cls"), "lr-AdamW", "grad_2.0_norm_total",
               "train_total_loss_epoch", "val_total_loss_epoch", "weird"]
        rows = [
            [0, 0, 1.5, 2.0, 1.0, 0.9, 0.05, None, 3.0, None, None, "abc"],
            [None, 0, None, None, None, None, None, 1e-4, None, None, None, None],   # LR monitor row, same step
            [0, 10, "nan", 1.9, 0.9, 0.8, 0.04, None, "inf", None, None, 5],
            [None, 10, None, None, None, None, None, 2e-4, None, None, None, None],
            [0, 19, None, None, None, None, None, None, None, 1.2, 1.1, None],        # epoch row only
        ]
        write_csv(os.path.join(d, "csv", "exp", "version_0", "metrics.csv"), hdr, rows)
        log = P.load_log(d, "x")
        self.assertEqual(log.steps, [0, 10, 19])
        self.assertEqual(log.cols["lr-AdamW"][:2], [1e-4, 2e-4])
        self.assertTrue(math.isnan(log.cols["train_total_loss"][1]))
        self.assertEqual(log.cols["train_total_loss"][0], 1.5)
        self.assertIn("train_total_loss_epoch", log.epoch_cols)
        self.assertEqual(log.epoch_cols["train_total_loss_epoch"], [(19, 1.2)])
        self.assertGreaterEqual(log.skipped_cells, 1)
        cl = log.classification
        self.assertEqual(set(cl["sublosses"]), {f"{T}/d0_loss_cls"})
        self.assertEqual(set(cl["sublosses"][f"{T}/d0_loss_cls"]["cols"]), {"L", "weighted", "no_reg", "s"})
        self.assertEqual(cl["lr"], ["lr-AdamW"])
        self.assertEqual(cl["grad_norm"], ["grad_2.0_norm_total"])
        self.assertEqual(cl["totals"]["total"], "train_total_loss")
        self.assertIn("weird", cl["other"])
        self.assertEqual(log.series("grad_2.0_norm_total"), ([0], [3.0]))  # inf dropped
        s = log.summary()
        self.assertTrue(s["has_log_sigma"] and s["has_lr"] and s["has_grad_norm"])

    def test_versions_merge_and_jsonl_and_generic(self):
        d = tmpdir()
        write_csv(os.path.join(d, "csv", "e", "version_0", "metrics.csv"), ["step", "train_total_loss"], [[0, 3.0], [5, 2.0]])
        write_csv(os.path.join(d, "csv", "e", "version_1", "metrics.csv"), ["step", "train_total_loss"], [[5, 1.9], [9, 1.5]])
        log = P.load_log(d)
        self.assertEqual(log.steps, [0, 5, 9])
        self.assertEqual(log.cols["train_total_loss"], [3.0, 1.9, 1.5])  # later version wins
        self.assertTrue(any("merged" in n for n in log.notes))
        # JSONL with nested dicts and generic loss/log_sigma names, no metrics.csv
        j = tmpdir()
        with open(os.path.join(j, "m.jsonl"), "w") as f:
            f.write(json.dumps({"step": 1, "loss": {"cls": 1.0, "box": 2.0}, "log_sigma": {"cls": 0.1}, "lr": 1e-3}) + "\n")
            f.write("not json\n")
            f.write(json.dumps({"step": 2, "loss": {"cls": 0.9, "box": 1.8}, "lr": 9e-4}) + "\n")
        lj = P.load_log(j)
        cl = lj.classification
        self.assertTrue(cl["generic"])
        self.assertEqual(set(cl["sublosses"]), {"task/cls", "task/box"})
        self.assertEqual(cl["sublosses"]["task/cls"]["cols"], {"s": "log_sigma/cls", "L": "loss/cls"})
        self.assertEqual(cl["lr"], ["lr"])
        self.assertTrue(any("not JSON" in n for n in lj.notes))
        # no step column -> row index
        g = tmpdir()
        write_csv(os.path.join(g, "log.csv"), ["total_loss", "box_loss"], [[2.0, 1.0], [1.5, 0.8]])
        lg = P.load_log(g)
        self.assertEqual(lg.steps, [0, 1])
        self.assertIn("task/box", lg.classification["sublosses"])

    def test_nan_text_log_and_discovery(self):
        root = tmpdir()
        d = os.path.join(root, "run_a")
        write_csv(os.path.join(d, "metrics.csv"), ["step", "train_total_loss"], [[0, 1.0]])
        with open(os.path.join(d, "train.log"), "w") as f:
            f.write("x\nWARNING There are invalid gradients for: ['a']\nThere are invalid gradients for: ['b']\n")
        os.makedirs(os.path.join(root, "empty"))
        os.makedirs(os.path.join(root, "_hidden"))
        write_csv(os.path.join(root, "_hidden", "metrics.csv"), ["step"], [[0]])
        self.assertEqual(P.discover_logs(root), ["run_a"])
        self.assertEqual(P.load_log(d).nan_warnings, 2)


class ProfileTests(unittest.TestCase):
    def test_registry_and_weights(self):
        reg = PR.sd_registry()
        self.assertEqual(len(reg), 27)
        self.assertAlmostEqual(sum(w for _, w in reg.values()), 37.0)
        subs = {f"{T}/d0_loss_cls": (T, "d0_loss_cls"), f"{T}/d0_loss_bbox": (T, "d0_loss_bbox")}
        c = PR.resolve_constants(subs, "gt")
        self.assertEqual(c["profile"], "gt")
        self.assertAlmostEqual(c["per"][f"{T}/d0_loss_cls"]["W"], 1.5 / 37)
        self.assertEqual(c["per"][f"{T}/d0_loss_cls"]["c"], 1.0)
        self.assertEqual(c["per"][f"{T}/d0_loss_bbox"]["c"], 2.0)
        c5 = PR.resolve_constants(subs, "1v5r")
        self.assertAlmostEqual(c5["per"][f"{T}/d0_loss_cls"]["W"], 42 * 1.5 / 39.5)
        self.assertEqual(PR.detect_profile({"a": (T, "radar_head_class_loss")}), "1v5r")
        self.assertEqual(PR.detect_profile(subs), "gt")
        self.assertEqual(PR.guess_type("mid_semantic_loss"), "classification")
        self.assertEqual(PR.guess_type("height_loss"), "regression")
        meta = {"task_weights": {T: 2.0}, "post_uw_weights": {f"{T}/d0_loss_cls": 0.5}}
        cm = PR.resolve_constants(subs, "gt", meta)
        self.assertAlmostEqual(cm["per"][f"{T}/d0_loss_cls"]["W"], 1.0)
        self.assertEqual(cm["per"][f"{T}/d0_loss_cls"]["W_source"], "meta x meta")


def _two_loss_log(with_sigma=True, n=30):
    """cls: L 1.8, s = 1/2 ln 3.6 (q = 1/2); bbox: L 3.0, s = 0 (q = 1.5). W cls 1.2, bbox 0.8 (task weight 2)."""
    d = tmpdir()
    s_cls = 0.5 * math.log(3.6)
    hdr = ["step"] + uw_cols("d0_loss_cls") + uw_cols("d0_loss_bbox")
    rows = []
    for k in range(n):
        rows.append([k * 10] + uw_vals(1.8, s_cls, 1.2, 1.0) + uw_vals(3.0, 0.0, 0.8, 2.0))
    if not with_sigma:
        hdr = [h for h in hdr if not h.endswith("uncertainty_weight_log_sigma")]
        rows = [[r[0], r[1], r[2], r[3], r[5], r[6], r[7]] for r in rows]
    write_csv(os.path.join(d, "metrics.csv"), hdr, rows)
    meta = {"task_weights": {T: 2.0},
            "post_uw_weights": {f"{T}/d0_loss_cls": 0.6, f"{T}/d0_loss_bbox": 0.4}}
    with open(os.path.join(d, "training_meta.json"), "w") as f:
        json.dump(meta, f)
    return P.load_log(d)


class AnalysisTests(unittest.TestCase):
    def test_hand_computed_effective_weights_shares_equilibrium(self):
        a = A.analyze(_two_loss_log(), profile="gt")
        r = {x["name"]: x for x in a["sublosses"]}
        cls, box = r["d0_loss_cls"], r["d0_loss_bbox"]
        self.assertAlmostEqual(cls["W"], 1.2, places=6)
        self.assertAlmostEqual(box["W"], 0.8, places=6)
        self.assertAlmostEqual(cls["tail"]["eff"], 1.2 / 3.6, places=5)
        self.assertAlmostEqual(box["tail"]["eff"], 0.8 / 2.0, places=5)
        self.assertAlmostEqual(cls["tail"]["share"], 1 / 3, places=3)   # 0.6 / (0.6 + 1.2)
        self.assertAlmostEqual(box["tail"]["share"], 2 / 3, places=3)
        self.assertAlmostEqual(cls["tail"]["q"], 0.5, places=4)
        self.assertAlmostEqual(box["tail"]["q"], 1.5, places=4)
        self.assertTrue(cls["at_equilibrium"])
        self.assertFalse(box["at_equilibrium"])
        self.assertAlmostEqual(box["tail"]["s_eq"], 0.5 * math.log(3.0), places=3)
        self.assertAlmostEqual(cls["tail"]["implied_fixed_weight"], 1.2 / 3.6, places=5)
        self.assertAlmostEqual(box["tail"]["implied_fixed_weight"], 0.8 / 6.0, places=5)
        self.assertAlmostEqual(cls["tail"]["share_at_equilibrium"], 0.6, places=5)
        self.assertEqual(cls["steps_to_equilibrium"], 0)
        self.assertIsNone(box["steps_to_equilibrium"])
        # constants check: W derivable only where |s| > 0.05 (cls), and it matches
        cc = {c["id"]: c for c in a["constants_check"]}
        self.assertIn(f"{T}/d0_loss_cls", cc)
        self.assertAlmostEqual(cc[f"{T}/d0_loss_cls"]["W_derived"], 1.2, places=4)
        self.assertEqual(cc[f"{T}/d0_loss_cls"]["c_derived"], 1.0)
        ids = {x["id"] for x in a["alerts"]}
        self.assertNotIn("TL-CONST-MISMATCH", ids)
        self.assertIn("TL-CLIP-UNOBSERVED", ids)
        self.assertEqual(a["equilibrium"]["at_equilibrium"], 1)

    def test_log_sigma_derived_when_not_logged(self):
        a = A.analyze(_two_loss_log(with_sigma=False), profile="gt")
        r = {x["name"]: x for x in a["sublosses"]}
        self.assertTrue(r["d0_loss_cls"]["s_source"].startswith("derived"))
        self.assertAlmostEqual(r["d0_loss_cls"]["tail"]["s"], 0.5 * math.log(3.6), places=4)
        self.assertAlmostEqual(r["d0_loss_cls"]["tail"]["q"], 0.5, places=3)

    def test_const_mismatch_detected(self):
        log = _two_loss_log()
        log.meta = {}  # profile gt -> W = 1.5/37, but logs say 1.2
        a = A.analyze(log, profile="gt")
        self.assertIn("TL-CONST-MISMATCH", {x["id"] for x in a["alerts"]})

    def test_numerics(self):
        self.assertAlmostEqual(A.pearson([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
        self.assertAlmostEqual(A.pearson([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertIsNone(A.pearson([1, 1, 1], [1, 2, 3]))
        self.assertEqual(A.median([3, None, 1, 2]), 2)
        self.assertEqual(A.rolling_median([1, 100, 1, 1, 1], 3)[1], 1)
        self.assertEqual(A.downsample_idx(10, 4), [0, 3, 6, 9])
        steps = list(range(0, 400, 10))
        vals = [1.0 + 0.01 * ((i * 7) % 5) for i in range(40)]
        vals[20] = 4.0
        sp = A.detect_spikes(steps, vals)
        self.assertEqual([s["step"] for s in sp], [200])
        flat = [1.0] * 40
        self.assertTrue(A.detect_plateau(steps, flat)["plateau"])
        dec = [2.0 - 0.04 * i for i in range(40)]
        self.assertFalse(A.detect_plateau(steps, dec)["plateau"])
        div = [1.0] * 20 + [3.0] * 20
        self.assertTrue(A.detect_divergence(steps, div)["diverged"])

    def test_schedule_warmup_clipping_runaway(self):
        d = tmpdir()
        lr0, tw = 1e-3, 100
        hdr = ["step", "epoch", "lr-AdamW", "grad_2.0_norm_total"] + uw_cols("d0_loss_cls")
        rows = []
        for t in range(0, 4000, 10):
            lr = lr0 * (0.1 + 0.9 * t / tw) if t < tw else lr0 * (0.5 + 0.5 * math.cos(math.pi * (t - tw) / 4000))
            L = 0.0 if (t // 10) % 2 == 0 else 0.8      # zero half of the time
            g = 2.0 if t < 2000 else 0.5                  # clipped in the first half
            rows.append([t, t // 2000, lr, g] + uw_vals(L, -0.1, 0.04, 1.0))
        write_csv(os.path.join(d, "metrics.csv"), hdr, rows)
        with open(os.path.join(d, "training_meta.json"), "w") as f:
            json.dump({"trainer": {"epoch_length": 2000, "release_epoch_length": 666}}, f)
        log = P.load_log(d)
        a = A.analyze(log, profile="gt")
        sc = a["schedule"]
        self.assertTrue(sc["warmup"]["detected"])
        self.assertAlmostEqual(sc["warmup"]["estimate"], tw, delta=1)
        self.assertAlmostEqual(sc["warmup"]["start_factor"], 0.1, places=2)
        self.assertAlmostEqual(sc["warmup_frac_of_epoch"], 0.05, places=3)
        self.assertEqual(sc["f04_predicted_warmup"], 99)
        self.assertEqual(sc["epoch_length"], 2000)
        self.assertEqual(sc["epoch_boundaries"], [2000])
        cl = a["clipping"]
        self.assertAlmostEqual(cl["frac_clipped"], 0.5)
        self.assertAlmostEqual(cl["mean_clip_scale"], 0.75)
        ids = {x["id"] for x in a["alerts"]}
        self.assertIn("TL-WARMUP-SHORT", ids)
        self.assertIn("TL-CLIP-OFTEN", ids)
        self.assertIn("TL-SIGMA-RUNAWAY", ids)
        # epoch length from the epoch column when meta has none
        log.meta = {}
        self.assertEqual(A.schedule_analysis(log, {"expected_warmup_frac": 0.15})["epoch_length"], 2000)


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import make_synthetic_training_log as G
        cls.root = tmpdir()
        cls.res = {}
        for sc in G.SCENARIOS:
            p = G.generate(cls.root, sc, epoch_length=1000, epochs=4, log_every=20, quiet=True)
            cls.res[sc] = A.analyze(P.load_log(p))

    def ids(self, sc):
        return {a["id"] for a in self.res[sc]["alerts"]}

    def test_layout_and_profiles(self):
        a = self.res["gt_reference"]
        self.assertEqual(a["profile"]["name"], "gt")
        self.assertEqual(len(a["sublosses"]), 16)
        self.assertTrue(os.path.isfile(os.path.join(self.root, "gt_reference", "csv", "synthetic_gt_reference",
                                                    "version_0", "metrics.csv")))
        b = self.res["r1v5r_reference"]
        self.assertEqual(b["profile"]["name"], "1v5r")
        self.assertEqual(set(b["task_balance"]), {T, "occupancy"})
        for sc in self.res:
            self.assertNotIn("TL-CONST-MISMATCH", self.ids(sc), sc)

    def test_injected_effects_are_detected(self):
        self.assertIn("TL-DOMINANT", self.ids("gt_imbalance"))
        self.assertIn("TL-NOT-AT-EQ", self.ids("gt_imbalance"))
        self.assertIn("TL-WARMUP-SHORT", self.ids("gt_short_warmup"))
        self.assertIn("TL-CLIP-UNOBSERVED", self.ids("gt_short_warmup"))
        self.assertIn("TL-CLIP-ALWAYS", self.ids("r1v5r_reference"))
        self.assertIn("TL-SIGMA-RUNAWAY", self.ids("r1v5r_reference"))
        for bad in ("TL-DOMINANT", "TL-NOT-AT-EQ", "TL-WARMUP-SHORT"):
            self.assertNotIn(bad, self.ids("gt_reference"))
        # healthy reference: most sub-losses at equilibrium
        eq = self.res["gt_reference"]["equilibrium"]
        self.assertGreaterEqual(eq["at_equilibrium"], 14)


class DocTests(unittest.TestCase):
    def test_every_alert_has_a_doc_section(self):
        class App:  # minimal stand-in for server.App
            workspace_root = WS
        src = open(os.path.join(WS, "backend", "gtdebug_backend", "training_logs", "analysis.py"), encoding="utf-8").read()
        ids = sorted(set(re.findall(r'"(TL-[A-Z-]+)"', src)))
        self.assertGreater(len(ids), 15)
        for i in ids:
            sec = EXT.doc(App, {"section": [i]})
            self.assertTrue(sec["title"].upper().startswith(i), (i, sec["title"]))
        toc = EXT.doc(App, {})
        self.assertTrue(any(s["title"].startswith("3. Equilibrium") for s in toc["sections"]))


if __name__ == "__main__":
    unittest.main()
