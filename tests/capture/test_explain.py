"""Schema 1.3 explain capture: flags, capability flags, tensor specs and the pure bookkeeping of scoring, matching,
contributions, DN and attribution (stdlib only, no torch; docs/architecture/EXPLAIN_DESIGN.md §2)."""
import itertools
import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from bundle_reader import read_json, read_tensors
from gtdebug_capture import explain
from gtdebug_capture.bundle_writer import BundleWriter
from gtdebug_capture.explain import attrib, contrib, dn, matching, report, scoring
from gtdebug_capture.hooks import CaptureHooks
from gtdebug_capture.run_capture import attention_mode, parse_args

GT_MAPS = [{"id": f"camera_tv_{i}_s16", "sensor": f"camera_tv_{i}", "kind": "camera", "stride": 16} for i in range(4)] + \
          [{"id": "lidar_s4", "sensor": "lidar", "kind": "bev", "stride": 4},
           {"id": "lidar_s8", "sensor": "lidar", "kind": "bev", "stride": 8}]
R1V5_MAPS = [{"id": "camera_fc1_0_s8", "sensor": "camera_fc1_0", "kind": "camera", "stride": 8},
             {"id": "radar", "sensor": "radar", "kind": "bev", "stride": None}]


class FlagTests(unittest.TestCase):
    def test_level_explain_enables_everything(self):
        f = explain.flags_from_args(NS(level="explain"))
        self.assertTrue(all(getattr(f, n) for n in explain.FLAG_NAMES))
        self.assertEqual(set(f.capabilities()), {"explain_logits", "explain_topk", "explain_matching", "explain_dn",
                                                 "explain_contrib", "explain_attrib"})
        self.assertEqual(explain.effective_level("explain"), "detailed")
        self.assertEqual(explain.effective_level("full"), "full")

    def test_individual_flags_and_defaults(self):
        f = explain.flags_from_args(NS(level="standard"))
        self.assertFalse(f.any())
        f = explain.flags_from_args(NS(level="minimal", explain_matching=True, explain_top=20))
        self.assertEqual([n for n in explain.FLAG_NAMES if getattr(f, n)], ["matching"])
        self.assertEqual((f.top_fp, f.top_tp), (20, 5))
        f = explain.flags_from_args(NS(level="standard", explain_attrib=True))
        self.assertTrue(f.attrib and f.logits and f.topk and not f.matching and not f.dn)
        f = explain.flags_from_args(NS(level="standard", explain_logits=True))
        self.assertTrue(f.logits and f.topk and not f.contrib)

    def test_cli(self):
        a = parse_args(["--level", "explain", "--random_weights"])
        self.assertEqual(a.level, "explain")
        self.assertEqual(attention_mode(a), "hooks")
        a = parse_args(["--level", "minimal", "--explain-attrib", "--explain-top", "8", "--explain-chunk", "1"])
        f = explain.flags_from_args(a)
        self.assertTrue(f.attrib)
        self.assertEqual((f.top_fp, f.top_tp, f.chunk), (8, 2, 1))
        self.assertEqual(attention_mode(a), "hooks")  # rollout needs the attention weights
        self.assertEqual(attention_mode(parse_args(["--level", "minimal"])), "off")

    def test_tensor_specs_and_disabled_flags_emit_nothing(self):
        dims = {"L": 4, "N": 1152, "K": 20, "Qd": 2, "M": 7, "G": 30, "T": 4, "D": 90, "S": 80, "A": 14}
        on = explain.flags_from_args(NS(level="explain"))
        exp = explain.expected_explain_shapes(dims, on)
        self.assertEqual(exp["q.layer.logits"], [4, 1152, 20])
        self.assertEqual(exp["m.cost"], [4, 5, 1152, 30])
        self.assertNotIn("m.cost_sparse_idx", exp)
        self.assertEqual(explain.expected_explain_shapes(dict(dims, R=8), on)["m.cost"], [4, 5, 1152, 8])
        self.assertEqual(exp["q.layer.sample_feat_stats"], [4, 1152, 7, 3])
        self.assertEqual(exp["x.rollout_idx"], [80, 16])
        self.assertEqual(exp["x.grad_contrib"], [80, 4, 7])
        none = explain.ExplainFlags()
        self.assertEqual(explain.expected_explain_shapes(dims, none), {})
        tensors = {name: (spec[0], [0]) for name, spec in explain.TENSOR_SPECS.items()}
        tensors["q.layer.score"] = ("f32", [0.0])  # a 1.x tensor passes through
        self.assertEqual(explain.filter_tensors(tensors, none), {"q.layer.score": ("f32", [0.0])})
        only_m = explain.filter_tensors(tensors, explain.ExplainFlags(matching=True))
        self.assertEqual(sorted(k for k in only_m if k != "q.layer.score"),
                         sorted(k for k in explain.TENSOR_SPECS if k.startswith("m.")))
        self.assertEqual(explain.check_dtypes(tensors), [])
        self.assertEqual(explain.check_dtypes({"m.assign": ("f32", [])}), ["m.assign"])


class SuspensionTests(unittest.TestCase):
    def test_guarded_hooks_are_noops_while_suspended_and_never_replace_outputs(self):
        hooks = CaptureHooks(model=None, level="standard")
        calls = []
        g = hooks._guard(lambda *a: calls.append(a) or "replacement")
        self.assertIsNone(g("m", (1,), "out"))
        with hooks.suspended():
            self.assertTrue(hooks.is_suspended)
            self.assertIsNone(g("m", (2,), "out"))
            with hooks.suspended():
                pass
            self.assertTrue(hooks.is_suspended)
        self.assertFalse(hooks.is_suspended)
        self.assertEqual(len(calls), 1)


class ScoringTests(unittest.TestCase):
    def test_rank_topk_threshold(self):
        self.assertEqual(scoring.ranks_from_sorted_ids([2, 0, 3, 1], 4), [1, 3, 0, 2])
        keep, out = scoring.topk_keep_and_index([3, 0], 5)
        self.assertEqual((keep, out), ([1, 0, 0, 1, 0], [1, -1, -1, 0, -1]))
        self.assertEqual(scoring.score_threshold_keep([0.1, 0.3, 0.5], 0.3), [0, 1, 1])
        self.assertEqual(scoring.score_threshold_keep([0.1], None), [1])

    def test_boost_and_kept_by_boost(self):
        # slots [learned 0..2 | memory 3..4]; memory slot 4 is an active track with a low score
        scores = [0.9, 0.8, 0.7, 0.2, 0.1]
        tids = [-1, 5, -1, -1, 7]  # slot 1 got a new id this frame but is a learned slot -> never boosted
        b = scoring.boosted_scores(scores, tids, num_new=3, prioritise=True)
        self.assertEqual(b, [0.9, 0.8, 0.7, 0.2, 0.1 + 0.9])
        self.assertEqual(scoring.boosted_scores(scores, tids, 3, prioritise=False), scores)
        keep = scoring.keep_mask(sorted(scoring.topk_set(b, 2)), 5)
        self.assertEqual(keep, [1, 0, 0, 0, 1])
        self.assertEqual(scoring.kept_by_boost(scores, keep, 2, prioritise=True), [0, 0, 0, 0, 1])
        self.assertEqual(scoring.kept_by_boost(scores, keep, 2, prioritise=False), [0] * 5)

    def test_memory_selection_as_an_array(self):
        """Owner report 2026-12-05: the hooks give the selected memory slots as an array ([1, k] with the batch
        axis); 'selected or []' raised 'truth value of an array ... is ambiguous' and stopped the evaluation."""
        import numpy as np

        sel = np.array([[4, 0]])
        self.assertEqual(scoring.as_int_list(sel), [4, 0])
        self.assertEqual(scoring.as_int_list([[1], [2]]), [1, 2])
        self.assertIsNone(scoring.as_int_list(None))
        self.assertEqual(scoring.keep_mask(sel, 5), [1, 0, 0, 0, 1])
        self.assertEqual(scoring.keep_mask(np.array([], dtype=int), 3), [0, 0, 0])
        self.assertTrue(scoring.same_set(np.array([0, 4]), [4, 0]))
        t, c = scoring.scoring_tensors(n=5, rank_ids=[0, 1, 2, 3, 4], out_ids=[0, 4], final_scores=[0.9, 0.8, 0.7, 0.2, 1.0],
                                       score_threshold=0.3, mem_scores=[0.9, 0.8, 0.7, 0.2, 0.1],
                                       post_track_ids=[-1, 5, -1, -1, 7], num_new=3, prioritise=True,
                                       memory_selected=sel, memory_k=2)
        self.assertEqual(t["mem.keep"][1], [1, 0, 0, 0, 1])
        self.assertTrue(c["mem_boost_verified"])

    def test_track_decisions(self):
        prev_ids = [-1, -1, 3, 4, 5, 6]
        post_ids = [-1, 9, 3, 4, -1, 6]
        prev_mis = [0, 0, 0, 1, 4, 2]
        post_mis = [0, 0, 0, 2, 5, 0]
        self.assertEqual(scoring.track_decisions(prev_ids, post_ids, prev_mis, post_mis), [0, 1, 2, 3, 4, 2])

    def test_scoring_tensors_shapes_dtypes_and_check(self):
        n = 6
        t, c = scoring.scoring_tensors(
            n=n, rank_ids=[5, 0, 1, 2, 3, 4], out_ids=[5, 0], final_scores=[0.5, 0.4, 0.3, 0.2, 0.1, 0.9],
            score_threshold=0.3, mem_scores=[0.5, 0.4, 0.3, 0.2, 0.1, 0.9], post_track_ids=[-1, -1, -1, -1, 2, 3],
            num_new=4, prioritise=True, memory_selected=[5, 4], memory_k=2,
            tim_prev=([-1, -1, -1, -1, 2, 3], [0] * 6), tim_post=([-1, -1, -1, -1, 2, 3], [0, 0, 0, 0, 1, 0]))
        self.assertEqual(explain.check_dtypes(t), [])
        self.assertTrue(all(len(v[1]) == n for v in t.values()))
        self.assertEqual(t["post.rank"][1], [1, 2, 3, 4, 5, 0])
        self.assertEqual(t["mem.keep"][1], [0, 0, 0, 0, 1, 1])
        self.assertEqual(t["mem.kept_by_boost"][1], [0, 0, 0, 0, 1, 0])
        self.assertEqual(t["trk.decision"][1], [0, 0, 0, 0, 3, 2])
        self.assertTrue(c["mem_boost_verified"])
        _, c = scoring.scoring_tensors(n=n, rank_ids=list(range(n)), out_ids=[0], final_scores=[0.0] * n,
                                       score_threshold=None, mem_scores=[0.5, 0.4, 0.3, 0.2, 0.1, 0.9],
                                       post_track_ids=[-1] * n, num_new=4, prioritise=True,
                                       memory_selected=[0, 1], memory_k=2)
        self.assertFalse(c["mem_boost_verified"])  # the model used a different selection -> flagged
        t, _ = scoring.scoring_tensors(n=3, rank_ids=[0, 1, 2], out_ids=[0], final_scores=[1, 1, 1],
                                       score_threshold=0.5)
        self.assertEqual(sorted(t), ["post.out_index", "post.rank", "post.score_thr_keep", "post.topk_keep"])


def brute_force_min(total):
    """Optimal one-to-one assignment cost of a small [N][G] matrix (G <= N)."""
    n, g = len(total), len(total[0])
    return min(sum(total[p[j]][j] for j in range(g)) for p in itertools.permutations(range(n), g))


class MatchingTests(unittest.TestCase):
    def test_assignment_matrix(self):
        a = matching.assignment_matrix([[2, 0], [1, 0]], [[0, 1], [1, 0]], 4)
        self.assertEqual(a, [[1, -1, 0, -1], [0, 1, -1, -1]])

    def test_cost_decomposition_sums_to_total(self):
        rnd = random.Random(1)
        n, g, t = 5, 3, 4
        terms = [[[rnd.uniform(-1, 3) for _ in range(g)] for _ in range(n)] for _ in range(t)]
        bias = [0.0, 0.0, 0.0, -1.25, -1.25]  # memory-query bias on the last 2 slots
        total = matching.total_from_terms(terms, bias)
        self.assertEqual(matching.decomposition_residual(terms, bias, total), 0.0)
        self.assertAlmostEqual(total[4][1], sum(tt[4][1] for tt in terms) - 1.25)
        total[0][0] += 0.5
        self.assertAlmostEqual(matching.decomposition_residual(terms, bias, total), 0.5)

    def test_assignment_cost_and_optimality(self):
        total = [[1.0, 5.0], [2.0, 0.5], [9.0, 9.0]]
        assign = [0, 1, -1]
        self.assertEqual(matching.assignment_cost(total, assign), 1.5)
        self.assertEqual(matching.assignment_cost(total, assign), brute_force_min(total))

    def test_sparse_selection(self):
        total = [[3.0, 1.0, 2.0], [0.0, 5.0, 4.0]]
        idx = matching.nearest_gt_idx(total, 2, assigned_last=[0, 2])
        self.assertEqual(idx, [[1, 0], [0, 2]])  # slot 0's own GT (0) forced in; slot 1 keeps its two best... + own
        self.assertEqual(matching.nearest_gt_idx([[1.0]], 3), [[0, -1, -1]])
        cost = [[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]]]  # [L=1][T+1=2][N=1][G=3]
        sp = matching.gather_sparse(cost, [[2, -1]])
        self.assertEqual(sp[0][1][0][0], 6.0)
        self.assertTrue(math.isnan(sp[0][0][0][1]))
        self.assertTrue(matching.use_sparse(4, 3, 1152, 300, 4_000_000))
        self.assertFalse(matching.use_sparse(4, 3, 1152, 100, 4_000_000))

    def test_gt_row_mapping(self):
        frame_gt = [{"id": 0, "center": [10.0, 0.0, 0.0], "ignore": False},
                    {"id": 1, "center": [20.0, 1.0, 0.0], "ignore": True},
                    {"id": 2, "center": [20.0, 1.0, 0.0], "ignore": False}]
        rows = matching.map_gt_rows([[20.01, 1.0, 0.0], [10.0, 0.0, 0.0], [50.0, 0.0, 0.0], [10.0, 0.0, 0.0]], None,
                                    frame_gt)
        self.assertEqual(rows, [2, 0, -1, -1])  # ignore boxes skipped, each frame GT used once

    def test_cost_term_entries_and_box_split(self):
        e = matching.cost_term_entries([("label:focal_loss_cost", 2.0)],
                                       [("box:BoxCost.pos", 1.0, "box:BoxCost"), ("box:BoxCost.size", 1.0,
                                                                                  "box:BoxCost")], -1.25, 256)
        self.assertEqual([x["name"] for x in e], ["label:focal_loss_cost", "box:BoxCost.pos", "box:BoxCost.size",
                                                  "memory_query_cost_bias"])
        self.assertEqual((e[0]["weight"], e[1]["split_of"], e[-1]["value"]), (2.0, "box:BoxCost", -1.25))
        BoxCost = type("BoxCost", (), {})
        bc = BoxCost()
        bc._image_weight, bc._p, bc._num_coords = 0.0, 1, 8
        self.assertEqual(matching._box_split(bc), [("pos", (0, 1, 2)), ("size", (3, 4, 5)), ("yaw", (6, 7))])
        bc._num_coords = 10
        self.assertEqual(matching._box_split(bc)[-1], ("other", (8, 9)))
        bc._image_weight = 5.0
        self.assertIsNone(matching._box_split(bc))  # min(cdist, image cost) cannot be split exactly
        bc._image_weight, bc._p = 0.0, 2
        self.assertIsNone(matching._box_split(bc))
        self.assertIsNone(matching._box_split(object()))

    def test_box_split_sums_to_weighted_l1(self):
        # the masked-input split used by compute_matching, on the BoxCost formula (fusion_head_loss.py:110-117)
        w = [0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]

        def boxcost(p, g):
            return sum(abs(p[d] * w[d] - g[d] * w[d]) for d in range(8))

        rnd = random.Random(3)
        p = [rnd.uniform(-5, 5) for _ in range(8)]
        g = [rnd.uniform(-5, 5) for _ in range(8)]
        parts = []
        for _, idx in matching.BOX_SPLIT_GROUPS:
            m = [1.0 if d in idx else 0.0 for d in range(8)]
            parts.append(boxcost([a * b for a, b in zip(p, m)], [a * b for a, b in zip(g, m)]))
        self.assertAlmostEqual(sum(parts), boxcost(p, g), places=12)


def _linear(w, x):
    return [sum(w[i][j] * x[j] for j in range(len(x))) for i in range(len(w))]


class ContribTests(unittest.TestCase):
    def test_shares_sum_to_one_minus_bias_share(self):
        rnd = random.Random(7)
        for _ in range(20):
            c, m = 6, 4
            vecs = [[rnd.gauss(0, 1) for _ in range(c)] for _ in range(m)]
            bias = [rnd.gauss(0, 0.3) for _ in range(c)]
            r = contrib.shares_from_vectors(vecs, bias)
            self.assertAlmostEqual(sum(r["share"]), 1.0 - r["bias_share"], places=10)
            self.assertEqual(len(r["norm"]), m)
        z = contrib.shares_from_vectors([[0.0, 0.0]], [0.0, 0.0])
        self.assertEqual((z["share"], z["bias_share"]), ([0.0], 0.0))

    def test_exact_additive_decomposition_of_reduce_then_project(self):
        """Mirror of deformable_cross_attention.py:601-613: concat -> linear reduction -> Linear(W, b).

        Masking map m's channel block before the reduction gives R(f_m); W R(f_m) summed over maps plus b equals
        the projection of the full reduction (sum and weighted-sum reducers, P = 2 points)."""
        rnd = random.Random(11)
        C, M, P = 4, 3, 2
        W = [[rnd.gauss(0, 1) for _ in range(C)] for _ in range(C)]
        b = [rnd.gauss(0, 1) for _ in range(C)]
        feats = [[[rnd.gauss(0, 1) for _ in range(C)] for _ in range(M)] for _ in range(P)]  # [P][M][C]
        weights = [[rnd.random() for _ in range(M)] for _ in range(P)]

        def reduce(fs, weighted):
            return [sum((weights[p][m] if weighted else 1.0) * fs[p][m][c] for p in range(P) for m in range(M))
                    for c in range(C)]

        def masked(m_keep):
            return [[[v if m == m_keep else 0.0 for v in fs] for m, fs in enumerate(pt)] for pt in feats]

        for weighted in (False, True):
            u = [a + bb for a, bb in zip(_linear(W, reduce(feats, weighted)), b)]
            vecs = [_linear(W, reduce(masked(m), weighted)) for m in range(M)]
            recon = [sum(v[c] for v in vecs) + b[c] for c in range(C)]
            for x, y in zip(recon, u):
                self.assertAlmostEqual(x, y, places=10)
            r = contrib.shares_from_vectors(vecs, b)
            self.assertAlmostEqual(sum(r["share"]) + r["bias_share"], 1.0, places=10)

    def test_oob_stats_delta_groups(self):
        self.assertEqual(contrib.oob_count([[0.0, 0.0], [1.5, 0.0], [0.0, -1.01], [1.0, -1.0]]), 2)
        mean, std, mx = contrib.feat_stats([1.0, -3.0, 2.0])
        self.assertAlmostEqual(mean, 0.0)
        self.assertAlmostEqual(std, math.sqrt(14 / 3))
        self.assertEqual(mx, 3.0)
        self.assertEqual(contrib.feat_stats([]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(contrib.delta_ratio([3.0, 4.0], [3.0, 4.0 + 5.0]), 1.0)
        self.assertEqual(contrib.delta_ratio([0.0], [0.0]), 0.0)
        self.assertEqual(contrib.map_groups(GT_MAPS), {"camera_all": [0, 1, 2, 3], "lidar": [4, 5]})
        self.assertEqual(contrib.map_groups(R1V5_MAPS), {"camera_all": [0], "radar": [1]})


class DNTests(unittest.TestCase):
    def test_bookkeeping(self):
        bg = 7
        labels = [0, 2, 1, bg, 2, 1]  # G = 2 groups x 3 GT; one negative (relabelled to background)
        bk = dn.dn_bookkeeping(labels, bg, 3)
        self.assertEqual(bk["gt_row"], [0, 1, 2, 0, 1, 2])
        self.assertEqual(bk["group"], [0, 0, 0, 1, 1, 1])
        self.assertEqual(bk["is_negative"], [0, 0, 0, 1, 0, 0])
        self.assertEqual(bk["noisy_label"], labels)
        self.assertEqual(dn.dn_bookkeeping([], bg, 0)["gt_row"], [])
        with self.assertRaises(ValueError):
            dn.dn_bookkeeping([0, 1, 2], bg, 2)

    def test_denormalize(self):
        out = dn.denormalize([[0.0, 0.5, 1.0]], [-96.0, -48.0, -5.0], [288.0, 96.0, 10.0])
        self.assertEqual(out, [[-96.0, 0.0, 5.0]])


class AttribTests(unittest.TestCase):
    def test_select_slots(self):
        dets = [{"query": 10, "score": 0.9, "cls": 1, "center": [10.0, 0.0, 0.0]},
                {"query": 11, "score": 0.8, "cls": 1, "center": [10.5, 0.0, 0.0]},  # duplicate -> FP
                {"query": 12, "score": 0.7, "cls": 2, "center": [30.0, 0.0, 0.0]},  # wrong class -> FP
                {"query": 13, "score": 0.6, "cls": 2, "center": [50.0, 1.0, 0.0]},  # TP
                {"query": 14, "score": 0.1, "cls": 2, "center": [80.0, 0.0, 0.0]}]  # below score threshold
        gt = [{"id": 0, "cls": 1, "center": [10.2, 0.0, 0.0]}, {"id": 1, "cls": 1, "center": [30.0, 0.0, 0.0]},
              {"id": 2, "cls": 2, "center": [50.0, 0.0, 0.0]}, {"id": 3, "cls": 2, "center": [80.0, 0.0, 0.0],
                                                                "ignore": True}]
        self.assertEqual(attrib.select_slots(dets, gt), [(11, "fp"), (12, "fp"), (10, "tp"), (13, "tp")])
        self.assertEqual(attrib.select_slots(dets, gt, max_fp=1, max_tp=1), [(11, "fp"), (10, "tp")])
        self.assertEqual(attrib.select_slots(dets, [], max_fp=2), [(10, "unlabelled"), (11, "unlabelled")])

    def test_ablation_specs_config_agnostic(self):
        gt = attrib.ablation_specs(GT_MAPS, has_memory=True)
        names = [s["name"] for s in gt]
        self.assertEqual(names[:6], [f"drop:{m['id']}" for m in GT_MAPS])
        self.assertIn("drop:camera_all", names)
        self.assertIn("drop:lidar", names)
        self.assertNotIn("drop:radar", names)
        self.assertEqual(names[-2:], ["drop:camera_all_global", "drop:lidar_global"])
        self.assertTrue(next(s for s in gt if s["name"] == "no_prev_query")["memory_only"])
        r = [s["name"] for s in attrib.ablation_specs(R1V5_MAPS, has_memory=False)]
        self.assertEqual(r, ["drop:camera_fc1_0_s8", "drop:radar", "drop:camera_all", "no_self_attn",
                             "drop:camera_all_global", "drop:radar_global"])
        self.assertEqual(len(r), len(set(r)))  # names are unique keys
        self.assertEqual(next(s for s in gt if s["name"] == "drop:lidar")["maps"], [4, 5])

    def test_plan_and_scatter_bookkeeping(self):
        specs = attrib.ablation_specs(R1V5_MAPS, has_memory=True)
        names = [s["name"] for s in specs]
        slots = [3, 40]  # 40 is a memory slot
        plan = attrib.plan_rows(slots, specs, memory_slots={40, 41})
        a_prev = names.index("no_prev_query")
        self.assertIn((0, a_prev), plan["na"])
        self.assertIn((1, a_prev), plan["local"])
        self.assertEqual(sorted(plan["global"]), [names.index("drop:camera_all_global"),
                                                  names.index("drop:radar_global")])
        n_local = len(specs) - len(plan["global"])
        self.assertEqual(len(plan["local"]) + len(plan["na"]), len(slots) * n_local)
        rows = attrib.replay_rows(slots, specs, plan)
        self.assertEqual(len(rows), len(plan["local"]) + len(plan["global"]))
        score, center = attrib.empty_results(len(slots), len(specs))
        num_slots = 42
        for batch in attrib.chunks(rows, 4):
            row_scores = [[0.0] * num_slots for _ in batch]
            row_centers = [[[0.0, 0.0, 0.0]] * num_slots for _ in batch]
            for r, row in enumerate(batch):
                for s in slots:  # encode (row ablation, slot) into the fake replay result
                    row_scores[r][s] = row["a"] + s / 100.0
                    row_centers[r][s] = [float(row["a"]), float(s), 0.0]
            attrib.scatter_results(score, center, batch, row_scores, row_centers, slots)
        for si, s in enumerate(slots):
            for a in range(len(specs)):
                if (si, a) in plan["na"]:
                    self.assertTrue(math.isnan(score[si][a]))
                    self.assertTrue(all(math.isnan(v) for v in center[si][a]))
                else:
                    self.assertAlmostEqual(score[si][a], a + s / 100.0)
                    self.assertEqual(center[si][a], [float(a), float(s), 0.0])
        self.assertEqual(attrib.chunks([1, 2, 3], 2), [[1, 2], [3]])
        self.assertEqual(attrib.chunks([1, 2], 0), [[1], [2]])

    def test_rollout(self):
        n = 3
        eye = [[[1.0 if i == j else 0.0 for j in range(n + 2)] for i in range(n)]] * 2  # + 2 old-memory keys
        r = attrib.rollout_py(eye, n)
        self.assertEqual(r, [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)])
        uni = [[[1.0] * n for _ in range(n)]]
        r = attrib.rollout_py(uni, n)
        for i in range(n):
            self.assertAlmostEqual(sum(r[i]), 1.0)
            self.assertAlmostEqual(r[i][i], 0.5 + 0.5 / 3)
        # two layers: slot 0 reads slot 1, slot 1 reads slot 2 -> slot 0 depends on slot 2 after rollout
        a1 = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
        r = attrib.rollout_py([a1, a1], n)
        self.assertAlmostEqual(r[0][2], 0.25)
        self.assertAlmostEqual(sum(r[0]), 1.0)
        idx, w = attrib.topk_sparse(r[0], 5)
        self.assertEqual(idx[0], 1)  # R[0] = [0.25, 0.5, 0.25]
        self.assertEqual(idx[3:], [-1, -1])
        self.assertEqual(w[3:], [0.0, 0.0])
        self.assertEqual(sorted(idx[:3]), [0, 1, 2])

    def test_parameter_guard(self):
        a = attrib.hash_named_bytes([("w", b"\x00\x01"), ("b", b"\x02")])
        self.assertEqual(a, attrib.hash_named_bytes([("w", b"\x00\x01"), ("b", b"\x02")]))
        self.assertNotEqual(a, attrib.hash_named_bytes([("w", b"\x00\x01"), ("b", b"\x03")]))
        self.assertNotEqual(a, attrib.hash_named_bytes([("w", b"\x00"), ("\x01b", b"\x02")]))
        before = {"w": (1.0, 2.0), "b": (0.5, 0.5)}
        attrib.assert_unchanged(before, dict(before))
        self.assertEqual(attrib.changed_entries(before, {"w": (1.0, 2.0)}), ["b"])
        with self.assertRaises(attrib.ParameterChangedError):
            attrib.assert_unchanged(before, {"w": (1.0, 2.0000001), "b": (0.5, 0.5)})


def _consistent_frame(n=6, L=2, M=3, G=2, T=3):
    """Explain tensors that satisfy every bundle check (built with the pure helpers)."""
    rnd = random.Random(5)
    contrib_l, bias_l = [], []
    for _ in range(L):
        rows, brow = [], []
        for _ in range(n):
            vecs = [[rnd.gauss(0, 1) for _ in range(4)] for _ in range(M)]
            r = contrib.shares_from_vectors(vecs, [rnd.gauss(0, 0.2) for _ in range(4)])
            rows.append(r["share"])
            brow.append(r["bias_share"])
        contrib_l.append(rows)
        bias_l.append(brow)
    bias = [0.0] * (n - 2) + [-1.25, -1.25]
    cost = []
    for _ in range(L):
        terms = [[[round(rnd.uniform(0, 4), 2) for _ in range(G)] for _ in range(n)] for _ in range(T)]
        cost.append(terms + [matching.total_from_terms(terms, bias)])
    t, _ = scoring.scoring_tensors(n=n, rank_ids=list(range(n)), out_ids=[0, 1, 2], final_scores=[0.5] * n,
                                   score_threshold=0.3, mem_scores=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
                                   post_track_ids=[-1] * n, num_new=4, prioritise=False, memory_selected=[0, 1],
                                   memory_k=2, tim_prev=([-1] * n, [0] * n), tim_post=([-1] * n, [0] * n))
    t.update({"q.layer.contrib": ("f32", contrib_l), "q.layer.contrib_bias": ("f32", bias_l),
              "m.cost": ("f16", cost), "m.bias": ("f32", bias),
              "m.assign": ("i32", [[0, 1, -1, -1, -1, -1], [-1, -1, -1, -1, 0, 1]]), "m.gt_rows": ("i32", [3, -1]),
              "x.slots": ("i32", [1, 4]), "x.ablate_score": ("f32", [[0.1, float("nan")], [0.2, 0.3]])})
    return t


class ReportTests(unittest.TestCase):
    def write_bundle(self, tensors, checks):
        td = tempfile.mkdtemp()
        w = BundleWriter(Path(td) / "run", run_id="r", schema_version=explain.SCHEMA_VERSION_EXPLAIN)
        w.update_model(max_detections=3, capabilities={"memory_size": 2, "explain_topk": True})
        w.write_frame("s", 0, timestamp_ns=0, frame={"capture_checks": {"explain": checks}}, tensors=tensors)
        w.finalize()
        return Path(td) / "run"

    def test_consistent_bundle_passes_and_roundtrips(self):
        t = _consistent_frame()
        self.assertEqual(explain.check_dtypes(t), [])
        run = self.write_bundle(t, {"topk_score_max_abs_diff": 0.0, "mem_boost_verified": None,
                                    "memory_state_unchanged": True, "contrib": {"reconstruct_rel": 1e-6}})
        man = read_json(run / "manifest.json")
        self.assertEqual(man["schema_version"], "1.3.0")
        idx, vals = read_tensors(run, "tensors/s/000000.bin")
        self.assertEqual(idx["tensors"]["m.cost"]["shape"], [2, 4, 6, 2])
        self.assertEqual(idx["tensors"]["m.cost"]["dtype"], "f16")
        self.assertEqual(vals["post.topk_keep"], [1, 1, 1, 0, 0, 0])
        rep = report.check_bundle(run, autocast=False)
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(rep["frames"], 1)

    def test_problems_are_reported(self):
        t = _consistent_frame()
        t["m.cost"][1][0][-1][2][1] += 3.0  # total no longer equals the terms + bias
        t["m.assign"] = ("i32", [[0, 0, -1, -1, -1, -1], [-1] * 6])
        t["q.layer.contrib_bias"][1][1][3] += 0.1
        t["trk.decision"] = ("u8", [0, 9, 0, 0, 0, 0])
        run = self.write_bundle(t, {"contrib": {"reconstruct_rel": 0.5}, "memory_state_unchanged": False,
                                    "grads_written": ["w"]})
        rep = report.check_bundle(run, autocast=False)
        self.assertFalse(rep["ok"])
        text = " | ".join(rep["bundle_problems"])
        for needle in ("cost terms", "assigned to more than one", "contrib shares", "trk.decision"):
            self.assertIn(needle, text)
        fails = " | ".join(rep["capture_checks"]["failures"])
        for needle in ("reconstruct_rel", "memory_state_unchanged", "gradients written"):
            self.assertIn(needle, fails)

    def test_frame_consistency_with_1x_fields(self):
        t = {"post.out_index": [1, -1, 0], "mem.keep": [1, 0, 1], "trk.decision": [1, 0, 4], "q.track_id": [5, -1, -1]}
        frame = {"detections": [{"id": 0, "query": 2}, {"id": 1, "query": 0}], "memory_selected_slots": [2, 0]}
        self.assertEqual(report.frame_consistency(frame, t), [])
        frame = {"detections": [{"id": 0, "query": 0}], "memory_selected_slots": [1, 0]}
        t["q.track_id"] = [-1, -1, 3]
        bad = " | ".join(report.frame_consistency(frame, t))
        for needle in ("out_index", "mem.keep", "q.track_id"):
            self.assertIn(needle, bad)
        bad = report.evaluate_checks([{"matching_equals_loss_forward": "loss forward failed: X"}])
        self.assertFalse(bad["ok"])
        self.assertTrue(report.evaluate_checks([{"matching_equals_loss_forward": True}])["ok"])

    def test_tolerances_depend_on_autocast(self):
        chk = [{"contrib": {"reconstruct_rel": 1e-2}}]
        self.assertFalse(report.evaluate_checks(chk, autocast=False)["ok"])
        self.assertTrue(report.evaluate_checks(chk, autocast=True)["ok"])
        self.assertTrue(report.evaluate_checks([{}, None])["ok"])


if __name__ == "__main__":
    unittest.main()
