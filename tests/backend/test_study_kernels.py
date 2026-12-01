"""W32 item 1: the numpy kernels of the studies and of the evidence extraction (studies/kernels.py,
evidence/extraction.PointIndex) give IDENTICAL results to the stdlib loops they replace, on synthetic fixture runs and
on crafted edge cases (empty frames, no points, points on box edges and on the 3 m near-ego circle, NaN / inf, -0.0,
integer and f16 tensors). Identical means equal JSON (float repr), not "close".

Also checks the two one-pass rewrites of per-frame loops against the old per-threshold / per-distance loops:
sc.best_threshold (one match per frame at the lowest threshold) and du.dist_sweep (pair distances once per frame).

Runs under any interpreter: without numpy the comparisons are skipped (the stdlib path runs in the rest of the suite).
"""
from __future__ import annotations

import json
import math
import struct
import unittest
from array import array
from typing import ClassVar

from gtdebug_backend.hypotheses import Params
from gtdebug_backend.matching import find_duplicates, match_frame
from gtdebug_backend.sensors import vec
from gtdebug_backend.store import Store, TensorArray
from helpers import fixture_runs

_runs: dict = {}


def runs_dir() -> str:
    """The test_parallel fixture runs (shared fixture cache, READ-ONLY): sensors, layer and attention tensors."""
    if not _runs:
        _runs["dir"] = fixture_runs({
            "sens": dict(seed=11, n_seq=2, n_frames=12, images=False, quiet=True, sensors=True),
            "expl": dict(seed=21, variant="b", profile="explain", n_seq=1, n_frames=12, images=False, quiet=True,
                         sensors=True, explain=True)})
    return _runs["dir"]


def dumps(x) -> str:
    return json.dumps(x, sort_keys=True, default=repr)


def tensor(values, shape, dtype="f32") -> TensorArray:
    if dtype == "f16":
        raw = struct.pack(f"<{len(values)}e", *values)
    else:
        code = {"f32": "f", "i32": "i", "u8": "B"}[dtype]
        raw = array(code, values).tobytes()
    return TensorArray("t", dtype, shape, raw)


NAN, INF = float("nan"), float("inf")


def crafted_points() -> list[tuple]:
    """(x, y, z, intensity) rows hitting the edge cases of the box tests and statistics."""
    pts = [
        (10.0, 0.0, 0.0, 1.0), (10.0 + 1.2, 0.0, 0.0, 2.0), (10.0 - 1.2, 0.0, 6.0, 3.0),   # on the grown box edges
        (10.0, 0.7, -6.0, 0.0), (10.0, -0.7, 0.0, -0.0), (11.2001, 0.0, 0.0, 4.0),            # just outside in x
        (3.0, 0.0, 0.0, -0.0), (0.0, -3.0, 1.0, 5.0), (1.8, 2.4, 0.0, 5.0), (2.9999999, 0.0, 0.0, 5.0),  # 3 m circle
        (NAN, 1.0, 0.0, 1.0), (1.0, NAN, 0.0, 1.0), (INF, 0.0, 0.0, 1.0), (0.0, -INF, 9.0, NAN),
        (2.0, 2.0, NAN, INF), (-4.0, -4.0, 5.0, -INF), (4.0, -4.0, -5.0, 0.0), (5.9999, 5.9999, 0.0, 7.0),
        (16.0, 6.0, 0.0, 7.0), (-0.0, 0.0, 0.0, 7.0), (0.0, 0.0, 0.0, 7.0),
    ]
    # a dense block with many distinct values (first-64-distinct over the 1024 prefix) and repeated values
    for k in range(1500):
        pts.append((10.0 + (k % 37) * 0.07, -2.0 + (k % 23) * 0.2, (k % 11) * 0.5 - 2.5, 7.0 if k < 1200 else float(k)))
    return pts


@unittest.skipUnless(vec.available(), "numpy not installed (stdlib path only)")
class StudyKernelEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prev = vec.enabled()
        cls.store = Store(runs_dir())

    @classmethod
    def tearDownClass(cls):
        vec.set_enabled(cls.prev)

    def both(self, fn):
        """[fn() on the stdlib path, fn() on the numpy path]."""
        out = []
        for on in (False, True):
            vec.set_enabled(on)
            out.append(fn())
        vec.set_enabled(self.prev)
        return out

    def same(self, fn, label=""):
        a, b = self.both(fn)
        self.assertEqual(dumps(a), dumps(b), label)
        return a

    # ---- fixture runs
    def test_sensor_frame_partials_fixture(self):
        from gtdebug_backend.studies.context import RunContext, _sensor_frame_partial
        n = 0
        for key in ("sens", "expl"):
            run = self.store.get(key)
            ctx = RunContext(run, Params(), workers=1)
            for sm in ctx.sensors():
                for s, i in ctx.frames:
                    part = self.same(lambda run=run, sm=sm, s=s, i=i: _sensor_frame_partial(run, Params(), sm, s, i),
                                     f"{key} {sm['id']} {s}#{i}")
                    n += part["count"] is not None
        self.assertGreater(n, 10)

    def test_sensor_studies_fixture(self):
        from gtdebug_backend.studies import REGISTRY, RunContext
        from gtdebug_backend.studies.runner import run_one
        ids = [i for i in REGISTRY if i.startswith("sd.")] + ["ld.late_layer_rise", "sa.dup_mutual_attention",
                                                               "sc.best_threshold", "du.dist_sweep"]
        for key in ("sens", "expl"):
            def go(key=key):
                ctx = RunContext(self.store.get(key), Params(), workers=1)
                res = [run_one(ctx, REGISTRY[i]) for i in ids]
                for r in res:
                    r.pop("ms", None)
                return res
            res = self.same(go, key)
            self.assertTrue(any(r["status"] == "ok" for r in res))

    def test_det_tensor_and_attention_fixture(self):
        from gtdebug_backend.studies import RunContext
        had_dt = had_att = False
        for key in ("sens", "expl"):
            def go(key=key):
                ctx = RunContext(self.store.get(key), Params(), workers=1)
                dt, att = ctx.det_tensor(), ctx.attention()
                return {str(k): v for k, v in dt.items()}, {str(k): v for k, v in att.items()}
            dt, att = self.same(go, key)
            had_dt |= any(v.get("layer_scores") for v in dt.values())
            had_att |= bool(att)
        self.assertTrue(had_dt, "no fixture run has layer tensors")
        self.assertTrue(had_att, "no fixture run has attention tensors")

    def test_fp_box_counts_fixture(self):
        from gtdebug_backend.studies.s_sensors import _fp_box_counts
        run = self.store.get("sens")
        items = []
        for s in sorted(run.seq_frames):
            for i in run.seq_frames[s]:
                fr = run.frame(s, i)
                boxes = [(d["center"][0], d["center"][1], d["size"][0], d["size"][1], d["yaw"])
                         for d in fr["detections"]] + [(g["center"][0], g["center"][1], g["size"][0], g["size"][1],
                                                        g["yaw"]) for g in fr["gt"]]
                items.append((s, i, boxes))
        items.append((sorted(run.seq_frames)[0], 10 ** 6, [(0.0, 0.0, 1.0, 1.0, 0.0)]))   # no tensor: None
        counts = self.same(lambda: _fp_box_counts(run, "s0.lidar.points", 0, 1, items))
        self.assertIsNone(counts[-1])
        self.assertGreater(sum(sum(c) for c in counts[:-1]), 0)

    def test_evidence_extraction_fixture(self):
        from gtdebug_backend.evidence.dataset import BundleDatasetAdapter
        from gtdebug_backend.evidence.extraction import BundleStateExtractor
        src = BundleDatasetAdapter(runs_dir()).resolve(["sens"])[0]
        ex = BundleStateExtractor()
        ds, _pred = self.same(lambda: (ex.extract_dataset(src, workers=1),
                                      ex.extract_predictions(src, src.classes(), 5, workers=1)))
        rows = ds["object_state"]
        self.assertTrue(any(r["lidar_points_in_gt_box"] for r in rows))
        self.assertTrue(any(r["radar_points_in_gt_box"] for r in rows))

    # ---- crafted edge cases
    def test_field_stats_crafted(self):
        from gtdebug_backend.studies import kernels
        from gtdebug_backend.studies.context import _field_stats_py
        flat = [v for p in crafted_points() for v in p]
        cases = [tensor(flat, [len(flat) // 4, 4]), tensor([], [0, 4]), tensor([], [0, 0]),
                 tensor([-0.0, -0.0, -0.0, 0.0, -0.0, 0.0], [3, 2]), tensor([NAN, INF, -INF, NAN], [2, 2]),
                 tensor([3, -1, 7, 7, 0, 2 ** 31 - 1], [3, 2], "i32"), tensor([0, 255, 3, 3], [2, 2], "u8"),
                 tensor([1.5, -0.0, 65504.0, NAN, 0.0, 2.0], [3, 2], "f16")]
        for t in cases:
            K, F = t.shape
            a = _field_stats_py(t.data, K, F)
            vec.set_enabled(True)
            b = kernels.field_stats(kernels.view(t))
            vec.set_enabled(self.prev)
            self.assertEqual(dumps(a), dumps(b), f"{t.dtype} {t.shape}")
        # the distinct values: first 64 in order of appearance, -0.0 kept as first seen
        t = tensor([-0.0, 0.0, 1.0, -0.0, 2.0, 1.0], [6, 1])
        vec.set_enabled(True)
        self.assertEqual(dumps(kernels.field_stats(kernels.view(t))[0]["distinct"]), "[-0.0, 1.0, 2.0]")
        vec.set_enabled(self.prev)

    def test_frame_points_crafted(self):
        from gtdebug_backend.studies import kernels
        from gtdebug_backend.studies.context import _GridPoints
        boxes = [([10.0, 0.0], [2.0, 1.0], 0.0), ([10.0, 0.0], [2.0, 1.0], math.pi / 2), ([0.0, 0.0], [6.0, 6.0], 0.3),
                 ([16, 6], [1, 1], 0), ([-4.0, -4.0], [0.1, 0.1], -2.0), ([100.0, 100.0], [1.0, 1.0], 0.0),
                 ([10.6, 0.3], [1.3, 2.2], 0.7)]
        for pts, F, iz in ((crafted_points(), 4, 2), ([], 4, 2), ([(1.0, 2.0)], 2, None), ([(NAN, NAN)], 2, None)):
            t = tensor([v for p in pts for v in p], [len(pts), F])
            K = len(pts)
            g = _GridPoints(t.data, K, F, 0, 1, iz)
            vec.set_enabled(True)
            n = kernels.FramePoints(kernels.view(t), 0, 1, iz)
            self.assertEqual((g.near_ego, g.z_out), (n.near_ego, n.z_out), f"{K} points")
            for center, size, yaw in boxes:
                self.assertEqual(g.count_in_box(center, size, yaw), n.count_in_box(center, size, yaw),
                                 f"{K} points, box {center} {size} {yaw}")
            vec.set_enabled(self.prev)
        # the edge points are counted (inclusive edges of the box grown by 0.4 m)
        t = tensor([v for p in crafted_points()[:6] for v in p], [6, 4])
        self.assertEqual(_GridPoints(t.data, 6, 4, 0, 1, 2).count_in_box([10.0, 0.0], [2.0, 1.0], 0.0), 5)

    def test_fp_box_counts_crafted(self):
        from gtdebug_backend.studies.s_sensors import _fp_box_counts
        pts = crafted_points()

        class FakeRun:
            T: ClassVar[dict] = {("s", 0): tensor([v for p in pts for v in p], [len(pts), 4]), ("s", 1): tensor([], [0, 4]),
                 ("s", 2): tensor([1, 2, 3, 4], [2, 2], "i32"),
                 ("s", 3): tensor([10.0, 0.0, 1.0, 10.5, 0.2, 2.0], [2, 3], "f16")}

            def tensor(self, seq, index, name):
                return self.T.get((seq, index))

        boxes = [(10.0, 0.0, 2.0, 1.0, 0.0), (10.0, 0.0, 2.0, 1.0, math.pi / 2), (0.0, 0.0, 30.0, 30.0, 0.1),
                 (16.0, 6.0, 1.0, 1.0, 0.0), (5.9999, 5.9999, 0.0, 0.0, 0.0), (NAN, 0.0, 1.0, 1.0, 0.0),
                 (10.0, 0.0, NAN, 1.0, 0.0), (INF, 0.0, 1.0, 1.0, 0.0), (1.0, 2.0, 0.5, 0.5, 0.0)]
        items = [("s", k, boxes) for k in range(5)] + [("s", 0, [])]
        counts = self.same(lambda: _fp_box_counts(FakeRun(), "x", 0, 1, items))
        self.assertIsNone(counts[4])

    def test_point_index_crafted(self):
        from gtdebug_backend.evidence.domain import SensorPoints
        from gtdebug_backend.evidence.extraction import FrameSensors
        pts = crafted_points()
        lid = SensorPoints("lidar", "lidar", ["x", "y", "z", "intensity"], array("f", [v for p in pts for v in p]),
                           len(pts))
        lid2 = SensorPoints("lidar_b", "lidar", ["a", "b", "c"], [1.0, 0.5, 0.0, NAN, 1.0, 0.0, 10.2, 0.1, 0.3], 3)
        rows = [(10.1, 0.1, 0.0, 5.0, 1.5, 0.0), (10.3, -0.2, 0.0, NAN, -2.0, 1.0), (9.5, 0.4, 0.0, 3.0, 0.0, 2.0),
                (0.0, 0.0, 0.0, 1.0, 1.0, 1.0), (10.0, 0.0, 0.0, 2.0, NAN, 7.0), (NAN, 0.0, 0.0, 1.0, 1.0, 1.0)]
        rad = SensorPoints("radar_fl", "radar", ["x", "y", "z", "rcs", "vr_ground", "device_role"],
                           array("f", [v for r in rows for v in r]), len(rows), {1: (3.5, 0.8), 2: (10.0, 0.0)})
        rad2 = SensorPoints("radar_fr", "radar", ["x", "y", "z"], array("f", [10.2, 0.2, 0.0]), 1)
        boxes = [{"center": [10.0, 0.0, 0.0], "size": [2.4, 1.4, 1.0], "yaw": 0.0, "velocity": [1.0, 0.5]},
                 {"center": [10.0, 0.0, 0.0], "size": [2.4, 1.4, 1.0], "yaw": 0.0, "velocity_known": False},
                 {"center": [10.0, 0.0, 0.5], "size": [4.0, 3.0, 0.2], "yaw": 0.4},
                 {"center": [0, 0, 0], "size": [8, 8, 30], "yaw": 1},
                 {"center": [50.0, 50.0, 0.0], "size": [1.0, 1.0, 1.0], "yaw": 0.0}]
        for sensors in ([lid, rad], [lid, lid2, rad, rad2], [rad2], [SensorPoints("l", "lidar", ["x", "y"], [], 0)]):
            def go(sensors=sensors):
                fs = FrameSensors(sensors, 2.0)
                out: list = []
                for b in boxes:
                    out.append([fs.lidar_in(b), fs.radar_in(b), fs.radar_details(b)])
                    for ix in (fs.lidar, fs.radar):
                        if ix is not None:
                            out.append([ix.in_box(b["center"], b["size"], b["yaw"], z) for z in (True, False)])
                return out
            self.same(go, [s.sensor_id for s in sensors])
        vec.set_enabled(True)
        fs = FrameSensors([lid, rad], 2.0)
        assert fs.lidar is not None
        self.assertIsNotNone(fs.lidar._np, "numpy PointIndex expected")      # the numpy path actually ran
        vec.set_enabled(self.prev)

    def test_gathers_crafted(self):
        """Per-slot gathers of the query tensors vs TensorArray.at / block and the context._points_* helpers."""
        from gtdebug_backend.studies import kernels
        from gtdebug_backend.studies.context import _points_any, _points_list, _points_mean
        L, N, P, C = 3, 5, 4, 3
        vals = [(k * 0.37) % 2.1 - 1.0 for k in range(L * N * P * C)]
        vals[7] = NAN
        vals[8] = -0.0
        t4 = tensor(vals, [L, N, P, C])
        t3 = tensor(vals[:L * N * C], [L, N, C])
        tu = tensor([k % 2 for k in range(L * N * P * C)], [L, N, P, C], "u8")
        t2 = tensor(vals[:L * N], [L, N])
        ti = tensor(list(range(L * N)), [L, N], "i32")
        slots = [0, 2, 4]
        vec.set_enabled(True)
        for t in (t3, t4, tu):
            for layer in (0, L - 1):
                for fn, ref in ((kernels.points_any_rows, _points_any), (kernels.points_mean_rows, _points_mean),
                                (kernels.points_list_rows, _points_list)):
                    got = fn(t, layer, slots)
                    self.assertIsNotNone(got)
                    assert got is not None
                    for n in slots:
                        self.assertEqual(dumps(got[n]), dumps(ref(t, layer, n, 1)), f"{fn.__name__} {t.shape}")
        for t in (t2, ti, t3):
            got = kernels.at_rows(t, slots, L)
            for n in slots:
                self.assertEqual(dumps(got[n]), dumps([t.at(layer, n) for layer in range(L)]))
        got = kernels.block_rows(t3, slots, L)
        for n in slots:
            self.assertEqual(dumps(got[n]), dumps([t3.block(layer, n) for layer in range(L)]))
        rp = tensor(vals[:N * 3], [N, 3])
        got = kernels.block1_rows(rp, slots)
        for n in slots:
            self.assertEqual(dumps(got[n]), dumps(rp.block(n)))
        ai = tensor([(k * 7) % N for k in range(L * N * 4)], [L, N, 4], "i32")
        aw = tensor([k / 10.0 for k in range(L * N * 4)], [L, N, 4])
        got = kernels.topk_rows(ai, aw, slots)
        for n in slots:
            ref = [[[int(a), float(b)] for a, b in zip(ai.block(layer, n), aw.block(layer, n), strict=True)]
                   for layer in range(L)]
            self.assertEqual(dumps(got[n]), dumps(ref))
        vec.set_enabled(self.prev)

    def test_pair_dists_crafted(self):
        from gtdebug_backend.studies import kernels
        dets = []
        for k in range(40):     # >= 16 per class: the numpy prefilter runs
            dets.append({"id": k, "cls": k % 2, "score": 0.2 + (k % 9) * 0.1,
                         "center": [(k % 7) * 0.45, (k // 7) * 0.6 + (0.5 if k == 5 else 0.0), 0.0]})
        dets += [{"id": 100, "cls": 0, "score": 0.9, "center": [0.0, 0.0, 0.0]},
                 {"id": 101, "cls": 0, "score": 0.9, "center": [1.0, 0.0, 0.0]},           # exactly 1 m
                 {"id": 102, "cls": 0, "score": 0.9, "center": [NAN, 0.0, 0.0]},
                 {"id": 103, "cls": 0, "score": 0.9, "center": [INF, 0.0, 0.0]}]
        for cut in (0.5, 1.0, 3.0, INF):
            d = self.same(lambda cut=cut: sorted(kernels.same_class_pair_dists(dets, 0.3, cut)), str(cut))
            for thr in (0.5, 1.0, 2.0, 3.0):
                if thr <= cut:
                    self.assertEqual(sum(1 for x in d if x < thr), len(find_duplicates(dets, 0.3, thr)))

    # ---- one-pass rewrites vs the old loops
    def test_best_threshold_matches_rematching(self):
        from gtdebug_backend.studies import REGISTRY, RunContext
        from gtdebug_backend.studies.runner import run_one
        grid = [0.0, 0.1, 0.25, 0.3, 0.3, 0.45, 0.7, 0.95, 1.5]
        for key in ("sens", "expl"):
            ctx = RunContext(self.store.get(key), Params(), workers=1)
            res = run_one(ctx, REGISTRY["sc.best_threshold"], {"grid": grid})
            self.assertEqual(res["status"], "ok", res.get("reason"))
            rows = res["findings"][0]["evidence"]["sweep"]
            for row, thr in zip(rows, grid, strict=True):
                tp = fp = fn = 0
                for s, i in ctx.frames:      # the old loop: re-match every frame at every threshold
                    fr = ctx.run.frame(s, i)
                    m = match_frame(fr["gt"], fr["detections"], ctx.p.dist_thr, float(thr))
                    tp += m.counts["tp"]
                    fp += m.counts["fp"]
                    fn += m.counts["fn"]
                self.assertEqual((row["score_thr"], row["tp"], row["fp"], row["fn"]), (thr, tp, fp, fn), key)

    def test_dist_sweep_matches_find_duplicates(self):
        from gtdebug_backend.studies import REGISTRY, RunContext
        from gtdebug_backend.studies.runner import run_one
        grid = [0.25, 0.5, 1.0, 2.0, 3.0, 8.0]
        for key in ("sens", "expl"):
            ctx = RunContext(self.store.get(key), Params(), workers=1)
            res = run_one(ctx, REGISTRY["du.dist_sweep"], {"grid": grid})
            rows = res["findings"][0]["evidence"]["sweep"]
            ref = [{"dup_dist": d, "pairs": sum(len(find_duplicates(ctx.run.frame(s, i)["detections"],
                                                                    ctx.p.score_thr, float(d)))
                                                for s, i in ctx.frames)} for d in grid]
            self.assertEqual(rows, ref, key)
            self.assertGreater(rows[-1]["pairs"], 0)


if __name__ == "__main__":
    unittest.main()
