"""W19 what-if, ego motion on the synthetic engine: the recorded motion comes from the data (ego_pose, else
frame.ego_motion, else none) and every ego_motion mode / dt_override behaves as documented (gtdebug_live/ego.py):
as_recorded and scale 1 are bit-identical to the baseline, no_compensation moves the memory reference points by the
recorded transform, scale is linear, Δt moves them by v·Δdt, a fast-yaw frame without compensation breaks carried
tracks, a run without ego motion reports it and still takes 'delta'."""
import inspect
import json
import math
import os
import shutil
import threading
import unittest

from gtdebug_backend.live import SessionStore
from gtdebug_backend.live import protocol as P
from gtdebug_backend.live.synthetic import SyntheticEngine
from gtdebug_backend.store import Store
from gtdebug_live import ego as EGO
from helpers import cached_dir
from test_live import live_runs

SEQ = "seq_0001"
_variants: dict = {}
_lock = threading.Lock()


def _rewrite(run_dir, fn):
    d = os.path.join(run_dir, "frames", SEQ)
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        with open(p, encoding="utf-8") as f:
            fr = json.load(f)
        fn(fr)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(fr, f)


def variant_runs() -> str:
    """Copies of the explain run 'x': 'fastyaw' (the ego turns 12° into frame 8), 'noego' (identity ego poses, no
    ego_motion), 'rates' (identity ego poses, ego_motion kept); shared fixture cache (READ-ONLY)."""
    with _lock:
        if not _variants:
            src = os.path.join(live_runs()["runs_dir"], "x")
            spec = {"kind": "ego_variants", "src": src, "rewrite": inspect.getsource(_rewrite)}
            _variants["root"] = cached_dir(spec, _build_variants(src), key_builder=_build_variants)
        return _variants["root"]


def _build_variants(src):
    def build(root):
        for name in ("x", "fastyaw", "noego", "rates"):
            shutil.copytree(src, os.path.join(root, name))
        T7 = None

        def fast(fr):
            nonlocal T7
            if fr["index"] == 7:
                T7 = EGO.as4(fr["ego_pose"])
            if fr["index"] >= 8:  # rotate the rest of the trajectory by 12° about the ego at frame 7
                assert T7 is not None
                R = EGO.matmul(EGO.matmul(T7, EGO.rz(math.radians(12.0))), EGO.inv_rigid(T7))
                fr["ego_pose"] = EGO.matmul(R, EGO.as4(fr["ego_pose"]))

        def noego(fr):
            fr["ego_pose"] = EGO.eye()
            fr.pop("ego_motion", None)

        def rates(fr):
            fr["ego_pose"] = EGO.eye()
            fr["ego_motion"] = {"velocity": [11.0, 0.0], "yaw_rate": 0.05, "source": "test odometry"}

        _rewrite(os.path.join(root, "fastyaw"), fast)
        _rewrite(os.path.join(root, "noego"), noego)
        _rewrite(os.path.join(root, "rates"), rates)
    return build


class EgoSyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = Store(variant_runs())
        cls.eng = SyntheticEngine(cls.store)
        cls.ss = SessionStore({"synthetic": cls.eng})
        cls.R = cls.store.get("x")

    def open(self, run="x", **kw):
        return self.ss.create({"run": run, "seq": SEQ, **kw}, frames_of=self.eng.frames_of)

    def go(self, sid, ivs, watch=()):
        return self.ss.intervene(sid, {"interventions": ivs, "watch": list(watch)})

    def test_recorded_motion_from_the_data(self):
        s = self.open(frame=6)
        fr, fp = self.R.frame(SEQ, 6), self.R.frame(SEQ, 5)
        ro = s["ego"]["focus"]
        want = EGO.relative(fr["ego_pose"], fp["ego_pose"])
        self.assertTrue(all(abs(ro["rel"][i][j] - want[i][j]) < 1e-6 for i in range(4) for j in range(4)))
        self.assertIn("ego_pose", ro["source"])
        dt = (fr["timestamp_ns"] - fp["timestamp_ns"]) / 1e9
        self.assertAlmostEqual(ro["dt_s"], dt)
        if fr.get("ego_motion"):
            self.assertIn("frame.ego_motion", ro["rates_source"])
            self.assertAlmostEqual(ro["speed_mps"], math.hypot(*fr["ego_motion"]["velocity"][:2]), places=2)
        else:  # rates derived from the pose pair
            self.assertIn("derived", ro["rates_source"])
            self.assertAlmostEqual(ro["speed_mps"], ro["displacement_m"] / dt, places=2)
        self.assertGreater(ro["ego_dx"], 0.5)  # the synthetic ego drives forward
        self.assertTrue(s["ego"]["has_motion"])
        self.assertEqual([r["index"] for r in s["ego"]["strip"]], self.R.seq_frames[SEQ])
        self.assertTrue(s["ego"]["strip"][0]["first"])
        b = self.ss.baseline(s["id"], {})
        self.assertEqual(b["ego"]["recorded"]["index"], 6)
        self.assertIsNone(b["ego"]["applied"])
        # derived from frame.ego_motion when the poses are identity; nothing when both are missing
        r = self.open("rates", frame=6)["ego"]
        self.assertIn("frame.ego_motion integrated", r["focus"]["source"])
        self.assertIn("test odometry", r["focus"]["rates_source"])
        self.assertAlmostEqual(r["focus"]["displacement_m"], 11.0 * dt, delta=0.01)
        self.assertAlmostEqual(r["focus"]["ego_dyaw_deg"], math.degrees(0.05 * dt), places=3)
        self.assertTrue(r["has_motion"])
        n = self.open("noego", frame=6)
        self.assertFalse(n["ego"]["has_motion"])
        self.assertTrue(n["ego"]["focus"]["identity"])
        self.assertIn("no recorded ego motion", " ".join(n["notes"]))

    def test_no_ops_are_bit_identical(self):
        s = self.open(frame=9)
        b = self.ss.baseline(s["id"], {"watch": [self.R.memory_start + 3]})
        dt = b["ego"]["recorded"]["dt_s"]
        for ivs in ([{"op": "ego_motion"}], [{"op": "ego_motion", "mode": "scale", "k": 1}],
                    [{"op": "ego_motion", "mode": "delta", "translation": [0, 0, 0], "yaw_deg": 0}],
                    [{"op": "dt_override", "dt_s": dt}]):
            r = self.go(s["id"], ivs, [self.R.memory_start + 3])
            self.assertEqual(r["detections"], b["detections"], ivs)
            self.assertEqual(r["slots"], b["slots"], ivs)
            self.assertEqual(sum(r["diff"]["n"].values()), 0, ivs)
            self.assertEqual(r["memory_shift"]["n"], 0, ivs)

    def test_no_compensation_moves_memory_by_the_recorded_transform(self):
        s = self.open(frame=9)
        sid = s["id"]
        rel = s["ego"]["focus"]["rel"]
        inv = EGO.inv_rigid(rel)
        r = self.go(sid, [{"op": "ego_motion", "mode": "no_compensation"}])
        ms = r["memory_shift"]
        self.assertGreater(ms["n"], 10)
        fm = self.eng.model(self.ss.get(sid).ctx, 9)
        checked = 0
        for row in ms["slots"]:
            if any(fm.vel.get(row["slot"], [0.0, 0.0])):
                continue  # moving targets: + rotated velocity term, covered by the ego math tests
            want = [sum(inv[i][k] * row["ref_base"][k] for k in range(3)) + inv[i][3] for i in range(3)]
            self.assertTrue(all(abs(row["ref_new"][i] - want[i]) < 5e-3 for i in range(2)), (row, want))
            checked += 1
        self.assertGreater(checked, 3)
        self.assertAlmostEqual(ms["mean_m"], s["ego"]["focus"]["displacement_m"], delta=0.3)
        mem0 = self.R.memory_start
        self.assertTrue(all(e["slot"] >= mem0 for e in r["diff"]["score_changed"] + r["diff"]["moved"]))
        self.assertEqual(r["ego"]["applied"]["identity"], True)
        self.assertIn("no ego compensation", r["described"][0])

    def test_scale_is_linear_and_zero_is_no_compensation(self):
        sid = self.open(frame=9)["id"]
        nc = self.go(sid, [{"op": "ego_motion", "mode": "no_compensation"}])["memory_shift"]
        s0 = self.go(sid, [{"op": "ego_motion", "mode": "scale", "k": 0}])["memory_shift"]
        half = self.go(sid, [{"op": "ego_motion", "mode": "scale", "k": 0.5}])["memory_shift"]
        dbl = self.go(sid, [{"op": "ego_motion", "mode": "scale", "k": 2}])["memory_shift"]
        by = lambda ms: {r["slot"]: r["shift_m"] for r in ms["slots"]}  # noqa: E731
        a, z, hf, d2 = by(nc), by(s0), by(half), by(dbl)
        for slot in a:
            self.assertAlmostEqual(z[slot], a[slot], delta=2e-3)
            self.assertAlmostEqual(hf[slot], 0.5 * a[slot], delta=5e-3)
            self.assertAlmostEqual(d2[slot], a[slot], delta=5e-3)  # |k - 1| = 1 either way
        r = self.go(sid, [{"op": "ego_motion", "mode": "zero_yaw"}])
        self.assertLess(r["memory_shift"]["max_m"], nc["max_m"])

    def test_dt_override_moves_by_v_dt(self):
        sid = self.open(frame=9)["id"]
        fm = self.eng.model(self.ss.get(sid).ctx, 9)
        dt = self.ss.baseline(sid, {})["ego"]["recorded"]["dt_s"]
        r = self.go(sid, [{"op": "dt_override", "hz": 2}])
        self.assertAlmostEqual(r["ego"]["applied"]["dt_s"], 0.5)
        moving = [row for row in r["memory_shift"]["slots"] if math.hypot(*fm.vel.get(row["slot"], [0.0, 0.0])[:2]) > 0.5]
        self.assertTrue(moving)
        for row in moving:
            v = fm.vel[row["slot"]]
            self.assertAlmostEqual(row["shift_m"], math.hypot(v[0], v[1]) * (0.5 - dt), delta=2e-3)
        self.assertTrue(all(math.hypot(*fm.vel.get(row["slot"], [0.0, 0.0])[:2]) > 0 for row in r["memory_shift"]["slots"]))
        self.assertGreater(r["diff"]["counts"]["fn"]["delta"] + r["diff"]["n"]["vanished"], 0)  # 2 Hz Δt breaks tracks
        r15 = self.go(sid, [{"op": "dt_override", "hz": 15}])
        self.assertLess(r15["memory_shift"]["max_m"], r["memory_shift"]["max_m"])

    def test_fast_yaw_without_compensation_breaks_carried_tracks(self):
        s = self.open("fastyaw", frame=8)
        self.assertAlmostEqual(s["ego"]["focus"]["ego_dyaw_deg"], 12.0 + self.open(frame=8)["ego"]["focus"]["ego_dyaw_deg"], delta=0.01)
        fastest = max((r for r in s["ego"]["strip"] if not r["first"]), key=lambda r: abs(r["yaw_rate_dps"]))
        self.assertEqual(fastest["index"], 8)  # the strip points at the fast-rotation frame
        r = self.go(s["id"], [{"op": "ego_motion", "mode": "no_compensation"}])
        c = r["diff"]["counts"]
        self.assertGreater(c["fn"]["delta"], 0)
        self.assertLess(c["tp"]["delta"], 0)
        self.assertGreater(r["memory_shift"]["max_m"], 5.0)
        same = self.go(s["id"], [{"op": "ego_motion", "mode": "as_recorded"}])
        self.assertEqual(sum(same["diff"]["n"].values()), 0)

    def test_run_without_ego_motion(self):
        sid = self.open("noego", frame=9)["id"]
        r = self.go(sid, [{"op": "ego_motion", "mode": "no_compensation"}])
        self.assertEqual(r["memory_shift"]["n"], 0)
        self.assertEqual(sum(r["diff"]["n"].values()), 0)
        self.assertIn("no recorded ego motion", " ".join(r["notes"]))
        r = self.go(sid, [{"op": "ego_motion", "mode": "delta", "translation": [0, 0, 0], "yaw_deg": 3}])
        self.assertGreater(r["memory_shift"]["n"], 0)
        self.assertGreater(r["diff"]["n"]["score_changed"] + r["diff"]["n"]["vanished"], 0)
        r = self.go(sid, [{"op": "ego_perturb", "translation": [1.0, 0, 0], "yaw_deg": 0}])  # alias accepted
        self.assertEqual(r["interventions"][0]["mode"], "delta")
        self.assertGreater(r["memory_shift"]["n"], 0)

    def test_first_frame_and_scope_all(self):
        r = self.go(self.open(frame=0)["id"], [{"op": "ego_motion", "mode": "no_compensation"}])
        self.assertTrue(r["ego"]["recorded"]["first"])
        self.assertIn("first of its sequence", " ".join(r["notes"]))
        sid = self.open(frames=[6, 9], focus=9)["id"]
        foc = self.go(sid, [{"op": "dt_override", "hz": 2}])
        allf = self.go(sid, [{"op": "dt_override", "hz": 2, "scope": "all"}])
        self.assertEqual(foc["sequence"], [])
        self.assertEqual([x["index"] for x in allf["sequence"]], [6, 7, 8])
        self.assertTrue(any(x["counts_new"] != x["counts_base"] for x in allf["sequence"]))
        self.assertIn("all frames", allf["described"][0])

    def test_non_temporal_run_refuses(self):
        from helpers import synth_profile_runs
        pr = synth_profile_runs()
        st = Store(pr["runs_dir"])
        eng = SyntheticEngine(st)
        ss = SessionStore({"synthetic": eng})
        sid = ss.create({"run": pr["nontemporal"], "seq": SEQ, "frame": 2}, frames_of=eng.frames_of)["id"]
        for iv in ({"op": "ego_motion", "mode": "no_compensation"}, {"op": "dt_override", "hz": 15}):
            with self.assertRaises(P.UnsupportedIntervention) as cm:
                ss.intervene(sid, {"interventions": [iv]})
            self.assertIn("temporal memory", cm.exception.reason)


if __name__ == "__main__":
    unittest.main()
