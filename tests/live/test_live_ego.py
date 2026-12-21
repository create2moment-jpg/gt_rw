"""Ego motion of the what-if replay (gtdebug_live/ego.py): recorded relative motion, the documented ego interventions,
protocol validation of ego_motion / dt_override (ego_perturb alias) and the model engine's rel_odometry math, with
fakes (no torch)."""
import math
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace as NS

from gtdebug_live import ego as EGO
from gtdebug_live import model_engine as ME
from gtdebug_live import protocol as P
from gtdebug_live.sessions import SessionStore
from test_live_adapter import BASE, GT, N, info


def pose(x, y, yaw_deg):
    return EGO.rz(math.radians(yaw_deg), (x, y, 0.0))


def close(a, b, tol=1e-9):
    return all(abs(a[i][j] - b[i][j]) <= tol for i in range(4) for j in range(4))


def apply_pt(m, p):
    return [sum(m[i][k] * p[k] for k in range(3)) + m[i][3] for i in range(3)]


REL = EGO.relative(pose(11.0, 2.0, 25.0), pose(10.0, 2.0, 20.0))  # ego drove 1 m along x (world) and turned +5°


class EgoMathTests(unittest.TestCase):
    def test_relative_is_inv_curr_times_prev(self):
        Tc, Tp = pose(11.0, 2.0, 25.0), pose(10.0, 2.0, 20.0)
        self.assertTrue(close(EGO.matmul(Tc, REL), Tp))                  # T_curr · rel = T_prev
        p_prev = [5.0, 1.0, 0.0]                                           # a point in the previous ego frame
        world = apply_pt(Tp, p_prev)
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(apply_pt(REL, p_prev), apply_pt(EGO.inv_rigid(Tc), world), strict=True)))
        self.assertAlmostEqual(math.degrees(EGO.yaw_of(REL)), -5.0, places=9)  # curr<-prev turns the other way

    def test_readout_signs_and_rates(self):
        ro = EGO.readout(REL, 0.1, source="ego_pose")
        self.assertAlmostEqual(ro["ego_dyaw_deg"], 5.0, places=3)        # the ego's heading change
        self.assertAlmostEqual(ro["dyaw_deg"], -5.0, places=3)
        self.assertAlmostEqual(ro["displacement_m"], 1.0, places=4)
        self.assertAlmostEqual(ro["speed_mps"], 10.0, places=2)
        self.assertAlmostEqual(ro["yaw_rate_dps"], 50.0, places=2)
        self.assertGreater(ro["ego_dx"], 0.9)                             # moved forward in the previous frame's axes
        self.assertEqual(ro["hz"], 10.0)
        self.assertFalse(ro["identity"])
        r2 = EGO.readout(REL, 0.1, source="x", rates={"vx": 3.0, "vy": 4.0, "yaw_rate": math.radians(2)}, rates_source="frame.ego_motion")
        self.assertEqual((r2["speed_mps"], r2["yaw_rate_dps"], r2["rates_source"]), (5.0, 2.0, "frame.ego_motion"))
        self.assertTrue(EGO.readout(None, None, source="none")["identity"])

    def test_from_rates_matches_a_constant_turn(self):
        """Integrating (v, ω) over Δt gives the relative pose of an exact constant-curvature arc."""
        v, w, dt = 12.0, math.radians(20.0), 0.5
        R = v / w
        th = w * dt
        prev_T_curr = EGO.rz(th, (R * math.sin(th), R * (1 - math.cos(th)), 0.0))
        exact = EGO.inv_rigid(prev_T_curr)
        got = EGO.from_rates(v, 0.0, w, dt)
        self.assertTrue(close(got, exact, 1e-6), (got, exact))

    def test_modes_follow_the_documented_formulas(self):
        th = EGO.yaw_of(REL)
        t = [REL[i][3] for i in range(3)]
        self.assertEqual(EGO.apply_mode(REL, {"mode": "as_recorded"}), REL)
        self.assertEqual(EGO.apply_mode(REL, {"mode": "scale", "k": 1.0}), REL)          # exactly the recording
        self.assertEqual(EGO.apply_mode(REL, {"mode": "no_compensation"}), EGO.eye())
        s2 = EGO.apply_mode(REL, {"mode": "scale", "k": 2.0})
        self.assertAlmostEqual(EGO.yaw_of(s2), 2 * th, places=12)
        self.assertEqual([s2[i][3] for i in range(3)], [2 * v for v in t])
        s0 = EGO.apply_mode(REL, {"mode": "scale", "k": 0.0})
        self.assertTrue(close(s0, EGO.eye(), 1e-12))                                  # k = 0 = no compensation
        zy = EGO.apply_mode(REL, {"mode": "zero_yaw"})
        self.assertAlmostEqual(EGO.yaw_of(zy), 0.0, places=12)
        self.assertEqual([zy[i][3] for i in range(3)], t)
        zt = EGO.apply_mode(REL, {"mode": "zero_translation"})
        self.assertEqual([zt[i][3] for i in range(3)], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(EGO.yaw_of(zt), th, places=12)
        d = EGO.apply_mode(REL, {"mode": "delta", "translation": [0.5, -0.2, 0.0], "yaw_deg": 1.5})
        self.assertTrue(close(d, EGO.matmul(ME.perturbation_matrix([0.5, -0.2, 0.0], 1.5), REL), 1e-12))  # old ego_perturb
        self.assertEqual(EGO.apply_mode(REL, {"mode": "delta", "translation": [0, 0, 0], "yaw_deg": 0.0}), REL)
        self.assertEqual(EGO.apply(REL, 0.1, None, {"dt_s": 1 / 15})[1], 1 / 15)
        self.assertEqual(EGO.apply(REL, 0.1, None, None), (REL, 0.1))

    def test_scale_composes(self):
        for a, b in ((0.5, 2.0), (2.0, 0.5), (0.5, 0.5), (3.0, 1.2)):
            once = EGO.apply_mode(EGO.apply_mode(REL, {"mode": "scale", "k": a}), {"mode": "scale", "k": b})
            self.assertTrue(close(once, EGO.apply_mode(REL, {"mode": "scale", "k": a * b}), 1e-12), (a, b))

    def test_propagation_and_shift(self):
        p_last, v_last, dt = [20.0, 3.0, 0.5], [5.0, -1.0], 0.1
        ref = EGO.propagate(p_last, v_last, REL, dt)
        rot_v = [REL[0][0] * 5.0 + REL[0][1] * -1.0, REL[1][0] * 5.0 + REL[1][1] * -1.0]
        want = apply_pt(REL, p_last)
        self.assertTrue(all(abs(ref[i] - (want[i] + (rot_v[i] * dt if i < 2 else 0))) < 1e-12 for i in range(3)))
        self.assertEqual(EGO.propagate([0.0, 0.0, 0.0], v_last, REL, dt), [0.0, 0.0, 0.0])  # fresh memory
        # no compensation: the point stays where it was in the previous frame (plus its own motion)
        s = EGO.propagated_shift(ref, rot_v, REL, dt, EGO.eye(), dt)
        new = [ref[i] + s[i] for i in range(3)]
        self.assertTrue(all(abs(new[i] - (p_last[i] + (v_last[i] * dt if i < 2 else 0))) < 1e-9 for i in range(3)))
        # Δt override: shift = v_curr · (dt' - dt)
        s = EGO.propagated_shift(ref, rot_v, REL, dt, REL, 0.5)
        self.assertAlmostEqual(s[0], rot_v[0] * 0.4, places=9)
        self.assertAlmostEqual(s[1], rot_v[1] * 0.4, places=9)
        self.assertEqual(EGO.propagated_shift(ref, rot_v, REL, dt, REL, dt), [0.0, 0.0, 0.0])  # no-op is exact
        ms = EGO.memory_shift([p_last, [0, 0, 0]], [v_last, [0, 0]], REL, dt, EGO.eye(), dt, slot0=8)
        self.assertEqual((ms["n"], ms["slots"][0]["slot"]), (1, 8))
        self.assertGreater(ms["max_m"], 1.0)


class EgoProtocolTests(unittest.TestCase):
    def test_normalise(self):
        out = P.normalize([{"op": "ego_motion", "mode": "scale", "k": 0.5, "scope": "all"},
                           {"op": "dt_override", "hz": 15}], info(), has_range=True)
        self.assertEqual(out[0], {"op": "ego_motion", "mode": "scale", "k": 0.5, "scope": "all"})
        self.assertEqual((out[1]["dt_s"], out[1]["hz"], out[1]["scope"]), (1 / 15, 15.0, "focus"))
        a = P.normalize([{"op": "ego_perturb", "translation": [0.5, 0], "yaw_deg": 1}], info())[0]
        self.assertEqual((a["op"], a["mode"], a["alias"], a["translation"], a["yaw_deg"]), ("ego_motion", "delta", "ego_perturb", [0.5, 0.0, 0.0], 1.0))
        d = P.normalize([{"op": "ego_motion"}], info())[0]
        self.assertEqual((d["mode"], d["scope"]), ("as_recorded", "focus"))     # the default is a no-op
        for mode in EGO.MODES:
            n = P.normalize([{"op": "ego_motion", "mode": mode}], info())[0]
            self.assertIsInstance(P.describe(n), str)
        self.assertIn("all frames", P.describe(out[0]))
        self.assertIn("15 Hz", P.describe(out[1]))
        self.assertIn("ego_motion", P.OPS)
        self.assertIn("dt_override", P.OPS)

    def test_errors(self):
        bad = [{"op": "ego_motion", "mode": "teleport"}, {"op": "ego_motion", "mode": "scale", "k": 9},
               {"op": "ego_motion", "mode": "scale", "k": -1}, {"op": "ego_motion", "mode": "delta", "translation": [9, 0, 0]},
               {"op": "ego_motion", "mode": "delta", "yaw_deg": 40}, {"op": "dt_override"},
               {"op": "dt_override", "dt_s": 0.1, "hz": 10}, {"op": "dt_override", "hz": 1000},
               {"op": "dt_override", "dt_s": 0}, {"op": "ego_motion", "scope": "everywhere"}]
        for iv in bad:
            with self.assertRaises(P.InterventionError, msg=iv):
                P.normalize([iv], info())
        for pair in ([{"op": "ego_motion"}, {"op": "ego_motion", "mode": "zero_yaw"}],
                     [{"op": "ego_perturb", "yaw_deg": 1}, {"op": "ego_motion", "mode": "zero_yaw"}],
                     [{"op": "dt_override", "hz": 2}, {"op": "dt_override", "hz": 15}]):
            with self.assertRaises(P.InterventionError, msg=pair):
                P.normalize(pair, info())

    def test_non_temporal_refused_with_reason(self):
        for iv in ({"op": "ego_motion", "mode": "no_compensation"}, {"op": "dt_override", "hz": 15},
                   {"op": "ego_perturb", "yaw_deg": 1}):
            with self.assertRaises(P.UnsupportedIntervention) as cm:
                P.normalize([iv], info(temporal=False))
            self.assertIn("temporal memory", cm.exception.reason)
            self.assertIn("rel_odometry", cm.exception.reason)
        with self.assertRaises(P.UnsupportedIntervention):
            P.normalize([{"op": "ego_perturb", "yaw_deg": 1}], info(), {"ego_motion": "engine cannot"})


class EgoModelEngineTests(unittest.TestCase):
    def test_plan_scope_and_sequence(self):
        norm = P.normalize([{"op": "ego_motion", "mode": "no_compensation"}, {"op": "dt_override", "dt_s": 0.5}], info())
        p = ME.plan_replay(norm, info(), is_focus=True, base_scores=BASE, num_query=6, learned_start=2)
        self.assertEqual((p["ego"]["ego"]["mode"], p["ego"]["dt"]["dt_s"]), ("no_compensation", 0.5))
        self.assertIsNone(ME.plan_replay(norm, info(), is_focus=False, base_scores=BASE, num_query=6, learned_start=2)["ego"])
        self.assertIsNone(ME._single_attrib_row(p))
        self.assertFalse(ME.needs_sequence(norm))
        norm_all = P.normalize([{"op": "ego_motion", "mode": "zero_yaw", "scope": "all"}], info(), has_range=True)
        self.assertTrue(ME.needs_sequence(norm_all))
        q = ME.plan_replay(norm_all, info(), is_focus=False, base_scores=BASE, num_query=6, learned_start=2)
        self.assertEqual(q["ego"]["ego"]["mode"], "zero_yaw")

    def test_effective_rel_is_the_documented_formula(self):
        rec = (REL, 0.4667)
        same, changed = ME.effective_rel(rec, {"ego": {"mode": "as_recorded"}, "dt": None})
        self.assertFalse(changed)
        self.assertEqual(same, (REL, 0.4667))
        same, changed = ME.effective_rel(rec, {"ego": {"mode": "scale", "k": 1.0}, "dt": None})
        self.assertFalse(changed)
        (pose2, dt2), changed = ME.effective_rel(rec, {"ego": {"mode": "scale", "k": 0.5}, "dt": {"dt_s": 1 / 15}})
        self.assertTrue(changed)
        self.assertTrue(close(pose2, EGO.apply_mode(REL, {"mode": "scale", "k": 0.5})))
        self.assertAlmostEqual(EGO.yaw_of(pose2), 0.5 * EGO.yaw_of(REL), places=12)
        self.assertEqual(dt2, 1 / 15)
        (pose3, _), changed = ME.effective_rel(rec, {"ego": {"mode": "delta", "translation": [1, 0, 0], "yaw_deg": 2}, "dt": None})
        self.assertTrue(close(pose3, EGO.matmul(ME.perturbation_matrix([1, 0, 0], 2), REL)))
        self.assertEqual(ME.effective_rel(None, {"ego": {"mode": "no_compensation"}, "dt": None}), (None, False))

    def test_stride_rel_and_session_readout(self):
        cache = {("s", k): (EGO.rz(math.radians(-1.0), (-1.0, 0.0, 0.0)), 0.1) for k in range(1, 6)}
        cache[("s", 0)] = (EGO.eye(), 0.0)
        pose_, dt = ME.stride_rel(cache, "s", 2, 4)
        self.assertTrue(close(pose_, EGO.matmul(cache[("s", 4)][0], cache[("s", 3)][0])))
        self.assertAlmostEqual(dt, 0.2)
        se = ME.session_ego(cache, "s", 3)
        self.assertEqual(se["focus"]["source"], ME.REL_SOURCE)
        self.assertAlmostEqual(se["focus"]["ego_dyaw_deg"], 1.0, places=4)
        self.assertEqual([r["index"] for r in se["strip"]], [0, 1, 2, 3, 4, 5])
        self.assertTrue(se["strip"][0]["first"])
        self.assertTrue(se["has_motion"])
        self.assertIsNone(ME.session_ego({}, "s", 3))

    def test_engine_passes_modified_rel_odometry_only(self):
        """ModelEngine.evaluate with a fake replay: the replay gets the recorded rel_odometry (stride-composed when
        needed) and the plan's ego spec; the result carries the recorded and the applied readout; weights checked."""
        from gtdebug_live.safety import WeightGuard

        calls = []
        mod = NS(w={"a": (1.0,)})
        guard = WeightGuard(mod, fingerprint=lambda m: dict(m.w), grads=lambda m: [])

        class Eng(ME.ModelEngine):
            def _replay(self, cached, plan, memory=None, rel_override=None):
                calls.append({"frame": cached["frame"], "ego": plan["ego"], "rel": rel_override})
                raw = {"layer_score": [[s * 0.5 for s in BASE], BASE], "layer_center": [[[10.0 * n, 0, 0] for n in range(N)]] * 2,
                       "layer_size": [[[4, 2, 1]] * N] * 2, "layer_yaw": [[0.0] * N] * 2, "layer_cls": [[0] * N] * 2,
                       "track_id": [-1] * N}
                return {"raw": raw, "guard": self.guard.check("replay")}, None

        eng = Eng(run_id="gt", module=None, head=NS(_fusion_head=NS(_num_query=6)), hooks=None, args=None, config=None,
                  info=info(), guard=guard)
        step = EGO.rz(math.radians(-2.0), (-1.4, 0.0, 0.0))
        for k in range(5):
            eng.cache.frames[("s", k)] = {"inp": None, "mem": None, "gt": GT, "base_scores": BASE, "frame": k}
            eng.cache.ego[("s", k)] = (EGO.eye() if k == 0 else step, 0.0 if k == 0 else 0.4667)
        ss = SessionStore({"model": eng})
        s = ss.create({"run": "gt", "seq": "s", "frames": [0, 4], "focus": 4})
        self.assertAlmostEqual(s["ego"]["focus"]["ego_dyaw_deg"], 2.0, places=4)
        self.assertEqual(s["ego"]["focus"]["source"], ME.REL_SOURCE)
        r = ss.intervene(s["id"], {"interventions": [{"op": "ego_motion", "mode": "no_compensation"}, {"op": "dt_override", "hz": 15}]})
        self.assertEqual(calls[-1]["frame"], 4)
        self.assertEqual(calls[-1]["ego"]["ego"]["mode"], "no_compensation")
        self.assertIsNone(calls[-1]["rel"])                     # recorded rel_odometry of the cached input
        self.assertTrue(r["ego"]["applied"]["identity"])
        self.assertAlmostEqual(r["ego"]["applied"]["dt_s"], 1 / 15, places=6)
        self.assertAlmostEqual(r["ego"]["recorded"]["dt_s"], 0.4667, places=6)
        self.assertTrue(r["guard"]["weights_unchanged"])
        calls.clear()
        r = ss.intervene(s["id"], {"interventions": [{"op": "stride", "value": 2}, {"op": "ego_motion", "mode": "zero_yaw", "scope": "all"}]})
        self.assertEqual([c["frame"] for c in calls], [0, 2, 4])
        self.assertTrue(all(c["ego"]["ego"]["mode"] == "zero_yaw" for c in calls))
        self.assertTrue(close(calls[-1]["rel"][0], EGO.matmul(step, step)))   # composed over the stride
        self.assertAlmostEqual(calls[-1]["rel"][1], 2 * 0.4667)
        self.assertAlmostEqual(r["ego"]["recorded"]["ego_dyaw_deg"], 4.0, places=4)
        self.assertAlmostEqual(r["ego"]["applied"]["dyaw_deg"], 0.0, places=9)

    def test_no_torch_imported(self):
        """In a fresh process: where torch is installed, another test may have loaded it here."""
        code = "import sys, gtdebug_live.model_engine; sys.exit('torch' in sys.modules)"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        self.assertEqual(subprocess.run([sys.executable, "-B", "-c", code], env=env, timeout=60, check=False).returncode, 0)


if __name__ == "__main__":
    unittest.main()
