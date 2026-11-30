"""Fixes found with the real Loomy test data (loomy_direct bundles, features/real_test_data.md):

- deformed-cylinder camera model of the real TV cameras (projection, manifest validation)
- GT without motion labels: speed / box Doppler not computed instead of assuming a static object
- cache bounds by cost (points / bytes), float32 derived columns
"""
import array
import json
import math
import os
import shutil
import unittest

from gtdebug_backend.geometry import deformed_uv, make_projector
from gtdebug_backend.sensors.derived import frame_context
from gtdebug_backend.sensors.stats import box_stats
from gtdebug_backend.store import CostLRU, SchemaError, Store, validate_manifest
from helpers import fixture_runs, private_copy, tmpdir

FU, U0, V0, CUT = 458.3662, 768.0, 606.0584, math.radians(20.0)


def reference_inverse(u: float, v: float) -> tuple[float, float, float]:
    """Transcription of the reference inverse (xtorch/camera_models/deformed_cylinder.py,
    get_deformed_cylindrical_projection_inverse / _get_spherical_projection_inverse / cylinder inverse)."""
    ch = math.tan(CUT)
    if v < V0 - ch * FU:
        c = -ch
    elif v > V0 + ch * FU:
        c = ch
    else:
        th = (u - U0) / FU
        return math.sin(th), (v - V0) / FU, math.cos(th)
    sq = 1 - 0.329594 * (((u - U0) / FU) * 0.6366197723675814) ** 2
    nx, ny = (u - U0) / FU, (v - (V0 + FU * c)) / (FU * sq)
    th, ph = math.hypot(nx, ny), math.atan2(ny, nx)
    return math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph) + c, math.cos(th)


def _load(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _dump(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def angle_deg(a, b) -> float:
    d = sum(x * y for x, y in zip(a, b, strict=True)) / math.dist(a, (0, 0, 0)) / math.dist(b, (0, 0, 0))
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


class DeformedCylinderTests(unittest.TestCase):
    def test_cylindrical_inside_the_band(self):
        u, v = deformed_uv(0.3, 0.1, 2.0, FU, FU, U0, V0, CUT)
        r = math.hypot(0.3, 2.0)
        self.assertAlmostEqual(u, U0 + FU * math.atan2(0.3, 2.0), places=9)
        self.assertAlmostEqual(v, V0 + FU * 0.1 / r, places=9)

    def test_roundtrip_with_reference_inverse(self):
        for p in [(0.3, 0.9, 1.0), (-1.2, 2.0, 1.0), (0.0, -3.0, 1.0), (2.0, 1.5, 0.5), (-0.5, -1.0, 2.0)]:
            u, v = deformed_uv(*p, FU, FU, U0, V0, CUT)
            self.assertLess(angle_deg(p, reference_inverse(u, v)), 1e-4, p)

    def test_continuous_at_the_cut(self):
        for sgn in (1, -1):
            a = CUT * sgn
            lo = deformed_uv(0.2, math.tan(a - 1e-7 * sgn), 1.0, FU, FU, U0, V0, CUT)
            hi = deformed_uv(0.2, math.tan(a + 1e-7 * sgn), 1.0, FU, FU, U0, V0, CUT)
            self.assertAlmostEqual(lo[0], hi[0], places=3)
            self.assertAlmostEqual(lo[1], hi[1], places=3)

    def test_projector_uses_cut_angle(self):
        cam = {"R": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]], "t": [3.84, -0.1, 0.64], "image_size": [1536, 1536],
               "intrinsics": {"fu": FU, "fv": FU, "u0": U0, "v0": V0, "cut_angle": CUT}}
        u, v, ok = make_projector(cam)(4.84, -0.1, -1.36)  # 1 m ahead, 2 m below the camera: lower spherical part
        self.assertTrue(ok)
        self.assertAlmostEqual(u, 768.0, places=6)
        self.assertAlmostEqual(v, 1205.4267682477864, places=6)  # same value in tests/frontend/test_geometry.js
        cyl = dict(cam, intrinsics={k: v for k, v in cam["intrinsics"].items() if k != "cut_angle"})
        self.assertGreater(make_projector(cyl)(4.84, -0.1, -1.36)[1] - v, 300)  # plain cylinder: 317 px lower

    def test_manifest_accepts_deformed_cylinder_only_as_extra_model(self):
        m = {"schema": "gtdebug.artifact", "schema_version": "1.2.0", "run_id": "r", "source": {"kind": "loomy_direct"},
             "model": {"num_learned_queries": 1, "num_memory_tokens": 0, "num_layers": 1, "classes": ["a"],
                       "cameras": [{"id": "tv_front", "model": "deformed_cylinder", "image_size": [1536, 1536]}],
                       "feature_maps": []},
             "sequences": []}
        try:
            validate_manifest(m)
        except SchemaError as e:  # only the camera model matters here
            self.assertNotIn("cameras[0].model", str(e))
        m["model"]["cameras"][0]["model"] = "fisheye"
        with self.assertRaises(SchemaError) as ctx:
            validate_manifest(m)
        self.assertIn("cameras[0].model", str(ctx.exception))


class ServerBacklogTests(unittest.TestCase):
    def test_listen_backlog_is_large(self):
        from gtdebug_backend.server import App, make_server

        d = tmpdir()
        srv = make_server(App(d, d, d), port=0)
        try:
            self.assertGreaterEqual(srv.request_queue_size, 64)
        finally:
            srv.server_close()


class CostLRUTests(unittest.TestCase):
    def test_evicts_by_cost_keeping_min_entries(self):
        c = CostLRU(10, max_cost=100, cost=lambda v: v, min_entries=2)
        for k, v in enumerate([60, 30, 30, 200]):
            c.get(k, lambda v=v: v)
        self.assertEqual(len(c), 2)  # 200 alone exceeds the budget, but min_entries keeps 2
        self.assertEqual(c.get(3, lambda: -1), 200)
        self.assertEqual(c.get(2, lambda: -1), 30)
        self.assertEqual(c.get(0, lambda: 7), 7)  # recomputed

    def test_count_bound_still_applies(self):
        c = CostLRU(3, max_cost=1e9, cost=lambda v: 1)
        for k in range(5):
            c.get(k, lambda: 1)
        self.assertEqual(len(c), 3)


class VelocityUnknownTests(unittest.TestCase):
    """Real manual Loomy labels have no velocity (bev_box3d_loader.py:431-443): not 'static'."""

    @classmethod
    def setUpClass(cls):
        # private copy of the shared fixture run (a variant without GT velocity is written next to it)
        runs = private_copy(fixture_runs({"sens": dict(seed=11, n_seq=1, n_frames=12, images=False, quiet=True,
                                                       sensors=True)}), "runs_velocity")
        src = os.path.join(runs, "sens")
        dst = os.path.join(runs, "sens_novel")
        shutil.copytree(src, dst)
        man = _load(os.path.join(dst, "manifest.json"))
        man["run_id"] = "sens_novel"
        _dump(os.path.join(dst, "manifest.json"), man)
        fp = os.path.join(dst, "frames", "seq_0001", "000001.json")
        fr = _load(fp)
        for g in fr["gt"]:
            g.pop("velocity", None)
        _dump(fp, fr)
        st = Store(runs)
        cls.runs = runs
        cls.R, cls.N = st.get("sens"), st.get("sens_novel")

    def test_flag_and_stats(self):
        fn = frame_context(self.N, "seq_0001", 1)
        fk = frame_context(self.R, "seq_0001", 1)
        self.assertTrue(all(g["velocity_known"] is False for g in fn.gts))
        self.assertTrue(all(g["velocity_known"] is True for g in fk.gts))
        checked = 0
        for gn, gk in zip(fn.gts, fk.gts, strict=True):
            sn, sk = box_stats(fn, gn), box_stats(fk, gk)
            self.assertIsNone(sn["speed_mps"])
            self.assertIsNotNone(sk["speed_mps"])
            rn = sn["sensors"]["radar"]
            self.assertEqual(rn["doppler"]["n"], 0)
            self.assertIsNone(rn["doppler"]["consistent_frac"])
            checked += sk["sensors"]["radar"]["points"] > 0
        self.assertGreater(checked, 0)
        dn = fn.derived_columns("radar")["box_doppler_residual_mps"]
        self.assertTrue(all(math.isnan(x) for x in dn))

    def test_evidence_velocity_null_when_unknown(self):
        from gtdebug_backend.evidence.extraction import _geom

        g = {"center": [1.0, 2.0, 0.0], "size": [4.0, 2.0, 1.5], "yaw": 0.0, "velocity": [0.0, 0.0],
             "velocity_known": False}
        self.assertIsNone(_geom(g)["speed_m_s"])
        self.assertIsNone(_geom(g)["vx_m_s"])
        g["velocity_known"] = True
        self.assertEqual(_geom(g)["speed_m_s"], 0.0)

    def test_evidence_store_without_motion_labels(self):
        from gtdebug_backend.evidence.materialize import MaterializeRequest, db_path, materialize
        from gtdebug_backend.evidence.stores import ReadOnlySQLQueryEngine

        ev = os.path.join(tmpdir(), "evidence_novel")
        materialize(MaterializeRequest(runs=["sens_novel"], dataset_version="novel_v1", evidence_dir=ev,
                                       runs_dir=self.runs))
        q = ReadOnlySQLQueryEngine(db_path(ev, "novel_v1"))
        n_null, n = q.execute("SELECT SUM(speed_m_s IS NULL), COUNT(*) FROM object_state "
                              "WHERE frame_index = 1 AND ignore = 0").rows[0]
        self.assertEqual(n_null, n)
        self.assertGreater(n, 0)
        self.assertEqual(q.execute("SELECT COUNT(*) FROM object_state WHERE frame_index = 0 AND speed_m_s IS NULL")
                         .rows[0][0], 0)

    def test_studies_skip_unknown_velocity_and_cap_is_exact(self):
        from gtdebug_backend.hypotheses import Params
        from gtdebug_backend.studies import run_studies

        def res(run):
            doc = run_studies(run, Params(), None, ids=["ds.gt_velocity_consistency", "sd.point_counts"])
            return {r["study_id"]: r for r in doc["results"]}

        rk, rn = res(self.R), res(self.N)
        pairs = [int(r["ds.gt_velocity_consistency"]["findings"][0]["title"].split(" of ")[1].split()[0]) for r in (rk, rn)]
        self.assertLess(pairs[1], pairs[0])  # pairs ending in the frame without velocity are not compared
        for f in rk["sd.point_counts"]["findings"]:
            self.assertNotIn("cap", f["title"])  # synthetic lidar (~14k) / radar are below / not at the caps

    def test_derived_columns_are_float32(self):
        cols = frame_context(self.R, "seq_0001", 0).derived_columns("lidar")
        # stdlib path: array('f'); numpy path: float32 ndarray (sensors/vec.py)
        self.assertTrue(all((isinstance(c, array.array) and c.typecode == "f") or str(getattr(c, "dtype", "")) == "float32"
                            for c in cols.values()))


if __name__ == "__main__":
    unittest.main()
