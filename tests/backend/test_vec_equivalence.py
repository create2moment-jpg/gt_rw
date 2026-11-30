"""numpy vs stdlib paths of the sensor player (sensors/vec.py, sensors/npkernels.py): same results within float
tolerance, on synthetic sensor bundles (f32 and f16 lidar, with / without GT) plus injected NaNs.

Runs under any interpreter: without numpy (``py -3.13 -I -B``) the comparisons are skipped and the stdlib path is
exercised by the rest of the suite; with the .venv python both paths run here.
"""
import array
import math
import os
import struct
import unittest

import make_synthetic_run as msr
from gtdebug_backend.ext import player
from gtdebug_backend.sensors import vec
from gtdebug_backend.sensors.derived import (
    FRAME_CTX_CACHE,
    FrameContext,
    GroundModel,
    box_points,
    point_context,
    radar_doppler_fit,
    radar_mounts,
)
from gtdebug_backend.sensors.points import PointCloud
from gtdebug_backend.sensors.stats import box_stats
from gtdebug_backend.server import App
from helpers import tmpdir

SEQ = "seq_0001"
REL, ABS = 1e-5, 1e-4


def _runs():
    runs = os.path.join(tmpdir(), "runs_vec")
    if not os.path.isdir(runs):
        msr.generate(os.path.join(runs, "sens"), seed=11, n_seq=1, n_frames=12, images=False, quiet=True, sensors=True)
        msr.generate(os.path.join(runs, "sens_nogt"), seed=12, n_seq=1, n_frames=12, images=False, quiet=True,
                     sensors=True, no_gt=True, lidar_dtype="f16")
    return runs


def close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=REL, abs_tol=ABS)


def deep_close(tc: unittest.TestCase, a, b, path="$"):
    if isinstance(a, dict):
        tc.assertIsInstance(b, dict, path)
        tc.assertEqual(set(a), set(b), path)
        for k in a:
            deep_close(tc, a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        tc.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            deep_close(tc, x, y, f"{path}[{i}]")
    elif isinstance(a, set):
        tc.assertEqual(a, set(b), path)
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        tc.assertTrue(close(a, b), f"{path}: {a!r} != {b!r}")
    else:
        tc.assertEqual(a, b, path)


def columns_close(tc, a, b, name):
    tc.assertEqual(len(a), len(b), name)
    bad = [i for i in range(len(a)) if not close(a[i], b[i])]
    tc.assertFalse(bad, f"{name}: {len(bad)} of {len(a)} differ, first {bad[:3]}: "
                        f"{[(float(a[i]), float(b[i])) for i in bad[:3]]}")


@unittest.skipUnless(vec.available(), "numpy not installed (stdlib path only)")
class VecEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prev = vec.enabled()
        os.environ["GTWB_PLAYER_WARM"] = "0"
        cls.app = App(_runs(), os.path.join(tmpdir(), "sess_vec"), os.path.join(os.path.dirname(__file__), "..", "..",
                                                                                     "frontend"))

    @classmethod
    def tearDownClass(cls):
        vec.set_enabled(cls.prev)
        os.environ.pop("GTWB_PLAYER_WARM", None)

    def both(self, fn):
        """fn() under the stdlib path, then the numpy path (fresh contexts each time)."""
        out = []
        for on in (False, True):
            vec.set_enabled(on)
            FRAME_CTX_CACHE.clear()
            out.append(fn())
        return out

    def fc_pair(self, run_key, index, inject_nan=False):
        run = self.app.store.get(run_key)
        pair = []
        for on in (False, True):
            vec.set_enabled(on)
            fc = FrameContext(run, SEQ, index)
            if inject_nan:
                for sid, c in list(fc.clouds.items()):
                    fc.clouds[sid] = _with_nans(c, on)
            pair.append(fc)
        return pair

    # ---- frame context internals
    def check_frame(self, run_key, index, inject_nan=False):
        s, n = self.fc_pair(run_key, index, inject_nan)
        vec.set_enabled(False)
        for sid, c in s.clouds.items():
            nc = n.clouds[sid]
            self.assertFalse(vec.is_array(c.col("x")), "stdlib context must hold array columns")
            self.assertTrue(vec.is_array(nc.col("x")), "numpy context must hold ndarray columns")
            self.assertEqual(c.k, nc.k)
            for name in c.names:
                columns_close(self, c.cols[name], nc.cols[name], f"{run_key}/{index}/{sid}.{name}")
        gs, gn = s.ground, n.ground
        self.assertEqual(set(gs.cells), set(gn.cells))
        for k in gs.cells:
            self.assertTrue(close(gs.cells[k], gn.cells[k]), k)
        self.assertTrue(close(gs.default, gn.default))
        self.assertEqual(gs.source, gn.source)
        deep_close(self, s.ego, n.ego)
        for sid in s.clouds:
            for rect in ((-10, 30, -8, 8), (0, 0.5, 0, 0.5), (-100, 100, -50, 50)):
                vec.set_enabled(False)
                a = list(s.grid(sid).in_rect(*rect))
                vec.set_enabled(True)
                b = [int(i) for i in n.grid(sid).in_rect(*rect)]
                self.assertEqual(a, b, f"{sid} grid {rect}")
            vec.set_enabled(False)
            ms = s.members(sid)
            pbs = list(s.point_box(sid))
            ds = s.derived_columns(sid)
            vec.set_enabled(True)
            mn = n.members(sid)
            pbn = [int(x) for x in n.point_box(sid)]
            dn = n.derived_columns(sid)
            self.assertEqual(ms, mn, f"{sid} members")
            self.assertEqual(pbs, pbn, f"{sid} point_box")
            self.assertEqual(list(ds), list(dn), f"{sid} derived names / order")
            for name in ds:
                columns_close(self, ds[name], dn[name], f"{run_key}/{index}/{sid}.{name}")
            for kind in ("gt", "det"):
                for b in (s.gts if kind == "gt" else s.dets)[:6]:
                    vec.set_enabled(False)
                    a = box_stats(s, b, kind, with_indices=True)
                    vec.set_enabled(True)
                    deep_close(self, a, box_stats(n, b, kind, with_indices=True), f"box_stats {kind} {b['id']}")
            c = s.clouds[sid]
            for i in sorted({0, c.k // 3, c.k // 2, c.k - 1} | set(_box_point_sample(ms))):
                vec.set_enabled(False)
                a = point_context(s, sid, i)
                vec.set_enabled(True)
                deep_close(self, a, point_context(n, sid, i), f"point_context {sid} {i}")
        vec.set_enabled(False)
        a = s.static_boundary()
        vec.set_enabled(True)
        deep_close(self, a, n.static_boundary(), "static_boundary")

    def test_frames_with_gt(self):
        for index in (0, 3, 5):
            self.check_frame("sens", index)

    def test_frames_without_gt_f16_lidar(self):
        for index in (1, 4):
            self.check_frame("sens_nogt", index)

    def test_injected_nans(self):
        self.check_frame("sens", 2, inject_nan=True)

    def test_radar_doppler_fit(self):
        s, n = self.fc_pair("sens", 3)
        vec.set_enabled(False)
        a = radar_doppler_fit(s.clouds["radar"], radar_mounts(s.clouds["radar"].spec))
        vec.set_enabled(True)
        b = radar_doppler_fit(n.clouds["radar"], radar_mounts(n.clouds["radar"].spec))
        self.assertIsNotNone(a)
        deep_close(self, a, b, "radar_doppler_fit")

    def test_box_points_without_grid(self):
        s, n = self.fc_pair("sens", 4)
        for b in s.gts[:5]:
            vec.set_enabled(False)
            a = box_points(s.clouds["radar"], b, None)
            vec.set_enabled(True)
            self.assertEqual(a, box_points(n.clouds["radar"], b, None))

    def test_ground_heights_vectorised(self):
        vec.set_enabled(True)
        g = GroundModel({(0, 0): 0.1, (1, 0): 0.3, (0, 2): -0.2}, default=0.05, source="t")
        xs = [0.5, 4.5, 8.5, -3.0, 2.0, 100.0, float("nan"), 3.99, 4.0, -0.01]
        ys = [0.5, 1.0, 2.0, 0.0, 9.0, 0.0, 1.0, 7.99, 8.0, -0.01]
        hv = g.heights(vec.np.asarray(xs), vec.np.asarray(ys))
        for x, y, h in zip(xs, ys, hv.tolist(), strict=True):
            want = g.height(x, y) if not math.isnan(x) else g.default
            self.assertTrue(close(want, h), (x, y, want, h))

    # ---- routes
    def route(self, run, index, tail, q):
        return player.handle(self.app, "GET", ["runs", run, "frames", SEQ, str(index), *tail], q, None)

    def test_points_route_binary(self):
        for run, index in (("sens", 2), ("sens_nogt", 3)):
            for sensor in ("lidar", "radar"):
                for q in ({}, {"fields": "x,y,z,height_above_ground_m,gt_id"}, {"max": "500"}, {"derived": "0"}):
                    s, n = self.both(lambda q=q, sensor=sensor, run=run, index=index: self.route(run, index, ["points"],
                                                                                  {"sensor": sensor, **q}))
                    hs, cs = _parse_gtpc(s.body)
                    hn, cn = _parse_gtpc(n.body)
                    deep_close(self, hs, hn, f"{run}/{sensor} header {q}")
                    for j, name in enumerate(hs["columns"]):
                        columns_close(self, cs[j], cn[j], f"{run}/{sensor}.{name} {q}")

    def test_points_route_json(self):
        s, n = self.both(lambda: self.route("sens", 1, ["points"], {"sensor": "radar", "format": "json", "max": "400"}))
        deep_close(self, s, n, "points json")

    def test_stats_routes(self):
        qs = [(["stats", "hist"], {"sensor": "radar", "field": "radial_velocity_over_ground", "group": "box_class"}),
              (["stats", "hist"], {"sensor": "lidar", "field": "height_above_ground_m", "bins": "25"}),
              (["stats", "hist"], {"sensor": "radar", "field": "rcs", "group": "device_role", "where": "range_m::60",
                                   "scope": "seq", "max_frames": "3"}),
              (["stats", "hist"], {"sensor": "radar", "field": "rcs", "group": "synthetic_tag", "min": "-10",
                                   "max": "20"}),
              (["stats", "scatter"], {"sensor": "radar", "x": "azimuth_deg", "y": "radial_velocity",
                                      "group": "box_class", "curve": "static", "max_points": "300"}),
              (["stats", "scatter"], {"sensor": "lidar", "x": "range_m", "y": "intensity", "bins": "30",
                                      "where": "z:-1:3", "scope": "seq", "max_frames": "2"}),
              (["boxes"], {"kind": "gt"}), (["boxes"], {"kind": "det", "min_score": "0.2"}),
              (["summary"], {}), (["point"], {"sensor": "radar", "i": "7"}), (["point"], {"sensor": "lidar", "i": "11"}),
              (["box"], {"kind": "gt", "id": "0"})]
        for run in ("sens", "sens_nogt"):
            for tail, q in qs:
                if run == "sens_nogt" and tail == ["box"]:
                    continue
                s, n = self.both(lambda tail=tail, q=q, run=run: self.route(run, 3, tail, q))
                deep_close(self, s, n, f"{run} {'/'.join(tail)} {q}")


def _box_point_sample(members: dict) -> list[int]:
    out = []
    for idxs in members.values():
        out += list(idxs[:2])
    return out[:6]


def _with_nans(c: PointCloud, as_numpy: bool) -> PointCloud:
    """A copy of the cloud with NaNs in x, z, Doppler and device_role at fixed positions."""
    k = c.k
    hits = {"x": range(0, k, 97), "z": range(5, k, 53), "radial_velocity_over_ground": range(3, k, 41),
            "radial_velocity": range(7, k, 37), "device_role": range(11, k, 61), "delta_t": range(13, k, 29)}
    cols = {}
    for name in c.names:
        vals = [float(v) for v in c.cols[name]]
        for i in hits.get(name, ()):
            vals[i] = float("nan")
        cols[name] = vec.np.asarray(vals, dtype=vec.np.float32) if as_numpy else array.array("f", vals)
    return PointCloud(c.spec, c.names, cols, k, c.dtype, dict(c.extra))


def _parse_gtpc(body: bytes):
    import json

    hl = struct.unpack("<I", body[4:8])[0]
    h = json.loads(body[8:8 + hl])
    n, C = h["count"], len(h["columns"])
    vals = array.array("f")
    vals.frombytes(body[8 + hl:8 + hl + 4 * n * C])
    return h, [vals[j * n:(j + 1) * n] for j in range(C)]


if __name__ == "__main__":
    unittest.main()
