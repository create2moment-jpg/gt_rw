"""Sensor player: synthetic sensor data (schema 1.2), derived quantities, statistics, hints and the /api/x/player routes."""
import collections
import http.client
import json
import math
import os
import struct
import threading
import unittest

import make_synthetic_run as msr
from gtdebug_backend.sensors import hints as H
from gtdebug_backend.sensors.derived import (
    frame_context,
    point_context,
    radar_doppler_fit,
    radar_mounts,
    static_doppler,
)
from gtdebug_backend.sensors.points import sensor_problems
from gtdebug_backend.sensors.stats import binned2d, box_context, box_stats, histogram, parse_where
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import Store
from helpers import WS, fixture_run, fixture_runs, needs_knowledge, tmpdir

SEQ = "seq_0001"
_runs: dict = {}


SENS_ARGS = dict(seed=11, n_seq=1, n_frames=12, images=False, quiet=True, sensors=True)
SENS_NOGT_ARGS = dict(seed=12, n_seq=1, n_frames=12, images=False, quiet=True, sensors=True, no_gt=True,
                      lidar_dtype="f16")


def sensor_runs():
    """runs/sens, runs/sens_nogt (f16 lidar); shared fixture cache (READ-ONLY)."""
    if not _runs:
        _runs.update({"runs_dir": fixture_runs({"sens": SENS_ARGS, "sens_nogt": SENS_NOGT_ARGS})})
    return _runs


def tags_of(cloud):
    return [int(t) for t in cloud.extra["synthetic_tag"]]


class SyntheticSensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = Store(sensor_runs()["runs_dir"])
        cls.R, cls.nogt = st.get("sens"), st.get("sens_nogt")

    def test_manifest_schema_12(self):
        m = self.R.manifest
        self.assertEqual(m["schema_version"], "1.2.0")
        kinds = {s["id"]: s["kind"] for s in m["model"]["sensors"]}
        self.assertEqual(kinds["radar"], "radar")
        self.assertEqual(kinds["lidar"], "lidar")
        self.assertEqual(sum(1 for k in kinds.values() if k == "camera"), 5)
        radar = next(s for s in m["model"]["sensors"] if s["id"] == "radar")
        self.assertEqual([f["name"] for f in radar["fields"]],
                         ["x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model",
                          "radial_velocity", "signal_to_noise_ratio"])
        self.assertEqual(len(radar["devices"]), 5)
        self.assertEqual(sensor_problems(m["model"]), [])

    def test_tensors_and_dtypes(self):
        ix = self.R.idx(SEQ, 4)["tensors"]
        self.assertEqual(ix["s0.radar.points"]["shape"][1], 10)
        self.assertEqual(ix["s0.lidar.points"]["shape"][1], 5)
        self.assertGreater(ix["s0.lidar.points"]["shape"][0], 5000)
        self.assertEqual(self.nogt.idx(SEQ, 4)["tensors"]["s0.lidar.points"]["dtype"], "f16")

    def test_no_gt_run(self):
        for i in self.nogt.seq_frames[SEQ]:
            self.assertEqual(self.nogt.frame(SEQ, i)["gt"], [])
        fc = frame_context(self.nogt, SEQ, 3)
        self.assertFalse(fc.has_gt)
        self.assertEqual(sorted(fc.clouds), ["lidar", "radar"])

    def test_default_generator_has_no_sensor_tensors(self):
        d = fixture_run("plain", seed=3, n_seq=1, n_frames=12, images=False, quiet=True)
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
        self.assertEqual(m["schema_version"], "1.1.0")
        self.assertNotIn("sensors", m["model"])
        with open(os.path.join(d, "tensors", SEQ, "000003.idx.json"), encoding="utf-8") as f:
            self.assertFalse(any(k.startswith("s0.") for k in json.load(f)["tensors"]))

    def test_phenomena_present(self):
        seen = collections.Counter()
        for i in self.R.seq_frames[SEQ]:
            fc = frame_context(self.R, SEQ, i)
            for c in fc.clouds.values():
                seen.update(tags_of(c))
        for code in (1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14):
            self.assertGreater(seen[code], 0, msr.POINT_TAGS[str(code)])

    def test_static_world_doppler(self):
        fc = frame_context(self.R, SEQ, 5)
        c = fc.clouds["radar"]
        d = fc.derived_columns("radar")
        og, raw = c.col("radial_velocity_over_ground"), c.col("radial_velocity")
        n = 0
        for i, t in enumerate(tags_of(c)):
            if t in (2, 11, 12):   # rail, wall, pole: static
                self.assertLess(abs(og[i]), 0.5)
                self.assertAlmostEqual(raw[i], d["static_doppler_expected_mps"][i], delta=0.4)
                n += 1
            self.assertLess(abs(d["ego_comp_residual_mps"][i]), 0.05)   # synthetic compensation is exact
        self.assertGreater(n, 10)

    def test_radar_doppler_fit_recovers_ego_speed(self):
        fc = frame_context(self.R, SEQ, 5)
        fit = radar_doppler_fit(fc.clouds["radar"], radar_mounts(fc.clouds["radar"].spec))
        self.assertAlmostEqual(fit["vx"], fc.ego["vx"], delta=0.3)
        self.assertAlmostEqual(fit["vy"], 0.0, delta=0.5)

    def test_static_curve_formula(self):
        ego = {"vx": 10.0, "vy": 0.0, "yaw_rate": 0.0}
        m = {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}
        self.assertAlmostEqual(static_doppler(50.0, 0.0, ego, m), -10.0)
        self.assertAlmostEqual(static_doppler(0.0, 50.0, ego, m), 0.0, places=6)
        self.assertAlmostEqual(static_doppler(-50.0, 0.0, ego, m), 10.0)

    def test_box_doppler_consistency_and_gate(self):
        fc = frame_context(self.R, SEQ, 6)
        cons, smear = [], 0
        for g in fc.gts:
            st = box_stats(fc, g)
            r = st["sensors"]["radar"]
            if r["points"] >= 4 and st["speed_mps"] > 3:
                cons.append(r["doppler"]["consistent_frac"])
                smear += r["points"] > r["points_raw_gate"]
        self.assertTrue(cons)
        self.assertGreater(sorted(cons)[len(cons) // 2], 0.6)
        self.assertGreater(smear, 0)   # motion-compensated gate recovers trail points

    def test_static_boundary_is_the_guard_rail(self):
        found = [frame_context(self.R, SEQ, i).static_boundary()["right"] for i in self.R.seq_frames[SEQ]]
        ys = [b["abs_y_m"] for b in found if b]
        self.assertGreater(len(ys), len(found) // 2)
        self.assertAlmostEqual(sorted(ys)[len(ys) // 2], 18.0, delta=1.5)

    def test_lidar_expected_points(self):
        fc = frame_context(self.R, SEQ, 6)
        ratios = []
        for g in fc.gts:
            st = box_stats(fc, g)
            li = st["sensors"]["lidar"]
            if li["expected_upper_bound"] and li["expected_upper_bound"] > 20:
                ratios.append(li["observed_ratio"])
        self.assertTrue(ratios)
        self.assertGreater(sorted(ratios)[len(ratios) // 2], 0.3)


class HintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = H.load(WS)
        cls.kb = cls.res["kb"]
        cls.R = Store(sensor_runs()["runs_dir"]).get("sens")

    @needs_knowledge
    def test_kb_valid_and_cited(self):
        self.assertEqual(self.res["problems"], [])
        self.assertGreaterEqual(len(self.kb["entries"]), 60)
        for e in self.kb["entries"]:
            path = e["source"].split("#")[0]
            self.assertTrue(os.path.isfile(os.path.join(WS, *path.split("/"))), f"{e['id']}: {path}")
        scopes = collections.Counter((e["sensor"], e["scope"]) for e in self.kb["entries"])
        self.assertGreater(scopes[("radar", "point")], 15)
        self.assertGreater(scopes[("lidar", "point")], 8)
        self.assertGreater(scopes[("radar", "box")] + scopes[("lidar", "box")], 10)

    def test_operators(self):
        ctx = {"a": 5.0, "b": None, "s": "car", "t": True, "radial_velocity_over_ground": -3.0}
        T = lambda op, v=None, f="a": H.cond_true({"f": f, "op": op, "v": v}, ctx)  # noqa: E731
        self.assertTrue(T(">", 4))
        self.assertFalse(T("<", 4))
        self.assertTrue(T("between", [5, 6]))
        self.assertTrue(T("outside", [6, 7]))
        self.assertTrue(T("abs>", 2, "v_r_og"))   # alias resolution
        self.assertTrue(T("missing", None, "b"))
        self.assertFalse(T(">", 0, "b"))           # missing field -> false
        self.assertTrue(T("in", ["car", "truck"], "s"))
        self.assertTrue(T("true", None, "t"))
        self.assertTrue(T("exists", None, "s"))
        self.assertTrue(H.matches({"when": [{"f": "a", "op": ">", "v": 1}],
                                   "any": [[{"f": "b", "op": "exists"}], [{"f": "t", "op": "true"}]]}, ctx))

    def test_validation_catches_errors(self):
        bad = {"entries": [{"id": "X", "sensor": "radar", "scope": "point", "title": "t", "hint": "h",
                            "physics": "p", "distinguish": "d", "source": "web",
                            "when": [{"f": "a", "op": "~"}]},
                           {"id": "X", "sensor": "sonar", "scope": "frame"}]}
        p = H.validate(bad)
        self.assertTrue(any("source" in x for x in p))
        self.assertTrue(any("bad condition" in x for x in p))
        self.assertTrue(any("duplicate" in x for x in p))

    def _rate(self, sid, tag, hint_id, frames=(3, 6, 9)):
        hit = tot = 0
        for i in frames:
            fc = frame_context(self.R, SEQ, i)
            c = fc.clouds[sid]
            for k, t in enumerate(tags_of(c)):
                if t != tag:
                    continue
                tot += 1
                ids = [h["id"] for h in H.evaluate(self.kb, point_context(fc, sid, k), "point", c.kind)]
                hit += hint_id in ids
        return hit, tot

    @needs_knowledge
    def test_mirror_ghosts_flagged(self):
        hit, tot = self._rate("radar", 3, "R-P-GHOST-MIRROR")
        self.assertGreater(tot, 5)
        self.assertGreater(hit / tot, 0.6)

    def test_guard_rail_not_flagged_as_ghost(self):
        hit, tot = self._rate("radar", 2, "R-P-GHOST-MIRROR")
        self.assertGreater(tot, 5)
        self.assertEqual(hit, 0)

    @needs_knowledge
    def test_bloom_halo_flagged(self):
        hit, tot = self._rate("lidar", 9, "L-P-BLOOM-HALO")
        self.assertGreater(tot, 5)
        self.assertGreater(hit / tot, 0.5)

    @needs_knowledge
    def test_gantry_flagged(self):
        hit, tot = self._rate("radar", 5, "R-P-Z-HIGH", frames=tuple(range(12)))
        self.assertGreater(tot, 3)
        self.assertGreater(hit / tot, 0.3)

    @needs_knowledge
    def test_box_hints(self):
        fc = frame_context(self.R, SEQ, 6)
        ids = collections.Counter()
        for g in fc.gts:
            for h_ in H.evaluate(self.kb, box_context(box_stats(fc, g)), "box", None):
                ids[h_["id"]] += 1
                self.assertEqual(h_["label"], H.LABEL)
        self.assertGreater(ids["R-B-DOPPLER-CONSISTENT"], 0)

    @needs_knowledge
    def test_radar_no_lidar_name_and_old_alias(self):
        """#22: ``radar_only`` is renamed ``radar_no_lidar`` (radar hits, zero lidar hits); the old key is an alias."""
        fc = frame_context(self.R, SEQ, 6)
        for g in fc.gts:
            st = box_stats(fc, g)
            self.assertIn("radar_no_lidar", st)
            self.assertEqual(st["radar_only"], st["radar_no_lidar"])
            ctx = box_context(st)
            self.assertEqual(ctx["radar_no_lidar"], ctx["radar_only"])
        import json
        import os

        from helpers import WS
        with open(os.path.join(WS, "knowledge", "sensor_hints.json"), encoding="utf-8") as fh:
            raw = fh.read()
        self.assertIn('"f": "radar_no_lidar"', raw)
        self.assertNotIn('"f": "radar_only"', raw)
        json.loads(raw)


class StatsTests(unittest.TestCase):
    def test_histogram(self):
        r = histogram([0.0, 0.5, 1.0, float("nan"), 2.0, -1.0], 2, 0.0, 1.0, ["a", "b", "a", "a", "b", "b"])
        self.assertEqual(r["counts"], [1, 2])
        self.assertEqual((r["nan"], r["below"], r["above"]), (1, 1, 1))
        self.assertEqual(r["groups"], {"a": [1, 1], "b": [0, 1]})

    def test_binned2d(self):
        r = binned2d([0, 1, 1, 2], [0, 0, 1, 2], 2, 2, (0, 2), (0, 2), max_points=2)
        self.assertEqual(sum(r["counts"]), 4)
        self.assertEqual(r["counts"], [1, 1, 0, 2])
        self.assertEqual(len(r["points"]), 2)

    def test_where(self):
        self.assertEqual(parse_where("rcs:0:30;range_m::50"), [("rcs", 0.0, 30.0), ("range_m", -math.inf, 50.0)])
        with self.assertRaises(Exception):
            parse_where("rcs:0")


class PlayerApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runs = sensor_runs()["runs_dir"]
        root = tmpdir()
        cls.app = App(runs, os.path.join(root, "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        c.request("GET", "/api/x/player" + path)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, r.getheader("Content-Type"), data

    def get(self, path, status=200):
        st, _, data = self.req(path)
        self.assertEqual(st, status, data[:300])
        return json.loads(data)

    def test_extension_listed(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", "/api/x")
        ext = {e["name"]: e for e in json.loads(c.getresponse().read())["extensions"]}
        c.close()
        self.assertTrue(ext["player"]["loaded"], ext["player"])

    @needs_knowledge
    def test_index_fields_hints(self):
        self.assertIn("routes", self.get(""))
        self.assertIn("derived", self.get("/fields"))
        h = self.get("/hints?sensor=lidar&scope=point")
        self.assertTrue(h["entries"])
        self.assertTrue(all(e["sensor"] in ("lidar", "any") and e["scope"] == "point" for e in h["entries"]))

    def test_sensors(self):
        s = self.get("/runs/sens/sensors")
        self.assertTrue(s["has_gt"])
        self.assertEqual(s["schema_version"], "1.2.0")
        radar = next(x for x in s["sensors"] if x["id"] == "radar")
        self.assertEqual(radar["first_frame"]["dtype"], "f32")
        self.assertFalse(self.get("/runs/sens_nogt/sensors")["has_gt"])

    def test_points_binary_and_json(self):
        st, ctype, data = self.req("/runs/sens/frames/seq_0001/4/points?sensor=radar&format=bin")
        self.assertEqual(st, 200)
        self.assertEqual(ctype, "application/octet-stream")
        self.assertEqual(data[:4], b"GTPC")
        hl = struct.unpack("<I", data[4:8])[0]
        self.assertEqual((8 + hl) % 4, 0)
        hdr = json.loads(data[8:8 + hl])
        n, C = hdr["count"], len(hdr["columns"])
        self.assertEqual(len(data) - 8 - hl, 4 * n * C)
        self.assertIn("ego_comp_residual_mps", hdr["columns"])
        self.assertIn("synthetic_tag", hdr["columns"])
        j = self.get("/runs/sens/frames/seq_0001/4/points?sensor=radar&format=json&derived=0")
        self.assertEqual(j["count"], n)
        xi = j["columns"].index("x")
        first_x = struct.unpack("<f", data[8 + hl + 4 * n * hdr["columns"].index("x"):][:4])[0]
        self.assertAlmostEqual(j["rows"][0][xi], first_x, places=4)
        sub = self.get("/runs/sens/frames/seq_0001/4/points?sensor=lidar&format=json&max=500&fields=x,y,intensity")
        self.assertLessEqual(sub["count"], 500)
        self.assertEqual(sub["columns"], ["x", "y", "intensity"])
        self.get("/runs/sens/frames/seq_0001/4/points?sensor=lidar&format=json", 400)   # too many rows for JSON
        self.get("/runs/sens/frames/seq_0001/4/points?sensor=nope", 404)

    def test_point_and_box(self):
        p = self.get("/runs/sens/frames/seq_0001/4/point?sensor=radar&i=0")
        self.assertEqual(p["raw"][0]["name"], "x")
        self.assertIn("hints", p)
        self.assertEqual(p["los_origin"], "sensor mount")
        self.get("/runs/sens/frames/seq_0001/4/point?sensor=radar&i=999999", 400)
        b = self.get("/runs/sens/frames/seq_0001/4/box?kind=gt&id=0")
        self.assertIn("radar", b["stats"]["sensors"])
        self.assertIn("indices", b["stats"]["sensors"]["radar"])
        rows = self.get("/runs/sens/frames/seq_0001/4/boxes?kind=gt")["rows"]
        self.assertTrue(rows and "doppler_consistent_frac" in rows[0])
        self.get("/runs/sens/frames/seq_0001/4/box?kind=gt&id=9999", 404)

    def test_stats_routes(self):
        h = self.get("/runs/sens/frames/seq_0001/4/stats/hist?sensor=radar&field=rcs&bins=20&group=box_class")
        self.assertEqual(sum(h["counts"]) + h["nan"] + h["below"] + h["above"], h["n"])
        self.assertIn("outside GT", h["groups"])
        s = self.get("/runs/sens/frames/seq_0001/4/stats/scatter?sensor=radar&x=azimuth_deg&y=radial_velocity"
                     "&group=device_role&curve=static")
        self.assertEqual(len(s["curves"]), 5)
        self.assertEqual(s["point_columns"], ["x", "y", "group", "i", "frame"])
        w = self.get("/runs/sens/frames/seq_0001/4/stats/hist?sensor=radar&field=abs_vr_og&where=abs_vr_og:1:")
        self.assertGreaterEqual(w["summary"]["min"], 1.0)
        q = self.get("/runs/sens/frames/seq_0001/4/stats/hist?sensor=radar&field=rcs&scope=seq&max_frames=4")
        self.assertEqual(q["frames"], 4)
        self.get("/runs/sens/frames/seq_0001/4/stats/hist?sensor=radar&field=nope", 400)

    def test_no_gt_routes(self):
        rows = self.get("/runs/sens_nogt/frames/seq_0001/2/boxes?kind=det&min_score=0.3")["rows"]
        self.assertTrue(all(r["kind"] == "det" for r in rows))
        self.assertEqual(self.get("/runs/sens_nogt/frames/seq_0001/2/boxes?kind=gt")["rows"], [])
        h = self.get("/runs/sens_nogt/frames/seq_0001/2/stats/hist?sensor=lidar&field=intensity&group=box_class")
        self.assertEqual(list(h["groups"]), ["no GT"])
        p = self.get("/runs/sens_nogt/frames/seq_0001/2/point?sensor=lidar&i=3")
        self.assertFalse(p["has_gt"])


if __name__ == "__main__":
    unittest.main()
