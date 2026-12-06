"""Feature-map explorer (ext/featuremaps.py + featuremaps.py): catalog, per-frame statistics against direct
computation, in-GT contrast on a crafted BEV map and on the synthetic lidar maps, sequence statistics with cache,
absence handling and HTTP errors."""
import http.client
import json
import os
import threading
import unittest
from collections import Counter
from unittest import mock

from gtdebug_backend import featuremaps as F
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import BadRequest, NotFound, Store
from helpers import WS, BundleBuilder, det, gt, tmpdir

SEQ = "seq_0001"
# crafted BEV map: 6 x 2 cells over the BEV range x [-96, 192], y [-48, 48] (no fm_cell_m): cell 48 m x 48 m
CRAFT = [200, 10, 0, 10, 0, 10, 255, 10, 250, 10, 10, 10]
CRAFT_FM = [{"id": "bev_t", "sensor": "lidar", "kind": "bev", "stride": 4},
            {"id": "radar_bev_s8", "sensor": "radar", "kind": "bev", "stride": 8}]


def _craft(runs: str) -> None:
    b = BundleBuilder(runs, "crafted_fm")
    b.model_extra = {"feature_maps": CRAFT_FM}
    box = gt(0, 0, -72.0, -24.0)     # centre of cell (0, 0); 4 x 2 m: only that cell centre is inside
    ignored = gt(1, 0, 24.0, 24.0, ignore=True)   # ignore: not part of the mask
    b.add_frame("s1", 0, [box, ignored], [det(0, 0, 0, 0.9, -72.0, -24.0)], tensors=[("fm.bev_t", "u8", [6, 2], CRAFT)])
    b.add_frame("s1", 1, [], [], tensors=[("q.layer.dummy", "u8", [1], [0])])
    b.write()


# crafted BEV map with fm_cell_m = 10 that does NOT span the BEV range: 4 x 3 cells anchored at (x_min, y_min) = (-96, -48),
# cell centres x = -91 + 10 i, y = -43 + 10 j. The GT box sits on cell (1, 2); with the spanning grid (cell 72 x 32 m) the
# box would hit cell (0, 0) whose centre is outside it, so a wrongly ignored fm_cell_m shows as contrast None.
CELL = [10] * 12
CELL[1 * 3 + 2] = 200
CELL_FM = [{"id": "bev_cell", "sensor": "lidar", "kind": "bev", "stride": 4, "fm_cell_m": 10.0}]
# parity fixture shared with tests/frontend/test_featuremaps.js (same numbers on both sides): non-square, asymmetric 3 x 5
PARITY = [0, 10, 20, 30, 255, 5, 5, 250, 251, 100, 0, 0, 7, 200, 64]
PARITY_STATS = {"n": 15, "mean": 79.8, "p50": 20, "p95": 255, "max": 255, "zero_frac": 0.2, "sat_frac": 0.2,
                "hist16": [7, 2, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 3]}
PARITY_CELLS = {"span": {"origin": (-48.0, -38.4), "last": (144.0, 38.4)}, "cell10": {"last": (-71.0, -3.0)}}


def _cell(runs: str) -> None:
    b = BundleBuilder(runs, "crafted_cell")
    b.model_extra = {"feature_maps": CELL_FM}
    b.add_frame("s1", 0, [gt(0, 0, -81.0, -23.0)], [], tensors=[("fm.bev_cell", "u8", [4, 3], CELL)])
    b.write()


def _bad(runs: str) -> None:
    b = BundleBuilder(runs, "crafted_bad")
    b.model_extra = {"feature_maps": [{"id": "m_ok", "sensor": "cam_a", "kind": "camera", "stride": 16},
                                      {"id": "m_f16", "sensor": "cam_a", "kind": "camera", "stride": 16},
                                      {"id": "m_rank", "sensor": "cam_a", "kind": "camera", "stride": 16}]}
    for i in (0, 1):
        b.add_frame("s1", i, [], [], tensors=[("fm.m_ok", "u8", [2, 2], [1, 2, 3, 4]), ("fm.m_f16", "f16", [2, 2], [0.5] * 4),
                                              ("fm.m_rank", "u8", [1, 2, 2], [9, 9, 9, 9])])
    b.write()


def _plain(runs: str) -> None:
    b = BundleBuilder(runs, "crafted")
    b.add_frame("s1", 0, [gt(0, 0, 10.0, 0.0)], [det(0, 0, 0, 0.9, 10.2, 0.0)])
    b.write()


def _extra(runs: str) -> None:
    _craft(runs)
    _cell(runs)
    _bad(runs)
    _plain(runs)


_state: dict = {}


def runs_dir() -> str:
    if not _state:
        from helpers import SYNTH_A, fixture_runs
        _state["dir"] = fixture_runs({"synth_a": SYNTH_A}, extra=_extra, tag="featuremaps2")
    return _state["dir"]


def stats_of(run, seq, index, meta):
    """map_stats that must exist (narrows the Optional result)."""
    st = F.map_stats(run, seq, index, meta)
    assert st is not None, (seq, index, meta)
    return st


def direct(vals):
    """Reference statistics computed with sorted lists (not the histogram path of the module)."""
    n, s = len(vals), sorted(vals)
    return {"mean": sum(vals) / n, "p50": s[max(1, -(-n // 2)) - 1], "p95": s[max(1, -(-95 * n // 100)) - 1], "max": s[-1],
            "zero_frac": sum(v == 0 for v in vals) / n, "sat_frac": sum(v >= 250 for v in vals) / n}


class FeatureMapLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = Store(runs_dir())
        cls.a = cls.store.get("synth_a")

    def test_catalog_synthetic(self):
        c = F.catalog(self.a)
        self.assertTrue(c["available"])
        by = {m["id"]: m for m in c["maps"]}
        self.assertEqual(by["lidar_s32"]["shape"], [72, 24])
        self.assertEqual(by["lidar_s4"]["shape"], [144, 48])
        self.assertEqual(by["lidar_s32"]["cell_m"], 4.0)
        self.assertEqual(by["tv_front_s16"]["shape"], [17, 30])
        self.assertEqual(by["tv_front_s16"]["kind"], "camera")
        self.assertEqual(by["tv_front_s16"]["stride"], 16)
        self.assertTrue(all(m["frames_with_map"] == m["frames_total"] == 24 and m["tensor"] == "fm." + m["id"] for m in c["maps"]))

    def test_catalog_missing_tensor_and_absent_run(self):
        c = F.catalog(self.store.get("crafted_fm"))
        by = {m["id"]: m for m in c["maps"]}
        self.assertTrue(c["available"])
        self.assertEqual(by["bev_t"]["shape"], [6, 2])
        self.assertEqual((by["bev_t"]["frames_with_map"], by["bev_t"]["frames_total"]), (1, 2))
        self.assertIsNone(by["radar_bev_s8"]["shape"])              # listed in the manifest, no tensor
        self.assertEqual(by["radar_bev_s8"]["frames_with_map"], 0)
        none = F.catalog(self.store.get("crafted"))
        self.assertFalse(none["available"])
        self.assertIn("fm.*", none["reason"])
        self.assertTrue(none["maps"] and all(m["shape"] is None for m in none["maps"]))

    def test_hist_and_percentiles(self):
        h = F.hist256([0, 0, 5, 255])
        self.assertEqual((h[0], h[5], h[255], sum(h)), (2, 1, 1, 4))
        s = F.summarize(h)
        self.assertEqual((s["p50"], s["p95"], s["max"], s["zero_frac"], s["sat_frac"]), (0, 255, 255, 0.5, 0.25))
        self.assertEqual(s["hist16"][0], 3)
        self.assertEqual(s["hist16"][15], 1)
        self.assertIsNone(F.summarize([0] * 256)["mean"])

    def test_frame_stats_match_direct_computation(self):
        metas = F.select_maps(self.a, None, SEQ, [7])
        out = F.frame_stats(self.a, SEQ, 7, metas)
        self.assertEqual(len(out["maps"]), len(metas))
        for m in out["maps"]:
            t = self.a.tensor(SEQ, 7, "fm." + m["id"])
            assert t is not None
            self.assertEqual(m["shape"], t.shape)
            self.assertEqual(sum(m["hist16"]), t.shape[0] * t.shape[1])
            ref = direct(list(t.data))
            self.assertAlmostEqual(m["mean"], ref["mean"], places=3)
            for k in ("p50", "p95", "max"):
                self.assertEqual(m[k], ref[k], (m["id"], k))
            self.assertAlmostEqual(m["zero_frac"], ref["zero_frac"], places=4)
            self.assertAlmostEqual(m["sat_frac"], ref["sat_frac"], places=4)
            if m["kind"] == "camera":
                self.assertIsNone(m["contrast"])

    def test_crafted_contrast_and_masks(self):
        r = self.store.get("crafted_fm")
        st = stats_of(r, "s1", 0, {"id": "bev_t", "kind": "bev"})
        ref = direct(CRAFT)
        self.assertAlmostEqual(st["mean"], ref["mean"], places=3)
        self.assertEqual((st["p50"], st["p95"], st["max"]), (ref["p50"], ref["p95"], ref["max"]))
        self.assertEqual((st["zero_frac"], st["sat_frac"]), (round(2 / 12, 4), round(2 / 12, 4)))
        self.assertEqual(st["n_gt_cells"], 1)                       # the ignored GT adds nothing
        self.assertEqual(st["in_gt_mean"], 200.0)
        self.assertAlmostEqual(st["bg_mean"], (sum(CRAFT) - 200) / 11, places=3)
        self.assertAlmostEqual(st["contrast"], 200.0 / ((sum(CRAFT) - 200) / 11), places=3)
        self.assertIsNone(F.map_stats(r, "s1", 1, {"id": "bev_t", "kind": "bev"}))   # frame without the tensor

    def test_synthetic_lidar_contrast_on_gt_frames(self):
        n = 0
        for i in self.a.seq_frames[SEQ]:
            if not any(not g["ignore"] for g in self.a.frame(SEQ, i)["gt"]):
                continue
            n += 1
            for mid in ("lidar_s4", "lidar_s32"):
                st = stats_of(self.a, SEQ, i, {"id": mid, "kind": "bev", "fm_cell_m": 2.0 if mid == "lidar_s4" else 4.0})
                if st["n_gt_cells"]:
                    self.assertGreater(st["contrast"], 1.5, (i, mid))
        self.assertGreater(n, 5)

    def test_sequence_stats_and_cache(self):
        metas = F.select_maps(self.a, "lidar_s32,tv_front_s16", SEQ, [0])
        s1 = F.sequence_stats(self.a, SEQ, metas, 8)
        self.assertFalse(s1["cached"])
        self.assertTrue(s1["sampled"])
        self.assertEqual(len(s1["rows"]), 8)
        self.assertEqual((s1["rows"][0]["index"], s1["rows"][-1]["index"]), (0, 23))
        self.assertEqual(s1["maps"], ["lidar_s32", "tv_front_s16"])
        row = s1["rows"][3]
        one = F.frame_stats(self.a, SEQ, row["index"], metas)["maps"][0]
        self.assertEqual(row["per_map"]["lidar_s32"], {k: one[k] for k in ("mean", "p95", "zero_frac", "contrast")})
        s2 = F.sequence_stats(self.a, SEQ, metas, 8)
        self.assertTrue(s2["cached"])
        self.assertEqual(s2["rows"], s1["rows"])
        full = F.sequence_stats(self.a, SEQ, metas, 200)
        self.assertFalse(full["sampled"])
        self.assertEqual(len(full["rows"]), 24)
        with self.assertRaises(BadRequest):
            F.sequence_stats(self.a, SEQ, metas, 0)
        with self.assertRaises(NotFound):
            F.sequence_stats(self.a, "nope", metas, 5)

    def test_evenly(self):
        self.assertEqual(F.evenly(list(range(10)), 4), [0, 3, 6, 9])
        self.assertEqual(F.evenly(list(range(3)), 10), [0, 1, 2])
        self.assertEqual(F.evenly(list(range(5)), 1), [0])

    def test_unknown_map(self):
        with self.assertRaises(BadRequest):
            F.select_maps(self.a, "lidar_s32,nope", SEQ, [0])
        self.assertEqual(Counter(m["id"] for m in F.select_maps(self.a, "lidar_s32", SEQ, [0])), {"lidar_s32": 1})
        dup = F.select_maps(self.a, "lidar_s32, lidar_s32,tv_front_s16,lidar_s32", SEQ, [0])
        self.assertEqual([m["id"] for m in dup], ["lidar_s32", "tv_front_s16"])
        self.assertEqual(F.select_maps(self.a, "lidar_s32", SEQ, [0])[0]["fm_cell_m"], 4.0)   # manifest fields, incl. cell size

    def test_select_maps_does_not_scan_the_run(self):
        """Ids are validated against the manifest and the requested frames only (no run-wide presence scan)."""
        r = self.store.get("synth_a")
        with mock.patch.object(r, "idx", wraps=r.idx) as spy:
            F.select_maps(r, "lidar_s32", SEQ, [3])
            F.select_maps(r, None, SEQ, [3])
        self.assertEqual({c.args for c in spy.call_args_list}, {(SEQ, 3)})
        self.assertEqual([m["id"] for m in F.select_maps(self.store.get("crafted_fm"), None, "s1", [0, 1])], ["bev_t", ])

    def test_cell_size_reaches_the_mask_through_select_maps(self):
        """F1: the manifest fm_cell_m (not the catalog cell_m spelling) decides the grid used for the GT mask."""
        r = self.store.get("crafted_cell")
        metas = F.select_maps(r, "bev_cell", "s1", [0])
        st = F.frame_stats(r, "s1", 0, metas)["maps"][0]
        self.assertEqual((st["n_gt_cells"], st["in_gt_mean"], st["bg_mean"], st["contrast"]), (1, 200.0, 10.0, 20.0))
        cat = F.catalog(r)["maps"][0]
        self.assertEqual(cat["cell_m"], 10.0)
        # the catalog spelling is understood as well
        st2 = stats_of(r, "s1", 0, {"id": "bev_cell", "kind": "bev", "cell_m": 10.0})
        self.assertEqual(st2["contrast"], 20.0)
        spanning = stats_of(r, "s1", 0, {"id": "bev_cell", "kind": "bev"})
        self.assertIsNone(spanning["contrast"])                       # the spanning grid misses the box entirely

    def test_non_u8_or_wrong_rank_is_a_per_map_error(self):
        r = self.store.get("crafted_bad")
        metas = F.select_maps(r, None, "s1", [0])
        self.assertEqual([m["id"] for m in metas], ["m_ok", "m_f16", "m_rank"])
        fs = {m["id"]: m for m in F.frame_stats(r, "s1", 0, metas)["maps"]}
        self.assertEqual(fs["m_ok"]["mean"], 2.5)
        self.assertIn("f16", fs["m_f16"]["error"])
        self.assertIn("[1, 2, 2]", fs["m_rank"]["error"])
        self.assertNotIn("mean", fs["m_rank"])
        seq = F.sequence_stats(r, "s1", metas, 10)                    # one bad frame / map does not fail the sequence
        self.assertEqual(len(seq["rows"]), 2)
        self.assertEqual(seq["rows"][0]["per_map"]["m_ok"]["mean"], 2.5)
        self.assertIn("error", seq["rows"][0]["per_map"]["m_f16"])

    def test_empty_maps_sequence(self):
        r = self.store.get("crafted")
        metas = F.select_maps(r, None, "s1", [0])
        self.assertEqual(metas, [])
        out = F.sequence_stats(r, "s1", metas, 10)
        self.assertEqual((out["rows"], out["maps"]), ([], []))
        self.assertIn("fm.*", out["reason"])

    def test_cache_cleared_by_refresh_frames(self):
        """The sequence / presence caches live in run.derived_cache: a grown run starts fresh."""
        r = self.store.get("synth_a")
        metas = F.select_maps(r, "lidar_s32", SEQ, [0])
        F.sequence_stats(r, SEQ, metas, 5)
        self.assertTrue(F.sequence_stats(r, SEQ, metas, 5)["cached"])
        F.catalog(r)
        self.assertIn(("featuremaps", "presence"), r.derived_cache)
        r.derived_cache.clear()                                       # what refresh_frames() does when frames appear
        self.assertFalse(F.sequence_stats(r, SEQ, metas, 5)["cached"])

    def test_parity_fixture_with_the_js_tests(self):
        """Same numbers as tests/frontend/test_featuremaps.js (non-square, asymmetric 3 x 5 map)."""
        s = F.summarize(F.hist256(PARITY))
        self.assertEqual(s, PARITY_STATS)
        r = self.store.get("crafted_fm")
        c = PARITY_CELLS
        for key, (i, j), meta, want in (("origin", (0, 0), {}, c["span"]["origin"]), ("last", (2, 4), {}, c["span"]["last"]),
                                         ("last", (2, 4), {"fm_cell_m": 10}, c["cell10"]["last"])):
            got = F.bev_cell_center(r, meta, [3, 5], i, j)
            assert got is not None
            self.assertAlmostEqual(got[0], want[0], places=6, msg=key)
            self.assertAlmostEqual(got[1], want[1], places=6, msg=key)


class FeatureMapRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = App(runs_dir(), os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, status=200):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        self.assertEqual(r.status, status, data[:300])
        return json.loads(data)

    def test_routes(self):
        self.assertTrue({e["name"]: e for e in self.get("/api/x")["extensions"]}["featuremaps"]["loaded"])
        idx = self.get("/api/x/featuremaps/")
        self.assertEqual(idx["name"], "featuremaps")
        self.assertEqual(len(idx["routes"]), 4)
        cat = self.get("/api/x/featuremaps/runs/synth_a/catalog")
        self.assertTrue(cat["available"] and {m["id"] for m in cat["maps"]} >= {"lidar_s4", "lidar_s32", "tv_front_s16"})
        st = self.get(f"/api/x/featuremaps/runs/synth_a/frames/{SEQ}/3/stats?maps=lidar_s32")
        self.assertEqual([m["id"] for m in st["maps"]], ["lidar_s32"])
        self.assertEqual(sum(st["maps"][0]["hist16"]), 72 * 24)
        allm = self.get(f"/api/x/featuremaps/runs/synth_a/frames/{SEQ}/3/stats")
        self.assertGreaterEqual(len(allm["maps"]), 7)
        seq1 = self.get(f"/api/x/featuremaps/runs/synth_a/sequence/{SEQ}/stats?maps=lidar_s32&max_frames=10")
        self.assertFalse(seq1["cached"])
        self.assertEqual(len(seq1["rows"]), 10)
        self.assertTrue(self.get(f"/api/x/featuremaps/runs/synth_a/sequence/{SEQ}/stats?maps=lidar_s32&max_frames=10")["cached"])
        self.assertTrue(self.get(f"/api/x/featuremaps/runs/synth_a/sequence/{SEQ}/stats?maps=lidar_s32")["rows"])

    def test_cell_size_through_the_route(self):
        """F1 end to end: a BEV map whose fm_cell_m grid does not span bev_range, via the HTTP route."""
        cat = self.get("/api/x/featuremaps/runs/crafted_cell/catalog")["maps"][0]
        self.assertEqual((cat["cell_m"], cat["shape"]), (10.0, [4, 3]))
        st = self.get("/api/x/featuremaps/runs/crafted_cell/frames/s1/0/stats?maps=bev_cell")["maps"][0]
        self.assertEqual((st["n_gt_cells"], st["in_gt_mean"], st["bg_mean"], st["contrast"]), (1, 200.0, 10.0, 20.0))
        allm = self.get("/api/x/featuremaps/runs/crafted_cell/frames/s1/0/stats")["maps"]
        self.assertEqual(allm[0]["contrast"], 20.0)
        seq = self.get("/api/x/featuremaps/runs/crafted_cell/sequence/s1/stats?maps=bev_cell")
        self.assertEqual(seq["rows"][0]["per_map"]["bev_cell"]["contrast"], 20.0)

    def test_bad_tensors_and_empty_maps_through_the_route(self):
        fr = self.get("/api/x/featuremaps/runs/crafted_bad/frames/s1/0/stats")
        by = {m["id"]: m for m in fr["maps"]}
        self.assertEqual(by["m_ok"]["mean"], 2.5)
        self.assertIn("error", by["m_f16"])
        seq = self.get("/api/x/featuremaps/runs/crafted_bad/sequence/s1/stats")
        self.assertEqual([len(seq["rows"]), seq["maps"]], [2, ["m_ok", "m_f16", "m_rank"]])
        empty = self.get("/api/x/featuremaps/runs/crafted/sequence/s1/stats")
        self.assertEqual((empty["rows"], empty["maps"]), ([], []))
        self.assertIn("reason", empty)
        # an id that no sampled frame stores is not an error for the sequence route: empty rows
        ghost = self.get(f"/api/x/featuremaps/runs/synth_a/sequence/{SEQ}/stats?maps=ghost_map&max_frames=4")
        self.assertEqual((ghost["maps"], len(ghost["rows"]), [r["per_map"] for r in ghost["rows"]]), (["ghost_map"], 4, [{}] * 4))
        self.get(f"/api/x/featuremaps/runs/synth_a/frames/{SEQ}/3/stats?maps=ghost_map", 400)   # the frame route still rejects it
        dup = self.get("/api/x/featuremaps/runs/crafted_bad/sequence/s1/stats?maps=m_ok,m_ok")
        self.assertEqual(dup["maps"], ["m_ok"])

    def test_absent_and_errors(self):
        cat = self.get("/api/x/featuremaps/runs/crafted/catalog")
        self.assertFalse(cat["available"])
        self.assertIn("reason", cat)
        miss = self.get("/api/x/featuremaps/runs/crafted_fm/catalog")
        self.assertIsNone({m["id"]: m for m in miss["maps"]}["radar_bev_s8"]["shape"])
        none = self.get("/api/x/featuremaps/runs/crafted/frames/s1/0/stats")
        self.assertEqual(none["maps"], [])
        self.get(f"/api/x/featuremaps/runs/synth_a/frames/{SEQ}/3/stats?maps=nope", 400)
        self.get(f"/api/x/featuremaps/runs/synth_a/frames/{SEQ}/x/stats", 400)
        self.get(f"/api/x/featuremaps/runs/synth_a/frames/{SEQ}/999/stats", 404)
        self.get("/api/x/featuremaps/runs/synth_a/frames/nope/0/stats", 404)
        self.get("/api/x/featuremaps/runs/nope/catalog", 404)
        self.get(f"/api/x/featuremaps/runs/synth_a/sequence/{SEQ}/stats?max_frames=abc", 400)
        self.get(f"/api/x/featuremaps/runs/synth_a/sequence/{SEQ}/stats?max_frames=0", 400)
        self.get("/api/x/featuremaps/runs/synth_a/sequence/nope/stats", 404)
        self.get("/api/x/featuremaps/runs/synth_a/bogus", 404)


if __name__ == "__main__":
    unittest.main()
