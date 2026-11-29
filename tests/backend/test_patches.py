"""Feature patches (W23, schema 1.4): synthetic p.* tensors are additive (existing tensors byte-identical), patch
decoding per slot, planted causes visible in the patches, PNG validity of the crops, graceful absence, HTTP routes."""
import http.client
import json
import os
import struct
import threading
import unittest
import zlib

import make_synthetic_run as msr
from gtdebug_backend import patches as P
from gtdebug_backend.server import App, make_server
from gtdebug_backend.store import NotFound, Store
from helpers import WS, BundleBuilder, det, gt, tmpdir

SEQ = "seq_0001"
_runs: dict = {}


def patch_runs() -> dict:
    if not _runs:
        runs = os.path.join(tmpdir(), "runs")
        kw = dict(seed=21, variant="b", n_seq=1, n_frames=12, images=False, quiet=True, profile="explain",
                  sensors=True, explain=True)
        msr.generate(os.path.join(runs, "xp"), patches=True, **kw)
        msr.generate(os.path.join(runs, "xp_plain"), **kw)
        b = BundleBuilder(runs, "crafted")
        b.add_frame("s1", 0, [gt(0, 0, 10.0, 0.0)], [det(0, 0, 0, 0.9, 10.2, 0.0)])
        b.write()
        _runs["runs_dir"] = runs
    return _runs


def decode_png(png: bytes):
    """Minimal PNG reader (8-bit RGB, filter 0): checks signature and chunk CRCs, returns (w, h, rows)."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, []
    while pos < len(png):
        n = struct.unpack(">I", png[pos:pos + 4])[0]
        tag, data = png[pos + 4:pos + 8], png[pos + 8:pos + 8 + n]
        crc = struct.unpack(">I", png[pos + 8 + n:pos + 12 + n])[0]
        assert zlib.crc32(tag + data) & 0xFFFFFFFF == crc, tag
        chunks.append((tag, data))
        pos += 12 + n
    assert chunks[0][0] == b"IHDR" and chunks[-1][0] == b"IEND"
    w, h, depth, ctype = struct.unpack(">IIBB", chunks[0][1][:10])
    assert (depth, ctype) == (8, 2)
    raw = zlib.decompress(b"".join(d for t, d in chunks if t == b"IDAT"))
    assert len(raw) == h * (1 + 3 * w)
    rows = [raw[i * (1 + 3 * w) + 1:(i + 1) * (1 + 3 * w)] for i in range(h)]
    assert all(raw[i * (1 + 3 * w)] == 0 for i in range(h))
    return w, h, rows


class PatchSynthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = patch_runs()["runs_dir"]
        cls.store = Store(cls.runs)
        cls.rn = cls.store.get("xp")

    def test_additive_over_the_run_without_patches(self):
        a, b = self.store.get("xp_plain"), self.rn
        for i in a.seq_frames[SEQ]:
            with open(a.frame_path(SEQ, i), "rb") as f1, open(b.frame_path(SEQ, i), "rb") as f2:
                self.assertEqual(f1.read(), f2.read())
            ia, ib = a.idx(SEQ, i)["tensors"], b.idx(SEQ, i)["tensors"]
            self.assertEqual({k: ib[k] for k in ia}, ia)        # same dtype / shape / offset / nbytes
            extra = set(ib) - set(ia)
            self.assertTrue(extra and all(k.startswith(("p.", "synthetic.p.")) for k in extra), extra)
            with open(a.tensor_paths(SEQ, i)[0], "rb") as f1, open(b.tensor_paths(SEQ, i)[0], "rb") as f2:
                ba, bb = f1.read(), f2.read()
            self.assertEqual(bb[:len(ba)], ba)
        m = b.manifest
        self.assertEqual(m["schema_version"], "1.4.0")
        self.assertTrue(m["model"]["capabilities"]["feature_patches"])
        self.assertEqual(m["model"]["patches"]["fields"][:2], ["x", "y"])

    def test_shapes(self):
        ix = self.rn.idx(SEQ, 3)["tensors"]
        S = ix["p.slots"]["shape"][0]
        L, C, M = self.rn.num_layers, len(self.rn.camera_ids), len(self.rn.model["feature_maps"])
        md = self.rn.model["patches"]
        self.assertEqual(ix["p.cam.rgb"]["shape"], [S, L, C, md["R"], md["R"], 3])
        self.assertEqual(ix["p.fm.norm"]["shape"], [S, L, M, md["r"], md["r"]])
        self.assertEqual(ix["p.bev.lidar"]["shape"], [S, L, md["r"], md["r"]])
        self.assertEqual(ix["p.bev.radar"]["shape"], [S, L, md["K"], 10])
        self.assertEqual(ix["p.fm.center_val"]["dtype"], "f16")

    def test_slot_patches_and_png(self):
        fs = P.frame_slots(self.rn, SEQ, 3)
        self.assertTrue(fs["available"])
        slot = fs["slots"][0]["slot"]
        sp = P.slot_patches(self.rn, SEQ, 3, slot)
        self.assertTrue(sp["available"])
        self.assertEqual(len(sp["layers"]), self.rn.num_layers)
        rgb = self.rn.tensor(SEQ, 3, "p.cam.rgb")
        R = rgb.shape[3]
        n_valid = 0
        for L in sp["layers"]:
            for c in L["cameras"]:
                if not c["valid"]:
                    self.assertIsNone(c["png"])
                    continue
                n_valid += 1
                self.assertTrue(0.4 < c["marker"][0] < 0.6 and 0.4 < c["marker"][1] < 0.6)   # crop centred on uv
                import base64
                png = base64.b64decode(c["png"].split(",", 1)[1])
                w, h, rows = decode_png(png)
                self.assertEqual((w, h), (R, R))
                o = rgb.offset(sp["row"], L["layer"], c["camera"])
                self.assertEqual(b"".join(rows), bytes(rgb.data[o:o + R * R * 3]))
            for m in L["maps"]:
                if m["valid"]:
                    lo, hi = m["scale"]
                    vals = [v for row in m["grid"] for v in row]
                    self.assertAlmostEqual(min(vals), lo, places=4)
                    self.assertAlmostEqual(max(vals), hi, places=4)
                    self.assertTrue(lo - 0.05 <= m["center_val"] <= hi + 0.05)
                else:
                    self.assertIsNone(m["grid"])
            self.assertEqual(L["radar"]["n"], len(L["radar"]["points"]))
            for p in L["radar"]["points"]:
                self.assertLessEqual(max(abs(p["dx"]), abs(p["dy"])), 4.0 + 1e-6)
        self.assertGreater(n_valid, 0)
        crop = P.crop_png(self.rn, SEQ, 3, slot, self.rn.num_layers - 1,
                          next(c["camera"] for c in sp["layers"][-1]["cameras"] if c["valid"]))
        self.assertEqual(decode_png(crop)[:2], (R, R))

    def test_planted_causes_visible(self):
        seen = set()
        for x in self.rn.manifest["synthetic"]["planted_causes"]:
            sp = P.slot_patches(self.rn, x["seq_id"], x["index"], x["slot"], crops=False)
            self.assertTrue(sp["available"], x)            # planted slots always get patches
            last = sp["layers"][-1]
            best = max((m for m in last["maps"] if m["valid"]), key=lambda m: m["center_val"])
            if x["cause"] == "radar_ghost":
                self.assertEqual(last["lidar"]["total"], 0, x)
                self.assertEqual(best["sensor"], "radar")
                if x.get("ghost_points"):
                    self.assertTrue(any(p["tag"] in (3, 4) for p in last["radar"]["points"]), x)
                seen.add("radar_ghost")
            if x["cause"] == "camera_only":   # no lidar point near the sample (centre 3 x 3 cells of the window)
                g, c = last["lidar"]["grid"], len(last["lidar"]["grid"]) // 2
                self.assertEqual(sum(g[i][j] for i in range(c - 1, c + 2) for j in range(c - 1, c + 2)), 0, x)
                self.assertEqual(best["kind"], "camera")
                seen.add("camera_only")
        self.assertTrue(seen, "no radar-ghost / camera-only FP planted in the test run")

    def test_missing_slot_and_absent_patches(self):
        fs = P.frame_slots(self.rn, SEQ, 3)
        have = {s["slot"] for s in fs["slots"]}
        other = next(n for n in range(self.rn.num_slots) if n not in have)
        sp = P.slot_patches(self.rn, SEQ, 3, other)
        self.assertFalse(sp["available"])
        self.assertEqual(sorted(sp["patch_slots"]), sorted(have))
        plain = self.store.get("xp_plain")
        self.assertFalse(P.frame_slots(plain, SEQ, 3)["available"])
        sp = P.slot_patches(plain, SEQ, 3, 0)
        self.assertFalse(sp["available"])
        self.assertIn("--patches", sp["reason"])
        self.assertEqual(P.capabilities(plain)["captured"], False)
        with self.assertRaises(NotFound):
            P.crop_png(plain, SEQ, 3, 0, 0, 0)

    def test_png_encoder(self):
        data = bytes(range(48)) * 4   # 8 x 8 x 3
        w, h, rows = decode_png(P.encode_crop(data, 8))
        self.assertEqual((w, h, b"".join(rows)), (8, 8, data))
        with self.assertRaises(ValueError):
            P.encode_crop(b"\x00" * 10, 8)


class RecorderPatchTests(unittest.TestCase):
    def test_patches_only_in_full_frames(self):
        runs = os.path.join(tmpdir(), "runs")
        msr.generate(os.path.join(runs, "rp"), seed=31, variant="c", n_seq=1, n_frames=60, images=False, quiet=True,
                     profile="online", sensors=True, no_gt=True, recorder=True, recorder_opts={"pre": 4, "post": 4},
                     patches=True, patch_max_slots=4)
        run = Store(runs).get("rp")
        n_full = n_bg = 0
        for i in run.seq_frames[SEQ]:
            lvl = run.frame(SEQ, i)["recorder"]["level"]
            has = P.frame_slots(run, SEQ, i)["available"]
            self.assertEqual(has, lvl == "full", i)
            n_full += lvl == "full"
            n_bg += lvl == "background"
            if has and P.frame_slots(run, SEQ, i)["slots"]:
                sp = P.slot_patches(run, SEQ, i, P.frame_slots(run, SEQ, i)["slots"][0]["slot"], crops=False)
                self.assertIsNone(sp["layers"][0]["lidar"])           # no lidar in the 1v5r-like profile
                self.assertEqual(len(sp["layers"][0]["cameras"]), 1)
        self.assertTrue(n_full and n_bg)


class PatchRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = patch_runs()["runs_dir"]
        cls.app = App(cls.runs, os.path.join(tmpdir(), "sessions"), os.path.join(WS, "frontend"))
        cls.srv = make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def raw(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, r.getheader("Content-Type"), data

    def get(self, path, status=200):
        st, _, data = self.raw(path)
        self.assertEqual(st, status, data[:300])
        return json.loads(data)

    def test_routes(self):
        self.assertTrue({e["name"]: e for e in self.get("/api/x")["extensions"]}["patches"]["loaded"])
        cap = self.get("/api/x/patches/runs/xp/capabilities")
        self.assertTrue(cap["declared"] and cap["captured"])
        fr = self.get(f"/api/x/patches/runs/xp/frames/{SEQ}/2")
        slot = fr["slots"][0]["slot"]
        sp = self.get(f"/api/x/patches/runs/xp/frames/{SEQ}/2/slot/{slot}?layers=0,3")
        self.assertEqual([L["layer"] for L in sp["layers"]], [0, 3])
        nocrop = self.get(f"/api/x/patches/runs/xp/frames/{SEQ}/2/slot/{slot}?crops=0")
        self.assertTrue(all(c["png"] is None for L in nocrop["layers"] for c in L["cameras"]))
        cam = next(c["camera"] for c in sp["layers"][-1]["cameras"] if c["valid"])
        st, ct, data = self.raw(f"/api/x/patches/runs/xp/frames/{SEQ}/2/slot/{slot}/crop/3/{cam}.png")
        self.assertEqual((st, ct), (200, "image/png"))
        decode_png(data)
        self.assertFalse(self.get("/api/x/patches/runs/crafted/frames/s1/0/slot/0")["available"])
        self.assertFalse(self.get("/api/x/patches/runs/crafted/frames/s1/0")["available"])
        self.get(f"/api/x/patches/runs/xp/frames/{SEQ}/2/slot/999999", 400)
        self.get(f"/api/x/patches/runs/xp/frames/{SEQ}/99/slot/0", 404)
        self.get(f"/api/x/patches/runs/xp/frames/{SEQ}/2/slot/{slot}?layers=9", 400)
        self.get(f"/api/x/patches/runs/xp/frames/{SEQ}/2/slot/{slot}/crop/9/0", 400)


if __name__ == "__main__":
    unittest.main()
