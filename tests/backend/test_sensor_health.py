"""Sensor health (backend/gtdebug_backend/sensors/health.py, features/sensor_health.md): items per sensor / radar device
/ camera / ego / GT on crafted bundles (missing radar device, lidar dropout, all-NaN lidar delta_t (F-58), missing
camera image, broken calibration, ego jump), no-GT and no-lidar runs, the routes, the Diagnostics summary, and the
real Loomy bundle artifacts/runs/real_dyo_gt_tiny_test when it exists (git-ignored real data; skipped otherwise)."""
import array
import json
import math
import os
import sys
import unittest

from gtdebug_backend.sensors import health as SH
from gtdebug_backend.store import Store
from gtdebug_backend.writer import write_json, write_tensor_bundle
from helpers import WS, fixture_run, private_copy

SEQ = "seq_0001"
REAL = os.path.join(WS, "artifacts", "runs", "real_dyo_gt_tiny_test")

GT_ARGS = dict(seed=21, n_seq=1, n_frames=12, images=True, quiet=True, sensors=True)
ONLINE_ARGS = dict(seed=22, n_seq=1, n_frames=12, images=True, quiet=True, sensors=True, profile="online")
NOGT_ARGS = dict(seed=23, n_seq=1, n_frames=10, images=False, quiet=True, sensors=True, no_gt=True)


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def frame_path(run_dir, i):
    return os.path.join(run_dir, "frames", SEQ, f"{i:06d}.json")


def edit_frame(run_dir, i, fn):
    p = frame_path(run_dir, i)
    fr = _load(p)
    fn(fr)
    write_json(p, fr)


def edit_points(run_dir, i, tensor, fn):
    """Rewrite one f32 [K, F] point tensor of frame i: fn(rows: list[list[float]]) -> rows."""
    b = os.path.join(run_dir, "tensors", SEQ, f"{i:06d}.bin")
    ip = os.path.join(run_dir, "tensors", SEQ, f"{i:06d}.idx.json")
    idx = _load(ip)
    with open(b, "rb") as f:
        blob = f.read()
    out: list[tuple] = []
    for name, t in idx["tensors"].items():
        raw = blob[t["offset"]:t["offset"] + t["nbytes"]]
        if name == tensor:
            assert t["dtype"] == "f32"
            k, nf = t["shape"]
            a = array.array("f")
            a.frombytes(raw)
            if sys.byteorder != "little":
                a.byteswap()
            rows = fn([list(a[j * nf:(j + 1) * nf]) for j in range(k)])
            flat = [v for r in rows for v in r]
            out.append((name, "f32", [len(rows), nf], flat))
        elif name == "synthetic." + tensor + ".tag":
            continue          # the tag column no longer matches the edited rows
        else:
            out.append((name, t["dtype"], t["shape"], raw))
    write_tensor_bundle(b, ip, out)


def rows_by_id(res):
    return {r["id"]: r for r in res["rows"]}


def items(row):
    return {i["id"]: i for i in row["items"]}


class CraftedHealthTests(unittest.TestCase):
    """GT-like sensors run (lidar + radar + 5 cameras) and a 1v5r-like online run (1 camera + 5 radars, no lidar)."""

    @classmethod
    def setUpClass(cls):
        cls.gt_dir = private_copy(fixture_run("health_gt", **GT_ARGS), "health_gt")
        cls.on_dir = private_copy(fixture_run("health_online", **ONLINE_ARGS), "health_online")
        g, o = cls.gt_dir, cls.on_dir
        man = _load(os.path.join(o, "manifest.json"))
        radar = next(s for s in man["model"]["sensors"] if s["id"] == "radar")
        names = [f["name"] if isinstance(f, dict) else f for f in radar["fields"]]
        cls.role_col = names.index("device_role")
        cls.dropped = next(d for d in radar["devices"] if d["role"] == 2)["id"]
        # online run: frame 4 loses radar device role 2; frame 6: camera image deleted; frame 7: broken calibration;
        # frame 9: ego pose jumps 25 m; frame 5: implausible speed
        edit_points(o, 4, "s0.radar.points", lambda rows: [r for r in rows if int(r[cls.role_col]) != 2])
        fr6 = _load(frame_path(o, 6))
        os.remove(os.path.join(o, fr6["cameras"][0]["image"]))

        def break_calib(fr):
            fr["cameras"][0]["R"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]   # y axis = vehicle y (not down)
        edit_frame(o, 7, break_calib)

        def jump(fr):
            fr["ego_pose"][0][3] += 25.0
        edit_frame(o, 9, jump)

        def fast(fr):
            fr["ego_motion"]["velocity"] = [200.0, 0.0]
        edit_frame(o, 5, fast)
        # GT run: frame 3 lidar dropout (5 % of the points), every lidar delta_t NaN in frame 8 (F-58 pattern),
        # frame 10: camera image entry removed (no image in the bundle)
        edit_points(g, 3, "s0.lidar.points", lambda rows: rows[::20])
        lman = _load(os.path.join(g, "manifest.json"))
        lidar = next(s for s in lman["model"]["sensors"] if s["id"] == "lidar")
        dt_col = [f["name"] if isinstance(f, dict) else f for f in lidar["fields"]].index("delta_t")

        def nan_dt(rows):
            for r in rows:
                r[dt_col] = float("nan")
            return rows
        edit_points(g, 8, "s0.lidar.points", nan_dt)

        def no_image(fr):
            fr["cameras"][1]["image"] = None
        edit_frame(g, 10, no_image)
        st = Store(os.path.dirname(g))
        cls.G = st.get("health_gt")
        cls.O = Store(os.path.dirname(o)).get("health_online")

    # ---- radar devices
    def test_missing_radar_device(self):
        res = SH.frame_health(self.O, SEQ, 4)
        rows = rows_by_id(res)
        dev = rows[f"radar:{self.dropped}"]
        self.assertEqual(dev["status"], "fail")
        self.assertEqual(dev["items"][0]["value"], 0)
        devices = items(rows["radar"])["devices"]
        self.assertEqual(devices["status"], "fail")
        self.assertIn(self.dropped, devices["value"])
        self.assertIn("4 of 5", devices["value"])
        ok = SH.frame_health(self.O, SEQ, 3)
        self.assertEqual(items(rows_by_id(ok)["radar"])["devices"]["status"], "ok")
        self.assertEqual(sum(1 for r in ok["rows"] if r["kind"] == "radar_device"), 5)

    def test_no_lidar_run(self):
        res = SH.frame_health(self.O, SEQ, 2)
        kinds = {r["kind"] for r in res["rows"]}
        self.assertNotIn("lidar", kinds)
        self.assertIn("radar", kinds)
        cam = rows_by_id(res)["camera_fc1_0"]
        calib = items(cam)["calibration"]
        self.assertEqual(calib["status"], "ok", calib)
        self.assertIn("radar points", calib["value"])          # no lidar: radar points are the reference

    # ---- cameras
    def test_missing_camera_image(self):
        cam = rows_by_id(SH.frame_health(self.O, SEQ, 6))["camera_fc1_0"]
        img = items(cam)["image"]
        self.assertEqual(img["status"], "fail")
        self.assertEqual(img["value"], "file missing")
        ok = items(rows_by_id(SH.frame_health(self.O, SEQ, 2))["camera_fc1_0"])["image"]
        self.assertEqual(ok["status"], "ok")
        self.assertIn("png", ok["value"])

    def test_no_image_in_bundle(self):
        res = SH.frame_health(self.G, SEQ, 10)
        cid = _load(frame_path(self.gt_dir, 10))["cameras"][1]["id"]
        img = items(rows_by_id(res)[cid])["image"]
        self.assertEqual(img["status"], "warn")
        self.assertEqual(img["value"], "no image in the bundle")

    def test_broken_calibration(self):
        cal = items(rows_by_id(SH.frame_health(self.O, SEQ, 7))["camera_fc1_0"])["calibration"]
        self.assertEqual(cal["status"], "fail")
        self.assertIn("y axis", cal["value"])

    # ---- ego
    def test_ego_jump_and_speed(self):
        ego = items(rows_by_id(SH.frame_health(self.O, SEQ, 9))["ego"])
        self.assertEqual(ego["jump"]["status"], "fail", ego["jump"])
        fast = items(rows_by_id(SH.frame_health(self.O, SEQ, 5))["ego"])
        self.assertEqual(fast["speed"]["status"], "fail")
        self.assertIn(fast["accel"]["status"], ("warn", "fail"))
        calm = items(rows_by_id(SH.frame_health(self.O, SEQ, 3))["ego"])
        self.assertTrue(all(i["status"] == "ok" for i in calm.values()), calm)

    # ---- lidar
    def test_lidar_dropout(self):
        lid = items(rows_by_id(SH.frame_health(self.G, SEQ, 3))["lidar"])["points"]
        self.assertIn(lid["status"], ("warn", "fail"))
        self.assertIn("dropout", lid["hint"])
        self.assertEqual(items(rows_by_id(SH.frame_health(self.G, SEQ, 2))["lidar"])["points"]["status"], "ok")

    def test_lidar_delta_t_all_nan_is_f58(self):
        res = SH.frame_health(self.G, SEQ, 8)
        lid = rows_by_id(res)["lidar"]
        f = items(lid)["fields_f58"]
        self.assertEqual(f["status"], "warn")
        self.assertEqual(f["known"], "F-58")                       # a structural flag on its own item
        self.assertIn("delta_t all-NaN (F-58)", f["value"])
        self.assertEqual(items(lid)["fields"]["status"], "ok")     # the fields item itself stays clean
        self.assertEqual(lid["status"], "ok")                      # known: listed, not counted
        self.assertEqual(res["summary"]["known"][0]["known"], "F-58")
        self.assertEqual(res["summary"]["counts"]["warn"], 0)
        self.assertFalse(any(w["row"] == "lidar" for w in res["summary"]["worst"]))
        clean = items(rows_by_id(SH.frame_health(self.G, SEQ, 7))["lidar"])["fields"]
        self.assertEqual(clean["status"], "ok", clean)

    def test_known_finding_never_hides_a_real_failure(self):
        """x NaN in the same lidar cloud as the F-58 pattern: the failure is its own live item, F-58 stays separate."""
        e = {"k": 1000, "fields": {
            "x": {"nan": 50, "inf": 0, "const": False, "min": 0.0}, "delta_t": {"nan": 1000, "inf": 0, "const": False, "min": 0.0}}}
        its = SH._fields_item("lidar", "lidar", e)
        by = {i["id"]: i for i in its}
        self.assertEqual(by["fields"]["status"], "fail")
        self.assertIn("x 5.0% NaN", by["fields"]["value"])
        self.assertNotIn("F-58", by["fields"]["value"])
        self.assertEqual(by["fields_f58"]["known"], "F-58")
        self.assertIsNone(by["fields"].get("known"))
        row = {"id": "lidar", "items": its}
        s = SH.summarize([dict(row, status=SH.worst(i["status"] for i in SH._live(its)))])
        self.assertEqual(s["status"], "fail")
        self.assertEqual(s["counts"]["fail"], 1)
        self.assertEqual(len(s["known"]), 1)
        # a non-lidar all-NaN model field is NOT a known finding
        self.assertIsNone(next(i for i in SH._fields_item("radar", "radar", {"k": 10, "fields": {"rcs": {"nan": 10, "inf": 0, "const": False, "min": 0}}}) if i["id"] == "fields").get("known"))

    def test_gt_run_rows(self):
        res = SH.frame_health(self.G, SEQ, 2)
        rows = rows_by_id(res)
        self.assertEqual(items(rows["gt"])["present"]["status"], "ok")
        self.assertEqual(sum(1 for r in res["rows"] if r["kind"] == "camera"), 5)
        self.assertEqual(rows["lidar"]["status"], "ok", rows["lidar"])
        self.assertIn(res["summary"]["status"], ("ok", "warn"))

    # ---- sequence strip
    def test_sequence_strip(self):
        res = SH.sequence_health(self.O, SEQ)
        frames = res["frames"]
        self.assertEqual(len(frames), 12)
        ids = [r["id"] for r in res["rows"]]
        dev = res["cells"][ids.index(f"radar:{self.dropped}")]
        self.assertEqual(dev[frames.index(4)], 2)
        self.assertEqual(dev[frames.index(3)], 0)
        self.assertIn("4", res["reasons"][f"radar:{self.dropped}"])
        self.assertEqual(res["cells"][ids.index("camera_fc1_0")][frames.index(6)], 2)
        self.assertEqual(res["summary"]["status"], "fail")
        top = {(w["row"], w["item"]) for w in res["summary"]["worst"]}
        self.assertIn((f"radar:{self.dropped}", "points"), top)
        # bounded: every second frame
        small = SH.sequence_health(self.O, SEQ, 6)
        self.assertEqual(small["stride"], 2)
        self.assertEqual(len(small["frames"]), 6)

    def test_routes(self):
        from gtdebug_backend.ext import player as P
        from gtdebug_backend.store import BadRequest, NotFound

        class App:
            store = None
        app = App()
        app.store = Store(os.path.dirname(self.on_dir))
        r = P.handle(app, "GET", ["runs", "health_online", "health"], {"seq": SEQ, "frame": "4"}, None)
        self.assertEqual(r["index"], 4)
        self.assertEqual(r["summary"]["status"], "fail")
        s = P.handle(app, "GET", ["runs", "health_online", "health", "sequence"], {"seq": SEQ, "max_frames": "4"}, None)
        self.assertEqual(len(s["frames"]), 4)
        with self.assertRaises(NotFound):
            P.handle(app, "GET", ["runs", "health_online", "health"], {"seq": "nope"}, None)
        with self.assertRaises(BadRequest):
            P.handle(app, "GET", ["runs", "health_online", "health"], {"seq": SEQ, "frame": "x"}, None)
        json.dumps(r, allow_nan=False)
        json.dumps(s, allow_nan=False)
        self.assertTrue(any("health" in x for x in P.ROUTES))


class NoGtHealthTests(unittest.TestCase):
    def test_no_gt_run(self):
        d = fixture_run("health_nogt", **NOGT_ARGS)
        run = Store(os.path.dirname(d)).get("health_nogt")
        res = SH.frame_health(run, SEQ, 3)
        gt = items(rows_by_id(res)["gt"])["present"]
        self.assertEqual(gt["status"], "ok")
        self.assertEqual(gt["value"], "no-GT run")
        cam_imgs = [items(r)["image"] for r in res["rows"] if r["kind"] == "camera"]
        self.assertTrue(cam_imgs and all(i["value"] == "no image in the bundle" for i in cam_imgs))


class ImageInfoTests(unittest.TestCase):
    def test_png_and_jpeg_headers(self):
        from gtdebug_backend.writer import encode_png_rgb
        from helpers import tmpdir
        d = tmpdir()
        p = os.path.join(d, "a.png")
        with open(p, "wb") as f:
            f.write(encode_png_rgb(4, 3, [bytes(12)] * 3))
        info = SH.image_info(p)
        self.assertEqual((info["format"], info["width"], info["height"], info["error"]), ("png", 4, 3, None))
        with open(p, "rb") as f:
            data = f.read()
        with open(p, "wb") as f:
            f.write(data[:-12])
        self.assertIn("truncated", SH.image_info(p)["error"])
        j = os.path.join(d, "b.jpg")
        sof = b"\xff\xc0\x00\x11\x08" + (720).to_bytes(2, "big") + (1280).to_bytes(2, "big") + b"\x03" + bytes(9)
        with open(j, "wb") as f:
            f.write(b"\xff\xd8" + b"\xff\xe0\x00\x04ab" + sof + b"\x00" * 32 + b"\xff\xd9")
        info = SH.image_info(j)
        self.assertEqual((info["format"], info["width"], info["height"], info["error"]), ("jpeg", 1280, 720, None))
        self.assertEqual(SH.image_info(os.path.join(d, "none.png"))["error"], "file not found")
        txt = os.path.join(d, "c.png")
        with open(txt, "wb") as f:
            f.write(b"hello")
        self.assertIn("not a PNG", SH.image_info(txt)["error"])

    def test_calibration_problems(self):
        good = {"R": [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], "t": [2.0, 0.0, 1.4],
                "intrinsics": {"fu": 460.0, "fv": 460.0, "u0": 240.0, "v0": 135.0}, "image_size": [480, 270]}
        self.assertEqual(SH.calibration_problems(good), [])
        up = dict(good, R=[[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # det < 0 (flipped y)
        self.assertTrue(SH.calibration_problems(up))
        far = dict(good, t=[30.0, 0.0, 1.4])
        self.assertIn("not on the vehicle", " ".join(SH.calibration_problems(far)))
        self.assertAlmostEqual(SH.hfov_deg(good) or 0.0, math.degrees(480 / 460), places=6)


@unittest.skipUnless(os.path.isfile(os.path.join(REAL, "manifest.json")), "real Loomy bundle not exported")
class RealBundleHealthTests(unittest.TestCase):
    """artifacts/runs/real_dyo_gt_tiny_test (adapters/loomy_direct export of the reference test data)."""

    @classmethod
    def setUpClass(cls):
        cls.R = Store(os.path.dirname(REAL)).get("real_dyo_gt_tiny_test")
        cls.seq = next(iter(cls.R.seq_frames))

    def test_frame_items(self):
        res = SH.frame_health(self.R, self.seq, self.R.seq_frames[self.seq][0])
        rows = rows_by_id(res)
        f = items(rows["lidar"])["fields_f58"]
        self.assertEqual(f["status"], "warn")
        self.assertIn("delta_t all-NaN (F-58)", f["value"])        # F-58 as exported
        self.assertEqual(f["known"], "F-58")
        lid = items(rows["lidar"])
        self.assertEqual(lid["points"]["status"], "ok")
        self.assertEqual(lid["time_offset"]["status"], "ok")
        self.assertIn("+12.5 ms", lid["time_offset"]["value"])     # lidar stream +12.5 ms after the FC1 frame
        radar = items(rows["radar"])
        self.assertEqual(radar["devices"]["status"], "ok")
        self.assertIn("6 of 6", radar["devices"]["value"])
        self.assertEqual(radar["fields"]["status"], "ok")          # gen5 range_min / max all-NaN: a note only
        for cid in self.R.camera_ids:
            r = items(rows[cid])
            self.assertEqual(r["image"]["status"], "ok", r["image"])
            self.assertEqual(r["calibration"]["status"], "ok", r["calibration"])
            self.assertEqual(r["time_offset"]["status"], "ok")
        self.assertEqual(rows["ego"]["status"], "ok")
        self.assertEqual(rows["gt"]["status"], "ok")
        self.assertEqual(res["summary"]["status"], "ok")           # F-58 is known: listed, not counted
        self.assertEqual(res["summary"]["known"][0]["row"], "lidar")
        self.assertEqual(rows["lidar"]["status"], "ok")

    def test_sequence(self):
        res = SH.sequence_health(self.R, self.seq)
        ids = [r["id"] for r in res["rows"]]
        self.assertEqual(res["cells"][ids.index("lidar")], [0] * len(res["frames"]))     # known F-58: strip cell stays ok
        self.assertEqual(res["summary"]["known"][0]["known"], "F-58")
        self.assertEqual(res["summary"]["known"][0]["frames"], len(res["frames"]))
        self.assertEqual(res["summary"]["counts"]["fail"], 0)

    def test_diagnostics_summary(self):
        from gtdebug_backend.diagnostics.checks import sensor_health_check
        c = sensor_health_check(self.R)
        self.assertIn("F-58", c["detail"])
        # r1 (gen7, 9 devices): side_left_188 is stored last and cut by the loader's 100 000-point cap in frames 0-2
        self.assertEqual(c["status"], "fail")
        self.assertIn("side_left_188", c["detail"])

    def test_gen7_radar_cap_truncates_last_device(self):
        seq = "r1_FA602_20251127_082409"
        if seq not in self.R.seq_frames:
            self.skipTest("recording r1 not exported")
        rows = rows_by_id(SH.frame_health(self.R, seq, 0))
        dev = items(rows["radar"])["devices"]
        self.assertEqual(dev["status"], "fail")
        self.assertIn("side_left_188", dev["value"])
        self.assertIn("loader cap", dev["hint"])
        self.assertEqual(items(rows["radar"])["range"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
