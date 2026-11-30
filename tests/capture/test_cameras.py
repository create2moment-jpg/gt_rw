"""Camera images + calibration from a (fake) Loomy batch: gtdebug_capture.cameras.

Fakes stand in for the torch batch: ``MultiViewFrameData`` with nested lists ([B, N, C, H, W] images, [B, N, 1, 4, 4]
extrinsics, [B, N, 1, 1, 5] intrinsics, [B, N, 1, 1, 1] camera types; xtorch/.../bev.py:47-65). The torch path
(``to_rgb8_torch``, torchvision JPEG) is validated on the GPU machine (adapters/capture/EXPLAIN_VALIDATION.md, C).
"""
import enum
import math
import struct
import sys
import tempfile
import unittest
import zlib
from collections import namedtuple
from pathlib import Path
from typing import Any, ClassVar

from bundle_reader import read_frame, read_json
from gtdebug_capture import bundle_writer, run_capture
from gtdebug_capture import cameras as cm
from gtdebug_capture import sensor_export as se

WS = Path(__file__).resolve().parents[2]
MultiViewFrameData = namedtuple("MultiViewFrameData",
                                "extrinsics intrinsic_params images camera_types view_occlusion_masks")


class ValueKey(enum.Enum):
    DATA = "data"
    VALID = "valid"
    IDENTIFIER = "identifier"


class InputDataId(enum.Enum):
    CAMERA_TV = "camera_tv"
    CAMERA_FC1 = "camera_fc1"
    CAMERA_FC1_TRIFOCAL_CNN_FAR = "camera_fc1_trifocal_cnn_far"
    CAMERA_FC1_TRIFOCAL_CNN_WIDE = "camera_fc1_trifocal_cnn_wide"
    RADAR = "radar"


# camera -> vehicle rotation of a camera looking along +x (columns: x right = -y_veh, y down = -z_veh, z fwd = +x_veh)
R_FWD = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
T_FWD = [1.5, 0.0, 1.3]


def yaw_rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    z, x, y = (c, s, 0.0), (s, -c, 0.0), (0.0, 0.0, -1.0)
    return [[x[i], y[i], z[i]] for i in range(3)]


def ext44(R, t):
    return [[R[0][0], R[0][1], R[0][2], t[0]], [R[1][0], R[1][1], R[1][2], t[1]], [R[2][0], R[2][1], R[2][2], t[2]],
            [0.0, 0.0, 0.0, 1.0]]


def chw(W, H, fill=(40, 80, 120)):
    return [[[fill[c]] * W for _ in range(H)] for c in range(3)]


def mv(images, intr, exts, types):
    """[N] views -> collated [1, N, ...] fake MultiViewFrameData."""
    return MultiViewFrameData(extrinsics=[[[e] for e in exts]], intrinsic_params=[[[[k]] for k in intr]],
                              images=[images], camera_types=[[[[[float(t)]]] for t in types]],
                              view_occlusion_masks=None)


def entry(data, valid=True):
    return {ValueKey.DATA: data, ValueKey.VALID: [valid], ValueKey.IDENTIFIER: ["id"]}


def png_pixels(data):
    """Decode a stdlib RGB8 PNG (filter 0) -> (W, H, rows of bytes)."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat = 8, b""
    W = H = 0
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        if tag == b"IHDR":
            W, H = struct.unpack(">II", body[:8])
        elif tag == b"IDAT":
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    rows = [raw[y * (3 * W + 1) + 1:(y + 1) * (3 * W + 1)] for y in range(H)]
    return W, H, rows


def fake_jpeg_factory(q):
    return lambda img: b"\xff\xd8\xff\xe0" + bytes([q]) + img.hwc_bytes()[:16] + b"\xff\xd9"


class LayoutAndColourTests(unittest.TestCase):
    def test_layouts(self):
        self.assertEqual(cm.image_layout([3, 4, 6])["layout"], "CHW")
        self.assertEqual(cm.image_layout([4, 6, 3])["layout"], "HWC")
        self.assertEqual(cm.image_layout([3, 6, 3])["layout"], "CHW")   # ambiguous -> torch convention
        lay = cm.image_layout([1, 6, 8])
        self.assertEqual((lay["layout"], lay["height"], lay["width"]), ("I420", 4, 8))
        self.assertEqual(cm.image_layout([6, 8, 1], "nv12")["layout"], "NV12")
        self.assertEqual(cm.image_layout([5, 8])["layout"], "GRAY")
        with self.assertRaises(cm.CameraExportError):
            cm.image_layout([2, 4, 4])

    def test_colour(self):
        self.assertEqual(cm.color_info("camera_fc1", "CHW", False, 255)["color"], "rgb")
        c = cm.color_info("camera_fc1_trifocal_wide_yuv444", "CHW", True, 700)
        self.assertEqual((c["color"], c["bit_depth"]), ("yuv444", 10))
        c = cm.color_info("camera_tv", "CHW", True, 900, hint={"color": "yuv444", "bit_depth": 10})
        self.assertEqual((c["color"], c["bit_depth"]), ("yuv444", 10))
        # a uint8 tensor never follows a YUV hint (the loomy loaders deliver RGB uint8)
        self.assertEqual(cm.color_info("camera_fc1", "CHW", False, 255, hint={"color": "yuv444"})["color"], "rgb")
        c = cm.color_info("camera_fc1_trifocal_cnn_far_yuv420_qc", "NV12", False, 60000)
        self.assertEqual((c["bit_depth"], c["msb_shift"]), (10, 6))

    def test_rgb_chw_hwc_uint8_float_agree(self):
        W, H = 4, 2
        img = chw(W, H, (10, 200, 77))
        a, _, _ = cm.to_rgb8(img, "camera_fc1", 0)
        hwc = [[[img[c][y][x] for c in range(3)] for x in range(W)] for y in range(H)]
        b, _, _ = cm.to_rgb8(hwc, "camera_fc1", 0)
        f = [[[float(v) for v in row] for row in p] for p in img]
        c, _, _ = cm.to_rgb8(f, "camera_fc1", 0)
        self.assertEqual(a.hwc_bytes(), bytes([10, 200, 77] * (W * H)))
        self.assertEqual(a.hwc_bytes(), b.hwc_bytes())
        self.assertEqual(a.hwc_bytes(), c.hwc_bytes())

    def test_yuv444_10bit_grey_and_planes(self):
        # Y = 512 (10 bit) = 128 (8 bit), U = V = 512 -> neutral grey 128
        img = [[[512.0] * 4 for _ in range(2)] for _ in range(3)]
        rgb, _, col = cm.to_rgb8(img, "camera_tv_yuv444", 0)
        self.assertEqual(col["bit_depth"], 10)
        self.assertEqual(set(rgb.hwc_bytes()), {128})
        # I420 single channel 8 bit: |Y|Y|; |U|V|, U = 128, V = 255 -> red-ish
        W, H = 4, 2
        rows = [[100] * W for _ in range(H)] + [[128] * (W // 2) + [255] * (W // 2)]
        rgb, lay, _ = cm.to_rgb8([rows], "camera_fc1_yuv420", 0)
        self.assertEqual((lay["layout"], rgb.width, rgb.height), ("I420", W, H))
        r, g, b = rgb.hwc_bytes()[:3]
        self.assertEqual(r, 255)
        self.assertLess(g, 100)
        self.assertEqual(b, 100)
        # NV12, 10 bit MSB-aligned in uint16: U V interleaved
        y10, n = 512 << 6, 512 << 6
        rows = [[y10] * W for _ in range(H)] + [[n] * W]
        rows[0][0] = 1023 << 6
        rgb, lay, col = cm.to_rgb8([rows], "camera_fc1_trifocal_cnn_far_yuv420_qc", 0)
        self.assertEqual((lay["layout"], col["msb_shift"]), ("NV12", 6))
        px = rgb.hwc_bytes()
        self.assertEqual(px[3:6], bytes([128, 128, 128]))
        self.assertEqual(px[0], 255)

    def test_downscale_box(self):
        img = [[[0, 0, 255, 255], [0, 0, 255, 255]] for _ in range(3)]
        rgb, _, _ = cm.to_rgb8(img, "camera_fc1", 2)
        self.assertEqual((rgb.width, rgb.height), (2, 1))
        self.assertEqual(rgb.hwc_bytes(), bytes([0, 0, 0, 255, 255, 255]))


class CalibrationTests(unittest.TestCase):
    def test_calibration_from_batch_values(self):
        cal = cm.calibration([500.0, 501.0, 640.0, 360.0, 0.3], ext44(R_FWD, T_FWD), 2.0, (1280, 720))
        self.assertEqual(cal["model"], "deformed_cylinder")
        self.assertEqual(cal["intrinsics"]["cut_angle"], 0.3)
        self.assertEqual(cal["R"], R_FWD)
        self.assertEqual(cal["t"], T_FWD)
        cyl = cm.calibration([500.0, 501.0, 640.0, 360.0, 0.0], ext44(R_FWD, T_FWD), 1.0, (1280, 720))
        self.assertNotIn("cut_angle", cyl["intrinsics"])
        with self.assertRaises(cm.CameraExportError):
            cm.calibration([500.0, 500.0, 1.0, 1.0, 0.0], ext44(R_FWD, T_FWD), 0.0, (8, 8))   # pinhole

    def test_dummy_detected(self):
        R = [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]
        dummy = cm.calibration([2000.0, 2000.0, 576.0, 320.0, 0.0], ext44(R, [0.0, 0.0, 1.0]), 1.0, (1152, 640))
        self.assertTrue(cm.is_dummy_calibration(dummy))
        real = cm.calibration([1000.0, 1000.0, 575.5, 320.0, 0.0], ext44(R_FWD, T_FWD), 1.0, (1152, 640))
        self.assertFalse(cm.is_dummy_calibration(real))

    def test_downscale_keeps_projection(self):
        cal = cm.calibration([800.0, 800.0, 959.5, 539.5, 0.0], ext44(R_FWD, T_FWD), 1.0, (1920, 1080))
        small = cm.scale_calibration(cal, cm.stored_size(1920, 1080, 960))
        self.assertEqual(small["image_size"], [960, 540])
        f, g = cm.make_projector(cal), cm.make_projector(small)
        for p in ([20.0, 3.0, 0.5], [8.0, -4.0, 2.0]):
            u, v, _ = f(*p)
            us, vs, _ = g(*p)
            self.assertAlmostEqual(us, (u + 0.5) * 0.5 - 0.5, places=6)   # loader pixel-centre convention
            self.assertAlmostEqual(vs, (v + 0.5) * 0.5 - 0.5, places=6)

    def test_trifocal_crop_offsets_to_intrinsics(self):
        """A crop stream's intrinsics = the wide ones scaled and shifted by the crop (scale_crop_intrinsics,
        multiview_loader.py:201-243): the same 3D point lands on the same scene pixel in both images."""
        wide = cm.calibration([900.0, 900.0, 1151.5, 639.5, 0.0], ext44(R_FWD, T_FWD), 1.0, (2304, 1280))
        # far crop: 2x zoom of the wide image region starting at (off_w, off_h) of the 2x upsampled image
        s, off_w, off_h = 2.0, 1728.0, 960.0
        k = wide["intrinsics"]
        far_k = [k["fu"] * s, k["fv"] * s, (k["u0"] + 0.5) * s - 0.5 - off_w, (k["v0"] + 0.5) * s - 0.5 - off_h, 0.0]
        far = cm.calibration(far_k, ext44(R_FWD, T_FWD), 1.0, (1152, 640))
        fw, ff = cm.make_projector(wide), cm.make_projector(far)
        u, v, _ = fw(60.0, 1.0, 1.0)
        uf, vf, _ = ff(60.0, 1.0, 1.0)
        self.assertAlmostEqual(uf, (u + 0.5) * s - 0.5 - off_w, places=4)
        self.assertAlmostEqual(vf, (v + 0.5) * s - 0.5 - off_h, places=4)
        self.assertTrue(0 <= uf < 1152 and 0 <= vf < 640)
        self.assertFalse(cm.calibration_consistent(wide, far))   # same pose, different field of view

    def test_consistency_scaled(self):
        a = cm.calibration([450.0, 450.0, 575.5, 319.5, 0.0], ext44(R_FWD, T_FWD), 1.0, (1152, 640))
        b = cm.calibration([900.0, 900.0, 1151.5, 639.5, 0.0], ext44(R_FWD, T_FWD), 1.0, (2304, 1280))
        self.assertTrue(cm.calibration_consistent(a, b))
        c = dict(b, t=[1.5, 0.3, 1.3])
        self.assertFalse(cm.calibration_consistent(a, c))

    def test_view_ids(self):
        self.assertEqual([cm.view_id("camera_tv", k, 4) for k in range(4)], list(cm.TV_VIEW_NAMES))
        self.assertEqual(cm.view_id("camera_fc1", 0, 1), "fc1")
        self.assertEqual(cm.view_id("camera_fc1_trifocal_cnn_far", 0, 1), "fc1_trifocal_cnn_far")
        self.assertEqual(cm.view_id("camera_fc1", 1, 2), "fc1_1")


class ProjectionCheckTests(unittest.TestCase):
    CAM: ClassVar[dict] = {"model": "cylindrical", "image_size": [64, 32], "intrinsics": {"fu": 30.0, "fv": 30.0, "u0": 31.5,
                                                                        "v0": 15.5}, "R": R_FWD, "t": T_FWD}
    GT: ClassVar[list] = [{"center": [20.0, 0.0, 0.8], "size": [4, 2, 1.6]}, {"center": [30.0, 6.0, 0.8], "size": [4, 2, 1.6]},
          {"center": [15.0, -5.0, 0.8], "size": [4, 2, 1.6]}, {"center": [-20.0, 0.0, 0.8], "size": [4, 2, 1.6]},
          {"center": [25.0, 0.0, 0.8], "size": [4, 2, 1.6], "ignore": True}]

    def test_good_calibration(self):
        r = cm.projection_check(self.CAM, self.GT, [[30.0, 0.0, 0.5, 1.0], [-5.0, 0.0, 0.5, 1.0]])
        self.assertEqual((r["gt_front"], r["gt_inside"], r["flag"]), (3, 3, "ok"))
        self.assertEqual((r["points_front"], r["points_inside"]), (1, 1))

    def test_wrong_calibration_flagged(self):
        bad = dict(self.CAM, t=[1.5, 0.0, 40.0])   # 40 m high camera: the boxes fall below the image
        r = cm.projection_check(bad, self.GT)
        self.assertEqual(r["flag"], "suspect")
        self.assertEqual(cm.projection_check(self.CAM, self.GT[:1])["flag"], "few")

    def test_deformed_matches_backend(self):
        sys.path.insert(0, str(WS / "backend"))
        try:
            from gtdebug_backend.geometry import make_projector
        finally:
            sys.path.remove(str(WS / "backend"))
        cam = {"model": "deformed_cylinder", "image_size": [1536, 1536],
               "intrinsics": {"fu": 400.0, "fv": 400.0, "u0": 767.5, "v0": 767.5, "cut_angle": 0.2},
               "R": yaw_rot(0.7), "t": [2.0, 0.5, 1.0]}
        f, g = cm.make_projector(cam), make_projector(cam)
        for p in ([10.0, 5.0, -1.0], [6.0, 8.0, 4.0], [12.0, 3.0, 0.9]):
            u, v, _ = f(*p)
            ub, vb, _ = g(*p)
            self.assertAlmostEqual(u, ub, places=6)
            self.assertAlmostEqual(v, vb, places=6)


def fake_batch(fc1_size=(64, 32), with_tv=True, invalid_far=False):
    W, H = fc1_size
    k_fc1 = [30.0 * W / 64, 30.0 * W / 64, W / 2 - 0.5, H / 2 - 0.5, 0.0]
    img = chw(W, H)
    batch = {InputDataId.CAMERA_FC1: entry(mv([img], [k_fc1], [ext44(R_FWD, T_FWD)], [1])),
             InputDataId.CAMERA_FC1_TRIFOCAL_CNN_WIDE: entry(mv(
                 [chw(32, 16)], [[15.0, 15.0, 15.5, 7.5, 0.0]], [ext44(R_FWD, T_FWD)], [1])),
             InputDataId.CAMERA_FC1_TRIFOCAL_CNN_FAR: entry(mv(
                 [chw(32, 16)], [[60.0, 60.0, 15.5, 7.5, 0.0]], [ext44(R_FWD, T_FWD)], [1]), valid=not invalid_far),
             InputDataId.RADAR: {ValueKey.DATA: ([[[1.0, 2.0, 3.0]]], [[[0.0]]])}}
    if with_tv:
        yaws = [0.0, math.pi / 2, -math.pi / 2, math.pi]
        R = [yaw_rot(y) for y in yaws]
        batch[InputDataId.CAMERA_TV] = entry(mv(
            [chw(16, 16, (k * 50, 0, 0)) for k in range(4)], [[8.0, 8.0, 7.5, 7.5, 0.25]] * 4,
            [ext44(R[k], [1.0, 0.0, 1.0]) for k in range(4)], [2] * 4))
    return batch


GT: list[dict[str, Any]] = [{"id": 0, "track_id": 1, "cls": 0, "center": [20.0, 0.0, 0.8], "size": [4.0, 2.0, 1.6], "yaw": 0.0,
       "velocity": [0.0, 0.0], "ignore": False, "manual": None},
      {"id": 1, "track_id": 2, "cls": 0, "center": [25.0, 4.0, 0.8], "size": [4.0, 2.0, 1.6], "yaw": 0.0,
       "velocity": [0.0, 0.0], "ignore": False, "manual": None},
      {"id": 2, "track_id": 3, "cls": 0, "center": [30.0, -4.0, 0.8], "size": [4.0, 2.0, 1.6], "yaw": 0.0,
       "velocity": [0.0, 0.0], "ignore": False, "manual": None}]


class BatchTests(unittest.TestCase):
    def test_views_ids_order_and_calibration(self):
        notes = []
        exp = cm.CameraExporter(cm.CameraOptions(fmt="png"), notes.append)
        views = exp.extract(fake_batch())
        self.assertEqual([v.id for v in views], ["fc1", "fc1_trifocal_cnn_wide", "fc1_trifocal_cnn_far",
                                                 "tv_front", "tv_left", "tv_right", "tv_rear"])
        tv = views[3].camera
        self.assertEqual(tv["model"], "deformed_cylinder")
        self.assertEqual(tv["intrinsics"]["cut_angle"], 0.25)
        self.assertEqual(views[0].camera["image_size"], [64, 32])
        self.assertEqual(views[0].ext, "png")
        self.assertEqual(notes, [])

    def test_invalid_sample_and_pinhole_skipped_with_note(self):
        notes = []
        b = fake_batch(with_tv=False, invalid_far=True)
        b[InputDataId.CAMERA_FC1_TRIFOCAL_CNN_WIDE] = entry(mv(
            [chw(32, 16)], [[15.0, 15.0, 15.5, 7.5, 0.0]], [ext44(R_FWD, T_FWD)], [0]))
        exp = cm.CameraExporter(cm.CameraOptions(fmt="png"), notes.append)
        self.assertEqual([v.id for v in exp.extract(b)], ["fc1"])
        exp.extract(b)
        self.assertEqual(len(notes), 2)   # noted once per camera
        self.assertTrue(any("invalid" in n for n in notes) and any("pinhole" in n for n in notes))

    def test_downscale_intrinsics_follow_the_image(self):
        W, H = 64, 32
        cal = cm.calibration([30.0, 30.0, 31.5, 15.5, 0.0], ext44(R_FWD, T_FWD), 1.0, (W, H))
        p = (20.0, 2.0, 0.6)
        u, v, _ = cm.make_projector(cal)(*p)
        img = chw(W, H, (0, 0, 0))
        px, py = round(u), round(v)   # loader convention: pixel centres at integer coordinates
        for c in range(3):   # the aligned 2x2 block holding that pixel -> one white pixel after the 2x downscale
            for y in (2 * (py // 2), 2 * (py // 2) + 1):
                for x in (2 * (px // 2), 2 * (px // 2) + 1):
                    img[c][y][x] = 255
        batch = {InputDataId.CAMERA_FC1: entry(mv([img], [[30.0, 30.0, 31.5, 15.5, 0.0]], [ext44(R_FWD, T_FWD)],
                                                  [1]))}
        exp = cm.CameraExporter(cm.CameraOptions(max_px=32, fmt="png"), print)
        (view,) = exp.extract(batch)
        self.assertEqual(view.camera["image_size"], [32, 16])
        self.assertEqual(view.camera["native_size"], [64, 32])
        us, vs, _ = cm.make_projector(view.camera)(*p)
        W2, H2, rows = png_pixels(view.data)
        self.assertEqual((W2, H2), (32, 16))
        self.assertEqual((round(us), round(vs)), (px // 2, py // 2))
        self.assertEqual(rows[round(vs)][3 * round(us)], 255)

    def test_encoder_choice(self):
        ext, name, _, note = cm.pick_encoder("auto", 90, [("fake", fake_jpeg_factory)])
        self.assertEqual((ext, name, note), ("jpeg", "fake", None))
        ext, _, _, note = cm.pick_encoder("jpeg", 90, [("none", lambda q: None)])
        self.assertEqual(ext, "png")
        self.assertIn("no JPEG encoder", note or "")
        self.assertEqual(cm.pick_encoder("png", 90, [("fake", fake_jpeg_factory)])[0], "png")

    def test_model_cameras_link_and_dedupe(self):
        exp = cm.CameraExporter(cm.CameraOptions(fmt="png"), print)
        views = exp.extract(fake_batch(with_tv=True))
        # model camera of the FC1 key at half resolution, same calibration -> takes the image, no duplicate entry
        mc_fc1 = {"id": "camera_fc1_0", "model": "cylindrical", "image_size": [32, 16],
                  "intrinsics": {"fu": 15.0, "fv": 15.0, "u0": 15.5, "v0": 7.5}, "R": R_FWD, "t": T_FWD}
        # model TV camera mapped to a plain cylinder (head.py:214) -> takes the image, deformed view kept as well
        tv = views[3].camera
        mc_tv = {"id": "camera_tv_0", "model": "cylindrical", "image_size": [16, 16],
                 "intrinsics": {k: tv["intrinsics"][k] for k in ("fu", "fv", "u0", "v0")}, "R": tv["R"], "t": tv["t"]}
        cams, pending, checks = exp.frame(views, GT, None, model_cameras=[mc_fc1, mc_tv])
        ids = [c["id"] for c in cams]
        self.assertEqual(ids[:2], ["camera_fc1_0", "camera_tv_0"])   # C axis untouched
        self.assertNotIn("fc1", ids)
        self.assertIn("tv_front", ids)
        self.assertEqual(cams[0]["image_view"], "fc1")
        self.assertEqual(cams[1]["image_view"], "tv_front")
        self.assertEqual(set(pending), {v.id for v in views})
        self.assertEqual(checks["camera_fc1_0"]["flag"], "ok")
        self.assertEqual(exp.links["camera_fc1_0"]["calibration_consistent"], True)
        self.assertEqual(exp.links["camera_tv_0"]["calibration_consistent"], False)


class FlagTests(unittest.TestCase):
    def test_defaults(self):
        a = run_capture.parse_args(["--no-model"])
        self.assertIsNone(a.images)
        self.assertEqual((a.image_max_px, a.image_format), (cm.DEFAULT_MAX_PX, "auto"))
        self.assertTrue(cm.options_from_args(a, default_on=True).enabled)
        self.assertFalse(cm.options_from_args(a, default_on=False).enabled)

    def test_explicit(self):
        a = run_capture.parse_args(["--no-images", "--image-max-px", "0", "--image-format", "png"])
        o = cm.options_from_args(a, default_on=True)
        self.assertEqual((o.enabled, o.max_px, o.fmt), (False, 0, "png"))
        a = run_capture.parse_args(["--images", "--level", "minimal"])
        self.assertTrue(cm.options_from_args(a, default_on=False).enabled)
        with self.assertRaises(cm.CameraExportError):
            cm.options_from_args(run_capture.parse_args(["--image-jpeg-quality", "0"]), default_on=True)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "cam_run"

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, fmt="png", recorder_background=False):
        w = se.sensor_writer(self.dir, run_id="cam_run", source={"kind": "sensor_export", "config_name": "cfg"})
        exp = cm.CameraExporter(cm.CameraOptions(fmt=fmt), w.add_note, jpeg_factories=[("fake", fake_jpeg_factory)])
        sink = cm.image_sink(w, exp)
        radar_spec = se.sensor_spec("radar", "radar", ["x", "y", "z", "rcs"], "InputDataId.RADAR")
        w.begin_sequence("seq_a")
        radar = [[20.0, 0.0, 0.5, 1.0], [25.0, 4.0, 0.7, 2.0]]
        for i in range(2):
            views = exp.extract(fake_batch())
            cams, pending, checks = exp.frame(views, GT, {"radar": radar})
            extra = {"cameras": cams, cm.PENDING_KEY: pending, "capture_checks": {"cameras": checks}}
            if recorder_background and i == 1:
                extra["recorder"] = {"level": "background", "events": []}
            se.write_sensor_frame(w, "seq_a", i, 1000 * (i + 1), GT, None, {"radar": ("f32", radar)}, extra,
                                  sink=sink)
        vs = list(exp.views.values())
        m = se.placeholder_model(["car"], None, "cfg", [radar_spec, *cm.sensor_specs(vs)])
        m["cameras"] = cm.manifest_cameras(vs)
        m["camera_export"] = exp.manifest()
        w.update_model(**m)
        exp.finish_notes()
        w.finalize()
        return exp

    def test_layout_matches_loomy_direct(self):
        exp = self._write()
        fr = read_frame(self.dir, "seq_a", 0)
        self.assertNotIn(cm.PENDING_KEY, fr)
        cams = {c["id"]: c for c in fr["cameras"]}
        self.assertEqual(len(cams), 7)
        for c in cams.values():   # keys of adapters/loomy_direct/export.py frame cameras
            for k in ("id", "image", "image_size", "model", "intrinsics", "R", "t", "extrinsics_source"):
                self.assertIn(k, c)
            self.assertTrue((self.dir / c["image"]).exists())
        self.assertEqual(cams["fc1"]["image"], "images/seq_a/000000/fc1.png")
        self.assertEqual(fr["capture_checks"]["cameras"]["fc1"]["flag"], "ok")
        m = read_json(self.dir / "manifest.json")
        self.assertEqual([c["id"] for c in m["model"]["cameras"]], list(cams))
        self.assertEqual(m["model"]["camera_export"]["images"], 14)
        self.assertEqual(m["model"]["camera_export"]["bytes"], exp.bytes)
        self.assertIn("camera projection check fc1: 100%", m["source"]["notes"])

    def test_jpeg_extension_and_background_frames(self):
        self._write(fmt="auto", recorder_background=True)
        fr0, fr1 = read_frame(self.dir, "seq_a", 0), read_frame(self.dir, "seq_a", 1)
        self.assertTrue(fr0["cameras"][0]["image"].endswith(".jpeg"))
        self.assertTrue(all(c["image"] is None for c in fr1["cameras"]))
        self.assertFalse((self.dir / "images" / "seq_a" / "000001").exists())

    def test_writer_rejects_wrong_signature(self):
        w = bundle_writer.BundleWriter(self.dir, run_id="x")
        with self.assertRaises(bundle_writer.BundleError):
            w.write_image_bytes("s", 0, "fc1", b"not a jpeg", "jpeg")
        with self.assertRaises(bundle_writer.BundleError):
            w.write_image_bytes("s", 0, "fc1", b"\xff\xd8\xff", "gif")

    def test_backend_store_frames_images_projection(self):
        self._write()
        sys.path.insert(0, str(WS / "backend"))
        try:
            from gtdebug_backend.geometry import make_projector
            from gtdebug_backend.store import Store
            try:  # sensor health is optional (separate feature); checked when present
                from gtdebug_backend.sensors.health import frame_health
            except ImportError:
                frame_health = None
        finally:
            sys.path.remove(str(WS / "backend"))
        run = Store(str(self.dir.parent)).get("cam_run")
        self.assertEqual(run.camera_ids[:3], ["fc1", "fc1_trifocal_cnn_wide", "fc1_trifocal_cnn_far"])
        fr = run.frame("seq_a", 0)
        cams = {c["id"]: c for c in fr["cameras"]}
        f = make_projector(cams["fc1"])
        self.assertTrue(all(f(*g["center"])[2] for g in GT))
        _, _, valid = make_projector(cams["tv_front"])(*GT[0]["center"])
        self.assertTrue(valid)
        if frame_health is None:
            return
        rows = frame_health(run, "seq_a", 0)["rows"]
        cam_rows = {r["id"]: r for r in rows if r["id"] in cams}
        self.assertEqual(set(cam_rows), set(cams))
        for r in cam_rows.values():
            items = {i["id"]: i for i in r["items"]}
            self.assertIn("image", items, r)
            self.assertNotIn(items["image"]["status"], ("fail", "warn"), r)
            for k, it in items.items():
                self.assertNotEqual(it["status"], "fail", (r["id"], k, it))


if __name__ == "__main__":
    unittest.main()
