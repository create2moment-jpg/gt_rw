"""Schema 1.4 feature patches (W23): slot selection and caps, crop geometry (incl. image borders and resized input
images), feature-map patches, BEV occupancy / radar windows, tensor shapes / dtypes / validity masks for a GT-like
and a 1v5r-like config, bundle round trip and the 1.4 checker. Stdlib only (no torch)."""
import math
import tempfile
import unittest
from pathlib import Path

from gtdebug_capture.bundle_writer import BundleError, BundleWriter, encode_tensor
from gtdebug_capture.explain.report import check_bundle, read_tensors
from gtdebug_capture.patches import (
    TENSOR_SPECS,
    PatchConfig,
    bytes_per_frame,
    config_from_args,
    expected_shapes,
    select_slots,
)
from gtdebug_capture.patches.extract import (
    ListImage,
    ListMap,
    bev_grid,
    bev_occupancy,
    build_patch_tensors,
    camera_crop,
    crop_rect,
    fm_patch,
    grid_to_cell,
    radar_window,
)
from gtdebug_capture.points import PointIndex, count_in_box
from gtdebug_capture.run_capture import parse_args
from gtdebug_capture.schema14 import check_patch_tensors, check_schema14

# forward camera at 1 m height: camera z = vehicle x, camera x = vehicle -y, camera y = vehicle -z
CAM = {"id": "cam_0", "model": "cylindrical", "image_size": [64, 32],
       "intrinsics": {"fu": 20.0, "fv": 20.0, "u0": 32.0, "v0": 16.0},
       "R": [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], "t": [0.0, 0.0, 1.0]}
GT_MAPS = [{"id": "cam_0_s16", "sensor": "cam_0", "kind": "camera", "stride": 16},
           {"id": "lidar_s4", "sensor": "lidar", "kind": "bev", "stride": 4}]
R1V5_MAPS = [{"id": "cam_0_s8", "sensor": "cam_0", "kind": "camera", "stride": 8},
             {"id": "radar", "sensor": "radar", "kind": "bev", "stride": None}]
DET_RANGE = (-20.0, -10.0, -5.0, 60.0, 10.0, 5.0)


def grad_image(W, H):
    return ListImage([[[min(255, 4 * x), min(255, 8 * y), 7] for x in range(W)] for y in range(H)])


def px(crop, R, i, j):
    k = (i * R + j) * 3
    return tuple(crop[k:k + 3])


class SelectionAndConfigTests(unittest.TestCase):
    def test_defaults_off_and_cli(self):
        self.assertFalse(config_from_args(parse_args([])).enabled)
        c = config_from_args(parse_args(["--level", "detailed", "--patches", "--patch-max-slots", "4", "--patch-R", "8",
                                         "--patch-r", "5", "--patch-cam-px", "32", "--patch-bev-m", "6"]))
        self.assertEqual((c.enabled, c.max_slots, c.R, c.r, c.cam_px, c.bev_m), (True, 4, 8, 5, 32, 6.0))
        with self.assertRaises(ValueError):
            PatchConfig(r=4).validate()

    def test_select_slots(self):
        dets = [{"query": q, "score": s} for q, s in ((5, 0.9), (2, 0.8), (7, 0.2), (9, 0.5), (1, 0.31))]
        self.assertEqual(select_slots(dets, score_thr=0.3, max_slots=10), [1, 2, 5, 9])
        self.assertEqual(select_slots(dets, score_thr=0.3, max_slots=2), [2, 5])  # best scores
        self.assertEqual(select_slots(dets, score_thr=0.3, max_slots=3, priority=[7, 7, 50], num_slots=10), [2, 5, 7])
        self.assertEqual(select_slots([], score_thr=0.3, max_slots=4), [])

    def test_size_bound(self):
        cfg = PatchConfig()
        b = bytes_per_frame(cfg, L=4, C=4, M=7, F=7)
        S, L, C, M, R, r, K, F = 16, 4, 4, 7, 48, 9, 32, 7
        manual = (S * 4 + S * L * C * R * R * 3 + S * L * C + S * L * C * 16 + S * L * M * r * r + S * L * M * 8
                  + S * L * M * 2 + S * L * M + S * L * r * r + S * L * K * F * 4 + S * L * 4)
        self.assertEqual(b, manual)
        self.assertEqual(b, 1_877_888)  # default GT layout: 1.9 MB per frame, dominated by the crops
        self.assertEqual(set(expected_shapes({"S": 1, "L": 1, "C": 1, "M": 1, "R": 2, "r": 3, "K": 1, "F": 1})),
                         set(TENSOR_SPECS))

    def test_raw_bytes_encoding(self):
        data, shape = encode_tensor(bytes(range(6)), "u8", [1, 2, 3])
        self.assertEqual((data, shape), (bytes(range(6)), [1, 2, 3]))
        with self.assertRaises(BundleError):
            encode_tensor(bytes(6), "u8")
        with self.assertRaises(BundleError):
            encode_tensor(bytes(6), "u8", [7])


class CropGeometryTests(unittest.TestCase):
    def test_centre_crop_exact_pixels(self):
        img = grad_image(64, 32)
        crop, ok, box = camera_crop(img, 32.0, 16.0, True, CAM, cam_px=8, R=8)
        self.assertEqual((ok, box), (1, [28.0, 12.0, 36.0, 20.0]))
        self.assertEqual(len(crop), 8 * 8 * 3)
        self.assertEqual(px(crop, 8, 0, 0), (4 * 28, 8 * 12, 7))  # pixel (x=28, y=12)
        self.assertEqual(px(crop, 8, 7, 7), (4 * 35, 8 * 19, 7))

    def test_border_crop_zero_padding(self):
        img = grad_image(64, 32)
        crop, _ok, box = camera_crop(img, 1.0, 1.0, True, CAM, cam_px=8, R=8)  # rect [-3, -3, 5, 5]
        self.assertEqual(box, [-3.0, -3.0, 5.0, 5.0])
        self.assertEqual(px(crop, 8, 0, 0), (0, 0, 0))          # outside the image
        self.assertEqual(px(crop, 8, 2, 2), (0, 0, 0))
        self.assertEqual(px(crop, 8, 3, 3), (0, 0, 7))          # image pixel (0, 0)
        self.assertEqual(px(crop, 8, 7, 7), (16, 32, 7))        # image pixel (4, 4)
        # bottom-right corner
        crop, _, _ = camera_crop(img, 63.0, 31.0, True, CAM, cam_px=4, R=4)  # rect [61, 29, 65, 33]
        self.assertEqual(px(crop, 4, 0, 0), (4 * 61, 8 * 29, 7))
        self.assertEqual(px(crop, 4, 3, 3), (0, 0, 0))

    def test_downsampled_crop_and_resized_input_image(self):
        img = grad_image(64, 32)
        crop, _, _ = camera_crop(img, 32.0, 16.0, True, CAM, cam_px=8, R=4)  # 2x downsample: bilinear between pixels
        self.assertEqual(px(crop, 4, 0, 0), (round(4 * 28.5), round(8 * 12.5), 7))
        big = grad_image(128, 64)  # loader image twice the calibration image_size: coordinates scale
        crop2, _ok, box = camera_crop(big, 32.0, 16.0, True, CAM, cam_px=8, R=8)
        self.assertEqual(box, [28.0, 12.0, 36.0, 20.0])  # box stays in image_size pixels
        self.assertEqual(px(crop2, 8, 0, 0), (min(255, round(4 * 56.5)), round(8 * 24.5), 7))

    def test_invalid_crops(self):
        for args in ((None, 32.0, 16.0, True), (grad_image(4, 4), 32.0, 16.0, False),
                     (grad_image(4, 4), float("nan"), 1.0, True)):
            crop, ok, box = camera_crop(*args, CAM, cam_px=8, R=4)
            self.assertEqual((crop, ok), (bytes(48), 0))
            self.assertTrue(all(math.isnan(v) for v in box))
        self.assertEqual(crop_rect(10, 20, 6), (7, 17, 13, 23))


class FeatureMapAndBevTests(unittest.TestCase):
    def test_grid_to_cell_and_bev_grid_orientation(self):
        self.assertEqual(grid_to_cell(-1.0, -1.0, 10, 4), (-0.5, -0.5))
        self.assertEqual(grid_to_cell(1.0, 1.0, 10, 4), (9.5, 3.5))
        gx, gy = bev_grid([60.0, -10.0, 0.0], DET_RANGE)  # x max -> grid y (rows) = +1, y min -> grid x = -1
        self.assertEqual((gx, gy), (-1.0, 1.0))

    def test_fm_patch_centre_border_and_invalid(self):
        rows = [[float(10 * y + x) for x in range(8)] for y in range(6)]
        fmap = ListMap(rows)
        gx, gy = (3.5 + 0.5) / 8 * 2 - 1, (2.0 + 0.5) / 6 * 2 - 1  # cell (x=3.5, y=2.0)
        patch, scale, centre, ok = fm_patch(fmap, gx, gy, True, 3)
        self.assertEqual(ok, 1)
        self.assertAlmostEqual(centre, 23.5)  # bilinear between (3,2) and (4,2)
        self.assertEqual(scale, [13.0, 35.0])  # nearest cell (4, 2) +- 1
        self.assertEqual(patch[0][0], 0)
        self.assertEqual(patch[2][2], 255)
        # corner: cells outside the map are 0 and excluded from the min/max
        patch, scale, centre, ok = fm_patch(fmap, -1.0, -1.0, True, 3)
        self.assertEqual(scale, [0.0, 11.0])
        self.assertEqual(patch[0], [0, 0, 0])
        self.assertAlmostEqual(centre, 0.0)  # (-0.5, -0.5): a quarter of cell (0,0) = 0
        patch, scale, centre, ok = fm_patch(fmap, 0.0, 0.0, False, 3)
        self.assertEqual((ok, patch, math.isnan(centre)), (0, [[0] * 3] * 3, True))
        self.assertEqual(fm_patch(None, 0.0, 0.0, True, 3)[3], 0)

    def test_bev_occupancy_and_radar_window(self):
        pts = [[10.1, 0.1, 0.0], [10.1, 0.2, 5.0], [11.9, 1.9, 0.0], [8.0, -2.0, 0.0], [30.0, 0.0, 0.0]]
        grid = bev_occupancy([PointIndex(pts)], 10.0, 0.0, 4.0, 4)  # cells of 1 m from x=8, y=-2
        self.assertEqual(grid[2][2], 2)   # x 10..11, y 0..1 (both z)
        self.assertEqual(grid[3][3], 1)   # x 11..12, y 1..2
        self.assertEqual(grid[0][0], 1)   # (8, -2) on the lower edge
        self.assertEqual(sum(map(sum, grid)), 4)
        many = [[10.0, 0.0, 0.0]] * 300
        self.assertEqual(bev_occupancy([PointIndex(many)], 10.0, 0.0, 4.0, 3)[1][1], 255)  # clipped
        radar = PointIndex([[10.5, 0.0, 0.0, 1.5, 3.0], [11.9, 1.0, 0.0, -2.0, 1.0], [10.0, 0.1, 0.0, 0.0, 9.0],
                            [20.0, 0.0, 0.0, 0.0, 0.0]])
        rows, n = radar_window(radar, 10.0, 0.0, 4.0, 2, 5)
        self.assertEqual(n, 2)
        self.assertEqual([r[4] for r in rows], [9.0, 3.0])  # nearest first, K cap
        rows, n = radar_window(radar, 10.0, 0.0, 4.0, 4, 5)
        self.assertEqual(n, 3)
        self.assertTrue(all(math.isnan(v) for v in rows[3]))
        rows, n = radar_window(None, 0, 0, 4.0, 2, 3)
        self.assertEqual((n, len(rows), len(rows[0])), (0, 2, 3))

    def test_point_index_box(self):
        ix = PointIndex([[10.0, 0.0, 0.0], [11.9, 0.0, 0.0], [10.0, 1.2, 0.0], [10.0, 0.0, 3.0]])
        d = {"center": [10.0, 0.0, 0.0], "size": [4.0, 2.0, 2.0], "yaw": 0.0}
        self.assertEqual(count_in_box({"l": ix}, d, margin=0.0), {"l": 2})
        d["yaw"] = math.pi / 2  # rotated: the box is 2 m along x, 4 m along y
        self.assertEqual(count_in_box({"l": ix}, d, margin=0.0), {"l": 2})


def _frame_inputs(config):
    """sample points [L][N][3] for N = 4 slots, L = 2 layers."""
    sp = [[[10.0, 0.0, 1.0], [10.0, 3.0, 1.0], [-5.0, 0.0, 1.0], [70.0, 0.0, 0.0]],
          [[10.5, 0.0, 1.0], [10.0, 3.0, 1.0], [-5.0, 0.0, 1.0], [70.0, 0.0, 0.0]]]
    lidar = [PointIndex([[10.0, 0.0, 0.0], [10.2, 0.1, 0.0]])] if config == "gt" else []
    radar = PointIndex([[10.0, 0.5, 0.0, 2.0, 5.0, 0.0, 1.0, 0.0]]) if config == "1v5r" else None
    fields = ["x", "y", "z", "radial_velocity_over_ground", "rcs", "delta_t", "device_role", "device_model"]
    maps = GT_MAPS if config == "gt" else R1V5_MAPS
    fmaps = {maps[0]["id"]: ListMap([[1.0 + x + y for x in range(16)] for y in range(8)]),
             maps[1]["id"]: ListMap([[float(x * y) for x in range(20)] for y in range(40)])}
    return dict(sample_points=sp, cameras=[CAM], feature_maps=maps, images={"cam_0": grad_image(64, 32)},
                fmaps=fmaps, det_ranges={"lidar": DET_RANGE, "radar": DET_RANGE}, lidar=lidar, radar=radar,
                radar_fields=fields if config == "1v5r" else [])


def _model(config, cfg, fields):
    return {"num_layers": 2, "cameras": [{"id": "cam_0"}], "feature_maps": GT_MAPS if config == "gt" else R1V5_MAPS,
            "slot_groups": [{"id": "learned", "kind": "learned", "start": 0, "count": 4}],
            "capabilities": {"feature_patches": True},
            "patches": cfg.manifest(radar_fields=fields)}


class PatchTensorTests(unittest.TestCase):
    cfg = PatchConfig(enabled=True, max_slots=4, cam_px=8, R=4, r=3, bev_m=4.0, radar_k=2)

    def _check(self, config):
        inp = _frame_inputs(config)
        t = build_patch_tensors(self.cfg, slots=[0, 2, 3], **inp)
        F = len(inp["radar_fields"])
        want = expected_shapes({"S": 3, "L": 2, "C": 1, "M": 2, "R": 4, "r": 3, "K": 2, "F": F})
        self.assertEqual({k: v[2] for k, v in t.items()}, want)
        self.assertEqual({k: v[0] for k, v in t.items()}, {k: v[0] for k, v in TENSOR_SPECS.items()})
        # slot 0 (10 m ahead): crop valid; slot 2 (behind the camera): invalid; slot 3: outside the BEV range
        self.assertEqual([row[0][0] for row in t["p.cam.valid"][1]], [1, 0, 1])  # 70 m ahead is still visible
        self.assertTrue(all(math.isnan(v) for v in t["p.cam.box"][1][1][0][0]))
        fv = t["p.fm.valid"][1]
        self.assertEqual(fv[0][0], [1, 1])       # in front of the camera, inside the BEV range
        self.assertEqual(fv[1][0], [0, 1])       # behind the camera: camera map invalid, BEV valid
        self.assertEqual(fv[2][0], [1, 0])       # 70 m: outside the BEV detection range (60 m)
        return t

    def test_gt_config(self):
        t = self._check("gt")
        self.assertEqual(sum(map(sum, t["p.bev.lidar"][1][0][0])), 2)
        self.assertEqual(t["p.bev.radar_n"][1], [[0, 0], [0, 0], [0, 0]])
        self.assertEqual(len(t["p.cam.rgb"][1]), 3 * 2 * 1 * 4 * 4 * 3)

    def test_1v5r_config_radar_no_lidar(self):
        t = self._check("1v5r")
        self.assertEqual(t["p.bev.radar_n"][1][0], [1, 1])
        self.assertEqual(t["p.bev.radar"][1][0][0][0][4], 5.0)
        self.assertTrue(all(math.isnan(v) for v in t["p.bev.radar"][1][0][0][1]))
        self.assertEqual(sum(map(sum, t["p.bev.lidar"][1][0][0])), 0)

    def test_no_slots_and_no_cameras(self):
        inp = _frame_inputs("gt")
        t = build_patch_tensors(self.cfg, slots=[], **inp)
        self.assertEqual(t["p.cam.rgb"][2], [0, 2, 1, 4, 4, 3])
        inp.update(cameras=[], images={})
        t = build_patch_tensors(self.cfg, slots=[0], **inp)
        self.assertEqual(t["p.cam.valid"][2], [1, 2, 0])
        self.assertEqual(t["p.fm.valid"][1][0][0], [0, 1])  # camera map has no camera calibration -> invalid

    def test_bundle_roundtrip_and_checker(self):
        for config in ("gt", "1v5r"):
            with self.subTest(config=config), tempfile.TemporaryDirectory() as d:
                inp = _frame_inputs(config)
                run_dir = Path(d) / "run"
                w = BundleWriter(run_dir, schema_version="1.4.0")
                w.update_model(**_model(config, self.cfg, inp["radar_fields"]))
                t = build_patch_tensors(self.cfg, slots=[0, 2, 3], **inp)
                w.write_frame("s", 0, timestamp_ns=0, frame={}, tensors=t)
                w.finalize()
                idx, back = read_tensors(run_dir, "tensors/s/000000.bin", list(TENSOR_SPECS))
                self.assertEqual(back["p.slots"], [0, 2, 3])
                self.assertEqual(len(back["p.cam.rgb"][0][0][0]), 4)
                rep = check_schema14(run_dir)
                self.assertTrue(rep["ok"], rep["problems"])
                self.assertEqual(rep["patches"]["frames_checked"], 1)
                self.assertTrue(check_bundle(run_dir)["ok"])
                # tampering: rgb data for an invalid crop, too many radar rows
                shapes = {k: v["shape"] for k, v in idx["tensors"].items()}
                dtypes = {k: v["dtype"] for k, v in idx["tensors"].items()}
                back["p.cam.rgb"][1][0][0][0][0] = [1, 2, 3]
                back["p.bev.radar_n"][0][0] = 3
                probs = check_patch_tensors(back, shapes, dtypes, _model(config, self.cfg, inp["radar_fields"]))
                self.assertTrue(any("invalid crop" in p for p in probs))
                self.assertTrue(any("radar_n" in p for p in probs))
                shapes["p.fm.norm"] = [3, 2, 1, 3, 3]
                self.assertTrue(any("p.fm.norm: shape" in p for p in
                                    check_patch_tensors(back, shapes, dtypes, _model(config, self.cfg, []))))


if __name__ == "__main__":
    unittest.main()
