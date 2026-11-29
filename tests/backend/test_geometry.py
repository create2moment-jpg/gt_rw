import math
import unittest

import helpers  # noqa: F401
from gtdebug_backend import geometry as G


def cam(yaw=0.0, pitch=0.0, t=(0.0, 0.0, 1.0), f=100.0, W=400, H=200):
    return {"R": G.camera_rotation(yaw, pitch), "t": list(t), "intrinsics": {"fu": f, "fv": f, "u0": W / 2, "v0": H / 2},
            "image_size": [W, H]}


class CameraTests(unittest.TestCase):
    def test_rotation_columns_are_camera_axes(self):
        R = G.camera_rotation(0.0)
        cols = [[R[i][j] for i in range(3)] for j in range(3)]
        self.assertEqual([round(v, 9) for v in cols[0]], [0.0, -1.0, 0.0])   # x right = -y vehicle
        self.assertEqual([round(v, 9) for v in cols[1]], [0.0, 0.0, -1.0])   # y down
        self.assertEqual([round(v, 9) for v in cols[2]], [1.0, 0.0, 0.0])    # z forward
        R = G.camera_rotation(1.1, 0.2)
        for a in range(3):
            for b in range(3):
                dot = sum(R[i][a] * R[i][b] for i in range(3))
                self.assertAlmostEqual(dot, 1.0 if a == b else 0.0, places=9)

    def test_projection_known_values(self):
        c = cam()
        u, v, ok = G.project_cylindrical((10.0, 0.0, 1.0), c)
        self.assertAlmostEqual(u, 200.0)
        self.assertAlmostEqual(v, 100.0)
        self.assertTrue(ok)
        # 45 deg to the left: camera x = -10, z = 10 -> u = u0 - f*pi/4
        u, v, ok = G.project_cylindrical((10.0, 10.0, 1.0), c)
        self.assertAlmostEqual(u, 200.0 - 100.0 * math.pi / 4)
        self.assertTrue(ok)
        # 1 m below the camera at 10 m: y_c = 1, r = 10 -> v = v0 + f/10
        u, v, ok = G.project_cylindrical((10.0, 0.0, 0.0), c)
        self.assertAlmostEqual(v, 110.0)
        # cylindrical: v uses sqrt(x^2+z^2), not z
        u, v, ok = G.project_cylindrical((6.0, 8.0, 0.0), c)
        self.assertAlmostEqual(v, 110.0)

    def test_validity(self):
        c = cam()
        self.assertFalse(G.project_cylindrical((-5.0, 0.0, 1.0), c)[2])       # behind
        self.assertFalse(G.project_cylindrical((0.4, 0.0, 1.0), c)[2])        # z <= 0.5
        self.assertFalse(G.project_cylindrical((10.0, 0.0, 30.0), c)[2])      # above image
        self.assertTrue(G.project_cylindrical((0.6, 0.0, 1.0), c)[2])
        # rear camera sees points behind
        r = cam(yaw=math.pi)
        u, v, ok = G.project_cylindrical((-10.0, 0.0, 1.0), r)
        self.assertTrue(ok)
        self.assertAlmostEqual(u, 200.0, places=6)

    def test_translation(self):
        c = cam(t=(2.0, 1.0, 1.5))
        u, v, ok = G.project_cylindrical((12.0, 1.0, 1.5), c)
        self.assertAlmostEqual(u, 200.0)
        self.assertAlmostEqual(v, 100.0)


class BoxTests(unittest.TestCase):
    def test_iou_identical_and_disjoint(self):
        b = {"center": [1, 2, 0], "size": [4, 2, 1], "yaw": 0.3}
        self.assertAlmostEqual(G.iou_bev(b, b), 1.0, places=9)
        self.assertEqual(G.iou_bev((0, 0, 2, 2, 0), (10, 0, 2, 2, 0)), 0.0)

    def test_iou_half_overlap(self):
        self.assertAlmostEqual(G.iou_bev((0, 0, 2, 2, 0), (1, 0, 2, 2, 0)), 1 / 3, places=9)

    def test_iou_rotation(self):
        self.assertAlmostEqual(G.iou_bev((0, 0, 4, 2, 0), (0, 0, 2, 4, math.pi / 2)), 1.0, places=9)
        inter = 8 * (math.sqrt(2) - 1)  # square 2x2 vs itself rotated 45 deg: octagon
        self.assertAlmostEqual(G.iou_bev((0, 0, 2, 2, 0), (0, 0, 2, 2, math.pi / 4)), inter / (8 - inter), places=9)

    def test_iou_contained(self):
        self.assertAlmostEqual(G.iou_bev((0, 0, 4, 4, 0), (0, 0, 2, 2, 0.7)), 4 / 16, places=9)

    def test_point_in_box_and_corners(self):
        self.assertTrue(G.point_in_box_bev(1.9, 0.9, [0, 0, 0], [4, 2, 1], 0.0))
        self.assertFalse(G.point_in_box_bev(1.9, 0.9, [0, 0, 0], [4, 2, 1], math.pi / 2))
        cs = G.box_corners_bev(0, 0, 4, 2, 0)
        self.assertAlmostEqual(G.polygon_area(cs), 8.0)
        self.assertEqual(len(G.box_corners_3d([0, 0, 1], [4, 2, 2], 0)), 8)

    def test_wrap_and_pose(self):
        self.assertAlmostEqual(G.wrap_angle(3 * math.pi), math.pi)
        self.assertAlmostEqual(G.wrap_angle(-math.pi), math.pi)
        self.assertAlmostEqual(G.wrap_angle(0.5 - 2 * math.pi), 0.5)
        c, s = math.cos(0.4), math.sin(0.4)
        T = [[c, -s, 0, 5], [s, c, 0, -2], [0, 0, 1, 1], [0, 0, 0, 1]]
        p = G.transform_point(G.pose_inverse(T), G.transform_point(T, (1.0, 2.0, 3.0)))
        for a, b in zip(p, (1.0, 2.0, 3.0)):
            self.assertAlmostEqual(a, b)


if __name__ == "__main__":
    unittest.main()
