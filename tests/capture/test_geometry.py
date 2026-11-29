import math
import unittest

from gtdebug_capture import geometry as g

# Forward-looking camera at the vehicle origin: camera x (right) = -y_veh, camera y (down) = -z_veh,
# camera z (forward) = +x_veh. R columns are the camera axes in the vehicle frame (camera-to-vehicle).
R_FWD = [[0.0, 0.0, 1.0],
         [-1.0, 0.0, 0.0],
         [0.0, -1.0, 0.0]]
CAM = {"R": R_FWD, "t": [0.0, 0.0, 0.0], "intrinsics": {"fu": 500.0, "fv": 400.0, "u0": 640.0, "v0": 360.0},
       "image_size": [1280, 720]}


class ProjectionTests(unittest.TestCase):
    def test_vehicle_to_camera_axes(self):
        self.assertEqual(g.vehicle_to_camera([10, 0, 0], R_FWD, [0, 0, 0]), (0.0, 0.0, 10.0))
        self.assertEqual(g.vehicle_to_camera([10, -3, 0], R_FWD, [0, 0, 0]), (3.0, 0.0, 10.0))  # right of camera
        self.assertEqual(g.vehicle_to_camera([10, 0, -2], R_FWD, [0, 0, 0]), (0.0, 2.0, 10.0))  # below
        # translation: camera 2 m ahead, 1.5 m up
        self.assertEqual(g.vehicle_to_camera([12, 0, 1.5], R_FWD, [2, 0, 1.5]), (0.0, 0.0, 10.0))

    def test_cylindrical_hand_computed(self):
        u, v, ok = g.cylindrical_project((10.0, 0.0, 10.0), 500, 400, 640, 360)
        self.assertTrue(ok)
        self.assertAlmostEqual(u, 640 + 500 * math.pi / 4, places=9)
        self.assertAlmostEqual(v, 360.0, places=12)
        u, v, ok = g.cylindrical_project((0.0, 2.0, 10.0), 500, 400, 640, 360)
        self.assertAlmostEqual(u, 640.0)
        self.assertAlmostEqual(v, 360 + 400 * 0.2, places=12)
        # v uses the cylinder distance sqrt(x^2+z^2), not z
        u, v, ok = g.cylindrical_project((3.0, 4.0, 4.0), 1, 1, 0, 0)
        self.assertAlmostEqual(v, 4.0 / 5.0, places=12)
        self.assertAlmostEqual(u, math.atan2(3.0, 4.0), places=12)

    def test_behind_camera_clamped_like_model(self):
        u, v, ok = g.cylindrical_project((1.0, 0.0, -5.0), 500, 400, 640, 360)
        self.assertFalse(ok)
        self.assertAlmostEqual(u, 640 + 500 * math.atan(1.0 / 0.5))  # z clamped to 0.5
        un, vn = g.normalize_for_grid_sample(u, v, ok, 1280, 720)
        self.assertEqual(un, 1.1)
        self.assertEqual(vn, 0.0)
        self.assertFalse(g.cylindrical_project((0, 0, 0.5), 1, 1, 0, 0)[2])  # strict z > 0.5
        self.assertTrue(g.cylindrical_project((0, 0, 0.5001), 1, 1, 0, 0)[2])

    def test_normalization(self):
        self.assertEqual(g.normalize_for_grid_sample(640, 360, True, 1280, 720), (0.0, 0.0))
        self.assertEqual(g.normalize_for_grid_sample(0, 0, True, 1280, 720), (-1.0, -1.0))
        self.assertEqual(g.normalize_for_grid_sample(5000, -5000, True, 1280, 720), (1.1, -1.1))
        self.assertAlmostEqual(g.pixel_from_normalized(0.5, 1280), 960.0)
        self.assertAlmostEqual(g.pixel_from_normalized(-1.0, 720), 0.0)

    def test_validity_rule(self):
        self.assertTrue(g.is_valid_projection(0, 0, 1.0, 1280, 720))
        self.assertFalse(g.is_valid_projection(1280, 10, 1.0, 1280, 720))  # u < W strict
        self.assertFalse(g.is_valid_projection(10, -0.1, 1.0, 1280, 720))
        self.assertFalse(g.is_valid_projection(10, 10, 0.5, 1280, 720))

    def test_project_vehicle_point(self):
        r = g.project_vehicle_point([10, -10, 0], CAM)
        self.assertAlmostEqual(r["u"], 640 + 500 * math.pi / 4)
        self.assertTrue(r["valid"] and r["model_valid"])
        r = g.project_vehicle_point([-10, 0, 0], CAM)
        self.assertFalse(r["valid"])
        self.assertEqual(r["grid"][0], 1.1)
        r = g.project_vehicle_point([10, -100, 0], CAM)  # far right: z>0.5 but outside the image
        self.assertTrue(r["model_valid"])
        self.assertFalse(r["valid"])


class BoxConversionTests(unittest.TestCase):
    def test_quaternion_yaw(self):
        for yaw in (0.0, 0.7, -2.0, 3.0):
            q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
            self.assertAlmostEqual(g.yaw_from_quaternion_xyzw(q), yaw, places=12)

    def test_model_orientation_matches_atan2(self):
        for yaw in (0.0, 0.3, 1.6, -1.6, -3.1, 3.1, math.pi):
            s, c = 2.0 * math.sin(yaw), 2.0 * math.cos(yaw)  # unnormalized like the regression output
            self.assertAlmostEqual(g.wrap_yaw(g.yaw_from_model_orientation(s, c)),
                                   g.wrap_yaw(g.yaw_from_sin_cos(s, c)), places=9)
        # documented edge case: zero vector decodes to +pi/2 in the model, atan2 gives 0
        self.assertAlmostEqual(g.yaw_from_model_orientation(0.0, 0.0), math.pi / 2, places=12)
        self.assertEqual(g.yaw_from_sin_cos(0.0, 0.0), 0.0)

    def test_rotation_matrix_yaw(self):
        y = 0.9
        R = [[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]]
        self.assertAlmostEqual(g.yaw_from_rotation_matrix(R), y, places=12)

    def test_size_from_log(self):
        out = g.size_from_log([math.log(4.5), math.log(1.8), 0.0])
        self.assertAlmostEqual(out[0], 4.5)
        self.assertAlmostEqual(out[1], 1.8)
        self.assertEqual(out[2], 1.0)

    def test_wrap(self):
        self.assertAlmostEqual(g.wrap_yaw(math.pi), math.pi)
        self.assertAlmostEqual(g.wrap_yaw(-math.pi), math.pi)
        self.assertAlmostEqual(g.wrap_yaw(1.5 * math.pi), -0.5 * math.pi)
        self.assertAlmostEqual(g.wrap_yaw(0.25), 0.25)

    def test_sigmoid(self):
        self.assertEqual(g.sigmoid(0.0), 0.5)
        self.assertAlmostEqual(g.sigmoid(-800.0), 0.0)
        self.assertAlmostEqual(g.sigmoid(800.0), 1.0)


if __name__ == "__main__":
    unittest.main()
