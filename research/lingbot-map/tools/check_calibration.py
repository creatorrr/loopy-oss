"""Known-geometry tests: scale, floor axes, camera projection and invalid inputs."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from calibration_geometry import (
    apply_transform, camera_to_world, fit_room, independent_check,
    metres_per_unit, pick_point, transform_cameras,
)


class GeometryChecks(unittest.TestCase):
    def setUp(self):
        self.R = Rotation.from_euler("xyz", [27, -19, 63], degrees=True).as_matrix()
        self.s = 2.7
        self.t = np.array([4., -2., 1.5])
        self.to_raw = lambda x: (np.asarray(x) - self.t) @ self.R / self.s
        self.floor = self.to_raw([[0, 0, 0], [2, 0, 0], [0, 3, 0], [1, 2, 0]])
        self.reference = self.to_raw([[0, 1, 1], [0, 2.5, 1]])
        self.up = self.R.T @ [0, 0, 1]
        self.solution = fit_room(self.reference, 150, self.floor, self.up)

    def test_known_scale_and_pose_recovered(self):
        d = self.solution
        self.assertAlmostEqual(d["scale_metres_per_raw_unit"], self.s)
        np.testing.assert_allclose(d["rotation_room_from_raw"], self.R, atol=1e-12)
        np.testing.assert_allclose(d["translation_room_from_raw_m"], self.t, atol=1e-12)
        np.testing.assert_allclose(apply_transform(self.floor, np.array(d["raw_to_room_similarity"])),
                                   [[0, 0, 0], [2, 0, 0], [0, 3, 0], [1, 2, 0]], atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(d["rotation_room_from_raw"]), 1)

    def test_camera_projection_invariant(self):
        c2raw = np.eye(4)[None]
        c2raw[0, :3, :3] = Rotation.from_euler("xyz", [.4, -.2, .8]).as_matrix()
        c2raw[0, :3, 3] = [1.5, -2.1, -.7]
        point_camera = np.array([.7, .2, 3.0])
        raw_point = apply_transform(point_camera, c2raw[0])
        room_point = apply_transform(raw_point, np.array(self.solution["raw_to_room_similarity"]))
        room_pose = transform_cameras(c2raw, self.s, self.R, self.t)[0]
        room_camera_point = apply_transform(room_point, np.linalg.inv(room_pose))
        np.testing.assert_allclose(room_camera_point, self.s * point_camera, atol=1e-12)
        np.testing.assert_allclose(room_camera_point[:2] / room_camera_point[2], point_camera[:2] / point_camera[2])
        np.testing.assert_allclose(room_pose[:3, :3].T @ room_pose[:3, :3], np.eye(3), atol=1e-12)
        np.testing.assert_allclose(camera_to_world(np.linalg.inv(c2raw)[:, :3]), c2raw, atol=1e-12)

    def test_reverse_transform_restores_raw(self):
        d = self.solution
        transformed = apply_transform(self.reference, np.array(d["raw_to_room_similarity"]))
        restored = apply_transform(transformed, np.array(d["room_to_raw_similarity"]))
        np.testing.assert_allclose(restored, self.reference, atol=1e-12)

    def test_independent_check_does_not_fit_scale(self):
        points = self.to_raw([[0, 0, 0], [0, 2, 0]])
        result = independent_check(points, 190, self.s)
        self.assertAlmostEqual(result["map_distance_m"], 2)
        self.assertAlmostEqual(result["absolute_error_m"], .1)
        self.assertFalse(result["used_for_scale_fit"])

    def test_flip_keeps_right_handed_frame(self):
        flipped = fit_room(self.reference, 150, self.floor, self.up, True)
        np.testing.assert_allclose(np.array(flipped["floor_normal_raw"]), -np.array(self.solution["floor_normal_raw"]))
        self.assertAlmostEqual(np.linalg.det(flipped["rotation_room_from_raw"]), 1)

    def test_invalid_measurements_and_floor(self):
        for distance in [0, -5, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                metres_per_unit(*self.reference, distance)
        with self.assertRaises(ValueError):
            metres_per_unit(self.reference[0], self.reference[0], 100)
        with self.assertRaises(ValueError):
            fit_room(self.reference, 150, [[0, 0, 0], [1, 0, 0], [2, 0, 0]], self.up)

    def test_pick_front_surface_and_reject_empty_space(self):
        points = np.array([[0, 0, -1], [0, 0, 5], [.001, 0, 2], [2, 0, 2]])
        self.assertEqual(pick_point(points, [0, 0, 0], [0, 0, 1], .002), 2)
        with self.assertRaises(ValueError):
            pick_point(points, [0, 0, 0], [0, 1, 0], .002)


if __name__ == "__main__":
    unittest.main(verbosity=2)
