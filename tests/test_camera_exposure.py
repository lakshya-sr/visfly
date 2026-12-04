import math
import unittest

import numpy as np

from configuration import CameraEffectsConfig
from simulation.camera import BodyPose, Camera
from simulation.camera_effects import capture_camera_frame
from simulation.terrain import Terrain


class CameraExposureTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(81, 81, horizontal_fov_rad=2 * math.atan(0.5))
        self.pixels = np.zeros((201, 201), np.uint8)
        self.terrain = Terrain(self.pixels, 1, (100, -100), 0, 0, None)
        self.pose = BodyPose((0, 0, -81), attitude_rpy_rad=(0, 0, 0))

    def capture(self, exposure_s, *, velocity=(0, 0, 0), angular=(0, 0, 0), pose=None):
        return capture_camera_frame(
            self.camera, self.terrain, pose or self.pose, CameraEffectsConfig(shutter_exposure_s=exposure_s),
            velocity_ned_mps=velocity, angular_velocity_body_rad_s=angular, seed=42, tick=7, timestamp_s=0.07,
        )

    def test_disabled_and_stationary_exposure_match_instantaneous_camera(self):
        self.pixels[:] = np.arange(self.pixels.shape[1], dtype=np.uint8)
        expected = self.camera.render(self.terrain, self.pose)
        for actual in (self.capture(0, velocity=(0, 30, 0)), self.capture(0.05)):
            np.testing.assert_array_equal(actual.image, expected.image)
            np.testing.assert_array_equal(actual.valid_mask, expected.valid_mask)

    def test_translation_integrates_in_linear_light_and_responds_to_shutter_duration(self):
        self.pixels[100, 100] = 255
        east = self.capture(0.3, velocity=(0, 60, 0)).image
        north = self.capture(0.3, velocity=(60, 0, 0)).image
        short = self.capture(0.15, velocity=(0, 60, 0)).image
        np.testing.assert_array_equal(np.argwhere(east > 0), [[40, 34], [40, 40], [40, 46]])
        np.testing.assert_array_equal(np.argwhere(short > 0), [[40, 37], [40, 40], [40, 43]])
        np.testing.assert_array_equal(north, east.T)
        # One white and two black samples average to 1/3 in linear light.
        self.assertEqual(int(east[40, 40]), 156)

    def test_body_rotation_moves_an_off_axis_landmark_but_keeps_the_image_center(self):
        self.pixels[100, 100] = self.pixels[100, 120] = 255
        rate = math.pi / 2
        frame = self.capture(0.6, angular=(0, 0, rate))
        self.assertEqual(int(frame.image[40, 40]), 255)
        for offset in (-0.2, 0.2):
            sample_pose = BodyPose((0, 0, -81), attitude_rpy_rad=(0, 0, rate * offset))
            u, v = self.camera.project_world_point(sample_pose, (0, 20, 0))
            self.assertGreater(int(frame.image[round(v), round(u)]), 20)
        self.assertLess(int(frame.image[40, 60]), 255)

    def test_terrain_edges_are_valid_only_across_the_entire_exposure(self):
        self.pixels.fill(100)
        pose = BodyPose((0, 59, -81), attitude_rpy_rad=(0, 0, 0))
        frames = [self.camera.render(self.terrain, BodyPose((0, 59 + 60 * offset, -81), (0, 0, 0)))
                  for offset in (-0.1, 0, 0.1)]
        blur = self.capture(0.3, velocity=(0, 60, 0), pose=pose)
        expected = np.logical_and.reduce([frame.valid_mask for frame in frames])
        self.assertTrue(expected.any())
        self.assertLess(int(expected.sum()), int(frames[1].valid_mask.sum()))
        np.testing.assert_array_equal(blur.valid_mask, expected)
        self.assertEqual(blur.status, "partial")
        self.assertFalse(blur.image[~expected].any())
        np.testing.assert_allclose(blur.image[expected], 100)

        no_coverage = self.capture(0.3, velocity=(0, 2000, 0), pose=pose)
        self.assertFalse(no_coverage.valid_mask.any())
        self.assertEqual(no_coverage.status, "no_common_exposure_coverage")


if __name__ == "__main__":
    unittest.main()
