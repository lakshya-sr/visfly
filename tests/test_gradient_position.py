from dataclasses import replace
import math
from pathlib import Path
import unittest

import cv2
import numpy as np

from localization.gradient_position import GradientConfig, GradientLocalizer, GradientPrior
from simulation.camera import BodyPose, Camera
from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy
from simulation.dataset import CameraObservation
from simulation.terrain import Terrain


class GradientPositionTests(unittest.TestCase):
    def setUp(self):
        self.settings = GradientConfig.load(Path(__file__).resolve().parents[1] / "config/satellite_gradient.json")
        self.camera = Camera(320, 240, horizontal_fov_rad=math.radians(70))

    def terrain(self, image, angle=0):
        half = (image.shape[0] - 1) * 0.4 / 2
        north = half * (math.cos(angle) + math.sin(angle))
        east = -half * (math.cos(angle) - math.sin(angle))
        return Terrain(image, 0.4, (north, east), 0, angle, None)

    def texture(self, seed):
        rng = np.random.default_rng(seed)
        image = np.full((1000, 1000), 45, np.uint8)
        for x, y, width, height, color in rng.integers(
                (0, 0, 5, 5, 70), (1000, 1000, 85, 85, 231), size=(310, 5)):
            cv2.rectangle(image, (int(x), int(y)), (int(x + width), int(y + height)), int(color), -1)
        return image

    def observation(self, source, position, attitude):
        frame = self.camera.render(source, BodyPose(position, body_to_world=attitude))
        return CameraObservation(40, 0.4, frame, self.camera.intrinsic_matrix)

    def test_recovers_shift_from_a_banked_view_with_different_contrast_and_rotated_map(self):
        image = self.texture(4)
        source = self.terrain(image, math.radians(9))
        reference = self.terrain(np.uint8(20 + 220 * (image / 255) ** 1.5), math.radians(9))
        position = (23, -17, -78)
        attitude = rotation_rpy(0.35, -0.09, 0.36)
        observation = self.observation(source, position, attitude)
        prior = GradientPrior((38, -29, -78), attitude @ NADIR_CAMERA_TO_FRD)
        estimate = GradientLocalizer(reference, self.settings).estimate(observation, prior)

        self.assertTrue(estimate.valid, (estimate.status, estimate.diagnostics))
        self.assertEqual((estimate.tick, estimate.timestamp_s), (40, 0.4))
        np.testing.assert_allclose(estimate.position_ned_m, position, atol=0.9)
        np.testing.assert_allclose(estimate.camera_to_ned, prior.camera_to_ned)

    def test_rejects_unrelated_imagery_and_a_missing_prior(self):
        observation = self.observation(self.terrain(self.texture(1)), (0, 0, -80), np.eye(3))
        localizer = GradientLocalizer(self.terrain(self.texture(2)), self.settings)
        self.assertEqual(localizer.estimate(observation, None).status, "missing_pose_prior")
        estimate = localizer.estimate(observation, GradientPrior((0, 0, -80), NADIR_CAMERA_TO_FRD))
        self.assertFalse(estimate.valid)
        self.assertEqual(estimate.status, "low_gradient_correlation")

    def test_wide_reacquisition_recovers_a_position_beyond_the_nominal_search(self):
        image = np.pad(self.texture(5), 150, mode="reflect")
        terrain = self.terrain(image)
        attitude = rotation_rpy(0.18, -0.04, 0.3)
        position = (0, 0, -78)
        observation = self.observation(terrain, position, attitude)
        prior = GradientPrior((65, 8, -78), attitude @ NADIR_CAMERA_TO_FRD)
        localizer = GradientLocalizer(terrain, self.settings)

        self.assertFalse(localizer.estimate(observation, prior).valid)
        recovered = localizer.estimate(observation, prior, reacquire=True)
        self.assertTrue(recovered.valid, (recovered.status, recovered.diagnostics))
        np.testing.assert_allclose(recovered.position_ned_m, position, atol=1)

    def test_yaw_recovery_preserves_the_onboard_output_attitude(self):
        terrain = self.terrain(self.texture(4))
        position = (23, -17, -78)
        attitude = rotation_rpy(0.25, -0.05, 0.4)
        observation = self.observation(terrain, position, attitude)
        yaw_bias = rotation_rpy(0, 0, math.radians(-4))
        prior = GradientPrior((28, -22, -78), yaw_bias @ attitude @ NADIR_CAMERA_TO_FRD)
        localizer = GradientLocalizer(terrain, replace(self.settings, min_correlation=0.65, reacquisition_radius_m=40))

        self.assertEqual(localizer.estimate(observation, prior).status, "low_gradient_correlation")
        recovered = localizer.estimate(observation, prior, reacquire=True)
        self.assertTrue(recovered.valid, (recovered.status, recovered.diagnostics))
        self.assertEqual(recovered.diagnostics["rectification_yaw_adjustment_deg"], 4)
        np.testing.assert_allclose(recovered.position_ned_m, position, atol=0.2)
        np.testing.assert_array_equal(recovered.camera_to_ned, prior.camera_to_ned)

    def test_rejects_repeating_patterns_with_multiple_equivalent_peaks(self):
        motif = np.zeros((40, 40), np.uint8)
        cv2.rectangle(motif, (3, 8), (12, 27), 200, -1)
        cv2.rectangle(motif, (18, 16), (25, 30), 120, -1)
        texture = self.terrain(np.tile(motif, (23, 23))[:900, :900].copy())
        observation = self.observation(texture, (0, 0, -80), np.eye(3))
        localizer = GradientLocalizer(texture, self.settings)
        estimate = localizer.estimate(observation, GradientPrior((0, 0, -80), NADIR_CAMERA_TO_FRD))
        self.assertFalse(estimate.valid)
        self.assertIn(estimate.status, {"gradient_peak_at_search_edge", "ambiguous_gradient_peak"})


if __name__ == "__main__":
    unittest.main()
