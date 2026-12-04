import math
import unittest

import cv2
import numpy as np

from localization.global_position import GlobalPositionConfig, SatelliteLocalizer
from simulation.camera import BodyPose, Camera, CameraFrame
from simulation.dataset import CameraObservation
from simulation.terrain import Terrain


def texture(seed: int) -> np.ndarray:
    random = np.random.default_rng(seed)
    image = random.integers(0, 256, (480, 480), dtype=np.uint8)
    return cv2.GaussianBlur(image, (5, 5), 1.2)


class GlobalPositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        cls.addClassCleanup(cv2.setNumThreads, cls.original_threads)
        cls.camera = Camera(320, 240, intrinsic_matrix=((230, 12, 159.5), (0, 228, 119.5), (0, 0, 1)))
        cls.reference = Terrain(texture(19), 1, (310, -290), 13, math.radians(11), None)
        cls.config = GlobalPositionConfig()
        cls.localizer = SatelliteLocalizer(cls.reference, cls.config)

    def test_absolute_metric_pose_with_rotated_map_and_camera_skew(self):
        position = (35, -35, -207)
        attitude = (0.08, -0.07, 0.29)
        frame = self.camera.render(self.reference, BodyPose(position, attitude))
        observation = CameraObservation(20, 0.2, frame, self.camera.intrinsic_matrix)

        first = self.localizer.estimate(observation)
        repeated = self.localizer.estimate(observation)

        self.assertEqual(first.status, "valid", first.diagnostics)
        self.assertEqual((first.tick, first.timestamp_s), (20, 0.2))
        np.testing.assert_allclose(first.position_ned_m, position, atol=1.5)
        from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy

        np.testing.assert_allclose(first.camera_to_ned, rotation_rpy(*attitude) @ NADIR_CAMERA_TO_FRD, atol=0.02)
        self.assertEqual(first.position_ned_m, repeated.position_ned_m)
        self.assertEqual(first.diagnostics, repeated.diagnostics)

    def test_low_texture_and_invalid_masks_are_reported(self):
        image = np.full((240, 320), 127, dtype=np.uint8)
        for mask, status in ((np.ones_like(image, dtype=bool), "insufficient_frame_features"),
                             (np.zeros_like(image, dtype=bool), "no_valid_pixels")):
            with self.subTest(status=status):
                observation = CameraObservation(0, 0, CameraFrame(image, mask, "valid"), self.camera.intrinsic_matrix)
                estimate = self.localizer.estimate(observation)
                self.assertEqual(estimate.status, status)
                self.assertFalse(estimate.valid)
                self.assertIsNone(estimate.position_ned_m)

    def test_unrelated_textured_reference_rejected(self):
        frame = self.camera.render(self.reference, BodyPose((35, -35, -207), (0, 0, 0)))
        different_map = Terrain(texture(41), 1, (310, -290), 13, 0, None)
        localizer = SatelliteLocalizer(different_map, self.config)
        estimate = localizer.estimate(CameraObservation(0, 0, frame, self.camera.intrinsic_matrix))
        self.assertEqual(estimate.status, "insufficient_matches", estimate.diagnostics)
        self.assertFalse(estimate.valid)

    def test_invalid_config_values_raise(self):
        for invalid in ({"min_inliers": 4}, {"ratio_threshold": 1}, {"max_reprojection_rmse_px": float("nan")}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                GlobalPositionConfig(**invalid)
