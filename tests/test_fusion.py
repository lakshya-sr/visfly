import csv
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from localization.fusion import ErrorStateFilter, FusionConfig
from localization.fusion_replay import run
from localization.global_position import GlobalPositionConfig, GlobalPositionEstimate
from simulation.camera import CameraFrame
from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy
from simulation.dataset import CameraObservation
from simulation.imu import ImuObservation
from simulation.terrain import Terrain


class FusionTests(unittest.TestCase):
    def test_static_tilt_with_earth_rate_has_no_drift(self):
        attitude = rotation_rpy(0.3, -0.2, 0.8)
        earth_rate = np.array([5.8e-5, 0, -4.4e-5])
        config = FusionConfig()
        filter_ = ErrorStateFilter((2, 3, -5), attitude, config, earth_rate_ned_rad_s=earth_rate)
        force = attitude.T @ [0, 0, -config.gravity_mps2]
        angular_rate = attitude.T @ earth_rate
        for _ in range(100):
            filter_.predict(0.02, force, angular_rate)
        np.testing.assert_allclose(filter_.position, [2, 3, -5], atol=1e-11)
        np.testing.assert_allclose(filter_.velocity, [0, 0, 0], atol=1e-11)
        np.testing.assert_allclose(filter_.body_to_ned, attitude, atol=1e-12)

    def test_constant_rate_and_body_force_match_circular_motion(self):
        config = FusionConfig()
        filter_ = ErrorStateFilter((0, 0, 0), np.eye(3), config)
        acceleration, yaw_rate = 2.0, 0.4
        for _ in range(400):
            filter_.predict(0.01, (acceleration, 0, -config.gravity_mps2), (0, 0, yaw_rate))
        yaw = 4 * yaw_rate
        np.testing.assert_allclose(filter_.body_to_ned, rotation_rpy(0, 0, yaw), atol=1e-12)
        expected_velocity = acceleration / yaw_rate * np.array([math.sin(yaw), 1 - math.cos(yaw), 0])
        np.testing.assert_allclose(filter_.velocity, expected_velocity, atol=1e-5)
        expected_position = acceleration / yaw_rate**2 * np.array([1 - math.cos(yaw), yaw - math.sin(yaw), 0])
        np.testing.assert_allclose(filter_.position, expected_position, atol=4e-5)

    def test_outlier_does_not_mutate_state_and_covariance_grows_without_vision(self):
        config = FusionConfig(initial_velocity_ned_mps=(10, 0, 0))
        filter_ = ErrorStateFilter((0, 0, 0), np.eye(3), config)
        initial = filter_.covariance.copy()
        for _ in range(50):
            filter_.predict(0.02, (0, 0, -config.gravity_mps2), (0, 0, 0))
        covariance = filter_.covariance.copy()
        position = filter_.position.copy()
        np.testing.assert_allclose(position, [10, 0, 0], atol=1e-11)
        self.assertTrue(np.all(np.diag(covariance)[:3] > np.diag(initial)[:3]))
        rejection = filter_.correct((2000, 3000, 40), np.eye(3))
        self.assertFalse(rejection.accepted)
        self.assertGreater(rejection.normalized_innovation_squared, config.innovation_gate)
        np.testing.assert_array_equal(filter_.position, position)
        np.testing.assert_array_equal(filter_.covariance, covariance)
        self.assertTrue(filter_.correct((10.1, -0.1, 0), rotation_rpy(0, 0, 0.001)).accepted)
        self.assertTrue(np.all(np.diag(filter_.covariance)[:3] < np.diag(covariance)[:3]))
        np.testing.assert_allclose(filter_.covariance, filter_.covariance.T, atol=1e-13)
        np.linalg.cholesky(filter_.covariance)

    def test_zero_motion_gaussian_position_consistency(self):
        # Independent initial and subsequent pose noise with the exact configured variance.
        config = FusionConfig(vision_position_std_m=1, innovation_gate=1e6)
        generator = np.random.default_rng(42)
        errors = []
        for _ in range(200):
            prior, measurement = generator.standard_normal((2, 3))
            filter_ = ErrorStateFilter(prior, np.eye(3), config)
            self.assertTrue(filter_.correct(measurement, np.eye(3)).accepted)
            np.testing.assert_allclose(filter_.position, (prior + measurement) / 2)
            np.testing.assert_allclose(np.diag(filter_.covariance)[:3], 0.5)
            errors.append(float(filter_.position @ np.linalg.solve(filter_.covariance[:3, :3], filter_.position)) / 3)
        self.assertTrue(0.85 < np.mean(errors) < 1.15, np.mean(errors))

    def test_periodic_poses_limit_drift_from_imu_bias(self):
        config = FusionConfig()
        fused = ErrorStateFilter((0, 0, 0), np.eye(3), config)
        inertial = ErrorStateFilter((0, 0, 0), np.eye(3), config)
        for step in range(1, 251):
            for filter_ in (fused, inertial):
                filter_.predict(0.04, (0, 0, 0.16 - config.gravity_mps2), (0, 0, 0.004))
            if step % 10 == 0:
                self.assertTrue(fused.correct((0, 0, 0), np.eye(3)).accepted)
        self.assertLess(np.linalg.norm(fused.position), 0.3)
        self.assertGreater(np.linalg.norm(inertial.position), 7.9)
        self.assertAlmostEqual(fused.accel_bias[2], 0.16, delta=0.05)
        self.assertAlmostEqual(fused.gyro_bias[2], 0.004, delta=0.0015)

    def test_invalid_inputs_fail_before_mutation(self):
        for setting in ({"camera_outages_s": [[1, 2], [1.5, 3]]}, {"gravity_mps2": 0},
                        {"gyro_noise_density": -1}, {"initial_velocity_ned_mps": [0, True, 0]}):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                FusionConfig(**setting)
        filter_ = ErrorStateFilter((0, 0, 0), np.eye(3), FusionConfig())
        with self.assertRaises(ValueError):
            filter_.predict(1, (0, 0, 0), (0, 0, 0))
        with self.assertRaises(ValueError):
            filter_.correct((0, 0, 0), -np.eye(3))
        np.testing.assert_array_equal(filter_.position, [0, 0, 0])


class FusionReplayTests(unittest.TestCase):
    def test_asynchronous_mounted_sensors_with_outage_and_rejected_pose(self):
        origin = {"datum": "WGS84", "latitude_deg": 0, "longitude_deg": 0, "ellipsoid_height_m": 0}
        camera_mount = (0.1, 0.3, -0.1)
        imu_mount = (10, -4, 3)
        manifest = {
            "world_frame": {"axes": "north_east_down", "origin": origin},
            "camera": {"mount_rpy_rad": camera_mount},
            "imu": {"settings": {"mount_rpy_deg": imu_mount}, "axes": "sensor_xyz",
                    "location": "center_of_gravity", "acceleration": "specific_force_mps2",
                    "angular_rate": "inertial_rad_s"},
        }
        config = FusionConfig(initial_velocity_ned_mps=(10, 0, 0), camera_outages_s=((0.03, 0.06),))
        image = np.zeros((10, 10), np.uint8)
        terrain = Terrain(image, 1, (0, 0), 0, 0, None, metadata={"geographic_origin": origin})
        attitude = rotation_rpy(0.3, 0.4, 0.8)
        camera_to_world = attitude @ rotation_rpy(*camera_mount) @ NADIR_CAMERA_TO_FRD
        imu_to_body = rotation_rpy(*np.deg2rad(imu_mount))
        force = tuple(imu_to_body.T @ attitude.T @ [0, 0, -config.gravity_mps2])
        rate = tuple(imu_to_body.T @ attitude.T @ [7.292115e-5, 0, 0])
        imu = [ImuObservation(tick, time, force, rate)
               for tick, time in enumerate((0.0, 0.03, 0.06, 0.09, 0.12, 0.15))]
        frame = CameraFrame(image, np.ones_like(image, bool), "valid")
        cameras = [CameraObservation(tick, time, frame, np.eye(3))
                   for tick, time in enumerate((0.0, 0.035, 0.07, 0.105, 0.14))]

        def estimate(observation):
            time = observation.timestamp_s
            north = 10 * time + (100 if time == 0.07 else 0)
            return GlobalPositionEstimate(observation.tick, time, "valid", (north, 0, -10), camera_to_world, {})

        with (TemporaryDirectory() as temporary, patch("localization.fusion_replay.read_dataset_manifest", return_value=manifest),
              patch("localization.fusion_replay.replay_imu", return_value=iter(imu)),
              patch("localization.fusion_replay.replay_camera", return_value=iter(cameras)),
              patch("localization.fusion_replay.SatelliteLocalizer") as localizer):
            directory = Path(temporary)
            self.assertFalse((directory / "ground_truth.csv").exists())
            localizer.return_value.estimate.side_effect = estimate
            output = run(directory, terrain, GlobalPositionConfig(), config, directory)
            with (output / "fused.csv").open() as stream:
                fused = list(csv.DictReader(stream))
            with (output / "vision_only.csv").open() as stream:
                vision = list(csv.DictReader(stream))
            with (output / "imu_only.csv").open() as stream:
                inertial = list(csv.DictReader(stream))

        self.assertEqual([row["status"] for row in fused],
                         ["initialized", "imu_prediction", "vision_rejected", "vision_accepted", "vision_accepted"])
        self.assertEqual([row["valid"] for row in vision], ["true", "false", "true", "true", "true"])
        self.assertAlmostEqual(float(fused[2]["seconds_since_correction"]), 0.07)
        self.assertGreater(float(fused[2]["nis"]), config.innovation_gate)
        for stream in (fused, inertial):
            np.testing.assert_allclose([float(row["north_m"]) for row in stream],
                                       [observation.timestamp_s * 10 for observation in cameras], atol=1e-12)
            np.testing.assert_allclose([float(row["down_m"]) for row in stream], -10, atol=1e-12)
