import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from configuration import load_config
from localization.odometry import OdometryConfig, VisualOdometry, plane_motion
from simulation.camera import CameraFrame
from simulation.coordinates import rotation_rpy
from simulation.dataset import CameraObservation
from simulation.flight_dataset import run_dataset


ROOT = Path(__file__).resolve().parents[1]
INTRINSICS = np.array(((100.0, 0.0, 79.5), (0.0, 100.0, 59.5), (0.0, 0.0, 1.0)))


class PlaneMotionTests(unittest.TestCase):
    def test_known_tilted_plane_motion_and_arbitrary_homography_sign(self):
        intrinsic = INTRINSICS.copy()
        intrinsic[0, 1] = 3.0
        normal = np.array((0.15, -0.25, 1.0))
        normal /= np.linalg.norm(normal)
        expected_rotation = rotation_rpy(0.03, -0.07, 0.14)
        expected_translation = np.array((-0.035, 0.009, 0.07))
        source = np.array([(x, y) for x in (20, 60, 100, 140) for y in (10, 50, 100)], dtype=float)
        rays = np.column_stack((source, np.ones(len(source)))) @ np.linalg.inv(intrinsic).T
        points = rays / (rays @ normal)[:, None]
        target_homogeneous = (points @ expected_rotation.T + expected_translation) @ intrinsic.T
        target = target_homogeneous[:, :2] / target_homogeneous[:, 2, None]
        homography = -2.3 * intrinsic @ (expected_rotation + np.outer(expected_translation, normal)) @ np.linalg.inv(intrinsic)

        rotation, translation, error = plane_motion(homography, intrinsic, normal, source, target)

        np.testing.assert_allclose(rotation, expected_rotation, atol=1e-12)
        np.testing.assert_allclose(translation, expected_translation, atol=1e-12)
        np.testing.assert_allclose(error, 0, atol=1e-10)

    def test_degenerate_plane_tangents_are_rejected(self):
        points = np.array(((20, 20), (60, 20), (20, 60), (60, 60)), dtype=float)
        normalized = np.diag((1.0, 0.0, 1.0))
        homography = INTRINSICS @ normalized @ np.linalg.inv(INTRINSICS)
        with self.assertRaisesRegex(ValueError, "degenerate plane-tangent"):
            plane_motion(homography, INTRINSICS, np.array((0.0, 0.0, 1.0)), points, points)


class VisualOdometryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.texture = np.full((120, 160), 80, dtype=np.uint8)
        for x, y in rng.integers((8, 8), (152, 112), size=(200, 2)):
            cv2.circle(self.texture, (int(x), int(y)), int(rng.integers(1, 4)), int(rng.integers(95, 255)), -1)
        self.metric = OdometryConfig(initial_plane_distance_m=40, essential_diagnostic=False)

    def observation(self, tick, east=0.0, distance=40.0, *, image=None, mask=None):
        source = self.texture if image is None else image
        height, width = source.shape
        scale = 40 / distance
        cx, cy = INTRINSICS[0, 2], INTRINSICS[1, 2]
        transform = np.array(((scale, 0.0, (1 - scale) * cx - east * 100 / distance),
                              (0.0, scale, (1 - scale) * cy)))
        warped = cv2.warpAffine(source, transform, (width, height), flags=cv2.INTER_LINEAR)
        if mask is None:
            mask = cv2.warpAffine(np.ones_like(source), transform, (width, height), flags=cv2.INTER_NEAREST) != 0
        status = "valid" if mask.all() else "partial" if mask.any() else "outside_terrain"
        return CameraObservation(tick, tick * 0.1, CameraFrame(warped, mask, status), INTRINSICS)

    def test_stationary_frames_have_zero_translation_and_fixed_orientation(self):
        estimator = VisualOdometry(self.metric)
        estimates = [estimator.update(self.observation(tick)) for tick in range(5)]

        self.assertEqual([estimate.status for estimate in estimates], ["initialized", *("stationary",) * 4])
        self.assertTrue(all(estimate.position_ned == (0.0, 0.0, 0.0) for estimate in estimates))
        self.assertTrue(all(estimate.camera_to_ned == estimates[0].camera_to_ned for estimate in estimates))

    def test_known_camera_translation_is_metric_or_normalized_by_initial_distance(self):
        observations = [self.observation(tick, east=1.6 * tick) for tick in range(3)]
        metric = VisualOdometry(self.metric)
        normalized = VisualOdometry(replace(self.metric, initial_plane_distance_m=None))
        first = [metric.update(obs) for obs in observations]
        second = [normalized.update(obs) for obs in observations]

        for tick, (metres, units) in enumerate(zip(first, second)):
            self.assertTrue(metres.valid and units.valid)
            self.assertEqual(metres.position_units, "m")
            self.assertEqual(units.position_units, "initial_plane_distance")
            np.testing.assert_allclose(metres.position_ned, (0, 1.6 * tick, 0), atol=0.04)
            np.testing.assert_allclose(np.array(units.position_ned) * 40, metres.position_ned, atol=1e-10)

    def test_plane_distance_updates_after_a_change_in_height(self):
        estimator = VisualOdometry(self.metric)
        estimator.update(self.observation(0))
        descended = estimator.update(self.observation(1, distance=36))
        translated = estimator.update(self.observation(2, distance=36, east=2.16))

        self.assertTrue(descended.valid and translated.valid)
        np.testing.assert_allclose(descended.position_ned, (0, 0, 4), atol=0.08)
        np.testing.assert_allclose(translated.position_ned, (0, 2.16, 4), atol=0.08)

    def test_descent_does_not_introduce_lateral_drift_at_larger_scale_change(self):
        estimator = VisualOdometry(self.metric)
        estimator.update(self.observation(0))
        descended = estimator.update(self.observation(1, distance=35))
        translated = estimator.update(self.observation(2, distance=35, east=2.1))

        self.assertTrue(descended.valid and translated.valid)
        np.testing.assert_allclose(descended.position_ned, (0, 0, 5), atol=0.08)
        np.testing.assert_allclose(translated.position_ned, (0, 2.1, 5), atol=0.08)

    def test_failed_frames_are_explicit_and_recovery_uses_last_accepted_frame(self):
        estimator = VisualOdometry(self.metric)
        self.assertTrue(estimator.update(self.observation(0)).valid)
        invalid = estimator.update(self.observation(1, mask=np.zeros_like(self.texture, dtype=bool)))
        blank = estimator.update(self.observation(2, image=np.zeros_like(self.texture)))
        recovered = estimator.update(self.observation(3, east=1.6))

        self.assertEqual(invalid.status, "no_valid_image_region")
        self.assertEqual(blank.status, "insufficient_features")
        for failed in (invalid, blank):
            self.assertFalse(failed.valid)
            self.assertIsNone(failed.position_ned)
        self.assertTrue(recovered.valid)
        self.assertEqual(recovered.diagnostics["reference_tick"], 0)
        np.testing.assert_allclose(recovered.position_ned, (0, 1.6, 0), atol=0.04)

    def test_essential_diagnostic_is_reproducible_and_does_not_drive_trajectory(self):
        observations = [self.observation(tick, east=1.6 * tick) for tick in range(4)]
        deterministic = replace(self.metric, essential_diagnostic=True)

        def run(config):
            estimator = VisualOdometry(config)
            return [estimator.update(observation) for observation in observations]

        diagnosed = run(deterministic)
        self.assertEqual(diagnosed, run(deterministic))
        self.assertEqual([estimate.position_ned for estimate in diagnosed], [estimate.position_ned for estimate in run(self.metric)])
        self.assertTrue(all("essential_status" in estimate.diagnostics for estimate in diagnosed[1:]))

    def test_invalid_timeline_and_changed_geometry_are_reported(self):
        estimator = VisualOdometry(self.metric)
        estimator.update(self.observation(0))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            estimator.update(self.observation(0))
        observation = self.observation(1)
        changed = estimator.update(replace(observation, intrinsic_matrix=INTRINSICS @ np.diag((1.1, 1.1, 1))))
        self.assertEqual(changed.status, "camera_geometry_changed")
        self.assertFalse(changed.valid)


class OdometryDatasetTests(unittest.TestCase):
    def test_camera_only_cli_replay_and_metric_evaluation(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = load_config(ROOT / "config" / "dataset_demo.json")
        recording = run_dataset(replace(config, duration_s=0.3, output_dir=directory,
                                        dataset=replace(config.dataset, record_video=False)))
        camera_only = directory / "camera_only"
        camera_only.mkdir()
        for name in ("metadata.json", "camera.csv"):
            shutil.copyfile(recording / name, camera_only / name)
        for name in ("frames", "masks"):
            shutil.copytree(recording / name, camera_only / name)
        block_dynamics = """
import builtins
import runpy
import sys

original_import = builtins.__import__
def camera_only_import(name, *args, **kwargs):
    if name.split('.')[0] == 'jsbsim' or name in ('simulation.aircraft', 'simulation.engine'):
        raise AssertionError('simulator imported during visual odometry')
    return original_import(name, *args, **kwargs)
builtins.__import__ = camera_only_import
runpy.run_module('localization', run_name='__main__', alter_sys=True)
"""
        env = {key: val for key, val in os.environ.items() if key not in ("DISPLAY", "WAYLAND_DISPLAY")}
        run = subprocess.run(
            [sys.executable, "-c", block_dynamics, "--dataset", str(camera_only),
             "--config", str(ROOT / "config" / "odometry_demo.json"), "--output-dir", str(directory)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        [result] = directory.glob("odometry_*")
        with (result / "estimates.csv").open(newline="", encoding="utf-8") as stream:
            estimates = list(csv.DictReader(stream))
        self.assertEqual([int(row["tick"]) for row in estimates], [0, 7, 14, 20, 27])
        self.assertTrue(all(row["valid"] == "true" for row in estimates))
        self.assertTrue(all(math.isfinite(float(row["runtime_ms"])) for row in estimates))
        evaluation = subprocess.run(
            [sys.executable, "-m", "evaluation", "--ground-truth", str(recording / "ground_truth.csv"),
             "--expected-timestamps", str(camera_only / "camera.csv"), "--estimates", str(result / "estimates.csv"),
             "--no-plots", "--output-dir", str(directory)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(evaluation.returncode, 0, evaluation.stderr)
        [report] = directory.glob("evaluation_*")
        summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["success_rate"], 1.0)
        self.assertLess(summary["position_error"]["max_m"], 1.0)
