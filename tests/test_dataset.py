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

from configuration import CameraEffectsConfig, ImuConfig, load_config
from simulation.dataset import replay_camera, replay_imu
from simulation.flight_dataset import run_dataset


ROOT = Path(__file__).resolve().parents[1]


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        example = load_config(ROOT / "config" / "dataset_demo.json")
        self.config = replace(
            example, duration_s=0.239, output_dir=self.root,
            dataset=replace(example.dataset, record_video=False),
        )

    def assert_same_observations(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for first, second in zip(actual, expected):
            self.assertEqual((first.tick, first.timestamp_s, first.frame.status),
                             (second.tick, second.timestamp_s, second.frame.status))
            np.testing.assert_array_equal(first.frame.image, second.frame.image)
            np.testing.assert_array_equal(first.frame.valid_mask, second.frame.valid_mask)
            np.testing.assert_array_equal(first.intrinsic_matrix, second.intrinsic_matrix)

    def replay_cli_without_dynamics(self, directory, flag):
        environment = {key: val for key, val in os.environ.items() if key not in ("DISPLAY", "WAYLAND_DISPLAY")}
        check_imports = """
import builtins
import runpy
import sys

original_import = builtins.__import__
def sensor_only_import(name, *args, **kwargs):
    if name == 'jsbsim' or name.startswith('jsbsim.') or name == 'simulation.aircraft':
        raise AssertionError('flight dynamics imported during replay')
    return original_import(name, *args, **kwargs)
builtins.__import__ = sensor_only_import
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        return subprocess.run(
            [sys.executable, "-c", check_imports, str(ROOT / "main.py"), flag, str(directory)],
            cwd=ROOT, env=environment, capture_output=True, text=True, timeout=10,
        )

    def test_camera_and_truth_share_ticks_and_replay_matches_live(self):
        live = []
        run = run_dataset(self.config, live.append)

        self.assertEqual([obs.tick for obs in live], [0, 7, 14, 20])
        self.assertEqual([obs.timestamp_s for obs in live], [0.0, 0.07, 0.14, 0.20])
        with (run / "ground_truth.csv").open(newline="", encoding="utf-8") as stream:
            truth = list(csv.DictReader(stream))
        self.assertEqual(len(truth), 24)
        for obs in live:
            self.assertEqual(int(truth[obs.tick]["tick"]), obs.tick)
            self.assertEqual(float(truth[obs.tick]["timestamp_s"]), obs.timestamp_s)
        self.assertEqual(len(list((run / "frames").glob("*.png"))), 4)
        self.assertEqual(len(list((run / "masks").glob("*.png"))), 4)
        self.assertGreater(float(truth[-1]["north_m"]), 9)
        self.assertAlmostEqual(float(truth[0]["down_m"]), -180.0, delta=0.01)
        self.assertEqual(load_config(run / "config.json"), self.config)

        camera_only = self.root / "camera_only"
        camera_only.mkdir()
        for name in ("metadata.json", "camera.csv"):
            shutil.copyfile(run / name, camera_only / name)
        for name in ("frames", "masks"):
            shutil.copytree(run / name, camera_only / name)
        self.assert_same_observations(list(replay_camera(camera_only)), live)

        replay = self.replay_cli_without_dynamics(camera_only, "--replay")
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertIn("Replayed 4 camera observations", replay.stderr)

    def test_imu_timestamps_align_with_camera_and_truth_and_replay_without_dynamics(self):
        imu = ImuConfig(accel_noise_std_mps2=(0.05, 0.03, 0.09), gyro_bias_walk_rad_s_per_sqrt_s=(0.002, 0, 0))
        config = replace(self.config, update_rates_hz={"camera": 15, "imu": 40}, dataset=replace(self.config.dataset, imu=imu))
        live = []
        run = run_dataset(config, on_imu_observation=live.append)

        self.assertEqual([sample.tick for sample in live], [0, 3, 5, 8, 10, 13, 15, 18, 20, 23])
        self.assertEqual([sample.timestamp_s for sample in live], [0.0, 0.03, 0.05, 0.08, 0.10, 0.13, 0.15, 0.18, 0.20, 0.23])
        with (run / "ground_truth.csv").open(newline="", encoding="utf-8") as stream:
            truth_times = {int(row["tick"]): float(row["timestamp_s"]) for row in csv.DictReader(stream)}
        camera_times = {sample.tick: sample.timestamp_s for sample in replay_camera(run)}
        for sample in live:
            self.assertEqual(truth_times[sample.tick], sample.timestamp_s)
            if sample.tick in camera_times:
                self.assertEqual(camera_times[sample.tick], sample.timestamp_s)

        self.assertEqual(list(replay_imu(run)), live)
        repeated = run_dataset(config)
        self.assertEqual((run / "imu.csv").read_bytes(), (repeated / "imu.csv").read_bytes())
        self.assertEqual(load_config(run / "config.json").dataset.imu, imu)
        imu_only = self.root / "imu_only"
        imu_only.mkdir()
        for name in ("metadata.json", "imu.csv"):
            shutil.copyfile(run / name, imu_only / name)
        self.assertEqual(list(replay_imu(imu_only)), live)
        replay = self.replay_cli_without_dynamics(imu_only, "--replay-imu")
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertIn("Replayed 10 IMU observations", replay.stderr)

    def test_control_callback_runs_after_sensors_and_affects_next_step(self):
        config = replace(self.config, update_rates_hz={"camera": 15, "imu": 40, "navigation": 20},
                         dataset=replace(self.config.dataset, imu=ImuConfig()))
        events = []

        def control(timestamp):
            events.append((timestamp, "control"))
            return 0.1, -0.05

        controlled = run_dataset(
            config, lambda sample: events.append((sample.timestamp_s, "camera")),
            on_imu_observation=lambda sample: events.append((sample.timestamp_s, "imu")), control_offsets=control,
        )
        straight = run_dataset(config)
        self.assertEqual(events[:3], [(0, "imu"), (0, "camera"), (0, "control")])
        self.assertEqual([time for time, kind in events if kind == "control"], [0, 0.05, 0.10, 0.15, 0.20])
        with ((controlled / "ground_truth.csv").open() as left,
              (straight / "ground_truth.csv").open() as right):
            driven, undriven = list(csv.DictReader(left)), list(csv.DictReader(right))
        self.assertEqual(driven[0], undriven[0])
        self.assertGreater(float(driven[-1]["roll_rad"]), float(undriven[-1]["roll_rad"]))
        self.assertGreater(float(driven[-1]["pitch_rad"]), float(undriven[-1]["pitch_rad"]))

    def test_imu_replay_reports_missing_stream_and_corrupt_measurement(self):
        baseline = run_dataset(self.config)
        with self.assertRaisesRegex(ValueError, "does not contain IMU observations"):
            next(replay_imu(baseline))

        config = replace(self.config, update_rates_hz={"camera": 15, "imu": 40}, dataset=replace(self.config.dataset, imu=ImuConfig()))
        path = run_dataset(config)
        imu_csv = path / "imu.csv"
        lines = imu_csv.read_text(encoding="utf-8").splitlines()
        sample = lines[1].split(",")
        sample[2] = "nan"
        lines[1] = ",".join(sample)
        imu_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-finite IMU measurement at tick 0"):
            next(replay_imu(path))

    def test_repeated_runs_match_and_recording_can_be_disabled(self):
        expected = []
        first = run_dataset(self.config, expected.append)
        second = run_dataset(self.config)
        for path in first.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (second / path.relative_to(first)).read_bytes())

        live = []
        disabled = replace(self.config, dataset=replace(self.config.dataset, record_frames=False))
        third = run_dataset(disabled, live.append)
        self.assert_same_observations(live, expected)
        for name in ("camera.csv", "ground_truth.csv"):
            self.assertEqual((first / name).read_bytes(), (third / name).read_bytes())
        self.assertFalse((third / "frames").exists())
        self.assertFalse((third / "masks").exists())
        self.assertFalse((third / "preview.mp4").exists())
        with self.assertRaisesRegex(ValueError, "lossless frame recording was disabled"):
            next(replay_camera(third))

    def test_camera_effects_are_seeded_and_recorded_without_changing_truth_or_masks(self):
        effects = CameraEffectsConfig(noise_std_dn=12, brightness_range_dn=15, gaussian_sigma_px=1)
        config = replace(self.config, dataset=replace(self.config.dataset, imperfections=effects))
        baseline = run_dataset(self.config)
        live = []
        degraded = run_dataset(config, live.append)
        replay = list(replay_camera(degraded))
        self.assert_same_observations(replay, live)
        self.assert_same_observations(list(replay_camera(run_dataset(config))), live)
        for clean, affected in zip(replay_camera(baseline), replay):
            self.assertFalse(np.array_equal(clean.frame.image, affected.frame.image))
            np.testing.assert_array_equal(clean.frame.valid_mask, affected.frame.valid_mask)
        for name in ("ground_truth.csv", "camera.csv"):
            self.assertEqual((degraded / name).read_bytes(), (baseline / name).read_bytes())
        first = json.loads((baseline / "metadata.json").read_text())
        second = json.loads((degraded / "metadata.json").read_text())
        self.assertEqual(first["terrain"], second["terrain"])
        self.assertEqual(second["camera"]["imperfections"]["noise_std_dn"], 12)
        self.assertEqual(load_config(degraded / "config.json").dataset.imperfections, effects)

    def test_invalid_views_are_kept_and_replay_reports_corruption(self):
        source = json.loads(self.config.dataset.terrain_metadata.read_text(encoding="utf-8"))
        terrain_metadata = self.root / "outside.json"
        terrain_metadata.write_text(json.dumps({**source, "pixel_00_ne_m": [2000, 2000]}), encoding="utf-8")
        config = replace(self.config, dataset=replace(self.config.dataset, terrain_metadata=terrain_metadata))
        run = run_dataset(config)
        frames = list(replay_camera(run))
        self.assertEqual(len(frames), 4)
        for obs in frames:
            self.assertEqual(obs.frame.status, "outside_terrain")
            self.assertFalse(obs.frame.image.any())
            self.assertFalse(obs.frame.valid_mask.any())

        path = run / "camera.csv"
        original = path.read_text(encoding="utf-8")
        path.write_text(original.replace("7,0.07", "7,0.071"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unexpected tick, timestamp or row count"):
            list(replay_camera(run))
        path.write_text(original, encoding="utf-8")
        (run / "masks" / "00000007.png").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "missing.*00000007.png"):
            list(replay_camera(run))

    def test_world_pose_uses_terrain_basis_at_an_offset_longitude(self):
        metadata = json.loads(self.config.dataset.terrain_metadata.read_text(encoding="utf-8"))
        metadata["geographic_origin"].update(latitude_deg=0, longitude_deg=0)
        path = self.root / "equatorial.json"
        path.write_text(json.dumps(metadata), encoding="utf-8")
        aircraft = replace(self.config.aircraft, latitude_deg=0, longitude_deg=0.001)
        config = replace(self.config, aircraft=aircraft, dataset=replace(self.config.dataset, terrain_metadata=path))
        run = run_dataset(config)
        with (run / "ground_truth.csv").open(newline="", encoding="utf-8") as stream:
            truth = next(csv.DictReader(stream))
        longitude = math.radians(0.001)
        earth_radius, radial_distance = 6_378_137.0, 6_378_137.0 + 180
        self.assertAlmostEqual(float(truth["east_m"]), radial_distance * math.sin(longitude), places=6)
        self.assertAlmostEqual(float(truth["down_m"]), earth_radius - radial_distance * math.cos(longitude), places=6)
        pitch, yaw = (float(truth[f"{angle}_rad"]) for angle in ("pitch", "yaw"))
        local_east, local_down = math.sin(yaw) * math.cos(pitch), -math.sin(pitch)
        fixed_east = math.cos(longitude) * local_east - math.sin(longitude) * local_down
        self.assertAlmostEqual(float(truth["body_to_world_10"]), fixed_east, places=12)

    def test_video_preview_preserves_frame_count_with_odd_dimensions(self):
        camera = self.root / "odd_camera.json"
        camera.write_text(json.dumps({"width_px": 65, "height_px": 49, "horizontal_fov_deg": 70}), encoding="utf-8")
        config = replace(self.config, dataset=replace(
            self.config.dataset, camera_config=camera, record_video=True, record_frames=False,
        ))
        run = run_dataset(config)
        preview = cv2.VideoCapture(str(run / "preview.mp4"))
        self.addCleanup(preview.release)
        self.assertTrue(preview.isOpened())
        decoded = 0
        while True:
            ok, image = preview.read()
            if not ok:
                break
            self.assertEqual(image.shape, (50, 66, 3))
            decoded += 1
        self.assertEqual(decoded, 4)
        self.assertFalse((run / "frames").exists())

    def test_failed_run_does_not_publish_a_complete_manifest(self):
        def stop_after_second_sample(observation):
            if observation.tick == 7:
                raise RuntimeError("observation consumer failed")

        with self.assertRaisesRegex(RuntimeError, "observation consumer failed"):
            run_dataset(self.config, stop_after_second_sample)

        [incomplete] = self.root.glob("run_*")
        self.assertFalse((incomplete / "metadata.json").exists())
        with self.assertRaisesRegex(FileNotFoundError, "metadata.json"):
            next(replay_camera(incomplete))
