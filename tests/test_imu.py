import json
import math
import tempfile
import unittest
from pathlib import Path

import jsbsim
import numpy as np

from configuration import ImuConfig, load_config
from simulation.aircraft import Aircraft, read_ideal_imu
from simulation.imu import Imu


ROOT = Path(__file__).resolve().parents[1]
ZERO = (0.0, 0.0, 0.0)
EARTH_RATE_RAD_S = 7.292115e-5


class ImuTests(unittest.TestCase):
    def test_sensor_mount_rotates_both_axes_and_applies_bias_in_sensor_frame(self):
        imu = Imu(ImuConfig(mount_rpy_deg=(90, 0, 0), accel_bias_mps2=(0.2, -0.3, 0.5),
                            gyro_bias_rad_s=(0.001, 0, 0)), seed=42)
        observation = imu.sample(0, 0.0, (0, 0, -9.80665), (0.3, -0.4, 0.5))

        self.assertEqual((observation.tick, observation.timestamp_s), (0, 0.0))
        np.testing.assert_allclose(observation.specific_force_mps2, (0.2, -10.10665, 0.5), atol=1e-12)
        np.testing.assert_allclose(observation.angular_velocity_rad_s, (0.301, 0.5, 0.4), atol=1e-12)

    def test_ideal_static_and_constant_motion_readings(self):
        imu = Imu(ImuConfig(), seed=0)
        static = imu.sample(0, 0, (0, 0, -9.80665), (EARTH_RATE_RAD_S, 0, 0))
        motion = imu.sample(3, 0.03, (0, 0, -9.80665), (0, 0, 0.25))

        self.assertEqual(static.specific_force_mps2, (0, 0, -9.80665))
        self.assertEqual(static.angular_velocity_rad_s, (EARTH_RATE_RAD_S, 0, 0))
        self.assertEqual(motion.specific_force_mps2, static.specific_force_mps2)
        self.assertEqual(motion.angular_velocity_rad_s, (0, 0, 0.25))

    def test_white_noise_matches_configured_axis_strengths(self):
        std = (0.07, 0.12, 0.03)
        imu = Imu(ImuConfig(accel_noise_std_mps2=std), seed=62)
        samples = [imu.sample(tick, tick / 50, ZERO, ZERO) for tick in range(1200)]
        measured = np.array([sample.specific_force_mps2 for sample in samples])

        np.testing.assert_allclose(measured.std(axis=0), std, rtol=0.1)
        np.testing.assert_allclose(measured.mean(axis=0) / std, ZERO, atol=0.1)
        self.assertTrue(all(sample.angular_velocity_rad_s == ZERO for sample in samples))

    def test_bias_walk_uses_actual_intervals_and_is_independent_of_white_noise(self):
        config = ImuConfig(gyro_bias_walk_rad_s_per_sqrt_s=(1, 0, 0))
        long = Imu(config, seed=73)
        short = Imu(config, seed=73)
        noisy = Imu(ImuConfig(gyro_bias_walk_rad_s_per_sqrt_s=(1, 0, 0), gyro_noise_std_rad_s=(0.5, 0, 0)), seed=73)
        white = Imu(ImuConfig(gyro_noise_std_rad_s=(0.5, 0, 0)), seed=73)
        for sensor in (long, short, noisy, white):
            first = sensor.sample(0, 0, ZERO, ZERO)
            self.assertEqual(first.specific_force_mps2, ZERO)
        self.assertEqual(Imu(config, seed=24).sample(0, 0, ZERO, ZERO).angular_velocity_rad_s, ZERO)

        full = long.sample(5, 1, ZERO, ZERO).angular_velocity_rad_s[0]
        quarter = short.sample(5, 0.25, ZERO, ZERO).angular_velocity_rad_s[0]
        self.assertNotEqual(full, 0)
        self.assertAlmostEqual(quarter, full / 2, places=14)
        combined = noisy.sample(5, 1, ZERO, ZERO).angular_velocity_rad_s[0]
        self.assertAlmostEqual(combined, full + white.sample(5, 1, ZERO, ZERO).angular_velocity_rad_s[0], places=14)

        # Subtract a run experiencing the same second increment to verify accumulated bias.
        second_only = Imu(config, seed=73)
        second_only.sample(5, 1, ZERO, ZERO)
        next_increment = second_only.sample(6, 2, ZERO, ZERO).angular_velocity_rad_s[0]
        self.assertAlmostEqual(long.sample(6, 2, ZERO, ZERO).angular_velocity_rad_s[0], full + next_increment, places=14)

    def test_noise_and_walk_sequences_reproduce_for_the_same_seed(self):
        config = ImuConfig(accel_noise_std_mps2=(0.1, 0.2, 0.3), gyro_bias_walk_rad_s_per_sqrt_s=(0.01, 0.02, 0.03))

        def sample(seed):
            imu = Imu(config, seed=seed)
            return [imu.sample(index, index / 37, ZERO, ZERO) for index in range(6)]

        self.assertEqual(sample(42), sample(42))
        self.assertNotEqual(sample(42), sample(43))

    def test_invalid_samples_leave_timeline_intact(self):
        imu = Imu(ImuConfig(), seed=0)
        imu.sample(0, 0.0, ZERO, ZERO)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            imu.sample(0, 0.2, ZERO, ZERO)
        with self.assertRaisesRegex(ValueError, "non-negative and finite"):
            imu.sample(1, math.nan, ZERO, ZERO)
        with self.assertRaisesRegex(ValueError, "two finite three-axis vectors"):
            imu.sample(1, 0.2, (0, 0, math.inf), ZERO)

        self.assertEqual(imu.sample(1, 0.1, ZERO, ZERO).tick, 1)

    def test_imu_configuration_validates_axes_and_sampling_rate(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "simulation.json"
        sample = json.loads((ROOT / "config/dataset_imu_demo.json").read_text(encoding="utf-8"))
        valid = sample["dataset"]["imu"]
        path.write_text(json.dumps(sample), encoding="utf-8")
        self.assertEqual(load_config(path).dataset.imu.accel_bias_mps2, (0.02, -0.03, 0.04))

        invalid = (
            ({"accel_noise_std_mps2": [0, -1, 0]}, "non-negative"),
            ({"gyro_bias_walk_rad_s_per_sqrt_s": [0, math.inf, 0]}, "must be a finite number"),
            ({"mount_rpy_deg": [0, 1]}, "three values"),
            ({"gyro_bias_rad_s": [True, 1, 0]}, "must be a finite number"),
            ({"gyro_bias": [0, 0, 0]}, "unknown IMU settings"),
        )
        for value, message in invalid:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                sample["dataset"]["imu"] = value
                path.write_text(json.dumps(sample), encoding="utf-8")
                load_config(path)
        sample["dataset"]["imu"] = valid
        del sample["update_rates_hz"]["imu"]
        path.write_text(json.dumps(sample), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"requires 'update_rates_hz\.imu'"):
            load_config(path)


class JsbsimImuTests(unittest.TestCase):
    def test_parked_aircraft_senses_support_force_and_earth_rotation(self):
        fdm = jsbsim.FGFDMExec(None)
        fdm.set_debug_level(0)
        self.assertTrue(fdm.load_model("c172p"))
        fdm.set_dt(0.01)
        fdm["ic/lat-geod-deg"] = 0.0
        fdm["ic/long-gc-deg"] = 0.0
        fdm["ic/h-agl-ft"] = 4.0
        fdm["ic/vt-fps"] = 0.0
        for wheel in ("center", "left", "right"):
            fdm[f"fcs/{wheel}-brake-cmd-norm"] = 1.0
        self.assertTrue(fdm.run_ic())
        for _ in range(600):
            self.assertTrue(fdm.run())
        accel, rate = read_ideal_imu(fdm)

        self.assertLess(fdm["velocities/vg-fps"], 1e-4)
        self.assertAlmostEqual(math.hypot(*accel), 9.78, delta=0.06)
        self.assertLess(accel[2], -9.5)
        self.assertAlmostEqual(math.hypot(*rate), EARTH_RATE_RAD_S, delta=1e-7)

    def test_trimmed_cruise_and_commanded_roll(self):
        config = load_config(ROOT / "config/dataset_imu_demo.json")
        aircraft = Aircraft(config.aircraft, config.timestep_s, config.random_seed)
        initial = aircraft.state()
        for _ in range(100):
            state = aircraft.step()
        accel, rate = aircraft.imu_inputs()
        self.assertAlmostEqual(math.hypot(*state.velocity_ned_mps), math.hypot(*initial.velocity_ned_mps), delta=0.1)
        self.assertAlmostEqual(math.hypot(*accel), 9.8, delta=0.1)
        self.assertLess(accel[2], -9.5)
        self.assertLess(math.hypot(*rate), 0.001)

        aircraft.set_controls(aileron=0.25)
        for _ in range(50):
            state = aircraft.step()
        _, inertial = aircraft.imu_inputs()
        self.assertGreater(state.attitude_rpy_rad[0] - initial.attitude_rpy_rad[0], 0.04)
        self.assertGreater(inertial[0], 0.1)
        earth_rate = math.dist(inertial, state.angular_velocity_body_rad_s)
        self.assertAlmostEqual(earth_rate, EARTH_RATE_RAD_S, delta=1e-9)
