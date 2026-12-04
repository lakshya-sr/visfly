import math
import unittest
from dataclasses import replace
from dataclasses import astuple, replace
from pathlib import Path

from configuration import AileronCommand, load_config
from simulation.aircraft import RASCAL_MODEL, Aircraft


CONFIG = load_config(Path(__file__).resolve().parents[1] / "config" / "simulation.json")


class AircraftTests(unittest.TestCase):
    def make_aircraft(self, **initial_conditions):
        config = replace(CONFIG.aircraft, **initial_conditions)
        return Aircraft(config, CONFIG.timestep_s, CONFIG.random_seed)

    def test_initial_state_uses_configured_position_heading_and_si_units(self):
        state = self.make_aircraft().state()

        self.assertEqual(state.timestamp_s, 0.0)
        self.assertEqual(state.position_ned_m, (0.0, 0.0, 0.0))
        self.assertAlmostEqual(state.latitude_rad, math.radians(37.0), places=10)
        self.assertAlmostEqual(state.longitude_rad, math.radians(-122.0), places=10)
        self.assertAlmostEqual(state.altitude_m, 800.0, places=6)
        self.assertAlmostEqual(state.attitude_rpy_rad[2], math.radians(25.0), places=8)
        north, east, down = state.velocity_ned_mps
        self.assertAlmostEqual(north, 45.0 * math.cos(math.radians(25.0)), delta=0.01)
        self.assertAlmostEqual(east, 45.0 * math.sin(math.radians(25.0)), delta=0.01)
        self.assertAlmostEqual(down, 0.0, delta=0.01)

    def test_rascal_trims_and_flies_at_rc_cruise_speed(self):
        conditions = dict(model=RASCAL_MODEL, latitude_deg=18.67, longitude_deg=73.89,
                          heading_deg=0, true_airspeed_mps=22, altitude_m=80)
        first, second = (self.make_aircraft(**conditions) for _ in range(2))
        self.assertEqual(first.state(), second.state())
        self.assertEqual(first.state().timestamp_s, 0.0)
        self.assertAlmostEqual(first.true_airspeed_mps(), 22, delta=0.05)
        for _ in range(500):
            state = first.step()
            self.assertEqual(state, second.step())
        self.assertAlmostEqual(state.timestamp_s, 5, places=10)
        self.assertAlmostEqual(state.altitude_m, 80, delta=0.25)
        self.assertAlmostEqual(state.position_ned_m[0], 110, delta=0.5)
        first.set_controls(aileron=0.2)
        for _ in range(10):
            state = first.step()
        self.assertGreater(state.angular_velocity_body_rad_s[0], 0.15)

    def test_short_flight_is_finite_and_position_agrees_with_velocity(self):
        aircraft = self.make_aircraft()
        previous = aircraft.state()
        displacement = [0.0, 0.0, 0.0]
        for step in range(1, 1001):
            state = aircraft.step()
            dt = state.timestamp_s - previous.timestamp_s
            self.assertAlmostEqual(dt, CONFIG.timestep_s, places=12)
            self.assertAlmostEqual(state.timestamp_s, step * CONFIG.timestep_s, places=10)
            timestamp, latitude, longitude, altitude, position, velocity, attitude, rates = astuple(state)
            self.assertTrue(all(map(math.isfinite, (
                timestamp, latitude, longitude, altitude, *position, *velocity, *attitude, *rates,
            ))))
            self.assertLess(abs(altitude - CONFIG.aircraft.altitude_m), 10.0)
            self.assertLess(abs(math.hypot(*velocity) - CONFIG.aircraft.true_airspeed_mps), 5.0)
            self.assertLess(abs(attitude[0]), 0.1)
            for axis in range(3):
                displacement[axis] += dt * (previous.velocity_ned_mps[axis] + velocity[axis]) / 2
            previous = state

        self.assertGreater(state.position_ned_m[0], 350.0)
        self.assertGreater(state.position_ned_m[1], 150.0)
        for position, integrated in zip(state.position_ned_m, displacement):
            self.assertAlmostEqual(position, integrated, delta=0.02)

    def test_longitude_wrap_preserves_eastward_displacement(self):
        aircraft = self.make_aircraft(longitude_deg=179.9999, heading_deg=90.0)
        for _ in range(100):
            state = aircraft.step()

        self.assertLess(state.longitude_rad, 0)
        north, east, _ = state.position_ned_m
        self.assertAlmostEqual(north, 0.0, delta=0.05)
        self.assertAlmostEqual(east, 45.0, delta=0.05)

    def test_repeated_runs_produce_identical_states(self):
        first = self.make_aircraft()
        second = self.make_aircraft()
        self.assertEqual(first.state(), second.state())
        for _ in range(1000):
            self.assertEqual(first.step(), second.step())

    def test_basic_controls_affect_the_flight_state(self):
        aircraft = self.make_aircraft()
        aircraft.set_controls(aileron=0.25, elevator=0.05, rudder=0.01, throttle=0.75)
        for _ in range(50):
            state = aircraft.step()

        self.assertGreater(state.attitude_rpy_rad[0], 0.04)
        self.assertGreater(state.angular_velocity_body_rad_s[0], 0.1)

        for name, value in (("aileron", 1.1), ("elevator", -1.1), ("rudder", math.nan), ("throttle", -0.1)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                aircraft.set_controls(**{name: value})

    def test_rejects_invalid_timestep_before_starting_jsbsim(self):
        for timestep in (0, -0.01, math.inf, math.nan):
            with self.subTest(timestep=timestep), self.assertRaisesRegex(ValueError, "timestep_s"):
                Aircraft(CONFIG.aircraft, timestep, CONFIG.random_seed)

    def test_scheduled_aileron_applies_after_the_command_tick(self):
        normal = self.make_aircraft()
        config = replace(CONFIG.aircraft, aileron_schedule=(AileronCommand(10, 0.25),))
        maneuver = Aircraft(config, CONFIG.timestep_s, CONFIG.random_seed)
        self.assertEqual(normal.state(), maneuver.state())
        for _ in range(10):
            self.assertEqual(normal.step(), maneuver.step())
        for _ in range(50):
            straight, banked = normal.step(), maneuver.step()
        self.assertGreater(banked.attitude_rpy_rad[0] - straight.attitude_rpy_rad[0], 0.04)
