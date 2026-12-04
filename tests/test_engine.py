import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from configuration import SimulationConfig, load_config
from simulation.engine import SimulationEngine


class StubAircraft:
    def __init__(self, timestep_s):
        self.timestep_s = timestep_s
        self.steps = 0

    def state(self):
        return SimpleNamespace(timestamp_s=self.steps * self.timestep_s)

    def step(self):
        self.steps += 1
        return self.state()


class EngineTests(unittest.TestCase):
    def test_runs_the_exact_whole_step_count_without_using_wall_clock(self):
        config = SimulationConfig(0.3, 0.1, 0, Path("outputs"))
        engine = SimulationEngine(config)
        aircraft = StubAircraft(config.timestep_s)

        with (
            patch("time.sleep", side_effect=AssertionError("wall-clock delay")),
            patch("time.monotonic", side_effect=AssertionError("wall-clock scheduling")),
            patch("time.time", side_effect=AssertionError("wall-clock scheduling")),
        ):
            states = list(engine.run(lambda: aircraft))

        self.assertEqual(engine.steps, 3)
        self.assertEqual(aircraft.steps, 3)
        self.assertEqual(len(states), 4)
        for state, expected in zip(states, (0, 0.1, 0.2, 0.3)):
            self.assertAlmostEqual(state.timestamp_s, expected)

    def test_schedules_integer_and_fractional_rate_ratios(self):
        config = SimulationConfig(
            0.239, 0.01, 0, Path("outputs"),
            update_rates_hz={"camera": 30, "imu": 50, "localization": 7, "each_tick": 100},
        )
        engine = SimulationEngine(config)
        expected = {
            "camera": [0.0, 0.04, 0.07, 0.10, 0.14, 0.17, 0.20],
            "imu": [index / 100 for index in range(0, 24, 2)],
            "localization": [0.0, 0.15],
            "each_tick": [index / 100 for index in range(24)],
        }

        for run in range(2):
            with self.subTest(run=run):
                calls = {name: [] for name in expected}
                components = {name: lambda log=log: log.append for name, log in calls.items()}
                states = list(engine.run(lambda: StubAircraft(config.timestep_s), components))

                self.assertEqual(calls, expected)
                self.assertEqual(len(states), 24)
                self.assertAlmostEqual(states[-1].timestamp_s, 0.23)
                self.assertTrue(all(a.timestamp_s < b.timestamp_s for a, b in zip(states, states[1:])))

    def test_initializes_then_updates_in_registration_order_before_yielding(self):
        config = SimulationConfig(0.1, 0.1, 0, Path("outputs"), update_rates_hz={"imu": 10, "camera": 10})
        engine = SimulationEngine(config)
        aircraft = StubAircraft(config.timestep_s)
        events = []

        def create_aircraft():
            events.append("aircraft initialized")
            return aircraft

        def create_component(name):
            events.append(f"{name} initialized")
            return lambda timestamp: events.append((name, timestamp, aircraft.steps))

        components = {
            "camera": lambda: create_component("camera"),
            "imu": lambda: create_component("imu"),
        }
        states = engine.run(create_aircraft, components)
        self.assertEqual(events, ["aircraft initialized", "camera initialized", "imu initialized"])
        self.assertEqual(next(states).timestamp_s, 0)
        self.assertEqual(events[-2:], [("camera", 0, 0), ("imu", 0, 0)])
        self.assertEqual(next(states).timestamp_s, 0.1)
        self.assertEqual(events[-2:], [("camera", 0.1, 1), ("imu", 0.1, 1)])
        with self.assertRaises(StopIteration):
            next(states)

    def test_reports_unconfigured_component_before_initializing_aircraft(self):
        engine = SimulationEngine(SimulationConfig(1, 0.1, 0, Path("outputs")))
        create_aircraft = Mock()

        with self.assertRaisesRegex(ValueError, "no update rate configured for component 'camera'"):
            engine.run(create_aircraft, {"camera": Mock()})

        create_aircraft.assert_not_called()

    def test_surfaces_component_update_failure(self):
        config = SimulationConfig(1, 0.1, 0, Path("outputs"), update_rates_hz={"imu": 5})
        update = Mock(side_effect=RuntimeError("update failed"))
        states = SimulationEngine(config).run(lambda: StubAircraft(config.timestep_s), {"imu": lambda: update})

        with self.assertRaisesRegex(RuntimeError, "update failed"):
            next(states)

        update.assert_called_once_with(0.0)

    def test_scheduling_with_jsbsim_preserves_aircraft_states(self):
        from simulation.aircraft import Aircraft

        path = Path(__file__).resolve().parents[1] / "config" / "simulation.json"
        config = replace(load_config(path), duration_s=0.2)
        engine = SimulationEngine(config)

        def create_aircraft():
            return Aircraft(config.aircraft, config.timestep_s, config.random_seed)

        samples = []
        scheduled_states = list(engine.run(create_aircraft, {"camera": lambda: samples.append}))
        plain_states = list(engine.run(create_aircraft))
        self.assertEqual(samples, [0.0, 0.07, 0.14, 0.20])
        self.assertEqual(scheduled_states, plain_states)
        self.assertEqual(len(scheduled_states), 21)
        self.assertAlmostEqual(scheduled_states[-1].timestamp_s, 0.2)
