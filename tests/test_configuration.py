import json
import tempfile
import unittest
from pathlib import Path

from configuration import AileronCommand, AircraftConfig, SimulationConfig, load_config


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "simulation.json"
        self.settings = {
            "duration_s": 10,
            "timestep_s": 0.03,
            "random_seed": 0,
            "output_dir": "outputs/test",
        }

    def write_config(self):
        self.path.write_text(json.dumps(self.settings), encoding="utf-8")

    def test_loads_valid_configuration(self):
        self.write_config()

        self.assertEqual(
            load_config(self.path),
            SimulationConfig(10.0, 0.03, 0, Path.cwd() / "outputs/test"),
        )

    def test_keeps_absolute_output_directory(self):
        output = self.path.parent / "output"
        self.settings["output_dir"] = str(output)
        self.write_config()

        self.assertEqual(load_config(self.path).output_dir, output)

    def test_reports_all_missing_settings(self):
        self.path.write_text("{}", encoding="utf-8")

        with self.assertRaisesRegex(
            ValueError, "missing required settings: duration_s, output_dir, random_seed, timestep_s"
        ):
            load_config(self.path)

    def test_rejects_unknown_settings(self):
        self.settings["time_step_s"] = 0.01
        self.write_config()

        with self.assertRaisesRegex(ValueError, "unknown settings: time_step_s"):
            load_config(self.path)

    def test_rejects_invalid_field_values(self):
        cases = {
            "duration_s": (0, -1, True, "10", None, float("nan"), float("inf"), 10**400),
            "timestep_s": (0, -1, False, "0.01", float("-inf"), 11),
            "random_seed": (-1, False, 1.0, "42", None),
            "output_dir": ("", " \t", "out\0put", "\ud800", 42, None),
        }
        valid_settings = self.settings.copy()
        for key, invalid_values in cases.items():
            for value in invalid_values:
                with self.subTest(key=key, value=value):
                    self.settings = {**valid_settings, key: value}
                    self.write_config()
                    with self.assertRaisesRegex(ValueError, key):
                        load_config(self.path)

    def test_rejects_malformed_json(self):
        self.path.write_text('{\n  "duration_s":\n}', encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "invalid JSON at line 3, column 1"):
            load_config(self.path)

    def test_rejects_non_object_json(self):
        self.path.write_text("[]", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            load_config(self.path)

    def test_rejects_invalid_utf8(self):
        self.path.write_bytes(b"\xff")

        with self.assertRaisesRegex(ValueError, "must be UTF-8 text"):
            load_config(self.path)

    def test_loads_aircraft_settings(self):
        self.settings["aircraft"] = {
            "model": "c172p",
            "latitude_deg": 37.0,
            "longitude_deg": -122.0,
            "altitude_m": 800.0,
            "heading_deg": 25.0,
            "true_airspeed_mps": 45.0,
        }
        self.write_config()

        self.assertEqual(load_config(self.path).aircraft, AircraftConfig("c172p", 37, -122, 800, 25, 45))

    def test_rejects_invalid_aircraft_settings(self):
        valid = {
            "model": "c172p",
            "latitude_deg": 37.0,
            "longitude_deg": -122.0,
            "altitude_m": 800.0,
            "heading_deg": 25.0,
            "true_airspeed_mps": 45.0,
        }
        invalid = (
            (None, "must be a JSON object"),
            ({}, "missing required aircraft settings"),
            ({**valid, "heading_degrees": 25}, "unknown aircraft settings: heading_degrees"),
            ({**valid, "model": "../c172p"}, "aircraft.model"),
            ({**valid, "latitude_deg": 90}, "aircraft.latitude_deg"),
            ({**valid, "longitude_deg": -181}, "aircraft.longitude_deg"),
            ({**valid, "altitude_m": 0}, "aircraft.altitude_m"),
            ({**valid, "heading_deg": 360}, "aircraft.heading_deg"),
            ({**valid, "true_airspeed_mps": -10}, "aircraft.true_airspeed_mps"),
        )
        for aircraft, message in invalid:
            with self.subTest(aircraft=aircraft):
                self.settings["aircraft"] = aircraft
                self.write_config()
                with self.assertRaisesRegex(ValueError, message):
                    load_config(self.path)

    def test_loads_optional_component_rates(self):
        self.settings["timestep_s"] = 0.01
        self.settings["update_rates_hz"] = {"camera": 15, "imu": 100, "localization": 7.5}
        self.write_config()

        self.assertEqual(load_config(self.path).update_rates_hz, {"camera": 15, "imu": 100, "localization": 7.5})

    def test_rejects_invalid_component_rates(self):
        self.settings["timestep_s"] = 0.01
        invalid = (
            ([], "must be a JSON object"),
            ({" ": 10}, "component names must be non-blank"),
            ({"camera": 0}, r"update_rates_hz\.camera"),
            ({"camera": -1}, r"update_rates_hz\.camera"),
            ({"camera": True}, r"update_rates_hz\.camera"),
            ({"camera": float("inf")}, r"update_rates_hz\.camera"),
            ({"camera": 100.01}, "at most the dynamics frequency"),
        )
        for rates, message in invalid:
            with self.subTest(rates=rates):
                self.settings["update_rates_hz"] = rates
                self.write_config()
                with self.assertRaisesRegex(ValueError, message):
                    load_config(self.path)

    def test_loads_and_validates_dynamics_tick_commands(self):
        root = Path(__file__).resolve().parents[1]
        self.settings["aircraft"] = json.loads((root / "config/simulation.json").read_text(encoding="utf-8"))["aircraft"]
        schedule = [{"tick": 0, "value": 0.15}, {"tick": 30, "value": 0}]
        self.settings["aircraft"]["aileron_schedule"] = schedule
        self.write_config()
        self.assertEqual(load_config(self.path).aircraft.aileron_schedule, (AileronCommand(0, 0.15), AileronCommand(30, 0)))

        invalid = (
            ([{"tick": -1, "value": 0}], "non-negative integer"),
            ([{"tick": 0, "value": 1.1}], "between -1 and 1"),
            ([schedule[0], schedule[0]], "strictly increasing"),
            ([{"tick": 333, "value": 0}], "precede the final dynamics tick"),
            ([{"tick": 5}], "objects with tick and value"),
        )
        for commands, message in invalid:
            with self.subTest(commands=commands), self.assertRaisesRegex(ValueError, message):
                self.settings["aircraft"]["aileron_schedule"] = commands
                self.write_config()
                load_config(self.path)
