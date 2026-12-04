import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def setUp(self):
        self.workdir = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_cli(self, *args):
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        return subprocess.run(
            [sys.executable, str(ROOT / "main.py"), *args],
            cwd=self.workdir,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def test_creates_output_directory_and_can_reuse_it_headlessly(self):
        config = self.workdir / "simulation.json"
        settings = json.loads((ROOT / "config" / "simulation.json").read_text(encoding="utf-8"))
        settings["output_dir"] = "outputs/run_001"
        config.write_text(json.dumps(settings), encoding="utf-8")
        output = self.workdir / "outputs" / "run_001"

        for run in range(2):
            with self.subTest(run=run):
                result = self.run_cli("--config", str(config))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("INFO Initialized", result.stderr)
                self.assertIn(f"Output directory ready at {output}", result.stderr)
                self.assertTrue(output.is_dir())
                if run == 0:
                    (output / "existing.txt").write_text("keep", encoding="utf-8")

        self.assertEqual((output / "existing.txt").read_text(encoding="utf-8"), "keep")

    def test_reports_missing_config_file(self):
        result = self.run_cli("--config", "missing.json")

        self.assertEqual(result.returncode, 1)
        self.assertIn("ERROR Could not load configuration missing.json", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_rejects_invalid_config_before_creating_output(self):
        config = self.workdir / "invalid.json"
        config.write_text('{"output_dir": "outputs", "random_seed": 1}', encoding="utf-8")

        result = self.run_cli("--config", str(config))

        self.assertEqual(result.returncode, 1)
        self.assertIn("missing required settings: duration_s, timestep_s", result.stderr)
        self.assertFalse((self.workdir / "outputs").exists())

    def test_reports_output_path_blocked_by_file(self):
        output = self.workdir / "outputs"
        output.write_text("keep", encoding="utf-8")

        result = self.run_cli("--config", str(ROOT / "config" / "simulation.json"))

        self.assertEqual(result.returncode, 1)
        self.assertIn(f"ERROR Could not create output directory {output}", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(output.read_text(encoding="utf-8"), "keep")

    def test_reports_required_config_argument(self):
        result = self.run_cli()

        self.assertEqual(result.returncode, 2)
        self.assertIn("--config", result.stderr)

    def test_records_initial_and_advanced_states_to_csv(self):
        config = self.workdir / "simulation.json"
        settings = json.loads((ROOT / "config" / "simulation.json").read_text(encoding="utf-8"))
        settings.update(duration_s=0.3, timestep_s=0.1)
        settings.pop("update_rates_hz", None)
        config.write_text(json.dumps(settings), encoding="utf-8")

        result = self.run_cli("--config", str(config))

        self.assertEqual(result.returncode, 0, result.stderr)
        [states_path] = (self.workdir / "outputs").glob("aircraft_*/aircraft_states.csv")
        self.assertIn(str(states_path), result.stderr)
        with states_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual(float(rows[0]["timestamp_s"]), 0)
        self.assertAlmostEqual(float(rows[-1]["timestamp_s"]), 0.3)
        self.assertGreater(float(rows[-1]["north_m"]), 10.0)

    def test_reports_unknown_jsbsim_model(self):
        config = self.workdir / "simulation.json"
        settings = json.loads((ROOT / "config" / "simulation.json").read_text(encoding="utf-8"))
        settings["aircraft"]["model"] = "visfly-missing-model"
        config.write_text(json.dumps(settings), encoding="utf-8")

        result = self.run_cli("--config", str(config))

        self.assertEqual(result.returncode, 1)
        self.assertIn("JSBSim could not load aircraft model 'visfly-missing-model'", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(list((self.workdir / "outputs").glob("aircraft_*")))
