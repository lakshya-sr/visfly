import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cli_options import CONFIG, add_benchmark_arguments
from evaluation import sitl_benchmark


class SitlBenchmarkTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def write_run(self, directory, rows, *, duration=10, start=2):
        directory.mkdir(exist_ok=True)
        with (directory / "vision.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("timestamp_s", "disposition", "status", "north_m", "east_m", "worker_latency_ms"))
            writer.writerows(rows)
        with (directory / "physics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("timestamp_s", "north_m", "east_m"))
            writer.writerows((t, 10 * t, 0) for t in range(duration + 1))
        summary = {
            "guided_start_s": start, "simulation_seconds": duration, "camera_samples": len(rows),
            "vision_method": "gradient", "stop_reason": "route complete", "mission_complete": True,
            "safety_stop": False, "source": "gps", "truth_captures": [3], "waypoints_ne_m": [[30, 0]],
            "minimum_clearance_m": 77, "real_time_factor": 1.0, "seconds_after_gps_loss": None,
            "imagery": {"camera": {"provider": "esri"}, "reference": {"provider": "google"}},
        }
        (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return summary

    def parse(self, *flags):
        parser = argparse.ArgumentParser()
        add_benchmark_arguments(parser)
        return parser.parse_args(flags)

    def test_scores_airborne_clock_including_unavailable_vision(self):
        summary = self.write_run(self.directory, [
            (1, "measured", "valid", 100, 100, 900),
            (5, "skipped_busy", "skipped", "", "", ""),
            (3, "measured", "valid", 33, 4, 12),
            (7, "deadline_missed", "valid", 100, 100, 95),
            (6, "invalid", "invalid", "", "", 14),
            (8, "measured", "valid", 80, 0, 17),
            (9, "run_ended", "pending", "", "", ""),
        ])
        metrics = sitl_benchmark.score_run(self.directory, summary)
        self.assertEqual(metrics["capture_slots"], 6)
        self.assertEqual(metrics["timely_fixes"], 2)
        self.assertAlmostEqual(metrics["timely_fix_rate_pct"], 100 / 3)
        self.assertAlmostEqual(metrics["horizontal_rmse_m"], 5 / math.sqrt(2))
        self.assertEqual(metrics["longest_fix_gap_s"], 5)
        self.assertEqual(metrics["worker_p95_ms"], 95)
        for field in ("busy_skips", "missed_deadlines", "invalid", "run_ended"):
            self.assertEqual(metrics[field], 1)

    def test_no_fixes_reports_full_gap_and_no_error_statistic(self):
        summary = self.write_run(self.directory, [(3, "invalid", "invalid", "", "", 15)])
        metrics = sitl_benchmark.score_run(self.directory, summary)
        self.assertEqual(metrics["timely_fix_rate_pct"], 0)
        self.assertEqual(metrics["longest_fix_gap_s"], 8)
        self.assertIsNone(metrics["horizontal_rmse_m"])

    def test_safety_stop_during_preflight_has_no_guided_window(self):
        summary = self.write_run(self.directory, [(1, "measured", "valid", 10, 0, 15)], start=None)
        summary.update(safety_stop=True, mission_complete=False)
        self.assertEqual(sitl_benchmark._flight_result(summary), "safety_stop")
        metrics = sitl_benchmark.score_run(self.directory, summary)
        self.assertEqual(metrics["capture_slots"], 0)
        self.assertIsNone(metrics["timely_fix_rate_pct"])
        self.assertIsNone(metrics["longest_fix_gap_s"])

    def test_rejects_duplicate_capture_time(self):
        row = (3, "invalid", "invalid", "", "", 15)
        summary = self.write_run(self.directory, [row, row])
        with self.assertRaisesRegex(ValueError, "duplicate vision capture"):
            sitl_benchmark.score_run(self.directory, summary)

    def test_plan_defaults_and_replay(self):
        plan = sitl_benchmark._plan(self.parse())
        self.assertEqual(len(plan["cases"]), 8)
        self.assertEqual({case["route"] for case in plan["cases"]}, {"straight", "left"})
        self.assertEqual({case["pairing"] for case in plan["cases"]}, {"esri-google", "google-esri"})
        self.assertEqual({case["shutter_ms"] for case in plan["cases"]}, {0, 16.667})
        path = self.directory / "plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        self.assertEqual(sitl_benchmark._plan(self.parse("--plan", str(path))), plan)
        with self.assertRaisesRegex(ValueError, "--plan supplies"):
            sitl_benchmark._plan(self.parse("--plan", str(path), "--route", "right"))

    def test_failed_case_is_logged_and_does_not_abort_later_cases(self):
        args = self.parse("--route", "straight", "--pairing", "esri-google", "--output-dir", str(self.directory))

        def launch(command, *, cwd, stdout, stderr):
            self.assertIn("--measure-vision", command)
            exposure = float(command[command.index("--shutter-ms") + 1])
            if exposure == 0:
                stdout.write("flight fixture failed\n")
                return subprocess.CompletedProcess(command, 47)
            run = Path(command[command.index("--run-directory") + 1])
            self.write_run(run, [(3, "measured", "valid", 30, 0, 15)])
            return subprocess.CompletedProcess(command, 0)

        with (patch.object(sitl_benchmark, "_input_hashes", return_value={"profile": "example"}),
              patch.object(sitl_benchmark.subprocess, "run", side_effect=launch),
              self.assertLogs(sitl_benchmark.LOGGER, level="INFO")):
            self.assertEqual(sitl_benchmark.run(args), 1)
        suite, = self.directory.iterdir()
        with (suite / "summary.csv").open(newline="", encoding="utf-8") as stream:
            failed, complete = csv.DictReader(stream)
        self.assertEqual(failed["result"], "failed")
        self.assertIn("47", failed["error"])
        self.assertIn("flight fixture failed", (suite / failed["log"]).read_text(encoding="utf-8"))
        self.assertEqual(complete["result"], "complete")
        self.assertEqual(complete["baseline_result"], "failed")
        self.assertEqual(complete["delta_horizontal_rmse_m"], "")

    def test_archived_baseline_matches_route_and_reports_deltas(self):
        archived = self.directory / "past_straight"
        self.write_run(archived, [(3, "measured", "valid", 30, 0, 15)])
        (archived / "guidance.json").write_bytes((CONFIG / "sitl_route_straight.json").read_bytes())
        baselines = sitl_benchmark._baseline_runs(self.directory)
        row = {"route": "straight", "pairing": "esri-google", "source": "gps", "shutter_ms": 0,
               "result": "complete", "run": "runs/example", "horizontal_rmse_m": 2.5}
        sitl_benchmark._write_results(self.directory, [row], baselines)
        self.assertEqual(row["baseline_run"], str(archived.resolve()))
        self.assertEqual(row["delta_horizontal_rmse_m"], 2.5)

    def test_flight_result_preserves_completion_and_handoff_failures(self):
        summary = {"safety_stop": False, "mission_complete": True, "source": "vision", "vision_handoff_ok": False}
        self.assertEqual(sitl_benchmark._flight_result(summary), "handoff_failed")
        self.assertEqual(sitl_benchmark._flight_result({**summary, "mission_complete": False}), "incomplete")
        self.assertEqual(sitl_benchmark._flight_result({**summary, "safety_stop": True}), "safety_stop")
