import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation.metrics import PositionEstimate, TruthSample, evaluate_trajectory


ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def test_identical_positions_are_zero(self):
        truth = [TruthSample(t, (t, 2 * t, -t)) for t in range(3)]
        estimates = [PositionEstimate(row.timestamp_s, row.position_m, True, 1) for row in truth]
        summary = evaluate_trajectory(truth, estimates, dimensions=3).summary

        self.assertEqual(summary["success_rate"], 1)
        self.assertEqual(summary["position_error"], dict.fromkeys(("mean_m", "median_m", "max_m", "rmse_m"), 0))
        self.assertEqual(summary["final_position_error_m"], 0)
        self.assertEqual(summary["final_position_drift_m"], 0)
        self.assertEqual(summary["relative_translation_error"]["pair_count"], 2)

    def test_constant_offset_has_expected_2d_and_3d_errors(self):
        truth = [TruthSample(t, (t, 2 * t, -t)) for t in range(5)]
        estimates = [PositionEstimate(t, (t + 3, 2 * t + 4, -t + 12), True, 2) for t in range(5)]
        for dimensions, error in ((2, 5), (3, 13)):
            with self.subTest(dimensions=dimensions):
                result = evaluate_trajectory(truth, estimates, dimensions=dimensions)
                self.assertTrue(all(row.position_error_m == error for row in result.measurements))
                for value in result.summary["position_error"].values():
                    self.assertAlmostEqual(value, error)
                self.assertAlmostEqual(result.summary["final_position_error_m"], error)
                self.assertEqual(result.summary["final_position_drift_m"], 0)
                self.assertEqual(result.summary["relative_translation_error"]["rmse_m"], 0)

    def test_aggregate_metrics_and_relative_translation_match_hand_calculation(self):
        truth = [TruthSample(t, (2 * t, 0)) for t in range(3)]
        estimates = [PositionEstimate(t, (2 * t, offset), True, 1) for t, offset in enumerate((0, 3, 4))]
        report = evaluate_trajectory(truth, estimates)
        summary = report.summary

        self.assertEqual([row.position_error_m for row in report.measurements], [0, 3, 4])
        self.assertAlmostEqual(summary["position_error"]["mean_m"], 7 / 3)
        self.assertEqual(summary["position_error"]["median_m"], 3)
        self.assertEqual(summary["position_error"]["max_m"], 4)
        self.assertAlmostEqual(summary["position_error"]["rmse_m"], math.sqrt(25 / 3))
        self.assertEqual(summary["final_position_drift_m"], 4)
        self.assertEqual(summary["relative_translation_error"]["mean_m"], 2)
        self.assertAlmostEqual(summary["relative_translation_error"]["rmse_m"], math.sqrt(5))
        self.assertEqual([row.relative_translation_error_m for row in report.measurements], [None, 3, 1])
        longer = evaluate_trajectory(truth, estimates, relative_step=2)
        self.assertEqual(longer.measurements[2].relative_start_timestamp_s, 0)
        self.assertEqual(longer.summary["relative_translation_error"]["pair_count"], 1)
        self.assertEqual(longer.summary["relative_translation_error"]["max_m"], 4)

    def test_failures_unmatched_attempts_and_latency_are_explicit(self):
        truth = [TruthSample(t, (t, 0)) for t in range(5)]
        estimates = [PositionEstimate(0, (0, 0), True, 1), PositionEstimate(1, None, False, 2),
                     PositionEstimate(3, (3, 1), True, 4), PositionEstimate(5, (5, 0), True, 8)]
        report = evaluate_trajectory(truth, estimates)
        summary = report.summary

        self.assertEqual([row.status for row in report.measurements], ["valid", "invalid", "missing", "valid", "missing", "unmatched"])
        self.assertEqual(summary["counts"], {"valid": 2, "invalid": 1, "missing": 2, "unmatched": 1})
        self.assertEqual(summary["success_rate"], 0.4)
        self.assertIsNone(summary["final_position_error_m"])
        self.assertIsNone(summary["final_position_drift_m"])
        self.assertEqual(summary["last_valid_timestamp_s"], 3)
        self.assertEqual(summary["relative_translation_error"]["pair_count"], 0)
        self.assertEqual(summary["relative_translation_error"]["possible_pair_count"], 4)
        self.assertEqual(summary["runtime_ms"]["count"], 4)
        self.assertEqual(summary["runtime_ms"]["mean"], 3.75)
        self.assertEqual(summary["runtime_ms"]["p50"], 3)
        self.assertAlmostEqual(summary["runtime_ms"]["p95"], 7.4)
        self.assertAlmostEqual(summary["runtime_ms"]["p99"], 7.88)

    def test_expected_times_interpolate_truth_and_include_tolerance_boundary(self):
        truth = [TruthSample(0, (0, 0)), TruthSample(2, (4, 2))]
        estimates = [PositionEstimate(0.51, (1, 0.5), True, 1), PositionEstimate(1.49, (3, 1.5), True, 2)]
        report = evaluate_trajectory(truth, estimates, expected_times_s=[0.5, 1.5], time_tolerance_s=0.01)

        self.assertEqual([row.truth_source for row in report.measurements], ["interpolated", "interpolated"])
        self.assertEqual([row.position_error_m for row in report.measurements], [0, 0])
        self.assertEqual(report.summary["success_rate"], 1)

    def test_nearest_expected_assignment_and_deterministic_ties(self):
        truth = [TruthSample(0.1, (1, 0)), TruthSample(0.2, (2, 0))]
        estimates = [PositionEstimate(0.09, None, False, 2), PositionEstimate(0.11, (1, 0), True, 1),
                     PositionEstimate(0.15, (1.5, 0), True, 1), PositionEstimate(0.201, (2, 0), True, 1)]
        report = evaluate_trajectory(truth, estimates, time_tolerance_s=0.05)

        self.assertEqual([row.estimate.timestamp_s for row in report.measurements], [0.09, 0.201, 0.11, 0.15])
        self.assertEqual([row.status for row in report.measurements], ["invalid", "valid", "unmatched", "unmatched"])

    def test_empty_estimate_stream_reports_zero_success_and_unavailable_statistics(self):
        summary = evaluate_trajectory([TruthSample(0, (0, 0))], []).summary

        self.assertEqual(summary["success_rate"], 0)
        self.assertEqual(summary["counts"]["missing"], 1)
        self.assertTrue(all(value is None for value in summary["position_error"].values()))
        self.assertIsNone(summary["runtime_ms"]["mean"])
        self.assertIsNone(summary["runtime_ms"]["p95"])

    def test_invalid_input_is_reported(self):
        truth = [TruthSample(0, (0, 0)), TruthSample(1, (1, 1))]
        with self.assertRaisesRegex(ValueError, "covered by ground truth"):
            evaluate_trajectory(truth, [], expected_times_s=[1.1])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            evaluate_trajectory(truth, [PositionEstimate(0, (0, 0), True, 0)] * 2)
        with self.assertRaisesRegex(ValueError, "position if valid"):
            evaluate_trajectory(truth, [PositionEstimate(0, None, True, 0)])
        with self.assertRaisesRegex(ValueError, "finite coordinates"):
            evaluate_trajectory(truth, [PositionEstimate(0, (math.nan, 0), True, 0)])
        with self.assertRaisesRegex(ValueError, "runtime_ms"):
            evaluate_trajectory(truth, [PositionEstimate(0, None, False, -1)])


class EvaluationCLITests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.truth = self.root / "ground_truth.csv"
        self.estimates = self.root / "estimates.csv"
        self.expected = self.root / "camera.csv"
        self.truth.write_text("timestamp_s,north_m,east_m,down_m\n0,0,0,-2\n1,1,1,-3\n2,2,2,-4\n", encoding="utf-8")
        self.estimates.write_text(
            "timestamp_s,north_m,east_m,down_m,valid,runtime_ms\n0,3,4,10,true,1.5\n1,,,,0,1.0\n3,1,1,1,1,2.0\n",
            encoding="utf-8",
        )
        self.expected.write_text("tick,timestamp_s\n0,0\n50,0.5\n100,1\n", encoding="utf-8")

    def run_evaluation(self, *options):
        env = {key: val for key, val in os.environ.items() if key not in ("DISPLAY", "WAYLAND_DISPLAY")}
        env["MPLCONFIGDIR"] = str(self.root / "matplotlib")
        return subprocess.run(
            [sys.executable, "-m", "evaluation", "--ground-truth", str(self.truth), "--estimates", str(self.estimates),
             "--expected-timestamps", str(self.expected), "--output-dir", str(self.root), *options],
            env=env, cwd=ROOT, capture_output=True, text=True, timeout=45,
        )

    def test_exports_measurements_and_headless_plots_in_both_dimensions(self):
        for dimensions, error in ((2, 5.0), (3, 13.0)):
            with self.subTest(dimensions=dimensions):
                old = set(self.root.glob("evaluation_*"))
                result = self.run_evaluation("--dimensions", str(dimensions))
                self.assertEqual(result.returncode, 0, result.stderr)
                [directory] = set(self.root.glob("evaluation_*")) - old
                summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["coordinate_alignment"], "none")
                self.assertEqual(summary["position_error"]["max_m"], error)
                self.assertEqual(summary["counts"], {"valid": 1, "invalid": 1, "missing": 1, "unmatched": 1})
                with (directory / "measurements.csv").open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([row["status"] for row in rows], ["valid", "missing", "invalid", "unmatched"])
                self.assertEqual(rows[1]["truth_source"], "interpolated")
                self.assertEqual(rows[1]["truth_north_m"], "0.5")
                self.assertEqual(rows[-1]["runtime_ms"], "2.0")
                self.assertEqual(rows[-1]["expected_timestamp_s"], "")
                for name in ("trajectory.png", "position_error.png"):
                    self.assertTrue((directory / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_plots_are_optional_and_input_errors_have_column_context(self):
        result = self.run_evaluation("--no-plots")
        self.assertEqual(result.returncode, 0, result.stderr)
        [directory] = self.root.glob("evaluation_*")
        self.assertEqual({path.name for path in directory.iterdir()}, {"measurements.csv", "summary.json"})

        self.estimates.write_text("timestamp_s,north_m,east_m,valid\n0,1,0,true\n", encoding="utf-8")
        result = self.run_evaluation("--no-plots")
        self.assertEqual(result.returncode, 1)
        self.assertIn("missing columns: runtime_ms", result.stderr)
