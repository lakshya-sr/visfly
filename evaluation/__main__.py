"""Evaluate two timestamped position CSVs and write a headless benchmark report."""

import argparse
import csv
import json
import logging
from pathlib import Path
from tempfile import mkdtemp

from evaluation.metrics import EvaluationResult, PositionEstimate, TruthSample, evaluate_trajectory


LOGGER = logging.getLogger(__name__)
POSITION_FIELDS = ("north_m", "east_m", "down_m")


def _rows(path: Path, required: tuple[str, ...]):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields):
            raise ValueError(f"{path} contains duplicate column names")
        if missing := set(required) - set(fields):
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path} line {reader.line_num} has the wrong number of columns")
            yield reader.line_num, row


def _load_truth(path: Path, coordinates: tuple[str, ...]) -> list[TruthSample]:
    samples = []
    for number, row in _rows(path, ("timestamp_s", *coordinates)):
        try:
            samples.append(TruthSample(float(row["timestamp_s"]), tuple(float(row[field]) for field in coordinates)))
        except ValueError as exc:
            raise ValueError(f"{path} line {number} has an invalid ground truth timestamp or position") from exc
    return samples


def _load_estimates(path: Path, coordinates: tuple[str, ...]) -> list[PositionEstimate]:
    estimates = []
    validity = {"true": True, "1": True, "false": False, "0": False}
    for number, row in _rows(path, ("timestamp_s", *coordinates, "valid", "runtime_ms")):
        try:
            valid = validity[row["valid"].strip().lower()]
        except KeyError as exc:
            raise ValueError(f"{path} line {number} has invalid validity; use true, false, 1 or 0") from exc
        try:
            values = [row[field].strip() for field in coordinates]
            position = tuple(map(float, values)) if any(values) else None
            estimates.append(PositionEstimate(float(row["timestamp_s"]), position, valid, float(row["runtime_ms"])))
        except ValueError as exc:
            raise ValueError(f"{path} line {number} has an invalid estimate timestamp, position, or runtime_ms") from exc
    return estimates


def _load_expected(path: Path) -> list[float]:
    times = []
    for number, row in _rows(path, ("timestamp_s",)):
        try:
            times.append(float(row["timestamp_s"]))
        except ValueError as exc:
            raise ValueError(f"{path} line {number} has an invalid expected timestamp") from exc
    return times


def _write_measurements(path: Path, result: EvaluationResult, coordinates: tuple[str, ...]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "status", "expected_timestamp_s", "truth_source", "estimate_timestamp_s", "timestamp_offset_s",
            "estimate_valid", "runtime_ms", *(f"truth_{name}" for name in coordinates),
            *(f"estimate_{name}" for name in coordinates), "position_error_m",
            "relative_start_timestamp_s", "relative_translation_error_m",
        ))
        blank = (None,) * len(coordinates)
        for row in result.measurements:
            estimate = row.estimate
            timestamp = estimate.timestamp_s if estimate else None
            offset = timestamp - row.expected_timestamp_s if timestamp is not None and row.expected_timestamp_s is not None else None
            position = estimate.position_m[:len(coordinates)] if estimate and estimate.position_m is not None else blank
            writer.writerow((
                row.status, row.expected_timestamp_s, row.truth_source, timestamp, offset,
                str(estimate.valid).lower() if estimate else None, estimate.runtime_ms if estimate else None,
                *(row.truth_position_m if row.truth_position_m is not None else blank), *position,
                row.position_error_m, row.relative_start_timestamp_s, row.relative_translation_error_m,
            ))


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark timestamped localization estimates against ground truth.")
    parser.add_argument("--ground-truth", type=Path, required=True, help="CSV of ground truth positions")
    parser.add_argument("--estimates", type=Path, required=True, help="CSV of attempted estimates")
    parser.add_argument("--expected-timestamps", type=Path, help="CSV of scheduled estimates, such as camera.csv")
    parser.add_argument("--dimensions", type=int, choices=(2, 3), default=2, help="position dimensions to score")
    parser.add_argument("--time-tolerance-s", type=float, default=0.0, help="maximum timestamp association distance")
    parser.add_argument("--relative-step", type=int, default=1, help="relative translation error stride in expected samples")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="parent directory for the report")
    parser.add_argument("--no-plots", action="store_true", help="produce CSV and JSON only")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    coordinates = POSITION_FIELDS[:args.dimensions]
    try:
        ground_truth = _load_truth(args.ground_truth, coordinates)
        estimates = _load_estimates(args.estimates, coordinates)
        timeline = _load_expected(args.expected_timestamps) if args.expected_timestamps else None
        result = evaluate_trajectory(
            ground_truth, estimates, dimensions=args.dimensions, expected_times_s=timeline,
            time_tolerance_s=args.time_tolerance_s, relative_step=args.relative_step,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix="evaluation_", dir=args.output_dir.absolute()))
        _write_measurements(directory / "measurements.csv", result, coordinates)
        if not args.no_plots:
            from evaluation.visualization import save_plots

            save_plots(result, directory)
        summary = {
            "schema_version": 1,
            "coordinate_alignment": "none",
            "inputs": {
                "ground_truth": str(args.ground_truth.absolute()), "estimates": str(args.estimates.absolute()),
                "expected_timestamps": str(args.expected_timestamps.absolute()) if args.expected_timestamps else None,
            },
            **result.summary,
        }
        partial = directory / "summary.json.part"
        with partial.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
        partial.replace(directory / "summary.json")
    except (ImportError, OSError, ValueError, OverflowError, csv.Error) as exc:
        LOGGER.error("Evaluation failed: %s", exc)
        return 1

    counts = result.summary["counts"]
    LOGGER.info("Scored %d/%d expected estimates; %d invalid, %d missing, %d unmatched",
                counts["valid"], result.summary["expected_count"], counts["invalid"], counts["missing"], counts["unmatched"])
    LOGGER.info("Evaluation report at %s", directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
