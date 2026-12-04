"""Timestamp association and position metrics for a common local metric frame."""

import math
import statistics
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal


Position = tuple[float, ...]


@dataclass(frozen=True)
class TruthSample:
    timestamp_s: float
    position_m: Position


@dataclass(frozen=True)
class PositionEstimate:
    timestamp_s: float
    position_m: Position | None
    valid: bool
    runtime_ms: float


@dataclass(frozen=True)
class Measurement:
    status: Literal["valid", "invalid", "missing", "unmatched"]
    expected_timestamp_s: float | None
    truth_position_m: Position | None
    truth_source: Literal["exact", "interpolated"] | None
    estimate: PositionEstimate | None
    position_error_m: float | None = None
    relative_start_timestamp_s: float | None = None
    relative_translation_error_m: float | None = None


@dataclass(frozen=True)
class EvaluationResult:
    measurements: tuple[Measurement, ...]
    summary: dict


def _validate_times(times: Sequence[float], stream: str) -> None:
    if any(not math.isfinite(timestamp) for timestamp in times):
        raise ValueError(f"{stream} timestamps must be finite")
    if any(first >= second for first, second in zip(times, times[1:])):
        raise ValueError(f"{stream} timestamps must be strictly increasing")


def _validate_position(position: Position, dimensions: int, stream: str, timestamp: float) -> None:
    if not dimensions <= len(position) <= 3 or not all(map(math.isfinite, position)):
        raise ValueError(f"{stream} at t={timestamp} s requires at least {dimensions} and at most three finite coordinates")


def _error_stats(values: list[float]) -> dict:
    if not values:
        return dict.fromkeys(("mean_m", "median_m", "max_m", "rmse_m"))
    return {
        "mean_m": statistics.fmean(values),
        "median_m": statistics.median(values),
        "max_m": max(values),
        "rmse_m": math.hypot(*(value / math.sqrt(len(values)) for value in values)),
    }


def _latency(values: list[float]) -> dict:
    values.sort()
    percentiles = {}
    for level in (50, 95, 99):
        percentile = None
        if values:
            index = (len(values) - 1) * level / 100
            lower = math.floor(index)
            percentile = values[lower] + (index - lower) * (values[math.ceil(index)] - values[lower])
        percentiles[f"p{level}"] = percentile
    return {"count": len(values), "mean": statistics.fmean(values) if values else None, **percentiles}


def _associate(
    times: Sequence[float], estimates: Sequence[PositionEstimate], tolerance: float
) -> dict[int, tuple[Fraction, int]]:
    # Compare decimal timestamps exactly for tolerance boundaries and ties.
    exact = [Fraction(str(timestamp)) for timestamp in times]
    limit = Fraction(str(tolerance))
    matched = {}
    for estimate_index, estimate in enumerate(estimates):
        timestamp = Fraction(str(estimate.timestamp_s))
        insertion = bisect_left(times, estimate.timestamp_s)
        options = range(max(0, insertion - 1), min(len(times), insertion + 1))
        expected_index = min(options, key=lambda index: abs(timestamp - exact[index]))
        distance = abs(timestamp - exact[expected_index])
        if distance <= limit and (expected_index not in matched or distance < matched[expected_index][0]):
            matched[expected_index] = (distance, estimate_index)
    return matched


def evaluate_trajectory(
    ground_truth: Sequence[TruthSample],
    estimates: Sequence[PositionEstimate],
    *,
    dimensions: int = 2,
    expected_times_s: Sequence[float] | None = None,
    time_tolerance_s: float = 0.0,
    relative_step: int = 1,
) -> EvaluationResult:
    """Evaluate unregistered metric trajectories on an explicit expected timeline."""
    if type(dimensions) is not int or dimensions not in (2, 3):
        raise ValueError("trajectory dimension must be 2 or 3")
    if not math.isfinite(time_tolerance_s) or time_tolerance_s < 0:
        raise ValueError("time tolerance must be finite and non-negative")
    if type(relative_step) is not int or relative_step < 1:
        raise ValueError("relative step must be a positive integer")

    truth_times = [sample.timestamp_s for sample in ground_truth]
    times = list(expected_times_s) if expected_times_s is not None else truth_times
    for clock, stream in ((truth_times, "ground truth"), (times, "expected"),
                          ([sample.timestamp_s for sample in estimates], "estimate")):
        _validate_times(clock, stream)
    if not truth_times or not times:
        raise ValueError("ground truth and expected timeline must each contain at least one sample")
    if times[0] < truth_times[0] or times[-1] > truth_times[-1]:
        raise ValueError("expected timestamps must be covered by ground truth")
    for sample in ground_truth:
        _validate_position(sample.position_m, dimensions, "ground truth", sample.timestamp_s)
    for sample in estimates:
        if type(sample.valid) is not bool or (sample.valid and sample.position_m is None):
            raise ValueError(f"estimate at t={sample.timestamp_s} s requires boolean validity and a position if valid")
        if sample.position_m is not None:
            _validate_position(sample.position_m, dimensions, "estimate", sample.timestamp_s)
        if not math.isfinite(sample.runtime_ms) or sample.runtime_ms < 0:
            raise ValueError(f"estimate at t={sample.timestamp_s} s requires a finite, non-negative runtime_ms")

    matched = _associate(times, estimates, time_tolerance_s)
    used_estimates = {index for _, index in matched.values()}
    rows = []
    residuals: list[Position | None] = []
    position_errors = []
    relative_errors = []
    counts = {"valid": 0, "invalid": 0, "missing": 0, "unmatched": len(estimates) - len(used_estimates)}
    for index, timestamp in enumerate(times):
        next_truth = bisect_left(truth_times, timestamp)
        after = ground_truth[next_truth]
        source = "exact"
        truth = after.position_m[:dimensions]
        if after.timestamp_s != timestamp:
            before = ground_truth[next_truth - 1]
            fraction = (timestamp - before.timestamp_s) / (after.timestamp_s - before.timestamp_s)
            truth = tuple((1 - fraction) * start + fraction * end
                          for start, end in zip(before.position_m[:dimensions], truth))
            source = "interpolated"

        estimate = estimates[matched[index][1]] if index in matched else None
        status = "missing" if estimate is None else "valid" if estimate.valid else "invalid"
        counts[status] += 1
        residual = error = relative_start = relative_error = None
        if status == "valid":
            residual = tuple(value - reference for value, reference in zip(estimate.position_m, truth))
            error = math.hypot(*residual)
            position_errors.append(error)
            if index >= relative_step and residuals[index - relative_step] is not None:
                relative_start = times[index - relative_step]
                relative_error = math.dist(residuals[index - relative_step], residual)
                relative_errors.append(relative_error)
        residuals.append(residual)
        rows.append(Measurement(status, timestamp, truth, source, estimate, error, relative_start, relative_error))

    final_error = rows[-1].position_error_m
    final_drift = None
    if residuals[0] is not None and residuals[-1] is not None:
        final_drift = math.dist(residuals[0], residuals[-1])
    last_valid = next((row for row in reversed(rows) if row.status == "valid"), None)
    if (any(not math.isfinite(value) for value in (*position_errors, *relative_errors))
            or (final_drift is not None and not math.isfinite(final_drift))):
        raise ValueError("trajectory error exceeds finite numerical range")

    rows.extend(Measurement("unmatched", None, None, None, estimate)
                for index, estimate in enumerate(estimates) if index not in used_estimates)
    summary = {
        "dimensions": dimensions,
        "time_tolerance_s": time_tolerance_s,
        "expected_count": len(times),
        "estimate_count": len(estimates),
        "counts": counts,
        "success_rate": counts["valid"] / len(times),
        "position_error": _error_stats(position_errors),
        "final_position_error_m": final_error,
        "final_position_drift_m": final_drift,
        "last_valid_timestamp_s": last_valid.expected_timestamp_s if last_valid else None,
        "last_valid_position_error_m": last_valid.position_error_m if last_valid else None,
        "relative_translation_error": {
            "expected_step": relative_step, "pair_count": len(relative_errors),
            "possible_pair_count": max(0, len(times) - relative_step), **_error_stats(relative_errors),
        },
        "runtime_ms": _latency([estimate.runtime_ms for estimate in estimates]),
    }
    return EvaluationResult(tuple(rows), summary)
