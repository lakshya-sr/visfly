"""Score timely SITL position estimates using the independent physics recording."""

import csv
import math
from pathlib import Path

from configuration import finite_number, read_json_object
from evaluation.metrics import PositionEstimate, TruthSample, evaluate_trajectory


def score_run(run: Path, summary: dict) -> dict:
    """Score timely estimates on the airborne capture clock using independent truth."""
    start = summary["guided_start_s"]
    if start is not None:
        start = finite_number("guided_start_s", start)
    end = finite_number("simulation_seconds", summary["simulation_seconds"])
    if end < 0 or (start is not None and not 0 <= start <= end):
        raise ValueError("invalid guided flight time window")
    with (run / "vision.csv").open(newline="", encoding="utf-8") as stream:
        records = [(float(row["timestamp_s"]), row) for row in csv.DictReader(stream)]
    if len(records) != summary["camera_samples"]:
        raise ValueError("vision log disagrees with the number of recorded camera slots")
    if any(not math.isfinite(t) or not 0 <= t <= end for t, _ in records):
        raise ValueError("vision capture timestamp is outside the simulation")
    full_clock = {t for t, _ in records}
    if len(full_clock) != len(records):
        raise ValueError("duplicate vision capture timestamp")
    records = sorted((t, row) for t, row in records if start is not None and t >= start)
    dispositions = {"measured", "published", "invalid", "skipped_busy", "deadline_missed", "run_ended"}
    if any(row["disposition"] not in dispositions for _, row in records):
        raise ValueError("unknown vision disposition")
    times = [t for t, _ in records]
    truth = []
    if times:
        expected = set(times)
        with (run / "physics.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                t = float(row["timestamp_s"])
                if t in expected:
                    truth.append(TruthSample(t, (float(row["north_m"]), float(row["east_m"]))))
        if [sample.timestamp_s for sample in truth] != times:
            raise ValueError("camera capture timestamps do not match recorded physics ticks")

    counts = {status: 0 for status in dispositions}
    estimates = []
    latency = []
    for t, row in records:
        status = row["disposition"]
        counts[status] += 1
        elapsed = None
        if row["worker_latency_ms"]:
            elapsed = float(row["worker_latency_ms"])
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("invalid camera worker latency")
            latency.append(elapsed)
        if status in {"published", "measured"}:
            if row["status"] != "valid" or elapsed is None:
                raise ValueError("a timely fix must be valid and have recorded worker latency")
            estimates.append(PositionEstimate(t, (float(row["north_m"]), float(row["east_m"])), True, elapsed))

    rmse = None
    if estimates:
        result = evaluate_trajectory(truth, estimates, expected_times_s=times)
        rmse = result.summary["position_error"]["rmse_m"]
    gaps = [] if start is None else [start, *(sample.timestamp_s for sample in estimates), end]
    latency.sort()
    return {
        "vision_method": summary["vision_method"], "stop_reason": summary["stop_reason"],
        "waypoints_reached": len(summary["truth_captures"]), "waypoints_planned": len(summary["waypoints_ne_m"]),
        "minimum_clearance_m": summary["minimum_clearance_m"], "real_time_factor": summary["real_time_factor"],
        "seconds_after_gps_loss": summary["seconds_after_gps_loss"], "capture_slots": len(times),
        "timely_fixes": len(estimates), "timely_fix_rate_pct": 100 * len(estimates) / len(times) if times else None,
        "horizontal_rmse_m": rmse, "longest_fix_gap_s": max((b - a for a, b in zip(gaps, gaps[1:])), default=None),
        "worker_p95_ms": latency[math.ceil(0.95 * len(latency)) - 1] if latency else None,
        "busy_skips": counts["skipped_busy"], "missed_deadlines": counts["deadline_missed"], "invalid": counts["invalid"],
        "run_ended": counts["run_ended"],
    }


def inspect_run(run: Path) -> dict:
    """Read a completed run's summary, adding evaluation for compatible older recordings."""
    summary = read_json_object(run / "summary.json", "SITL run summary")
    if summary.get("vision_method") and "vision_evaluation" not in summary:
        summary["vision_evaluation"] = score_run(run, summary)
    return summary
