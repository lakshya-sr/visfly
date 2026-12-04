"""Summarize camera pointing, coverage and navigation during a banked flight."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from configuration import read_json_object
from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy
from simulation.dataset import read_dataset_manifest


_POSITION = ("north_m", "east_m", "down_m")
_ATTITUDE = tuple(f"body_to_world_{row}{column}" for row in range(3) for column in range(3))
_ACCEPTED = {"initialized", "accepted"}


def _read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def _position(row: dict) -> tuple[float, ...]:
    return tuple(float(row[name]) for name in _POSITION)


def _stats(samples: list[dict]) -> dict:
    errors = [sample["position_error_m"] for sample in samples if sample["position_error_m"] is not None]
    return {
        "frames": len(samples),
        "accepted_fixes": sum(sample["vision_status"] in _ACCEPTED for sample in samples),
        "mean_valid_coverage_fraction": (sum(sample["coverage"] for sample in samples) / len(samples)
                                         if samples else None),
        "fused_rmse_m": math.sqrt(sum(error**2 for error in errors) / len(errors)) if errors else None,
    }


def analyze(dataset: Path, threshold: float) -> tuple[dict, list[dict]]:
    manifest = read_dataset_manifest(dataset)
    camera = manifest["camera"]
    optical_axis_body = (rotation_rpy(*camera["mount_rpy_rad"]) @ NADIR_CAMERA_TO_FRD)[:, 2]
    pixels = camera["width_px"] * camera["height_px"]
    truth = {float(row["timestamp_s"]): row for row in _read(dataset / "ground_truth.csv")}
    navigation = {float(row["timestamp_s"]): row for row in _read(dataset / "navigation.csv")}
    if not truth or not navigation:
        raise ValueError("the stress report requires truth and navigation samples")
    samples = []
    for frame in _read(dataset / "camera.csv"):
        timestamp = float(frame["timestamp_s"])
        if timestamp not in truth or timestamp not in navigation:
            raise ValueError(f"camera timestamp {timestamp:g} s requires synchronized truth and navigation rows")
        state, estimate = truth[timestamp], navigation[timestamp]
        rotation = np.array([float(state[key]) for key in _ATTITUDE]).reshape(3, 3)
        if not np.isfinite(rotation).all():
            raise ValueError(f"non-finite attitude at {timestamp:g} s")
        camera_down = float((rotation @ optical_axis_body)[2])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, camera_down))))
        valid_pixels = int(frame["valid_pixels"])
        if not 0 <= valid_pixels <= pixels:
            raise ValueError(f"camera coverage at {timestamp:g} s exceeds the raster dimensions")
        samples.append({
            "timestamp_s": timestamp,
            "bank_deg": math.degrees(float(state["roll_rad"])),
            "camera_off_nadir_deg": tilt,
            "coverage": valid_pixels / pixels,
            "camera_status": frame["status"],
            "vision_status": estimate["vision_status"],
            "position_error_m": math.dist(_position(estimate), _position(state)) if estimate["north_m"] else None,
        })
    if not samples or len(samples) != camera["count"]:
        raise ValueError("the camera sample count does not match the dataset manifest")
    score = read_json_object(dataset / "navigation_summary.json", "navigation summary")
    banks = [math.degrees(float(row["roll_rad"])) for row in truth.values()]
    tilts = [sample["camera_off_nadir_deg"] for sample in samples]
    ages = [float(row["fix_age_s"]) for row in navigation.values() if row["fix_age_s"]]
    return ({
        "peak_left_bank_deg": min(banks), "peak_right_bank_deg": max(banks),
        "peak_camera_off_nadir_deg": max(tilts),
        "min_camera_coverage_fraction": min(sample["coverage"] for sample in samples),
        "camera_status_counts": dict(Counter(sample["camera_status"] for sample in samples)),
        "vision_status_counts": dict(Counter(sample["vision_status"] for sample in samples)),
        "bank_threshold_deg": threshold,
        "below_bank_threshold": _stats([sample for sample in samples if abs(sample["bank_deg"]) < threshold]),
        "at_or_above_bank_threshold": _stats([sample for sample in samples if abs(sample["bank_deg"]) >= threshold]),
        "max_fix_age_s": max(ages, default=None),
        "control_status_counts": score["command_counts"],
        "truth_confirmed_captures": score["truth_confirmed_captures"],
        "waypoint_count": len(score["waypoints"]),
        "max_abs_height_error_m": score["max_abs_height_error_m"],
        "navigation_position_rmse_m": score["navigation_position_rmse_m"],
    }, samples)


def save_plot(path: Path, summary: dict, samples: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    times = [sample["timestamp_s"] for sample in samples]
    coverage = [100 * sample["coverage"] for sample in samples]
    rejected = [index for index, sample in enumerate(samples) if sample["vision_status"] not in _ACCEPTED]
    figure, (angles, quality, error) = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    try:
        angles.plot(times, [sample["bank_deg"] for sample in samples], label="Aircraft bank")
        angles.plot(times, [sample["camera_off_nadir_deg"] for sample in samples], label="Camera angle from straight down")
        threshold = summary["bank_threshold_deg"]
        for limit in (-threshold, threshold):
            angles.axhline(limit, color="0.55", linestyle=":", linewidth=1)
        angles.set(title="Hard-turn camera and navigation stress test", ylabel="Angle (°)")
        angles.legend(loc="upper right")
        quality.plot(times, coverage, color="#235392", label="Valid terrain coverage")
        if rejected:
            quality.scatter([times[i] for i in rejected], [coverage[i] for i in rejected], marker="x", s=35,
                            color="#ae4e36", zorder=3, label="No accepted camera fix")
        quality.set(ylabel="Coverage (%)", ylim=(0, 105))
        quality.legend(loc="lower left")
        error.plot(times, [sample["position_error_m"] for sample in samples], color="#426747")
        error.set(xlabel="Simulation time (s)", ylabel="3D position error (m)", ylim=(0, None))
        for panel in (angles, quality, error):
            panel.grid(alpha=0.2)
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bank-threshold-deg", type=float, default=35.0)
    args = parser.parse_args()
    if not 0 < args.bank_threshold_deg < 90:
        parser.error("--bank-threshold-deg must be between 0 and 90")
    try:
        summary, samples = analyze(args.dataset, args.bank_threshold_deg)
        (args.dataset / "turn_stress.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        save_plot(args.dataset / "turn_stress.png", summary, samples)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Turn stress report failed: {exc}\n")
    print(args.dataset / "turn_stress.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
