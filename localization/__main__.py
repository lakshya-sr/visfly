"""Replay camera observations through visual odometry and export estimates."""

import argparse
import csv
import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter_ns

from localization.odometry import OdometryConfig, VisualOdometry
from simulation.dataset import replay_camera


LOGGER = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the visual odometry baseline on a recorded camera stream.")
    parser.add_argument("--dataset", type=Path, required=True, help="directory of lossless camera observations")
    parser.add_argument("--config", type=Path, required=True, help="odometry settings and startup priors")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="parent directory for estimates")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        config = OdometryConfig.load(args.config)
        odometry = VisualOdometry(config)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix="odometry_", dir=args.output_dir.absolute()))
        axes = tuple(f"{axis}_{odometry.position_units}" for axis in ("north", "east", "down"))
        partial = directory / "estimates.csv.part"
        counts: Counter[str] = Counter()
        essential: Counter[str] = Counter()
        valid_count = 0
        origin_tick = None
        with partial.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "timestamp_s", *axes, "valid", "runtime_ms", "tick", "status",
                *(f"camera_to_ned_{row}{column}" for row in range(3) for column in range(3)), "diagnostics_json",
            ))
            for observation in replay_camera(args.dataset):
                start = perf_counter_ns()
                estimate = odometry.update(observation)
                runtime_ms = (perf_counter_ns() - start) / 1e6
                counts[estimate.status] += 1
                valid_count += estimate.valid
                if estimate.status == "initialized":
                    origin_tick = estimate.tick
                if status := estimate.diagnostics.get("essential_status"):
                    essential[status] += 1
                position = estimate.position_ned if estimate.valid else (None,) * 3
                attitude = tuple(value for row in estimate.camera_to_ned for value in row) if estimate.valid else (None,) * 9
                writer.writerow((
                    estimate.timestamp_s, *position, str(estimate.valid).lower(), runtime_ms, estimate.tick, estimate.status,
                    *attitude, json.dumps(estimate.diagnostics, sort_keys=True, allow_nan=False),
                ))
        partial.replace(directory / "estimates.csv")
        metadata = {
            "dataset": str(args.dataset.absolute()), "settings": asdict(config), "position_units": odometry.position_units,
            "frame": "fixed North-East-Down aligned by the startup attitude prior",
            "origin": "camera center at first initialized observation", "origin_tick": origin_tick,
            "count": sum(counts.values()), "valid": valid_count, "status_counts": dict(counts),
            "essential_diagnostic_counts": dict(essential), "runtime_scope": "odometry update, excluding PNG replay and CSV output",
        }
        with (directory / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, OverflowError, csv.Error) as exc:
        LOGGER.error("Visual odometry failed: %s", exc)
        return 1

    LOGGER.info("Produced %d valid estimates for %d observations (%s)", valid_count, sum(counts.values()), odometry.position_units)
    LOGGER.info("Visual odometry estimates at %s", directory / "estimates.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
