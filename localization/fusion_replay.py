"""Compare camera/IMU fusion with vision-only and inertial-only replay."""

import argparse
import csv
import json
import logging
import math
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from heapq import merge
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter_ns

import cv2
import numpy as np

from localization.fusion import ErrorStateFilter, FusionConfig, earth_rate_ned, vector3
from localization.global_position import GlobalPositionConfig, SatelliteLocalizer
from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy
from simulation.dataset import read_dataset_manifest, replay_camera, replay_imu
from simulation.imu import ImuObservation
from simulation.terrain import Terrain


_MODELS = ("fused", "vision_only", "imu_only")
_POSITION_HEADER = ("timestamp_s", "north_m", "east_m", "down_m", "valid", "runtime_ms", "tick", "status")


def _calibration(manifest: dict, terrain: Terrain) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    try:
        origin = terrain.metadata["geographic_origin"]
        world = manifest["world_frame"]
        if world["axes"] != "north_east_down" or world["origin"] != origin:
            raise ValueError("reference and dataset must have the same WGS84 NED origin")
        camera_mount = vector3(manifest["camera"]["mount_rpy_rad"], "camera mount")
        imu = manifest["imu"]
        imu_mount = vector3(imu["settings"]["mount_rpy_deg"], "IMU mount")
        conventions = {"axes": "sensor_xyz", "location": "center_of_gravity",
                       "acceleration": "specific_force_mps2", "angular_rate": "inertial_rad_s"}
        if any(imu[field] != value for field, value in conventions.items()):
            raise ValueError("unsupported dataset IMU metadata")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"dataset or reference is missing fusion calibration: {exc}") from exc
    latitude = math.radians(origin["latitude_deg"])
    return rotation_rpy(*camera_mount) @ NADIR_CAMERA_TO_FRD, rotation_rpy(*np.deg2rad(imu_mount)), earth_rate_ned(latitude)


def _position_row(event, position, runtime_ns: int, status: str) -> tuple:
    valid = position is not None
    return (event.timestamp_s, *(position if valid else (None,) * 3),
            str(valid).lower(), runtime_ns / 1e6, event.tick, status)


def run(dataset: Path, terrain: Terrain, vision_config: GlobalPositionConfig,
        config: FusionConfig, output_dir: Path) -> Path:
    camera_to_body, imu_to_body, earth_rate = _calibration(read_dataset_manifest(dataset), terrain)
    start = perf_counter_ns()
    localizer = SatelliteLocalizer(terrain, vision_config)
    reference_ms = (perf_counter_ns() - start) / 1e6
    output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="fusion_", dir=output_dir.absolute()))
    counts = {name: Counter() for name in _MODELS}
    files = {name: directory / f"{name}.csv.part" for name in _MODELS}

    imu_time = state_time = last_correction = None
    force = angular_rate = None
    fused = inertial = None
    fused_ns = imu_ns = 0
    with ExitStack() as stack:
        writers = {name: csv.writer(stack.enter_context(path.open("x", encoding="utf-8", newline="")))
                   for name, path in files.items()}
        writers["fused"].writerow((*_POSITION_HEADER, "vision_status", "nis", "seconds_since_correction",
                                   "std_north_m", "std_east_m", "std_down_m"))
        for name in ("vision_only", "imu_only"):
            writers[name].writerow(_POSITION_HEADER)

        # Equal-time events preserve iterable order, so the previous IMU sample
        # propagates to this time and the new reading is held for the next interval.
        for event in merge(replay_imu(dataset), replay_camera(dataset), key=lambda sample: sample.timestamp_s):
            timestamp = event.timestamp_s
            if fused is not None:
                if timestamp - imu_time > config.max_imu_gap_s + 1e-12:
                    raise ValueError(f"IMU gap exceeds max_imu_gap_s at {timestamp} s")
                if timestamp > state_time:
                    dt = timestamp - state_time
                    start = perf_counter_ns()
                    fused.predict(dt, force, angular_rate)
                    fused_ns += perf_counter_ns() - start
                    start = perf_counter_ns()
                    inertial.predict(dt, force, angular_rate)
                    imu_ns += perf_counter_ns() - start
                    state_time = timestamp

            if isinstance(event, ImuObservation):
                imu_time = timestamp
                force = imu_to_body @ event.specific_force_mps2
                angular_rate = imu_to_body @ event.angular_velocity_rad_s
                continue

            pose = None
            if any(begin <= timestamp < end for begin, end in config.camera_outages_s):
                vision_status, vision_ns = "withheld", 0
            else:
                start = perf_counter_ns()
                pose = localizer.estimate(event)
                vision_ns = perf_counter_ns() - start
                vision_status = pose.status
            vision_position = pose.position_ned_m if pose is not None else None
            status = "awaiting_vision" if fused is None else "imu_prediction"
            inertial_status = "awaiting_vision" if fused is None else "imu_prediction"
            nis = None
            if vision_position is not None:
                start = perf_counter_ns()
                body_to_ned = pose.camera_to_ned @ camera_to_body.T
                if fused is None:
                    if imu_time is None or timestamp - imu_time > config.max_imu_gap_s + 1e-12:
                        raise ValueError(f"no recent IMU sample at first valid camera pose ({timestamp} s)")
                    fused = ErrorStateFilter(vision_position, body_to_ned, config, earth_rate_ned_rad_s=earth_rate)
                    fused_ns += perf_counter_ns() - start
                    start = perf_counter_ns()
                    inertial = ErrorStateFilter(vision_position, body_to_ned, config, earth_rate_ned_rad_s=earth_rate)
                    imu_ns += perf_counter_ns() - start
                    state_time = last_correction = timestamp
                    status = inertial_status = "initialized"
                else:
                    correction = fused.correct(vision_position, body_to_ned)
                    fused_ns += perf_counter_ns() - start
                    nis = correction.normalized_innovation_squared
                    status = "vision_accepted" if correction.accepted else "vision_rejected"
                    if correction.accepted:
                        last_correction = timestamp

            fused_position = fused.position if fused is not None else None
            inertial_position = inertial.position if inertial is not None else None
            std = np.sqrt(np.diag(fused.covariance)[:3]) if fused is not None else (None,) * 3
            correction_age = timestamp - last_correction if fused is not None else None
            writers["fused"].writerow((*_position_row(event, fused_position, fused_ns + vision_ns, status),
                                        vision_status, nis, correction_age, *std))
            writers["vision_only"].writerow(_position_row(event, vision_position, vision_ns, vision_status))
            # The shared vision bootstrap is charged once to the IMU-only baseline.
            writers["imu_only"].writerow(_position_row(event, inertial_position,
                                                       imu_ns + (vision_ns if inertial_status == "initialized" else 0),
                                                       inertial_status))
            for name, label in zip(_MODELS, (status, vision_status, inertial_status)):
                counts[name][label] += 1
            fused_ns = imu_ns = 0

    metadata = {
        "dataset": str(dataset.absolute()),
        "reference": terrain.metadata,
        "reference_image_pixels_sha256": sha256(terrain.image).hexdigest(),
        "vision_settings": asdict(vision_config),
        "fusion_settings": asdict(config),
        "statuses": counts,
        "reference_feature_extraction_ms": reference_ms,
        "runtime_scope": "sensor estimation per camera interval; excludes replay I/O, reference preparation and CSV writing",
        "frame": "fixed reference-map North-East-Down in metres",
    }
    with (directory / "metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    for name, path in files.items():
        path.replace(directory / f"{name}.csv")
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference-image", type=Path, required=True)
    parser.add_argument("--reference-metadata", type=Path, required=True)
    parser.add_argument("--vision-config", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(1)
    try:
        terrain = Terrain.load(args.reference_image, args.reference_metadata)
        vision_config = GlobalPositionConfig.load(args.vision_config)
        fusion_config = FusionConfig.load(args.config)
        directory = run(args.dataset, terrain, vision_config, fusion_config, args.output_dir)
    except (OSError, ValueError, OverflowError, csv.Error, cv2.error, np.linalg.LinAlgError) as exc:
        logging.error("Fusion replay failed: %s", exc)
        return 1
    logging.info("Fused, vision-only and IMU-only estimates in %s", directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
