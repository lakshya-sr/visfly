"""Run a headless, closed-loop waypoint experiment using virtual camera and IMU observations."""

import argparse
import csv
import json
import logging
import math
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile

import cv2
import numpy as np

from configuration import load_config
from evaluation.navigation import score_route
from localization.fusion import FusionConfig, earth_rate_ned
from localization.global_position import GlobalPositionConfig, SatelliteLocalizer
from navigation.closed_loop import ClosedLoopNavigation
from navigation.controller import NavigationConfig, WaypointController
from simulation.camera import Camera
from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy
from simulation.flight_dataset import run_dataset
from simulation.terrain import Terrain
from visualization.telemetry import FlightTelemetry, ned_to_enu


def run(simulation_path: Path, navigation_path: Path, fusion_path: Path, vision_path: Path, plot: bool,
        *, live_telemetry: Path | None = None, pace: bool = False) -> Path:
    simulation = load_config(simulation_path)
    settings = simulation.dataset
    if settings is None or settings.imu is None or simulation.aircraft is None:
        raise ValueError("navigation requires a configured aircraft, camera dataset, and IMU")
    if simulation.aircraft.model != "c172p":
        raise ValueError("the waypoint controller is configured for the simulated c172p model")
    if "navigation" not in simulation.update_rates_hz or simulation.aircraft.aileron_schedule:
        raise ValueError("navigation requires a navigation update rate and no scheduled aileron commands")
    if pace and live_telemetry is None:
        raise ValueError("pacing requires --live-telemetry")
    if live_telemetry is not None and "telemetry" not in simulation.update_rates_hz:
        simulation = replace(simulation, update_rates_hz={
            **simulation.update_rates_hz, "telemetry": simulation.update_rates_hz["navigation"],
        })
    config = NavigationConfig.load(navigation_path)
    fusion = FusionConfig.load(fusion_path)
    vision = GlobalPositionConfig.load(vision_path)
    terrain = Terrain.load(settings.terrain_image, settings.terrain_metadata)
    if terrain.geographic_frame is None:
        raise ValueError("navigation requires a WGS84 geographic origin")
    for waypoint in config.waypoints_ne_m:
        terrain.world_to_pixel(*waypoint)
    latitude = math.radians(terrain.metadata["geographic_origin"]["latitude_deg"])
    camera = Camera.load(settings.camera_config)
    controller = WaypointController(config)
    loop = ClosedLoopNavigation(
        SatelliteLocalizer(terrain, vision), fusion, controller,
        rotation_rpy(*camera.mount_rpy_rad) @ NADIR_CAMERA_TO_FRD,
        rotation_rpy(*map(math.radians, settings.imu.mount_rpy_deg)), earth_rate_ned(latitude),
    )
    command_counts: Counter = Counter()
    with ExitStack() as resources:
        log = resources.enter_context(TemporaryFile(mode="w+", encoding="utf-8", newline=""))
        telemetry = None
        if live_telemetry is not None:
            telemetry = resources.enter_context(FlightTelemetry(
                live_telemetry, terrain, config.waypoints_ne_m, config.capture_radius_m, pace=pace))
        latest_navigation = None
        writer = csv.writer(log)
        writer.writerow(("timestamp_s", "status", "vision_status", "next_waypoint", "reached_waypoint",
                         "desired_course_rad", "aileron_offset", "elevator_offset", "fix_age_s",
                         "north_m", "east_m", "down_m", "v_north_mps", "v_east_mps", "v_down_mps"))

        def controls_at(timestamp_s: float) -> tuple[float, float]:
            nonlocal latest_navigation
            command, estimate = loop.update(timestamp_s)
            command_counts[command.status] += 1
            estimated = ((estimate.fix_age_s, *estimate.position_ned_m, *estimate.velocity_ned_mps)
                         if estimate is not None else (None,) * 7)
            writer.writerow((timestamp_s, command.status, loop.vision_status, controller.next_waypoint,
                             command.reached_waypoint, command.desired_course_rad,
                             command.aileron_offset, command.elevator_offset, *estimated))
            if telemetry is not None:
                position = ned_to_enu(*estimate.position_ned_m) if estimate is not None else None
                latest_navigation = (timestamp_s, position, loop.vision_status, controller.next_waypoint,
                                     estimate.fix_age_s if estimate is not None else None)
            return command.aileron_offset, command.elevator_offset

        def publish(timestamp_s, position, rotation):
            telemetry.frame(timestamp_s, position, rotation, latest_navigation)

        dataset = run_dataset(simulation, loop.observe_camera, on_imu_observation=loop.observe_imu,
                              control_offsets=controls_at, terrain=terrain,
                              on_telemetry=publish if telemetry is not None else None)
        log.seek(0)
        controls_file = dataset / "navigation.csv"
        with controls_file.open("x", encoding="utf-8", newline="") as target:
            copyfileobj(log, target)

    scores = score_route(dataset, controls_file, config.waypoints_ne_m, config.target_down_m, config.capture_radius_m, plot)
    summary = {"navigation": asdict(config), "fusion": asdict(fusion), "vision": asdict(vision),
               "command_counts": command_counts, **scores}
    with (dataset / "navigation_summary.json").open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2, allow_nan=False)
        output.write("\n")
    logging.info("Waypoint captures verified against truth: %d/%d",
                 scores["truth_confirmed_captures"], len(config.waypoints_ne_m))
    return dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--navigation", type=Path, default=Path("config/navigation_demo.json"))
    parser.add_argument("--fusion", type=Path, default=Path("config/navigation_fusion_demo.json"))
    parser.add_argument("--vision", type=Path, default=Path("config/satellite_localization.json"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--live-telemetry", type=Path, help="write an optional live JSONL feed to this new file")
    parser.add_argument("--pace", action="store_true", help="pace a fast demo using its simulated timestamps")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(1)
    try:
        output = run(args.simulation, args.navigation, args.fusion, args.vision, args.plot,
                     live_telemetry=args.live_telemetry, pace=args.pace)
    except (OSError, RuntimeError, ValueError, OverflowError, csv.Error, cv2.error, np.linalg.LinAlgError) as exc:
        logging.error("Navigation simulation failed: %s", exc)
        return 1
    logging.info("Navigation telemetry and summary at %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
