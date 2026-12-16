"""Run a local ArduPlane SITL flight using the Visfly physics and camera pipeline."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, replace
from fractions import Fraction
from functools import partial
import json
import logging
import math
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

import cv2
import numpy as np

from cli_options import CONFIG as _CONFIG, PUNE_MAPS, add_flight_arguments, imagery_directory, validate_arduplane_binary
from configuration import finite_number, load_config, read_json_object
from evaluation.sitl_metrics import score_run
from localization.global_position import GlobalPositionConfig, RegionalSatelliteLocalizer, SatelliteLocalizer
from localization.gradient_position import GradientConfig, GradientLocalizer, GradientPrior
from simulation.aircraft import AIRCRAFT_FIELDS, RASCAL_MODEL, Aircraft, aircraft_row
from simulation.camera import BodyPose, Camera
from simulation.coordinates import NADIR_CAMERA_TO_FRD, LocalNEDFrame, ned_axes, rotation_rpy
from simulation.terrain import Terrain
from sitl.audit import audit
from sitl.protocol import ServoFrame, attitude_quaternion, sensor_datagram
from sitl.realtime import VISION_FIELDS, PendingCamera, RealtimeConfig, camera_work, pace, record_vision
from sitl.route import Mission, RouteProgress, flight_envelope
from sitl.vision import PoseVelocity, publish_pose


LOGGER = logging.getLogger(__name__)


def guidance(link, mavlink, frame, waypoint, altitude) -> None:
    latitude, longitude, _ = frame.ned_to_geographic(*waypoint, 0)
    link.mav.command_int_send(
        1, 1, mavlink.MAV_FRAME_GLOBAL_INT, mavlink.MAV_CMD_DO_REPOSITION, 0, 0,
        -1, mavlink.MAV_DO_REPOSITION_FLAGS_CHANGE_MODE, 0, math.nan,
        round(math.degrees(latitude) * 1e7), round(math.degrees(longitude) * 1e7), altitude,
    )


def send_mission_item(link, mavlink, frame, mission, index, altitude):
    if not 0 <= index <= len(mission.waypoints):
        raise RuntimeError(f"ArduPlane requested invalid mission item {index}")
    # Item zero is ArduPilot's home record. The first route waypoint is item one.
    point = mission.waypoints[index - 1] if index else (0, 0)
    latitude, longitude, _ = frame.ned_to_geographic(*point, 0)
    link.mav.mission_item_int_send(
        1, 1, index, mavlink.MAV_FRAME_GLOBAL_INT, mavlink.MAV_CMD_NAV_WAYPOINT, 0, 1,
        0, max(1, math.floor(mission.capture_radius_m)), 0, 0,
        round(math.degrees(latitude) * 1e7), round(math.degrees(longitude) * 1e7), altitude,
        mavlink.MAV_MISSION_TYPE_MISSION,
    )


def validate_reference_terrain(camera_terrain: Terrain, reference: Terrain) -> None:
    """Ensure camera poses, navigation priors and matches share a metric frame."""
    origin = (camera_terrain.metadata or {}).get("geographic_origin")
    if origin is None or (reference.metadata or {}).get("geographic_origin") != origin:
        raise ValueError("camera and reference maps must share the same WGS 84 NED origin")
    if reference.terrain_down_m != camera_terrain.terrain_down_m:
        raise ValueError("camera and reference maps must use the same ground-plane elevation")


def run(args, mavutil) -> Path:
    if args.measure_vision and args.source != "gps":
        raise ValueError("--measure-vision requires --source gps")
    reference_directory = PUNE_MAPS / args.reference_imagery if args.reference_imagery else args.reference_terrain_directory
    use_localizer = args.source == "vision" or args.measure_vision
    if reference_directory is not None and not use_localizer:
        raise ValueError("a reference map requires --source vision or --source gps --measure-vision")
    config = load_config(args.config)
    if args.duration is not None:
        if not 8 <= args.duration <= 180:
            raise ValueError("duration must be between 8 and 180 simulated seconds")
        config = replace(config, duration_s=args.duration)
    settings = config.dataset
    if settings is None or config.aircraft is None or config.aircraft.model not in {"c172p", RASCAL_MODEL}:
        raise ValueError("the SITL example requires a Rascal 110 or C172P and a camera dataset configuration")
    if directory := imagery_directory(args):
        root = directory.resolve()
        settings = replace(settings, terrain_image=root / "map.png", terrain_metadata=root / "metadata.json")
    if args.shutter_ms is not None:
        settings = replace(settings, imperfections=replace(settings.imperfections, shutter_exposure_s=args.shutter_ms / 1000))
    config = replace(config, dataset=settings)
    if config.aircraft.aileron_schedule:
        raise ValueError("actuator schedules cannot be combined with SITL servo outputs")
    rate = round(1 / config.timestep_s)
    if rate != 100 or config.timestep_s != 0.01:
        raise ValueError("the supplied SITL parameter profile requires a 0.01 s step")
    camera_rate = Fraction(str(config.update_rates_hz["camera"])) / rate
    if not 0 < camera_rate <= 1:
        raise ValueError("invalid camera rate")
    route = args.route or ("straight" if config.aircraft.model == RASCAL_MODEL else None)
    preset = _CONFIG / (f"sitl_route_{route}.json" if route else "sitl_guidance.json")
    settings_route = read_json_object(args.guidance or preset, "SITL waypoint settings")
    LOGGER.info("Loading flight profile %s and camera terrain %s", args.config, settings.terrain_image)
    terrain = Terrain.load(settings.terrain_image, settings.terrain_metadata)
    frame = terrain.geographic_frame
    if frame is None:
        raise ValueError("SITL requires a georeferenced terrain origin")
    mission = Mission.parse(settings_route, terrain)
    camera = Camera.load(settings.camera_config)
    realtime = RealtimeConfig.load(args.realtime_config)
    reference_image, reference_metadata = settings.terrain_image, settings.terrain_metadata
    reference_terrain = terrain
    if reference_directory is not None:
        root = reference_directory.resolve()
        reference_image, reference_metadata = root / "map.png", root / "metadata.json"
        if (reference_image, reference_metadata) != (settings.terrain_image, settings.terrain_metadata):
            reference_terrain = Terrain.load(reference_image, reference_metadata)
        validate_reference_terrain(terrain, reference_terrain)
    method = args.vision_method
    if method == "auto":
        method = "gradient" if reference_terrain is not terrain else "sift"
    LOGGER.info("SITL plan: %s, %d waypoints, %.1f s flight limit, camera %.2f Hz, %s",
                config.aircraft.model, len(mission.waypoints), config.duration_s, config.update_rates_hz["camera"],
                f"{method} localization ({'measurement' if args.measure_vision else 'navigation'})" if use_localizer else "GPS only")
    vision_config = gradient_config = None
    localizer = None
    if use_localizer and method == "gradient":
        gradient_config = GradientConfig.load(args.gradient_config)
        localizer = GradientLocalizer(reference_terrain, gradient_config)
    elif use_localizer:
        vision_config = GlobalPositionConfig.load(args.vision_config)
        if max(reference_terrain.width_px, reference_terrain.height_px) * reference_terrain.resolution_m_per_px > 1400:
            LOGGER.info("Preparing satellite reference windows for the planned route")
            localizer = RegionalSatelliteLocalizer(reference_terrain, vision_config,
                                                   search_span_m=realtime.vision_search_span_m,
                                                   match_radius_m=realtime.vision_match_radius_m, vectorized_matching=True)
            points = ((0, 0), *mission.waypoints)
            midpoints = [tuple((a + b) / 2 for a, b in zip(start, end)) for start, end in zip(points, points[1:])]
            localizer.prepare((*points, *midpoints))
        else:
            localizer = SatelliteLocalizer(reference_terrain, vision_config, vectorized_matching=True)
    aircraft = Aircraft(config.aircraft, config.timestep_s, config.random_seed, world_frame=frame)
    state = aircraft.state()
    if terrain.terrain_down_m - state.position_ned_m[2] <= mission.minimum_clearance_m:
        raise ValueError("initial altitude must exceed the minimum terrain clearance")
    world_axes = np.asarray(frame.axes_ecef)
    origin = terrain.metadata["geographic_origin"]
    # The local benchmark uses the same numerical altitude at the map and SITL origins.
    home = f"{origin['latitude_deg']},{origin['longitude_deg']},{origin['ellipsoid_height_m']},{config.aircraft.heading_deg}"

    defaults = [_CONFIG / "sitl_plane.parm"]
    if config.aircraft.model == RASCAL_MODEL:
        defaults.append(_CONFIG / "sitl_rascal.parm")
    if args.source == "vision":
        defaults.append(_CONFIG / "sitl_externalnav.parm")
    use_vision_velocity = args.source == "vision" and (
        args.vision_velocity or (method == "sift" and len(mission.waypoints) > 1)
    )
    if use_vision_velocity:
        defaults.append(_CONFIG / "sitl_externalnav_velocity.parm")
    defaults += [path.resolve() for path in args.extra_params]
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if args.run_directory is None:
        output = Path(mkdtemp(prefix=f"sitl_{args.source}_", dir=config.output_dir)).resolve()
    else:
        output = args.run_directory.resolve()
        output.mkdir()

    (output / "config.json").write_text(json.dumps(asdict(config), default=str, indent=2) + "\n")
    (output / "guidance.json").write_text(json.dumps(settings_route, indent=2) + "\n")
    (output / "realtime_config.json").write_text(json.dumps(asdict(realtime), indent=2) + "\n")
    imagery = {
        "camera": {"image": str(settings.terrain_image), "metadata": str(settings.terrain_metadata),
                   "provider": terrain.metadata.get("provider")},
        "reference": {"image": str(reference_image), "metadata": str(reference_metadata),
                      "provider": reference_terrain.metadata.get("provider")} if use_localizer else None,
    }
    (output / "imagery.json").write_text(json.dumps(imagery, indent=2) + "\n")
    parameter_lines = [path.read_text() for path in defaults]
    if len(mission.waypoints) > 1:
        parameter_lines.append(f"WP_MAX_RADIUS {max(1, math.floor(mission.capture_radius_m))}\n")
    if args.source == "vision":
        parameter_lines.append(f"VISO_DELAY_MS {realtime.vision_delay_ms}\n")
    parameters = output / "parameters.parm"
    parameters.write_text("\n".join(parameter_lines), encoding="utf-8", newline="\n")
    if vision_config is not None:
        (output / "vision_config.json").write_text(json.dumps(asdict(vision_config), indent=2) + "\n")
    if gradient_config is not None:
        (output / "gradient_config.json").write_text(json.dumps(asdict(gradient_config), indent=2) + "\n")
    previews = output / "camera" if args.record_camera_preview else None
    if previews is not None:
        previews.mkdir()
    LOGGER.info("ArduPlane logs and Visfly observations at %s", output)
    mavlink = mavutil.mavlink

    with (ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera") as camera_worker,
          socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as physics,
          (output / "arduplane.log").open("w") as console,
          (output / "physics.csv").open("w", newline="") as physics_log,
          (output / "vision.csv").open("w", newline="", buffering=1) as vision_log,
          (output / "mavlink.jsonl").open("w") as telemetry_log,
          (output / "track.jsonl").open("w", encoding="utf-8", buffering=1) as track):
        physics.bind(("127.0.0.1", 0))
        physics.settimeout(12)
        command = [str(args.binary.resolve()), "--model", "JSON:127.0.0.1", "--home", home,
                   "--rate", str(rate), "--speedup", "1", "--base-port", str(args.base_port),
                   "--sim-port-out", str(physics.getsockname()[1]), "--defaults", parameters.name]
        LOGGER.info("Starting ArduPlane on port %d and waiting for initial GPS and EKF state", args.base_port)
        process = subprocess.Popen(command, cwd=output, stdout=console, stderr=subprocess.STDOUT)
        try:
            link = mavutil.mavlink_connection(f"tcp:127.0.0.1:{args.base_port}", source_system=255,
                                               retries=15, reconnect_delay=0.2)
            try:
                report = exchange(args, mavutil, link, physics, process, aircraft, state, world_axes, frame, terrain,
                                  camera, localizer, config, camera_rate, mission,
                                  csv.writer(physics_log), csv.writer(vision_log), telemetry_log, track,
                                  use_vision_velocity, previews, realtime, camera_worker)
            finally:
                link.close()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    report.update(audit(output, mavutil, report["gps_disable_requested_s"], report["vision_release_delay_ms"]))
    report["imagery"] = imagery
    report["vision_mode"] = "measurement" if args.measure_vision else "navigation" if use_localizer else "off"
    report["vision_method"] = method if use_localizer else None
    report["shutter_exposure_ms"] = settings.imperfections.shutter_exposure_s * 1000
    report["shutter_samples"] = settings.imperfections.shutter_samples if report["shutter_exposure_ms"] else 1
    report["vision_handoff_ok"] = (args.source == "vision" and report["onboard_secondary_source_event"]
                                  and report["onboard_vision_poses_accepted_after_gps_loss"] > 0
                                  and report["ekf_absolute_position_after_gps_loss"]
                                  and report["gps_fix_type_at_end"] in (0, 1, 2))
    if use_localizer:
        report["vision_evaluation"] = score_run(output, report)
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "summary.json")
    LOGGER.info("SITL finished: %s, %.2f s simulated, %d/%d waypoints captured",
                report["stop_reason"], report["simulation_seconds"], len(report["truth_captures"]), len(mission.waypoints))
    return output


def exchange(args, mavutil, link, physics, process, aircraft, state, world_axes, frame, terrain,
             camera, localizer, config, camera_rate, mission, truth, vision, telemetry, track,
             use_vision_velocity, previews, realtime, camera_worker):
    mavlink = mavutil.mavlink
    mission_alt = state.altitude_m
    minimum_flight_airspeed = 12 if config.aircraft.model == RASCAL_MODEL else 23
    estimated_route = RouteProgress(mission)
    scored_route = RouteProgress(mission)
    auto_route = len(mission.waypoints) > 1 and not args.observe_only
    flight_mode = "AUTO" if auto_route else "GUIDED"
    mission_uploaded = not auto_route
    last_upload = -math.inf
    target_confirmed = False
    estimated_ne = estimated_down = None
    estimated_time = -math.inf
    position_boot_s = attitude_boot_s = None
    boot_offset_s = math.inf
    velocity_ekf = angular_velocity = None
    body_to_ekf = None
    uses_gradient = isinstance(localizer, GradientLocalizer)
    gradient_misses = 0
    camera_to_body = rotation_rpy(*camera.mount_rpy_rad) @ NADIR_CAMERA_TO_FRD
    position_std_m = localizer.config.position_std_m if uses_gradient else 0.8
    ekf_history = deque(maxlen=10)
    latest_visual_position = None
    latest_visual_velocity = None
    latest_preview = None
    preview_interval = math.ceil(0.2 / config.timestep_s)
    release_steps = round(realtime.vision_delay_ms / (1000 * config.timestep_s))
    process_camera = partial(camera_work, camera, terrain, config.dataset.imperfections,
                             config.random_seed, realtime.vision_image_width_px)
    pending_camera = None
    ready_vision = deque()
    vision_status = "waiting"
    velocity_fit = PoseVelocity() if use_vision_velocity else None
    closest_distances = [math.inf] * len(mission.waypoints)
    truth.writerow((*AIRCRAFT_FIELDS, "pwm_aileron", "pwm_elevator", "pwm_throttle", "pwm_rudder", "guided", "wall_lag_ms"))
    vision.writerow(VISION_FIELDS)
    epoch = None
    max_wall_lag = lagged_ticks = 0
    last_frame = -1
    tick = 0
    payload = b""
    sensor_sent_at = -math.inf
    mode = ""
    armed = False
    position_ready = False
    ekf_healthy_since = None
    map_to_ekf = ekf_offset = None
    source_reported = False
    gps_max_fix = 0
    requests_sent = False
    heartbeat_seen = False
    last_arm = last_guidance = -math.inf
    last_source_request = -math.inf
    last_vision_sample = last_vision_publish = -math.inf
    source_switched = gps_disable_confirmed = False
    gps_disable_requested = None
    source_switch_s = None
    gps_fix_type = None
    absolute_after_gps_loss = False
    fixes = sent = attempted = controls = 0
    skipped_busy = missed_deadline = completed_estimates = 0
    total_processing_ms = 0.0
    min_coverage = 1.0
    squared_error = 0.0
    minimum_clearance = math.inf
    minimum_airspeed = math.inf
    stop_reason = "time limit"
    guided_since = flight_start = None
    ekf_positions = 0
    flight_steps = Fraction(str(config.duration_s)) // Fraction(str(config.timestep_s))
    startup_steps = math.ceil(mission.startup_timeout_s / config.timestep_s)
    startup_log_steps = round(5 / config.timestep_s)
    progress_log_steps = round(10 / config.timestep_s)
    while flight_start is None or tick - flight_start <= flight_steps:
        try:
            packet, address = physics.recvfrom(256)
        except TimeoutError as exc:
            raise RuntimeError(f"SITL physics timed out at step {tick}, process status {process.poll()}") from exc
        servo = ServoFrame.decode(packet)
        if servo.index == last_frame:
            # A queued retransmission is not a new physics step.
            if perf_counter() - sensor_sent_at >= 0.5:
                physics.sendto(payload, address)
                sensor_sent_at = perf_counter()
            continue
        if last_frame >= 0 and servo.index != (last_frame + 1) % (1 << 32):
            raise RuntimeError(f"SITL physics skipped or reset from actuator frame {last_frame} to {servo.index}")
        last_frame = servo.index
        timestamp = round(tick * config.timestep_s, 9)
        if epoch is None:
            epoch = perf_counter()
        wall_lag = pace(epoch, timestamp)
        max_wall_lag = max(max_wall_lag, wall_lag)
        lagged_ticks += wall_lag >= config.timestep_s

        while (message := link.recv_match(blocking=False)) is not None:
            topic = message.get_type()
            if topic in {"HEARTBEAT", "STATUSTEXT", "GPS_RAW_INT", "GPS_GLOBAL_ORIGIN", "EKF_STATUS_REPORT",
                         "LOCAL_POSITION_NED", "GLOBAL_POSITION_INT", "COMMAND_ACK", "PARAM_VALUE",
                         "MISSION_ACK", "MISSION_CURRENT", "MISSION_ITEM_REACHED"} or (uses_gradient and topic == "ATTITUDE"):
                telemetry.write(json.dumps({"simulation_s": timestamp, **message.to_dict()}) + "\n")
            if topic == "HEARTBEAT" and message.get_srcSystem() == 1:
                heartbeat_seen = True
                mode = mavutil.mode_string_v10(message)
                armed = bool(message.base_mode & mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            elif topic == "GPS_GLOBAL_ORIGIN":
                ekf_frame = LocalNEDFrame(math.radians(message.latitude * 1e-7),
                                          math.radians(message.longitude * 1e-7), message.altitude / 1000)
                ekf_axes = np.asarray(ekf_frame.axes_ecef)
                map_to_ekf = ekf_axes @ world_axes.T
                ekf_offset = ekf_axes @ (np.asarray(frame.origin_ecef_m) - ekf_frame.origin_ecef_m)
            elif topic == "GPS_RAW_INT":
                gps_fix_type = int(message.fix_type)
                gps_max_fix = max(gps_max_fix, gps_fix_type)
            elif topic == "EKF_STATUS_REPORT":
                position_ready = bool(message.flags & mavlink.EKF_POS_HORIZ_ABS)
                innovation_ok = message.velocity_variance < 1 and message.pos_horiz_variance < 1
                if position_ready and innovation_ok:
                    if ekf_healthy_since is None:
                        ekf_healthy_since = timestamp
                else:
                    ekf_healthy_since = None
                absolute_after_gps_loss |= (gps_disable_confirmed and gps_fix_type is not None
                                            and gps_fix_type < 3 and position_ready)
            elif topic == "LOCAL_POSITION_NED":
                ekf_positions += 1
            elif topic == "GLOBAL_POSITION_INT" and message.get_srcSystem() == 1:
                north, east, estimated_down = frame.geographic_to_ned(
                    math.radians(message.lat * 1e-7), math.radians(message.lon * 1e-7), message.alt * 0.001,
                )
                estimated_ne = north, east
                estimated_time = timestamp
                position_boot_s = message.time_boot_ms / 1000
                boot_offset_s = min(boot_offset_s, timestamp - position_boot_s)
                velocity_ekf = np.array([message.vx, message.vy, message.vz]) / 100
                if position_ready:
                    ekf_history.append((position_boot_s + boot_offset_s, estimated_ne, velocity_ekf[:2]))
            elif topic == "ATTITUDE" and uses_gradient and message.get_srcSystem() == 1:
                body_to_ekf = rotation_rpy(message.roll, message.pitch, message.yaw)
                attitude_boot_s = message.time_boot_ms / 1000
                boot_offset_s = min(boot_offset_s, timestamp - attitude_boot_s)
                angular_velocity = np.array([message.rollspeed, message.pitchspeed, message.yawspeed])
            elif topic in {"MISSION_REQUEST_INT", "MISSION_REQUEST"} and auto_route:
                send_mission_item(link, mavlink, frame, mission, message.seq, mission_alt)
                last_upload = timestamp
            elif topic == "MISSION_ACK" and auto_route:
                if message.type != mavlink.MAV_MISSION_ACCEPTED:
                    raise RuntimeError(f"ArduPlane rejected the mission (MAV_MISSION_RESULT {message.type})")
                mission_uploaded = target_confirmed = True
            elif topic == "COMMAND_ACK" and message.command == mavlink.MAV_CMD_DO_REPOSITION:
                target_confirmed = message.result == mavlink.MAV_RESULT_ACCEPTED
            elif topic == "COMMAND_ACK" and message.command == mavlink.MAV_CMD_SET_EKF_SOURCE_SET:
                if message.result == mavlink.MAV_RESULT_ACCEPTED:
                    if not source_switched:
                        LOGGER.info("ArduPlane accepted the ExternalNav EKF source at %.2f s", timestamp)
                    source_switched = True
                    source_switch_s = timestamp
                    ekf_healthy_since = None
            elif topic == "PARAM_VALUE" and message.param_id == "SIM_GPS1_ENABLE":
                if not gps_disable_confirmed and message.param_value == 0:
                    LOGGER.info("ArduPlane confirmed simulated GPS disabled at %.2f s", timestamp)
                gps_disable_confirmed |= message.param_value == 0
            elif topic == "STATUSTEXT" and "external nav" in message.text.lower():
                source_reported = True
                LOGGER.info("ArduPlane: %s", message.text)

        controlled = armed and mode == flight_mode
        if flight_start is None and ((position_ready and args.observe_only) or controlled):
            flight_start = tick
        if flight_start is None and tick >= startup_steps:
            raise RuntimeError("ArduPlane did not complete the startup checks before the simulated deadline")
        if flight_start is not None and tick > flight_start:
            if armed:
                aircraft.set_controls(**servo.aircraft_controls())
            if controlled:
                controls += 1
            state = aircraft.step()
        clearance = terrain.terrain_down_m - state.position_ned_m[2]
        airspeed = aircraft.true_airspeed_mps()
        if flight_start is None and tick and tick % startup_log_steps == 0:
            LOGGER.info("SITL startup %.0f/%.0f s: GPS fix %s, EKF position %s, mode %s",
                        timestamp, mission.startup_timeout_s, gps_fix_type if gps_fix_type is not None else "pending",
                        "ready" if position_ready else "pending", mode or "waiting for heartbeat")
        if flight_start is not None and tick > flight_start and (tick - flight_start) % progress_log_steps == 0:
            LOGGER.info("Flight %.0f/%.0f s: %d/%d waypoints reached, %.1f m clearance, %.1f m/s airspeed",
                        (tick - flight_start) * config.timestep_s, config.duration_s,
                        estimated_route.index, len(mission.waypoints), clearance, airspeed)
        flight_abort = None
        if flight_start is not None:
            minimum_clearance = min(minimum_clearance, clearance)
            minimum_airspeed = min(minimum_airspeed, airspeed)
            flight_abort = flight_envelope(clearance, airspeed, *state.attitude_rpy_rad[:2],
                                           mission.minimum_clearance_m, min_airspeed_mps=minimum_flight_airspeed)
        if flight_start is not None and not args.observe_only:
            scored_route.update(state.position_ned_m[:2], timestamp)
        if controlled:
            if guided_since is None:
                guided_since = timestamp
                LOGGER.info("ArduPlane %s actuator control started at %.2f s", flight_mode, timestamp)
            for i, point in enumerate(mission.waypoints):
                closest_distances[i] = min(closest_distances[i], math.dist(point, state.position_ned_m[:2]))
            if position_ready and estimated_time == timestamp and estimated_ne is not None and target_confirmed:
                if estimated_route.update(estimated_ne, timestamp):
                    LOGGER.info("EKF reached waypoint %d/%d at %.2f s",
                                estimated_route.index, len(mission.waypoints), timestamp)
        body_to_ned = world_axes @ np.asarray(ned_axes(state.latitude_rad, state.longitude_rad)).T @ rotation_rpy(
            *state.attitude_rpy_rad)
        if flight_start is None:
            sample_state = replace(state, velocity_ned_mps=(0.0, 0.0, 0.0))
            force = body_to_ned.T @ np.array([0.0, 0.0, -9.80665])
            gyro = (0.0, 0.0, 0.0)
        else:
            sample_state = state
            force, _ = aircraft.imu_inputs()
            gyro = state.angular_velocity_body_rad_s
        payload = sensor_datagram(timestamp, sample_state, attitude_quaternion(body_to_ned), force, gyro,
                                  airspeed_mps=aircraft.calibrated_airspeed_mps() if flight_start is not None else 0.0)
        physics.sendto(payload, address)
        sensor_sent_at = perf_counter()
        truth.writerow((*aircraft_row(sample_state, timestamp), *servo.pwm[:4], controlled, wall_lag * 1000))

        route_finished = auto_route and estimated_route.target is None and scored_route.target is None
        if pending_camera is not None and pending_camera.future.done():
            result = pending_camera.future.result()
            if result.preview is not None:
                latest_preview = result.preview
            if result.estimate is not None:
                ready_vision.append((result, timestamp, pending_camera))
                if result.estimate.valid:
                    gradient_misses = 0
                elif result.estimate.status in {"low_gradient_correlation", "gradient_peak_at_search_edge"}:
                    gradient_misses += 1
            pending_camera = None
        while ready_vision and ready_vision[0][0].tick + release_steps <= tick:
            result, available_s, capture = ready_vision.popleft()
            estimate = result.estimate
            if (estimate.tick, estimate.timestamp_s) != (result.tick, result.timestamp_s):
                raise RuntimeError("camera estimate is tagged with a different capture time")
            completed_estimates += 1
            total_processing_ms += result.processing_ms
            min_coverage = min(min_coverage, result.coverage)
            if estimate.valid:
                fixes += 1
                # Evaluation uses truth from capture time outside the worker.
                squared_error += math.dist(estimate.position_ned_m, capture.truth) ** 2
            message_sent = False
            if (tick != result.tick + release_steps
                    or result.finished_at - capture.captured_at > realtime.vision_delay_ms / 1000):
                disposition = "deadline_missed"
                missed_deadline += 1
            elif flight_abort or route_finished:
                disposition = "run_ended"
            elif args.measure_vision:
                disposition = "measured" if estimate.valid else "invalid"
            else:
                # ArduPlane estimates the clock offset from packet arrival.
                # Fixed release age lets VISO_DELAY_MS recover capture time.
                velocity_ned = velocity_fit.update(estimate) if velocity_fit is not None else None
                message_sent = publish_pose(link, mavlink, estimate, camera.mount_rpy_rad,
                                            map_to_ekf=map_to_ekf, ekf_offset=ekf_offset,
                                            position_std_m=position_std_m,
                                            velocity_ned=velocity_ned, use_vision_velocity=use_vision_velocity)
                disposition = "published" if message_sent else "invalid"
                if message_sent:
                    sent += 1
                    last_vision_sample = result.timestamp_s
                    last_vision_publish = timestamp
                    latest_visual_position = estimate.position_ned_m
                    latest_visual_velocity = velocity_ned
            vision_status = estimate.status if disposition in {"published", "measured", "invalid"} else disposition
            record_vision(vision, capture, result, available_s, disposition, timestamp if message_sent else None)
        camera_due = tick * camera_rate // 1 > (tick - 1) * camera_rate // 1
        estimate_due = camera_due and localizer is not None and map_to_ekf is not None
        preview_due = (camera_due and previews is not None
                       and (latest_preview is None or tick - latest_preview["tick"] >= preview_interval))
        if (estimate_due or preview_due) and not (flight_abort or route_finished):
            attempted += estimate_due
            if pending_camera is None:
                prior = None
                position_prior_age_ms = attitude_prior_age_ms = None
                if estimate_due and isinstance(localizer, RegionalSatelliteLocalizer):
                    if position_ready and timestamp - estimated_time <= 0.6:
                        prior = estimated_ne
                    elif latest_visual_position is not None:
                        prior = latest_visual_position[:2]
                    else:
                        # Map coordinates of the GPS-initialized EKF origin.
                        prior = (map_to_ekf.T @ -ekf_offset)[:2]
                elif (estimate_due and uses_gradient and position_ready and position_boot_s is not None
                      and attitude_boot_s is not None):
                    # Telemetry is drained after receiving the response to the preceding physics sample.
                    position_age = max(0.0, timestamp - (position_boot_s + boot_offset_s)) + config.timestep_s
                    attitude_age = max(0.0, timestamp - (attitude_boot_s + boot_offset_s)) + config.timestep_s
                    position_prior_age_ms = position_age * 1000
                    attitude_prior_age_ms = attitude_age * 1000
                    if position_age <= 0.45 and attitude_age <= 0.12:
                        position = np.array((*estimated_ne, estimated_down)) + map_to_ekf.T @ velocity_ekf * position_age
                        body_at_capture = body_to_ekf @ cv2.Rodrigues(angular_velocity * attitude_age)[0]
                        prior = GradientPrior(tuple(position), map_to_ekf.T @ body_at_capture @ camera_to_body)
                pose = BodyPose(state.position_ned_m, body_to_world=body_to_ned)
                capture_wall = perf_counter()
                future = camera_worker.submit(process_camera, localizer if estimate_due else None,
                                              pose, tick, timestamp, prior, previews if preview_due else None,
                                              velocity_ned_mps=sample_state.velocity_ned_mps,
                                              angular_velocity_body_rad_s=gyro, reacquire=gradient_misses >= 2)
                pending_camera = PendingCamera(future, tick, timestamp, capture_wall,
                                               state.position_ned_m if estimate_due else None,
                                               position_prior_age_ms, attitude_prior_age_ms)
            elif estimate_due:
                skipped_busy += 1
                vision.writerow((tick, timestamp, "busy", False, "", "", "", "", "", "", "skipped_busy", *("",) * 8))
        if tick % 10 == 0 or flight_abort or route_finished or preview_due:
            track.write(json.dumps({
                "t": timestamp, "flight_s": None if flight_start is None else round((tick - flight_start) * config.timestep_s, 2),
                "ne": state.position_ned_m[:2], "down": float(state.position_ned_m[2]),
                "velocity_ned_mps": sample_state.velocity_ned_mps, "angular_velocity_body_rad_s": gyro,
                "basis": list(body_to_ned.ravel()), "estimate_ne": estimated_ne if position_ready else None,
                "estimate_down": estimated_down if position_ready else None,
                "clearance_m": clearance, "airspeed_mps": airspeed if flight_start is not None else 0.0,
                "bank_deg": math.degrees(state.attitude_rpy_rad[0]), "heading_deg": math.degrees(state.attitude_rpy_rad[2]) % 360,
                "waypoint": estimated_route.index, "pose_age_s": timestamp - last_vision_sample if sent else None,
                "vision_capture_s": last_vision_sample if sent else None,
                "vision_publish_s": last_vision_publish if sent else None,
                "vision_status": vision_status, "mode": mode, "gps_fix": gps_fix_type, "external_nav": source_switched,
                "camera": latest_preview,
            }, allow_nan=False) + "\n")
        if flight_abort:
            stop_reason = flight_abort
            LOGGER.warning("Simulation stopped at %.2f s before continuing outside the flight envelope (%s)", timestamp, flight_abort)
            break
        if route_finished:
            stop_reason = "route complete"
            break

        if tick % 100 == 0:
            link.mav.heartbeat_send(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            if localizer is not None and map_to_ekf is None:
                link.mav.command_long_send(1, 1, mavlink.MAV_CMD_REQUEST_MESSAGE, 0,
                                           mavlink.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN, 0, 0, 0, 0, 0, 0)
        if heartbeat_seen and not requests_sent:
            link.mav.request_data_stream_send(1, 1, mavlink.MAV_DATA_STREAM_ALL, 5, 1)
            if uses_gradient:
                link.mav.command_long_send(
                    1, 1, mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, mavlink.MAVLINK_MSG_ID_ATTITUDE, 40000, 0, 0, 0, 0, 0,
                )
            requests_sent = True
        if heartbeat_seen and position_ready and not mission_uploaded and timestamp - last_upload >= 2:
            link.mav.mission_count_send(1, 1, len(mission.waypoints) + 1, mavlink.MAV_MISSION_TYPE_MISSION)
            last_upload = timestamp
        if not args.observe_only and mission_uploaded and position_ready and timestamp >= 2:
            if not armed and timestamp - last_arm >= 2:
                link.mav.command_long_send(1, 1, mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
                last_arm = timestamp
            elif armed and mode != flight_mode and timestamp - last_guidance >= 1:
                if auto_route:
                    link.mav.command_long_send(
                        1, 1, mavlink.MAV_CMD_DO_SET_MODE, 0, mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                        link.mode_mapping()["AUTO"], 0, 0, 0, 0, 0,
                    )
                else:
                    guidance(link, mavlink, frame, mission.waypoints[0], mission_alt)
                last_guidance = timestamp

        if args.source == "vision" and flight_start is not None:
            since_launch = (tick - flight_start) * config.timestep_s
            fresh_vision = timestamp - last_vision_sample < 0.4
            matched_ekf = min(ekf_history, key=lambda row: abs(row[0] - last_vision_sample), default=None)
            position_agrees = (matched_ekf is not None and timestamp - estimated_time <= 0.5
                               and abs(matched_ekf[0] - last_vision_sample) <= 0.25 and latest_visual_position is not None
                               and math.dist(matched_ekf[1], latest_visual_position[:2]) < 15)
            velocity_agrees = (matched_ekf is not None and latest_visual_velocity is not None
                               and math.dist(matched_ekf[2], latest_visual_velocity[:2]) < 6)
            # A GPS fallback can look healthy in position telemetry while EKF3 rejects
            # innovations from the stationary-to-airborne transition. Check EKF3 itself.
            innovations_agree = ekf_healthy_since is not None and timestamp - ekf_healthy_since >= 0.35
            if uses_gradient:
                agreement = position_agrees and innovations_agree and (not use_vision_velocity or velocity_agrees)
            else:
                agreement = not use_vision_velocity or (position_agrees and velocity_agrees and innovations_agree)
            if (fresh_vision and agreement and since_launch >= mission.vision_switch_after_launch_s
                    and not source_switched and timestamp - last_source_request >= 1):
                if last_source_request == -math.inf:
                    LOGGER.info("Requesting the ExternalNav EKF source at %.2f s", timestamp)
                link.mav.command_long_send(1, 1, mavlink.MAV_CMD_SET_EKF_SOURCE_SET, 0, 2, 0, 0, 0, 0, 0, 0)
                last_source_request = timestamp
            if (source_switched and timestamp - source_switch_s >= 1
                    and fresh_vision and agreement and gps_disable_requested is None):
                LOGGER.info("Requesting simulated GPS disable at %.2f s", timestamp)
                link.mav.param_set_send(1, 1, b"SIM_GPS1_ENABLE", 0, mavlink.MAV_PARAM_TYPE_INT8)
                gps_disable_requested = timestamp

        tick += 1

    if not heartbeat_seen:
        raise RuntimeError("no ArduPlane heartbeat was received")
    wall_seconds = perf_counter() - epoch
    for result, available_s, capture in ready_vision:
        record_vision(vision, capture, result, available_s, "run_ended")
    if pending_camera is not None and pending_camera.truth is not None:
        vision.writerow((pending_camera.tick, pending_camera.timestamp_s, "pending", False, "", "", "", "", "", "",
                         "run_ended", "", "", "", "", pending_camera.position_prior_age_ms,
                         pending_camera.attitude_prior_age_ms, "", ""))
    complete = scored_route.target is None and estimated_route.target is None
    if stop_reason == "time limit" and complete:
        stop_reason = "route complete"
    return {
        "stop_reason": stop_reason,
        "flight_mode": flight_mode,
        "mission_complete": complete and stop_reason == "route complete",
        "safety_stop": stop_reason not in {"route complete", "time limit"},
        "minimum_clearance_m": minimum_clearance if math.isfinite(minimum_clearance) else None,
        "minimum_airspeed_mps": minimum_airspeed if math.isfinite(minimum_airspeed) else None,
        "waypoints_ne_m": mission.waypoints,
        "estimated_captures": estimated_route.captures,
        "truth_captures": scored_route.captures,
        "closest_distances_m": [distance if math.isfinite(distance) else None for distance in closest_distances],
        "aircraft_model": config.aircraft.model,
        "source": args.source, "simulation_seconds": timestamp, "camera_samples": attempted,
        "wall_seconds": wall_seconds, "real_time_factor": timestamp / wall_seconds if wall_seconds else None,
        "max_physics_wall_lag_ms": 1000 * max_wall_lag, "physics_ticks_late_by_one_step": lagged_ticks,
        "vision_release_delay_ms": realtime.vision_delay_ms if localizer is not None else None,
        "vision_skipped_busy": skipped_busy, "vision_deadline_missed": missed_deadline,
        "mean_vision_processing_ms": total_processing_ms / completed_estimates if completed_estimates else None,
        "valid_camera_estimates": fixes, "odometry_messages_sent": sent, "gps_max_fix_type": gps_max_fix,
        "ekf_external_nav_status_seen": source_reported, "ekf_absolute_horizontal_position": position_ready,
        "ekf_local_position_samples": ekf_positions, "armed_at_end": armed, "mode_at_end": mode,
        "switched_to_external_nav": source_switched, "source_switch_s": source_switch_s,
        "gps_disable_requested_s": gps_disable_requested,
        "gps_disable_confirmed": gps_disable_confirmed, "gps_fix_type_at_end": gps_fix_type,
        "ekf_absolute_position_after_gps_loss": absolute_after_gps_loss,
        "guided_start_s": guided_since, "guided_control_steps": controls, "target_ne_m": mission.waypoints[0],
        "closest_guided_distance_m": closest_distances[0] if math.isfinite(closest_distances[0]) else None,
        "capture_radius_m": mission.capture_radius_m,
        "target_captured": bool(scored_route.captures),
        "vision_rmse_m": math.sqrt(squared_error / fixes) if fixes else None,
        "min_camera_valid_fraction": min_coverage if completed_estimates else None,
    }


def _stop_simulation(_signum, _frame):
    raise KeyboardInterrupt


def fly(args) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cv2.setNumThreads(1)
    os.environ["MAVLINK20"] = "1"
    signal.signal(signal.SIGTERM, _stop_simulation)
    if sys.platform == "win32":
        signal.signal(signal.SIGBREAK, _stop_simulation)
    try:
        from pymavlink import mavutil

        validate_arduplane_binary(args.binary)
        if not 1024 <= args.base_port <= 65530:
            raise ValueError("base ArduPlane port must be between 1024 and 65530")
        output = run(args, mavutil)
    except KeyboardInterrupt:
        LOGGER.info("SITL run cancelled")
        return 130
    except ImportError as exc:
        LOGGER.error("Install the optional requirements-sitl.txt: %s", exc)
        return 1
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, cv2.error) as exc:
        LOGGER.error("SITL run failed: %s", exc)
        return 1
    LOGGER.info("SITL summary at %s", output / "summary.json")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_flight_arguments(parser)
    return fly(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
