"""Build an image dataset from canonical simulation ticks and a georeferenced terrain."""

import csv
import hashlib
import json
import logging
import platform
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import cv2
import jsbsim
import numpy as np

from configuration import SimulationConfig
from simulation.aircraft import AIRCRAFT_FIELDS, Aircraft, aircraft_row
from simulation.camera import BodyPose, Camera
from simulation.camera_effects import capture_camera_frame
from simulation.coordinates import Vector3, ned_axes, rotation_rpy
from simulation.dataset import CAMERA_FIELDS, IMU_FIELDS, SCHEMA_VERSION, CameraObservation, frame_paths
from simulation.engine import SimulationEngine
from simulation.imu import Imu, ImuObservation
from simulation.terrain import Terrain


LOGGER = logging.getLogger(__name__)


def _write_json(path: Path, values: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(values, stream, indent=2, default=str, allow_nan=False)
        stream.write("\n")


def _write_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write PNG {path}")


def run_dataset(
    config: SimulationConfig, on_observation: Callable[[CameraObservation], None] | None = None,
    *, on_imu_observation: Callable[[ImuObservation], None] | None = None,
    control_offsets: Callable[[float], tuple[float, float]] | None = None,
    terrain: Terrain | None = None,
    on_telemetry: Callable[[float, Vector3, np.ndarray], None] | None = None,
) -> Path:
    """Record the flight, delivering sensor observations, controls, then telemetry on a shared tick."""
    settings = config.dataset
    if settings is None or config.aircraft is None or "camera" not in config.update_rates_hz:
        raise ValueError("dataset, aircraft and camera rate settings are required")
    if on_imu_observation is not None and settings.imu is None:
        raise ValueError("IMU observations require dataset.imu settings")
    if control_offsets is not None and ("navigation" not in config.update_rates_hz or config.aircraft.aileron_schedule):
        raise ValueError("control offsets require a navigation rate and cannot be combined with an aileron schedule")
    imu = Imu(settings.imu, seed=config.random_seed) if settings.imu is not None else None
    if terrain is None:
        LOGGER.info("Loading terrain %s", settings.terrain_image)
        terrain = Terrain.load(settings.terrain_image, settings.terrain_metadata)
    frame = terrain.geographic_frame
    if frame is None:
        raise ValueError("camera datasets require a WGS84 geographic_origin in the terrain metadata")
    camera = Camera.load(settings.camera_config)
    engine = SimulationEngine(config)
    aircraft = Aircraft(config.aircraft, config.timestep_s, config.random_seed, world_frame=frame)
    components = ("imu", "camera") if imu is not None else ("camera",)
    if control_offsets is not None:
        components += ("navigation",)
    if on_telemetry is not None:
        components += ("telemetry",)
    ticks = engine.ticks(lambda: aircraft, components)
    world_axes = np.array(frame.axes_ecef)
    terrain_digest = hashlib.sha256(terrain.image).hexdigest()
    terrain_metadata = terrain.metadata

    config.output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="run_", dir=config.output_dir))
    LOGGER.info("Generating a camera dataset in %s", directory)
    _write_json(directory / "config.json", asdict(config))
    if settings.record_frames:
        (directory / "frames").mkdir()
        (directory / "masks").mkdir()

    statuses: Counter[str] = Counter()
    imu_count = 0
    rate = config.update_rates_hz["camera"]
    LOGGER.info("Recording %s at %dx%d, %.2f Hz camera, lossless frames %s, video %s",
                config.aircraft.model, camera.width_px, camera.height_px, rate,
                "on" if settings.record_frames else "off", "on" if settings.record_video else "off")
    next_progress = monotonic() + 5
    video_path = directory / "preview.mp4"
    padding = (camera.width_px % 2, camera.height_px % 2)
    video_size = (camera.width_px + padding[0], camera.height_px + padding[1])
    try:
        with ExitStack() as resources:
            truth = csv.writer(resources.enter_context((directory / "ground_truth.csv").open("x", newline="", encoding="utf-8")))
            observations = csv.writer(resources.enter_context((directory / "camera.csv").open("x", newline="", encoding="utf-8")))
            truth.writerow(("tick", *AIRCRAFT_FIELDS, *(f"body_to_world_{i}{j}" for i in range(3) for j in range(3))))
            observations.writerow(CAMERA_FIELDS)
            imu_rows = None
            if imu is not None:
                imu_stream = resources.enter_context((directory / "imu.csv").open("x", newline="", encoding="utf-8"))
                imu_rows = csv.writer(imu_stream)
                imu_rows.writerow(IMU_FIELDS)
            video = None
            if settings.record_video:
                video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), rate, video_size)
                resources.callback(video.release)
                if not video.isOpened():
                    raise OSError(f"could not open MP4 preview writer {video_path}")

            for tick in ticks:
                state = tick.aircraft_state
                local_axes = np.array(ned_axes(state.latitude_rad, state.longitude_rad))
                body_to_world = world_axes @ local_axes.T @ rotation_rpy(*state.attitude_rpy_rad)
                truth.writerow((tick.index, *aircraft_row(state, tick.timestamp_s), *body_to_world.ravel()))
                if imu_rows is not None and "imu" in tick.updates:
                    measurement = imu.sample(tick.index, tick.timestamp_s, *aircraft.imu_inputs())
                    imu_rows.writerow((measurement.tick, measurement.timestamp_s, *measurement.specific_force_mps2,
                                       *measurement.angular_velocity_rad_s))
                    imu_count += 1
                    if on_imu_observation is not None:
                        on_imu_observation(measurement)
                if "camera" in tick.updates:
                    pose = BodyPose(state.position_ned_m, body_to_world=body_to_world)
                    image = capture_camera_frame(
                        camera, terrain, pose, settings.imperfections,
                        velocity_ned_mps=state.velocity_ned_mps, angular_velocity_body_rad_s=state.angular_velocity_body_rad_s,
                        seed=config.random_seed, tick=tick.index, timestamp_s=tick.timestamp_s,
                    )
                    statuses[image.status] += 1
                    observations.writerow((tick.index, tick.timestamp_s, image.status, np.count_nonzero(image.valid_mask)))
                    if settings.record_frames:
                        image_path, mask_path = frame_paths(directory, tick.index)
                        _write_png(image_path, image.image)
                        _write_png(mask_path, image.valid_mask.astype(np.uint8) * 255)
                    if video is not None:
                        preview = image.image
                        if preview.ndim == 2:
                            preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
                        if any(padding):
                            preview = cv2.copyMakeBorder(preview, 0, padding[1], 0, padding[0], cv2.BORDER_CONSTANT)
                        video.write(preview)
                    if on_observation is not None:
                        on_observation(CameraObservation(tick.index, tick.timestamp_s, image, camera.intrinsic_matrix))
                if control_offsets is not None and "navigation" in tick.updates:
                    aircraft.set_trim_offsets(*control_offsets(tick.timestamp_s))
                if on_telemetry is not None and ("telemetry" in tick.updates or tick.index == engine.steps):
                    on_telemetry(tick.timestamp_s, state.position_ned_m, body_to_world)
                if tick.index % 100 == 0 and monotonic() >= next_progress:
                    LOGGER.info("Dataset progress: %.1f/%.1f s simulated, %d camera samples",
                                tick.timestamp_s, config.duration_s, sum(statuses.values()))
                    next_progress = monotonic() + 5
    except cv2.error as exc:
        raise OSError(f"OpenCV dataset recording failed in {directory}: {exc}") from exc

    if settings.record_video and (not video_path.is_file() or video_path.stat().st_size == 0):
        raise OSError(f"MP4 preview writer produced no file data at {video_path}")
    count = sum(statuses.values())
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "timestep_s": config.timestep_s,
        "ground_truth_count": engine.steps + 1,
        "world_frame": {"axes": "north_east_down", "origin": terrain_metadata["geographic_origin"]},
        "ground_truth": {"euler_reference": "current_local_ned", "altitude_reference": "jsbsim_sea_level",
                         "body_to_world": "row-major rotation from body forward-right-down to fixed world NED"},
        "terrain": {"image_pixels_sha256": terrain_digest, "metadata": terrain_metadata},
        "camera": {
            "width_px": camera.width_px, "height_px": camera.height_px, "intrinsic_matrix": camera.intrinsic_matrix.tolist(),
            "rate_hz": rate, "mount_rpy_rad": camera.mount_rpy_rad, "count": count, "status_counts": dict(statuses),
            "color": "gray" if terrain.image.ndim == 2 else "bgr", "record_frames": settings.record_frames,
            "preview_size_px": video_size if settings.record_video else None,
            "timestamp_reference": "exposure_midpoint",
            "imperfections": asdict(settings.imperfections),
        },
        "versions": {"python": platform.python_version(), "jsbsim": jsbsim.__version__,
                     "opencv": cv2.__version__, "numpy": np.__version__},
    }
    if settings.imu is not None:
        manifest["imu"] = {
            "rate_hz": config.update_rates_hz["imu"], "count": imu_count,
            "settings": asdict(settings.imu), "axes": "sensor_xyz",
            "mount_convention": "R_body_from_sensor = Rz(yaw) @ Ry(pitch) @ Rx(roll)",
            "location": "center_of_gravity", "acceleration": "specific_force_mps2",
            "angular_rate": "inertial_rad_s",
        }
    partial = directory / "metadata.json.part"
    _write_json(partial, manifest)
    partial.replace(directory / "metadata.json")
    LOGGER.info("Recorded %d truth states and %d camera samples in %s", engine.steps + 1, count, directory)
    if imu is not None:
        LOGGER.info("Recorded %d IMU samples in %s", imu_count, directory)
    return directory
