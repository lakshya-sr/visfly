"""Dataset format and streaming sensor replay, independent of flight dynamics."""

import csv
import math
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from configuration import read_json_object
from simulation.camera import Camera, CameraFrame
from simulation.imu import ImuObservation

SCHEMA_VERSION = 1
CAMERA_FIELDS = ("tick", "timestamp_s", "status", "valid_pixels")
IMU_FIELDS = (
    "tick", "timestamp_s", "ax_mps2", "ay_mps2", "az_mps2", "gx_rad_s", "gy_rad_s", "gz_rad_s",
)


@dataclass(frozen=True)
class CameraObservation:
    tick: int
    timestamp_s: float
    frame: CameraFrame
    intrinsic_matrix: np.ndarray


def camera_feature_inputs(observation: CameraObservation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return grayscale pixels, an eroded feature mask, and calibrated intrinsics."""
    image, mask = observation.frame.image, observation.frame.valid_mask
    if (image.dtype != np.uint8 or not image.size
            or (image.ndim != 2 and (image.ndim != 3 or image.shape[2] != 3))):
        raise ValueError("feature extraction requires an 8-bit grayscale or BGR image")
    if mask.dtype != np.bool_ or mask.shape != image.shape[:2]:
        raise ValueError("camera validity mask must be boolean and match the image dimensions")
    intrinsics = np.asarray(observation.intrinsic_matrix, dtype=np.float64)
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
            or intrinsics[1, 0] != 0 or not np.array_equal(intrinsics[2], [0, 0, 1])):
        raise ValueError("feature extraction requires a finite pinhole intrinsic matrix with positive focal lengths")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    valid = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return gray, valid, intrinsics


def frame_paths(directory: Path, tick: int) -> tuple[Path, Path]:
    filename = f"{tick:08d}.png"
    return directory / "frames" / filename, directory / "masks" / filename


def _read_png(path: Path, flag: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"recorded PNG is missing: {path}")
    try:
        image = cv2.imread(str(path), flag)
    except cv2.error as exc:
        raise ValueError(f"could not decode recorded PNG {path}") from exc
    if image is None or image.dtype != np.uint8:
        raise ValueError(f"could not decode recorded 8-bit PNG {path}")
    return image


def read_dataset_manifest(directory: Path) -> dict:
    manifest = read_json_object(directory / "metadata.json", "dataset manifest")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported dataset schema version in {directory}")
    return manifest


def _sensor_rows(
    directory: Path, manifest: dict, sensor: str, fields: tuple[str, ...]
) -> Iterator[tuple[int, float, dict]]:
    try:
        settings = manifest[sensor]
        sample_count = settings["count"]
        ground_truth_count = manifest["ground_truth_count"]
        timestep = Fraction(str(manifest["timestep_s"]))
        rate_per_tick = Fraction(str(settings["rate_hz"])) * timestep
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid {sensor} metadata in {directory}: {exc}") from exc
    if (type(sample_count) is not int or sample_count <= 0
            or type(ground_truth_count) is not int or ground_truth_count < sample_count
            or timestep <= 0 or not 0 < rate_per_tick <= 1
            or (ground_truth_count - 1) * rate_per_tick // 1 + 1 != sample_count):
        raise ValueError(f"invalid {sensor} metadata in {directory}")

    filename = f"{sensor}.csv"
    count = 0
    with (directory / filename).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"invalid {filename} header in {directory}")
        for count, row in enumerate(reader, 1):
            try:
                tick = int(row["tick"])
                timestamp = float(row["timestamp_s"])
                # Invert the scheduling rule to check the exact tick of each sample.
                expected_tick = -((1 - count) // rate_per_tick)
                if (None in row or None in row.values() or tick != expected_tick
                        or timestamp != float(timestep * tick) or count > sample_count):
                    raise ValueError("unexpected tick, timestamp or row count")
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid {filename} row {count + 1} in {directory}: {exc}") from exc
            yield tick, timestamp, row

    if count != sample_count:
        raise ValueError(f"{filename} contains {count} samples, manifest declares {sample_count}")


def replay_camera(directory: Path) -> Iterator[CameraObservation]:
    """Stream lossless observations with their original tick, mask, and calibration."""
    manifest = read_dataset_manifest(directory)
    try:
        settings = manifest["camera"]
        record_frames = settings["record_frames"]
        color = settings["color"]
        calibration = Camera(settings["width_px"], settings["height_px"], intrinsic_matrix=settings["intrinsic_matrix"])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"invalid camera metadata in {directory}: {exc}") from exc
    if type(record_frames) is not bool or color not in ("gray", "bgr"):
        raise ValueError(f"invalid camera metadata in {directory}")
    if not record_frames:
        raise ValueError("lossless frame recording was disabled for this dataset")

    shape = (calibration.height_px, calibration.width_px)
    image_shape = shape if color == "gray" else (*shape, 3)
    for tick, timestamp, row in _sensor_rows(directory, manifest, "camera", CAMERA_FIELDS):
        try:
            valid_pixels = int(row["valid_pixels"])
        except ValueError as exc:
            raise ValueError(f"invalid camera coverage at tick {tick}") from exc
        status = row["status"]
        frame_path, mask_path = frame_paths(directory, tick)
        image = _read_png(frame_path, cv2.IMREAD_UNCHANGED)
        mask_bytes = _read_png(mask_path, cv2.IMREAD_UNCHANGED)
        if image.shape != image_shape or mask_bytes.shape != shape:
            raise ValueError(f"recorded frame or mask has wrong dimensions at tick {tick}")
        if not np.all((mask_bytes == 0) | (mask_bytes == 255)):
            raise ValueError(f"recorded mask is not binary at tick {tick}")
        mask = mask_bytes != 0
        covered = int(np.count_nonzero(mask))
        if covered == mask.size:
            expected_statuses = ("valid",)
        elif covered:
            expected_statuses = ("partial",)
        else:
            expected_statuses = ("outside_terrain", "no_ground_intersection", "at_or_below_terrain",
                                 "no_common_exposure_coverage")
        if covered != valid_pixels or status not in expected_statuses:
            raise ValueError(f"recorded camera status or coverage disagrees with mask at tick {tick}")
        yield CameraObservation(tick, timestamp, CameraFrame(image, mask, status), calibration.intrinsic_matrix)


def replay_imu(directory: Path) -> Iterator[ImuObservation]:
    """Stream sensor-frame SI measurements without accessing ground-truth flight state."""
    manifest = read_dataset_manifest(directory)
    if "imu" not in manifest:
        raise ValueError("dataset does not contain IMU observations")
    for tick, timestamp, row in _sensor_rows(directory, manifest, "imu", IMU_FIELDS):
        try:
            channels = tuple(float(row[field]) for field in IMU_FIELDS[2:])
        except ValueError as exc:
            raise ValueError(f"invalid IMU measurement at tick {tick}") from exc
        if not all(map(math.isfinite, channels)):
            raise ValueError(f"non-finite IMU measurement at tick {tick}")
        yield ImuObservation(tick, timestamp, channels[:3], channels[3:])
