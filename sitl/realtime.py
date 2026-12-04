"""Wall-clock pacing and camera work for the real-time SITL bridge."""

from concurrent.futures import Future
from dataclasses import dataclass, fields, replace
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

from configuration import finite_number, read_json_object
from localization.global_position import GlobalPositionEstimate, RegionalSatelliteLocalizer
from localization.gradient_position import GradientLocalizer
from simulation.camera_effects import capture_camera_frame
from simulation.coordinates import Vector3
from simulation.dataset import CameraObservation
from sitl.camera_preview import record_frame


@dataclass(frozen=True)
class RealtimeConfig:
    vision_delay_ms: int
    vision_image_width_px: int
    vision_search_span_m: float
    vision_match_radius_m: float

    @classmethod
    def load(cls, path: Path) -> "RealtimeConfig":
        values = read_json_object(path, "SITL real-time settings")
        if values.keys() != {field.name for field in fields(cls)}:
            raise ValueError("SITL real-time settings require a delay, image width, search span and match radius")
        settings = cls(**values)
        if type(settings.vision_delay_ms) is not int or not 10 <= settings.vision_delay_ms <= 250 or settings.vision_delay_ms % 10:
            raise ValueError("vision_delay_ms must be a multiple of 10 between 10 and 250")
        if type(settings.vision_image_width_px) is not int or settings.vision_image_width_px < 32:
            raise ValueError("vision_image_width_px must be an integer of at least 32")
        if finite_number("vision_search_span_m", settings.vision_search_span_m) <= 0:
            raise ValueError("vision_search_span_m must be positive")
        if finite_number("vision_match_radius_m", settings.vision_match_radius_m) <= 0:
            raise ValueError("vision_match_radius_m must be positive")
        return settings


def pace(epoch: float, timestamp_s: float) -> float:
    """Pace an absolute simulation timestamp and return its wall-time lag."""
    target = epoch + timestamp_s
    while (remaining := target - perf_counter()) > 0:
        sleep(remaining)
    return -remaining


@dataclass(frozen=True)
class CameraResult:
    tick: int
    timestamp_s: float
    preview: dict | None
    estimate: GlobalPositionEstimate | None
    coverage: float
    processing_ms: float | None
    started_at: float
    render_ms: float
    preview_ms: float | None
    finished_at: float


@dataclass(frozen=True)
class PendingCamera:
    future: Future[CameraResult]
    tick: int
    timestamp_s: float
    captured_at: float
    truth: Vector3 | None
    position_prior_age_ms: float | None = None
    attitude_prior_age_ms: float | None = None


VISION_FIELDS = (
    "tick", "timestamp_s", "status", "sent", "processing_ms", "north_m", "east_m", "down_m",
    "available_s", "published_s", "disposition", "worker_latency_ms", "worker_queue_ms", "render_ms",
    "preview_ms", "position_prior_age_ms", "attitude_prior_age_ms", "search_radius_m", "rectification_yaw_adjustment_deg",
)


def record_vision(writer, pending, result, available_s, disposition, published_s=None):
    estimate = result.estimate
    writer.writerow((
        result.tick, result.timestamp_s, estimate.status, published_s is not None, result.processing_ms,
        *(estimate.position_ned_m or ("", "", "")), available_s, published_s, disposition,
        (result.finished_at - pending.captured_at) * 1000, (result.started_at - pending.captured_at) * 1000,
        result.render_ms, result.preview_ms, pending.position_prior_age_ms, pending.attitude_prior_age_ms,
        (estimate.diagnostics or {}).get("search_radius_m"),
        (estimate.diagnostics or {}).get("rectification_yaw_adjustment_deg"),
    ))


def resize_observation(observation: CameraObservation, width_limit: int) -> CameraObservation:
    image, mask = observation.frame.image, observation.frame.valid_mask
    height, width = image.shape[:2]
    if width <= width_limit:
        return observation
    size = (width_limit, max(1, round(height * width_limit / width)))
    sx, sy = size[0] / width, size[1] / height
    # Match OpenCV's pixel-center mapping for both principal point and skew.
    pixel_transform = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    sampled = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    valid = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= 1 - 1e-6
    return replace(observation, frame=replace(observation.frame, image=sampled, valid_mask=valid),
                   intrinsic_matrix=pixel_transform @ observation.intrinsic_matrix)


def camera_work(camera, terrain, effects, seed, width_limit, localizer, pose, tick, timestamp_s, prior, previews, *,
                velocity_ned_mps, angular_velocity_body_rad_s, reacquire=False):
    started_at = perf_counter()
    frame = capture_camera_frame(camera, terrain, pose, effects, velocity_ned_mps=velocity_ned_mps,
                                 angular_velocity_body_rad_s=angular_velocity_body_rad_s,
                                 seed=seed, tick=tick, timestamp_s=timestamp_s)
    render_ms = (perf_counter() - started_at) * 1000
    preview = preview_ms = None
    estimate = processing_ms = None
    if localizer is not None:
        observation = CameraObservation(tick, timestamp_s, frame, camera.intrinsic_matrix)
        if not isinstance(localizer, GradientLocalizer):
            observation = resize_observation(observation, width_limit)
        started = perf_counter()
        if isinstance(localizer, GradientLocalizer):
            estimate = localizer.estimate(observation, prior, reacquire=reacquire)
        elif isinstance(localizer, RegionalSatelliteLocalizer):
            estimate = localizer.estimate(observation, prior)
        else:
            estimate = localizer.estimate(observation)
        processing_ms = (perf_counter() - started) * 1000
    if previews is not None:
        started = perf_counter()
        preview = record_frame(previews, tick, timestamp_s, frame)
        preview_ms = (perf_counter() - started) * 1000
    coverage = float(np.mean(frame.valid_mask))
    return CameraResult(tick, timestamp_s, preview, estimate, coverage, processing_ms, started_at,
                        render_ms, preview_ms, perf_counter())
