"""Deterministic exposure integration and image-space camera effects."""

import math
from collections.abc import Callable

import cv2
import numpy as np

from configuration import CameraEffectsConfig
from simulation.camera import BodyPose, Camera, CameraFrame
from simulation.coordinates import Vector3, rotation_rpy
from simulation.terrain import Terrain


# Fixed stream identifiers allow experiments to vary one effect at a time.
_CONTRAST_STREAM = 0
_BRIGHTNESS_STREAM = 1
_NOISE_STREAM = 2
_EXPOSURE_STREAM = 3
_WHITE_BALANCE_STREAM = 4
_SRGB_LEVELS = np.arange(256, dtype=np.float64) / 255
_SRGB_TO_LINEAR = np.where(_SRGB_LEVELS <= 0.04045, _SRGB_LEVELS / 12.92,
                           ((_SRGB_LEVELS + 0.055) / 1.055) ** 2.4)
_SHUTTER_LINEAR = _SRGB_TO_LINEAR.astype(np.float32)
_LINEAR_LEVELS = np.linspace(0, 1, 16384)
_LINEAR_TO_SRGB8 = np.rint(255 * np.where(_LINEAR_LEVELS <= 0.0031308, 12.92 * _LINEAR_LEVELS,
                                        1.055 * _LINEAR_LEVELS ** (1 / 2.4) - 0.055)).astype(np.uint8)


def capture_camera_frame(
    camera: Camera, terrain: Terrain, pose: BodyPose, config: CameraEffectsConfig, *,
    velocity_ned_mps: Vector3, angular_velocity_body_rad_s: Vector3,
    seed: int, tick: int, timestamp_s: float,
) -> CameraFrame:
    """Capture a global-shutter image centered on the observation timestamp."""
    midpoint = camera.render(terrain, pose)
    if config.shutter_exposure_s and midpoint.valid_mask.any():
        velocity = np.asarray(velocity_ned_mps, dtype=np.float64)
        angular = np.asarray(angular_velocity_body_rad_s, dtype=np.float64)
        if (velocity.shape != (3,) or angular.shape != (3,)
                or not np.isfinite(velocity).all() or not np.isfinite(angular).all()):
            raise ValueError("shutter integration requires finite NED velocity and body angular-rate vectors")
        if velocity.any() or angular.any():
            midpoint = _integrate_shutter(camera, terrain, pose, midpoint, config, velocity, angular)
    return apply_camera_effects(midpoint, config, seed=seed, tick=tick, timestamp_s=timestamp_s)


def _integrate_shutter(camera, terrain, pose, midpoint, config, velocity, angular):
    body_to_world = pose.body_to_world if pose.body_to_world is not None else rotation_rpy(*pose.attitude_rpy_rad)
    position = np.asarray(pose.position_ned_m)
    linear = cv2.LUT(midpoint.image, _SHUTTER_LINEAR)
    mask = midpoint.valid_mask.copy()
    count = config.shutter_samples
    half = count // 2
    for index in range(-half, half + 1):
        if index == 0:
            continue
        offset = index * config.shutter_exposure_s / count
        # Body rates integrate on the right of the body-to-world rotation.
        increment = cv2.Rodrigues(angular * offset)[0]
        sample = camera.render(terrain, BodyPose(position + velocity * offset,
                                                  body_to_world=body_to_world @ increment))
        mask &= sample.valid_mask
        if not mask.any():
            return CameraFrame(np.zeros_like(midpoint.image), mask, "no_common_exposure_coverage")
        linear += cv2.LUT(sample.image, _SHUTTER_LINEAR)

    linear *= (len(_LINEAR_TO_SRGB8) - 1) / count
    np.rint(linear, out=linear)
    image = _LINEAR_TO_SRGB8[linear.astype(np.uint16)]
    image[~mask] = 0
    return CameraFrame(image, mask, "valid" if mask.all() else "partial")


def _generator(seed: int, tick: int, stream: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence((seed, tick, stream))))


def _masked_filter(
    image: np.ndarray, mask: np.ndarray, filter_image: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    weights = filter_image(mask.astype(np.float64))
    channel_mask = mask if image.ndim == 2 else mask[:, :, None]
    filtered = filter_image(image * channel_mask)
    if not np.all(weights > 0, where=mask):
        raise ValueError("camera spatial filter left a valid pixel without support")
    if image.ndim == 3:
        weights = weights[:, :, None]
    np.divide(filtered, weights, out=filtered, where=channel_mask)
    filtered[~mask] = 0
    return filtered


def _motion_kernel(length: int, angle_deg: float, width: int, height: int) -> np.ndarray:
    # Samples farther than the frame diagonal can never overlap the image.
    radius = min(length // 2, math.ceil(math.hypot(width - 1, height - 1)))
    angle = math.radians(angle_deg % 180)
    dx = round(radius * math.cos(angle))
    dy = round(radius * math.sin(angle))
    center = (abs(dx), abs(dy))
    kernel = np.zeros((2 * center[1] + 1, 2 * center[0] + 1), dtype=np.uint8)
    cv2.line(kernel, (center[0] - dx, center[1] - dy), (center[0] + dx, center[1] + dy), 1)
    return kernel.astype(np.float64) / np.count_nonzero(kernel)


def _lighting(image: np.ndarray, config: CameraEffectsConfig, seed: int, timestamp_s: float) -> np.ndarray:
    """Apply exposure, color balance and a broad gradient in linear light."""
    if not math.isfinite(timestamp_s) or timestamp_s < 0:
        raise ValueError("camera lighting timestamp must be finite and non-negative")
    time_angle = math.tau * ((timestamp_s % config.lighting_period_s) / config.lighting_period_s)
    linear = _SRGB_TO_LINEAR[image]
    if config.exposure_variation_ev:
        phase = _generator(seed, 0, _EXPOSURE_STREAM).uniform(0, math.tau)
        linear *= 2 ** (config.exposure_variation_ev * math.sin(time_angle + phase))
    if config.white_balance_variation and image.ndim == 3:
        phase = _generator(seed, 0, _WHITE_BALANCE_STREAM).uniform(0, math.tau)
        shift = config.white_balance_variation * math.sin(time_angle + phase)
        linear *= (1 - shift, 1, 1 + shift)  # OpenCV BGR: positive shift warms the frame.
    if config.lighting_gradient_strength:
        height, width = image.shape[:2]
        angle = math.radians(config.lighting_gradient_angle_deg % 360)
        right, down = math.cos(angle), math.sin(angle)
        # A one-pixel dimension has no directional variation.
        columns = np.linspace(-1, 1, width) if width > 1 else np.zeros(1)
        rows = np.linspace(-1, 1, height) if height > 1 else np.zeros(1)
        projection = (columns[None, :] * right + rows[:, None] * down) / (abs(right) + abs(down))
        gain = 1 + config.lighting_gradient_strength * projection
        linear *= gain if image.ndim == 2 else gain[:, :, None]
    np.clip(linear, 0, 1, out=linear)
    return 255 * np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def apply_camera_effects(
    frame: CameraFrame, config: CameraEffectsConfig, *, seed: int, tick: int, timestamp_s: float = 0.0
) -> CameraFrame:
    """Apply the configured spatial and intensity effects without changing validity or calibration."""
    if not config.enabled:
        return frame
    mask = frame.valid_mask
    if not mask.any():
        return frame

    if (config.exposure_variation_ev or config.lighting_gradient_strength
            or (config.white_balance_variation and frame.image.ndim == 3)):
        image = _lighting(frame.image, config, seed, timestamp_s)
    else:
        image = frame.image.astype(np.float64)
    height, width = mask.shape
    if config.gaussian_sigma_px:
        # A three-sigma window covers the kernel tail, capped at the largest useful image offset.
        radius = math.ceil(min(3 * config.gaussian_sigma_px, max(width, height) - 1))
        kernel_size = (2 * radius + 1, 2 * radius + 1)
        image = _masked_filter(image, mask, lambda values: cv2.GaussianBlur(
            values, kernel_size, config.gaussian_sigma_px, borderType=cv2.BORDER_CONSTANT,
        ))
    if config.motion_length_px:
        kernel = _motion_kernel(config.motion_length_px, config.motion_angle_deg, width, height)
        image = _masked_filter(image, mask, lambda values: cv2.filter2D(
            values, -1, kernel, borderType=cv2.BORDER_CONSTANT,
        ))
    if config.resolution_scale < 1:
        reduced = (max(1, round(width * config.resolution_scale)), max(1, round(height * config.resolution_scale)))

        def resize(values):
            lower = cv2.resize(values, reduced, interpolation=cv2.INTER_AREA)
            return cv2.resize(lower, (width, height), interpolation=cv2.INTER_LINEAR)

        image = _masked_filter(image, mask, resize)

    if config.contrast_range:
        gain = 1 + _generator(seed, tick, _CONTRAST_STREAM).uniform(-config.contrast_range, config.contrast_range)
        image -= 127.5
        image *= gain
        image += 127.5
    if config.brightness_range_dn:
        offset = _generator(seed, tick, _BRIGHTNESS_STREAM).uniform(-config.brightness_range_dn, config.brightness_range_dn)
        image += offset
    if config.noise_std_dn:
        try:
            with np.errstate(over="raise", invalid="raise"):
                noise = _generator(seed, tick, _NOISE_STREAM).standard_normal(image.shape)
                noise *= config.noise_std_dn
                image += noise
        except FloatingPointError as exc:
            raise ValueError("camera noise exceeds finite numerical range") from exc

    if not np.isfinite(image).all():
        raise ValueError("camera effects produced non-finite intensities")
    np.clip(image, 0, 255, out=image)
    np.rint(image, out=image)
    image[~mask] = 0
    return CameraFrame(image.astype(np.uint8), mask, frame.status)
