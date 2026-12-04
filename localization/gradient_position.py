"""Map-relative position from rectified image gradients and an onboard pose prior."""

from dataclasses import dataclass, fields, replace
import math
from pathlib import Path

import cv2
import numpy as np

from configuration import finite_number, read_json_object
from localization.global_position import GlobalPositionEstimate
from simulation.coordinates import Vector3, rotation_rpy
from simulation.dataset import CameraObservation, camera_feature_inputs
from simulation.terrain import Terrain


@dataclass(frozen=True)
class GradientConfig:
    resolution_m_per_px: float
    template_radius_m: float
    search_radius_m: float
    min_correlation: float
    min_peak_gap: float
    peak_exclusion_m: float
    position_std_m: float
    reacquisition_radius_m: float = 0.0
    reacquisition_yaw_deg: float = 0.0

    @classmethod
    def load(cls, path: Path) -> "GradientConfig":
        values = read_json_object(path, "gradient localization settings")
        values.setdefault("reacquisition_radius_m", 0.0)
        values.setdefault("reacquisition_yaw_deg", 0.0)
        if values.keys() != {field.name for field in fields(cls)}:
            raise ValueError("gradient localization settings must specify all configured fields")
        for name, value in values.items():
            value = finite_number(name, value)
            if name == "reacquisition_radius_m":
                if value < 0:
                    raise ValueError("reacquisition_radius_m must be non-negative")
            elif name == "reacquisition_yaw_deg":
                if not 0 <= value <= 15:
                    raise ValueError("reacquisition_yaw_deg must be between 0 and 15")
            elif value <= 0 or (name in {"min_correlation", "min_peak_gap"} and value >= 1):
                raise ValueError(f"invalid gradient localization setting '{name}'")
        if values["peak_exclusion_m"] >= values["search_radius_m"]:
            raise ValueError("the peak exclusion radius must be smaller than the search radius")
        if 0 < values["reacquisition_radius_m"] < values["search_radius_m"]:
            raise ValueError("the reacquisition radius must cover the nominal search")
        return cls(**values)


@dataclass(frozen=True)
class GradientPrior:
    position_ned_m: Vector3
    camera_to_ned: np.ndarray


def _gradients(image):
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 0.85)
    horizontal = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    vertical = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    # Compress the gain of high-contrast edges while preserving their direction.
    gain = np.sqrt(cv2.magnitude(horizontal, vertical) + 15)
    return np.stack((horizontal / gain, vertical / gain), axis=-1)


class GradientLocalizer:
    """Recover horizontal position by translating a rectified ground footprint."""

    def __init__(self, terrain: Terrain, config: GradientConfig):
        self.terrain = terrain
        self.config = config
        step = max(1, round(config.resolution_m_per_px / terrain.resolution_m_per_px))
        width, height = terrain.width_px // step, terrain.height_px // step
        grid_scale = terrain.resolution_m_per_px * step
        self.grid_scale = grid_scale
        self.half_template = max(1, round(config.template_radius_m / grid_scale))
        self.margin = max(1, round(config.search_radius_m / grid_scale))
        self.reacquisition_margin = max(self.margin, round(config.reacquisition_radius_m / grid_scale))
        self.exclusion = max(1, round(config.peak_exclusion_m / grid_scale))
        if min(width, height) <= 2 * (self.half_template + self.margin) or self.exclusion >= self.margin:
            raise ValueError("reference map and sampling grid are too small for the gradient search settings")

        gray = terrain.image[:height * step, :width * step]
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        self.reference = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA) if step > 1 else gray
        first = (step - 1) / 2
        self.origin = np.asarray(terrain.pixel_to_world(first, first))
        column = np.asarray(terrain.pixel_to_world(first + step, first)) - self.origin
        row = np.asarray(terrain.pixel_to_world(first, first + step)) - self.origin
        self.axes = np.column_stack((column, row))
        self.step = step
        side = self.half_template * 2
        self.rows, self.cols = np.ogrid[:side, :side]

    def estimate(self, observation: CameraObservation, prior: GradientPrior | None, *,
                 reacquire: bool = False) -> GlobalPositionEstimate:
        estimate = self._estimate(observation, prior, reacquire)
        yaw = self.config.reacquisition_yaw_deg
        if (not reacquire or not yaw or prior is None
                or estimate.status not in {"low_gradient_correlation", "gradient_peak_at_search_edge"}):
            return estimate
        recovered = []
        for change in (-yaw, yaw):
            rotated = rotation_rpy(0, 0, math.radians(change)) @ prior.camera_to_ned
            candidate = self._estimate(observation, replace(prior, camera_to_ned=rotated), False)
            if candidate.valid:
                candidate.diagnostics["rectification_yaw_adjustment_deg"] = change
                recovered.append(candidate)
        if not recovered:
            return estimate
        if len(recovered) == 2 and math.dist(
                recovered[0].position_ned_m[:2], recovered[1].position_ned_m[:2]) > self.config.peak_exclusion_m:
            return replace(estimate, status="ambiguous_yaw_recovery")
        best = max(recovered, key=lambda fix: fix.diagnostics["correlation"])
        return replace(best, camera_to_ned=prior.camera_to_ned)

    def _estimate(self, observation: CameraObservation, prior: GradientPrior | None,
                  reacquire: bool) -> GlobalPositionEstimate:
        diagnostics = {"method": "gradient"}

        def reject(status):
            return GlobalPositionEstimate(observation.tick, observation.timestamp_s, status, None, None, diagnostics)

        if prior is None:
            return reject("missing_pose_prior")
        position = np.asarray(prior.position_ned_m)
        rotation = np.asarray(prior.camera_to_ned)
        if position.shape != (3,) or rotation.shape != (3, 3) or not (
                np.isfinite(position).all() and np.isfinite(rotation).all()):
            return reject("invalid_pose_prior")
        ray = rotation[:, 2]
        clearance = self.terrain.terrain_down_m - position[2]
        if clearance <= 0 or ray[2] <= 0.35:
            return reject("invalid_pose_prior")
        middle = position[:2] + clearance * ray[:2] / ray[2]
        pixel = np.asarray(self.terrain.raster_coordinates(*middle))
        col, row = np.rint((pixel + 0.5) / self.step - 0.5).astype(int) - self.half_template
        side = self.half_template * 2
        margin = min(self.reacquisition_margin if reacquire else self.margin, col, row,
                     self.reference.shape[1] - col - side, self.reference.shape[0] - row - side)
        if margin < self.margin:
            return reject("reference_outside_search")
        diagnostics["search_radius_m"] = margin * self.grid_scale

        gray, validity, intrinsics = camera_feature_inputs(observation)
        top_left = self.origin + self.axes @ (col, row)
        plane_to_image = intrinsics @ rotation.T @ np.column_stack((self.axes, top_left - position))
        flags = cv2.WARP_INVERSE_MAP
        rectified = cv2.warpPerspective(gray, plane_to_image, (side, side), flags=flags | cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(validity.astype(np.uint8), plane_to_image, (side, side),
                                   flags=flags | cv2.INTER_NEAREST)
        depth = plane_to_image[2, 0] * self.cols + plane_to_image[2, 1] * self.rows + plane_to_image[2, 2]
        mask[depth <= 0] = 0
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
        # Exclude gradients formed through an invalid boundary or a tiny footprint.
        if cv2.countNonZero(mask) < 1000:
            return reject("insufficient_rectified_coverage")
        x, y, width, height = cv2.boundingRect(mask)
        template = _gradients(rectified)[y:y + height, x:x + width].copy()
        mask = mask[y:y + height, x:x + width].copy()
        col, row = col + x, row + y
        patch = self.reference[row - margin:row + height + margin, col - margin:col + width + margin]
        response = cv2.matchTemplate(_gradients(patch), template, cv2.TM_CCORR_NORMED, mask=mask)
        response[~np.isfinite(response)] = -1
        _, peak, _, (dx, dy) = cv2.minMaxLoc(response)
        diagnostics["correlation"] = peak
        if peak < self.config.min_correlation:
            return reject("low_gradient_correlation")
        if not 0 < dx < response.shape[1] - 1 or not 0 < dy < response.shape[0] - 1:
            return reject("gradient_peak_at_search_edge")
        refinements = []
        for before, after in ((response[dy, dx - 1], response[dy, dx + 1]),
                              (response[dy - 1, dx], response[dy + 1, dx])):
            curvature = before + after - 2 * peak
            refinements.append(float(np.clip((before - after) / (2 * curvature), -0.5, 0.5)) if curvature < 0 else 0)
        radius = self.exclusion
        response[max(0, dy - radius):dy + radius + 1, max(0, dx - radius):dx + radius + 1] = -1
        gap = peak - float(response.max())
        diagnostics["peak_gap"] = gap
        if gap < self.config.min_peak_gap:
            return reject("ambiguous_gradient_peak")

        # This image measurement updates NE. The prior supplies height and attitude.
        offset = self.axes @ (np.array((dx, dy)) + refinements - margin)
        center = tuple(map(float, position + offset))
        return GlobalPositionEstimate(observation.tick, observation.timestamp_s, "valid", center, rotation, diagnostics)
