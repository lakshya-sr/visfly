"""Feature-tracking visual odometry for a single horizontal terrain plane."""

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from configuration import finite_number, read_json_object
from simulation.coordinates import NADIR_CAMERA_TO_FRD, Vector3, rotation_rpy
from simulation.dataset import camera_feature_inputs

if TYPE_CHECKING:
    from simulation.dataset import CameraObservation


@dataclass(frozen=True)
class OdometryConfig:
    initial_camera_rpy_deg: Vector3 = (0.0, 0.0, 0.0)
    initial_plane_distance_m: float | None = None
    max_features: int = 300
    min_tracks: int = 12
    quality_level: float = 0.01
    min_feature_distance_px: float = 6.0
    forward_backward_limit_px: float = 0.75
    ransac_threshold_px: float = 1.25
    min_inlier_fraction: float = 0.5
    reprojection_limit_px: float = 1.5
    stationary_threshold_px: float = 0.05
    essential_diagnostic: bool = True
    random_seed: int = 42

    def __post_init__(self):
        attitude = self.initial_camera_rpy_deg
        if not isinstance(attitude, (tuple, list)) or len(attitude) != 3:
            raise ValueError("'initial_camera_rpy_deg' must be a roll, pitch, yaw vector")
        object.__setattr__(self, "initial_camera_rpy_deg", tuple(finite_number("initial_camera_rpy_deg", a) for a in attitude))
        if self.initial_plane_distance_m is not None:
            if finite_number("initial_plane_distance_m", self.initial_plane_distance_m) <= 0:
                raise ValueError("'initial_plane_distance_m' must be positive when supplied")
        if type(self.max_features) is not int or type(self.min_tracks) is not int or not 4 <= self.min_tracks <= self.max_features:
            raise ValueError("feature counts must satisfy 4 <= min_tracks <= max_features")
        for name in ("quality_level", "min_inlier_fraction"):
            if not 0 < finite_number(name, getattr(self, name)) <= 1:
                raise ValueError(f"'{name}' must lie in (0, 1]")
        for name in ("min_feature_distance_px", "forward_backward_limit_px", "ransac_threshold_px", "reprojection_limit_px"):
            if finite_number(name, getattr(self, name)) <= 0:
                raise ValueError(f"'{name}' must be positive")
        if finite_number("stationary_threshold_px", self.stationary_threshold_px) < 0:
            raise ValueError("'stationary_threshold_px' must be non-negative")
        if type(self.essential_diagnostic) is not bool:
            raise ValueError("'essential_diagnostic' must be boolean")
        if type(self.random_seed) is not int or self.random_seed < 0:
            raise ValueError("'random_seed' must be a non-negative integer")

    @classmethod
    def load(cls, path: Path) -> "OdometryConfig":
        values = read_json_object(path, "odometry configuration")
        if unknown := values.keys() - {setting.name for setting in fields(cls)}:
            raise ValueError(f"unknown odometry settings: {', '.join(sorted(unknown))}")
        return cls(**values)


@dataclass(frozen=True)
class OdometryEstimate:
    tick: int
    timestamp_s: float
    valid: bool
    status: str
    position_ned: Vector3 | None
    camera_to_ned: tuple[Vector3, Vector3, Vector3] | None
    position_units: str
    diagnostics: dict


def _track(previous: np.ndarray, current: np.ndarray, points: np.ndarray, valid: np.ndarray, limit: float):
    target, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if target is None or forward is None:
        return points[:0].reshape(-1, 2), points[:0].reshape(-1, 2)
    target = target.reshape(-1, 2)
    height, width = current.shape
    keep = (forward.ravel().astype(bool) & np.isfinite(target).all(axis=1)
            & (target[:, 0] >= 0) & (target[:, 0] <= width - 1)
            & (target[:, 1] >= 0) & (target[:, 1] <= height - 1))
    old, new = points.reshape(-1, 2)[keep], target[keep]
    indices = np.rint(new).astype(np.intp)
    keep = valid[indices[:, 1], indices[:, 0]]
    old, new = old[keep], new[keep]
    if not len(old):
        return old, new

    recovered, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, new, None)
    if recovered is None or backward is None:
        return old[:0], new[:0]
    difference = np.linalg.norm(recovered.reshape(-1, 2) - old, axis=1)
    keep = backward.ravel().astype(bool) & np.isfinite(difference) & (difference <= limit)
    return old[keep], new[keep]


def _refine_homography(previous, previous_mask, current, current_mask, source, homography, config):
    """Align planar patches before retracking to correct bias from scale and perspective changes."""
    size = current.shape[::-1]
    predicted = cv2.perspectiveTransform(source.reshape(-1, 1, 2), homography)
    xy = predicted.reshape(-1, 2)
    predicted = predicted[
        np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy <= np.asarray(size) - 1).all(axis=1)
    ]
    min_support = max(config.min_tracks, len(source) * config.min_inlier_fraction)
    if len(predicted) < min_support:
        return None
    aligned = cv2.warpPerspective(previous, homography, size)
    overlap = cv2.warpPerspective(previous_mask, homography, size, flags=cv2.INTER_NEAREST) != 0
    before, after = _track(aligned, current, predicted, current_mask & overlap, config.forward_backward_limit_px)
    if len(before) < min_support:
        return None
    correction, inliers = cv2.findHomography(before, after, cv2.RANSAC, config.ransac_threshold_px)
    if correction is None or inliers is None or np.count_nonzero(inliers) < min_support:
        return None
    return correction @ homography


def _rays(pixels: np.ndarray, inverse_intrinsics: np.ndarray) -> np.ndarray:
    return np.column_stack((pixels, np.ones(len(pixels)))) @ inverse_intrinsics.T


def plane_motion(
    homography: np.ndarray, intrinsics: np.ndarray, normal: np.ndarray, source: np.ndarray, target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover old-to-new rotation and translation divided by plane distance."""
    inverse = np.linalg.inv(intrinsics)
    homography = inverse @ homography @ intrinsics
    rays = _rays(source, inverse)
    direction = float(np.median(rays @ homography[2]))
    if not np.isfinite(homography).all() or not math.isfinite(direction) or direction == 0:
        raise ValueError("invalid normalized homography")
    if direction < 0:
        homography = -homography

    normal_length = math.hypot(*normal)
    if not math.isfinite(normal_length) or normal_length == 0:
        raise ValueError("plane normal must be finite and nonzero")
    normal = normal / normal_length
    tangent = np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal)
    tangent /= np.linalg.norm(tangent)
    tangents = np.column_stack((tangent, np.cross(normal, tangent)))
    # On plane-tangent directions the translation term vanishes, leaving a scaled rotation.
    left, singular, right = np.linalg.svd(homography @ tangents, full_matrices=False)
    if singular[0] <= 0 or singular[1] <= singular[0] * 1e-10:
        raise ValueError("degenerate plane-tangent homography")
    rotated = left @ right
    rotation = np.column_stack((rotated, np.cross(rotated[:, 0], rotated[:, 1]))) @ np.column_stack((tangents, normal)).T
    translation = (homography / singular.mean() - rotation) @ normal

    depth = rays @ normal
    visible = depth > 1e-9
    points = rays[visible] / depth[visible, None]
    moved = points @ rotation.T + translation
    positive = moved[:, 2] > 1e-9
    pixels = moved[positive] @ intrinsics.T
    reprojection = np.linalg.norm(pixels[:, :2] / pixels[:, 2, None] - target[visible][positive], axis=1)
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all() or not np.isfinite(reprojection).all():
        raise ValueError("non-finite plane pose")
    return rotation, translation, reprojection


def _essential_diagnostic(source, target, intrinsics, threshold_px, planar_translation, min_support) -> dict:
    if len(source) < 5:
        return {"essential_status": "insufficient_tracks"}
    inverse = np.linalg.inv(intrinsics)
    before, after = (_rays(points, inverse)[:, :2] for points in (source, target))
    threshold = threshold_px / math.sqrt(float(intrinsics[0, 0]) * float(intrinsics[1, 1]))
    try:
        essential, mask = cv2.findEssentialMat(before, after, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=threshold)
        if essential is None or mask is None:
            return {"essential_status": "no_model"}
        best_count, best_direction = 0, None
        for model in essential.reshape(-1, 3, 3):
            count, _, direction, _ = cv2.recoverPose(model, before, after, np.eye(3), mask=mask.copy())
            if count > best_count:
                best_count, best_direction = count, direction.ravel()
    except cv2.error as exc:
        return {"essential_status": "solver_failed", "essential_error": str(exc)}
    status = "no_positive_depth" if best_count == 0 else "weak_positive_depth" if best_count < min_support else "recovered"
    result = {"essential_status": status,
              "essential_ransac_inliers": int(np.count_nonzero(mask)), "essential_positive_depth": best_count}
    if best_direction is not None and np.isfinite(best_direction).all():
        result["essential_translation_direction_camera"] = best_direction.tolist()
        magnitude = np.linalg.norm(planar_translation)
        if magnitude > 1e-9:
            cosine = float(np.clip(best_direction @ (planar_translation / magnitude), -1, 1))
            result["essential_direction_difference_deg"] = math.degrees(math.acos(cosine))
    return result


class VisualOdometry:
    """Estimate displacement from image, mask and calibration observations only."""

    def __init__(self, config: OdometryConfig):
        self.config = config
        self.position_units = "m" if config.initial_plane_distance_m is not None else "initial_plane_distance"
        self._initial_distance = config.initial_plane_distance_m if config.initial_plane_distance_m is not None else 1.0
        self._rotation = rotation_rpy(*map(math.radians, config.initial_camera_rpy_deg)) @ NADIR_CAMERA_TO_FRD
        self._position = np.zeros(3)
        self._reference: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None = None
        self._last: tuple[int, float] | None = None

    def update(self, observation: "CameraObservation") -> OdometryEstimate:
        tick, timestamp = observation.tick, observation.timestamp_s
        if type(tick) is not int or tick < 0 or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("odometry requires a non-negative tick and finite non-negative timestamp")
        if self._last is not None and (tick <= self._last[0] or timestamp <= self._last[1]):
            raise ValueError("odometry observations must have strictly increasing ticks and timestamps")
        gray, mask, intrinsics = camera_feature_inputs(observation)
        self._last = tick, timestamp
        diagnostics = {}

        def estimate(status: str, valid: bool = False) -> OdometryEstimate:
            position = tuple(map(float, self._position)) if valid else None
            rotation = tuple(tuple(map(float, row)) for row in self._rotation) if valid else None
            return OdometryEstimate(tick, timestamp, valid, status, position, rotation, self.position_units, diagnostics)

        if not mask.any():
            return estimate("no_valid_image_region")
        if self._reference is not None:
            previous, previous_mask, old_features, old_intrinsics, reference_tick = self._reference
            diagnostics["reference_tick"] = reference_tick
            if previous.shape != gray.shape or not np.array_equal(old_intrinsics, intrinsics):
                return estimate("camera_geometry_changed")

        try:
            feature_mask = mask.astype(np.uint8)
            features = cv2.goodFeaturesToTrack(gray, self.config.max_features, self.config.quality_level,
                                               self.config.min_feature_distance_px, mask=feature_mask)
            diagnostics["detected_features"] = len(features) if features is not None else 0
            if features is None or len(features) < self.config.min_tracks:
                return estimate("insufficient_features")
            reference = gray.copy(), feature_mask, features, intrinsics.copy(), tick
            if self._reference is None:
                if self._rotation[2, 2] <= 1e-9:
                    return estimate("startup_camera_not_downward")
                self._reference = reference
                return estimate("initialized", True)

            source, target = _track(previous, gray, old_features, mask, self.config.forward_backward_limit_px)
            diagnostics["tracked_features"] = len(source)
            if len(source) < self.config.min_tracks:
                return estimate("insufficient_tracks")
            cv2.setRNGSeed((self.config.random_seed + tick) % (2**31))
            homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, self.config.ransac_threshold_px)
        except cv2.error as exc:
            diagnostics["error"] = str(exc)
            return estimate("feature_or_homography_solver_failed")

        if homography is None or inliers is None:
            return estimate("no_homography")
        keep = inliers.ravel().astype(bool)
        count = int(np.count_nonzero(keep))
        diagnostics["homography_inliers"] = count
        if count < self.config.min_tracks or count < len(source) * self.config.min_inlier_fraction:
            return estimate("insufficient_homography_inliers")
        displacement = float(np.median(np.linalg.norm(target[keep] - source[keep], axis=1)))
        diagnostics["median_track_displacement_px"] = displacement
        if displacement <= self.config.stationary_threshold_px:
            # Hold the pose and keep the reference so small consecutive motions can accumulate.
            return estimate("stationary", True)

        inlier_source, inlier_target = source[keep], target[keep]
        normal = self._rotation[2]
        try:
            rotation, translation, residuals = plane_motion(homography, intrinsics, normal, inlier_source, inlier_target)
        except (np.linalg.LinAlgError, ValueError) as exc:
            diagnostics["error"] = str(exc)
            return estimate("invalid_plane_pose")
        diagnostics["plane_positive_depth"] = len(residuals)
        if len(residuals) < self.config.min_tracks or len(residuals) < count * self.config.min_inlier_fraction:
            return estimate("insufficient_positive_depth")
        diagnostics["median_reprojection_error_px"] = float(np.median(residuals))
        if diagnostics["median_reprojection_error_px"] > self.config.reprojection_limit_px:
            return estimate("plane_reprojection_error")

        distance = self._initial_distance - self._position[2]
        new_rotation = self._rotation @ rotation.T
        new_position = self._position - new_rotation @ (translation * distance)
        if not np.isfinite(new_position).all() or new_position[2] >= self._initial_distance:
            return estimate("invalid_plane_distance")

        diagnostics["homography_refined"] = False
        try:
            refined = _refine_homography(previous, previous_mask, gray, mask, inlier_source, homography, self.config)
            if refined is not None:
                refined_rotation, refined_translation, refined_residuals = plane_motion(
                    refined, intrinsics, normal, inlier_source, inlier_target,
                )
                min_depth = max(self.config.min_tracks, count * self.config.min_inlier_fraction)
                if len(refined_residuals) >= min_depth:
                    refined_error = float(np.median(refined_residuals))
                    candidate_rotation = self._rotation @ refined_rotation.T
                    candidate_position = self._position - candidate_rotation @ (refined_translation * distance)
                    if (refined_error <= self.config.reprojection_limit_px and np.isfinite(candidate_position).all()
                            and candidate_position[2] < self._initial_distance):
                        new_rotation, new_position = candidate_rotation, candidate_position
                        translation = refined_translation
                        diagnostics["plane_positive_depth"] = len(refined_residuals)
                        diagnostics["median_reprojection_error_px"] = refined_error
                        diagnostics["homography_refined"] = True
        except (cv2.error, np.linalg.LinAlgError, ValueError) as exc:
            diagnostics["homography_refinement_error"] = str(exc)

        if self.config.essential_diagnostic:
            diagnostics.update(_essential_diagnostic(
                source, target, intrinsics, self.config.ransac_threshold_px, translation, self.config.min_tracks,
            ))
        self._position, self._rotation, self._reference = new_position, new_rotation, reference
        return estimate("tracked", True)
