"""Perspective projection of flat terrain into a virtual pinhole camera."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from configuration import finite_number, read_json_object
from simulation.coordinates import NADIR_CAMERA_TO_FRD, Vector3, rotation_rpy
from simulation.terrain import Terrain


_REMAP_DIMENSION_LIMIT = 32_767
_MIN_PLANE_SEPARATION_M = 1e-9
_MIN_DOWN_RAY_COMPONENT = 1e-10
_MAX_INTRINSIC_CONDITION = 1e12


@dataclass(frozen=True)
class BodyPose:
    """Aircraft position and attitude in fixed world NED, using angles or a rotation matrix."""

    position_ned_m: Vector3
    attitude_rpy_rad: Vector3 | None = None
    body_to_world: np.ndarray | None = None


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    valid_mask: np.ndarray
    status: Literal["valid", "partial", "outside_terrain", "no_ground_intersection", "at_or_below_terrain",
                    "no_common_exposure_coverage"]


def _float_array(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    message = f"'{name}' must have shape {shape} and contain finite numbers"
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise ValueError(message)
    try:
        with np.errstate(over="raise"):
            array = array.astype(np.float64, copy=False)
    except FloatingPointError as exc:
        raise ValueError(message) from exc
    if not np.isfinite(array).all():
        raise ValueError(message)
    return array


class Camera:
    """A camera collocated with the supplied body pose and mounted at a fixed rotation."""

    def __init__(
        self,
        width_px: int,
        height_px: int,
        *,
        horizontal_fov_rad: float | None = None,
        intrinsic_matrix: np.ndarray | Sequence[Sequence[float]] | None = None,
        mount_rpy_rad: Vector3 = (0.0, 0.0, 0.0),
    ):
        if any(type(size) is not int or not 0 < size < _REMAP_DIMENSION_LIMIT for size in (width_px, height_px)):
            raise ValueError(f"camera dimensions must be positive integers below {_REMAP_DIMENSION_LIMIT}")
        if (horizontal_fov_rad is None) == (intrinsic_matrix is None):
            raise ValueError("specify exactly one of horizontal field of view and intrinsic matrix")
        if intrinsic_matrix is None:
            if not 0 < horizontal_fov_rad < math.pi:
                raise ValueError("horizontal field of view must be between 0 and pi radians")
            tangent = math.tan(horizontal_fov_rad / 2)
            if tangent == 0:
                raise ValueError("horizontal field of view is numerically singular")
            focal = (width_px / 2) / tangent
            matrix = np.array(((focal, 0.0, (width_px - 1) / 2),
                               (0.0, focal, (height_px - 1) / 2),
                               (0.0, 0.0, 1.0)))
        else:
            matrix = _float_array(intrinsic_matrix, (3, 3), "intrinsic_matrix").copy()
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.array_equal(matrix[2], [0, 0, 1]) or matrix[1, 0] != 0:
            raise ValueError("intrinsic matrix must be upper triangular with positive focal lengths and bottom row [0, 0, 1]")
        try:
            condition = np.linalg.cond(matrix) if np.isfinite(matrix).all() else math.inf
            if not math.isfinite(condition) or condition > _MAX_INTRINSIC_CONDITION:
                raise ValueError("intrinsic matrix is non-finite or numerically singular")
            self._inverse_intrinsics = np.linalg.inv(matrix)
        except np.linalg.LinAlgError as exc:
            raise ValueError("intrinsic matrix is numerically singular") from exc

        self.width_px = width_px
        self.height_px = height_px
        matrix.setflags(write=False)
        self.intrinsic_matrix = matrix
        mount = _float_array(mount_rpy_rad, (3,), "mount_rpy_rad")
        self.mount_rpy_rad = tuple(float(angle) for angle in mount)
        self._camera_to_body = rotation_rpy(*mount) @ NADIR_CAMERA_TO_FRD
        self._columns = np.arange(width_px)[None, None, :]
        self._rows = np.arange(height_px)[None, :, None]
        self._corners = np.array([[0, width_px - 1, width_px - 1, 0],
                                  [0, 0, height_px - 1, height_px - 1], [1, 1, 1, 1]])

    @classmethod
    def load(cls, path: Path) -> "Camera":
        """Read camera dimensions, calibration and optional mount angles from JSON."""
        try:
            values = read_json_object(path, "camera configuration")
            required = {"width_px", "height_px"}
            options = {"horizontal_fov_deg", "intrinsic_matrix", "mount_rpy_deg"}
            if missing := required - values.keys():
                raise ValueError(f"missing camera settings: {', '.join(sorted(missing))}")
            if unknown := values.keys() - required - options:
                raise ValueError(f"unknown camera settings: {', '.join(sorted(unknown))}")
            if ("horizontal_fov_deg" in values) == ("intrinsic_matrix" in values):
                raise ValueError("specify exactly one of horizontal_fov_deg and intrinsic_matrix")
            fov_rad = None
            if "horizontal_fov_deg" in values:
                fov_deg = finite_number("horizontal_fov_deg", values["horizontal_fov_deg"])
                fov_rad = math.radians(fov_deg)
            mount = _float_array(values.get("mount_rpy_deg", (0, 0, 0)), (3,), "mount_rpy_deg")
            return cls(
                values["width_px"], values["height_px"], horizontal_fov_rad=fov_rad,
                intrinsic_matrix=values.get("intrinsic_matrix"), mount_rpy_rad=tuple(np.deg2rad(mount)),
            )
        except ValueError as exc:
            raise ValueError(f"invalid camera configuration {path}: {exc}") from exc

    def _pose(self, pose: BodyPose) -> tuple[np.ndarray, np.ndarray]:
        position = _float_array(pose.position_ned_m, (3,), "position_ned_m")
        if (pose.attitude_rpy_rad is None) == (pose.body_to_world is None):
            raise ValueError("supply exactly one body attitude representation")
        if pose.body_to_world is None:
            attitude = _float_array(pose.attitude_rpy_rad, (3,), "attitude_rpy_rad")
            rotation = rotation_rpy(*attitude)
        else:
            rotation = _float_array(pose.body_to_world, (3, 3), "body_to_world")
            if (np.max(np.abs(rotation)) > 1 + 1e-10
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0)
                    or np.linalg.det(rotation) < 0):
                raise ValueError("'body_to_world' must be a proper rotation matrix")
        return position, rotation @ self._camera_to_body

    def project_world_point(self, pose: BodyPose, point_ned_m: Vector3) -> tuple[float, float]:
        """Project a point in front of the lens to unbounded camera pixel coordinates."""
        position, camera_to_world = self._pose(pose)
        point = _float_array(point_ned_m, (3,), "point_ned_m")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                camera_point = camera_to_world.T @ (point - position)
                if camera_point[2] <= 0:
                    raise ValueError("world point must be in front of the camera")
                pixel = self.intrinsic_matrix @ (camera_point / camera_point[2])
            except FloatingPointError as exc:
                raise ValueError("point projection exceeds finite numerical range") from exc
        return float(pixel[0]), float(pixel[1])

    def render(self, terrain: Terrain, pose: BodyPose) -> CameraFrame:
        """Intersect camera rays with the reference plane and sample covered terrain."""
        position, camera_to_world = self._pose(pose)
        image_shape = (self.height_px, self.width_px, *terrain.image.shape[2:])
        mask_shape = image_shape[:2]
        if max(terrain.width_px, terrain.height_px) >= _REMAP_DIMENSION_LIMIT:
            raise ValueError(f"terrain image dimensions must be below {_REMAP_DIMENSION_LIMIT} for camera warping")
        clearance = terrain.terrain_down_m - float(position[2])
        if clearance <= 0:
            return CameraFrame(np.zeros(image_shape, np.uint8), np.zeros(mask_shape, bool), "at_or_below_terrain")
        if not math.isfinite(clearance) or clearance < _MIN_PLANE_SEPARATION_M:
            raise ValueError("camera-to-plane distance is numerically invalid for projection")

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                ray_basis = camera_to_world @ self._inverse_intrinsics
                down_at_corners = ray_basis[2] @ self._corners
                if (down_at_corners > _MIN_DOWN_RAY_COMPONENT).all():
                    col, row = terrain.raster_coordinates(*position[:2])
                    col_basis, row_basis = terrain.raster_displacement(*ray_basis[:2])
                    homography = np.stack((col * ray_basis[2] + clearance * col_basis,
                                           row * ray_basis[2] + clearance * row_basis, ray_basis[2]))
                    corners = (homography[:2] @ self._corners) / down_at_corners
                    if terrain.contains_pixel(*corners).all():
                        # With positive depth across the rectangle, inside corners imply full coverage.
                        image = cv2.warpPerspective(
                            terrain.image, homography, (self.width_px, self.height_px),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
                        )
                        return CameraFrame(image, np.ones(mask_shape, dtype=bool), "valid")
                ray_north, ray_east, ray_down = (
                    ray_basis[:, 0, None, None] * self._columns
                    + ray_basis[:, 1, None, None] * self._rows
                    + ray_basis[:, 2, None, None]
                )
                hits_ground = ray_down > _MIN_DOWN_RAY_COMPONENT
                if not hits_ground.any():
                    return CameraFrame(
                        np.zeros(image_shape, np.uint8), np.zeros(mask_shape, bool), "no_ground_intersection"
                    )
                distance = np.divide(clearance, ray_down, out=np.zeros_like(ray_down), where=hits_ground)
                north = position[0] + distance * ray_north
                east = position[1] + distance * ray_east
                column, row = terrain.raster_coordinates(north, east)
            except FloatingPointError as exc:
                raise ValueError("terrain projection exceeds finite numerical range") from exc

        mask = hits_ground & terrain.contains_pixel(column, row)
        if not mask.any():
            return CameraFrame(np.zeros(image_shape, np.uint8), mask, "outside_terrain")
        invalid = ~mask
        column[invalid] = 0
        row[invalid] = 0
        image = cv2.remap(
            terrain.image, column.astype(np.float32), row.astype(np.float32),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        image[invalid] = 0
        return CameraFrame(image, mask, "valid" if mask.all() else "partial")
