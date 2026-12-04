"""A fixed-NED, right-error inertial filter with absolute camera pose corrections."""

from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np

from configuration import finite_number, read_json_object


def earth_rate_ned(latitude_rad: float) -> tuple[float, float, float]:
    """Project Earth's angular velocity onto the fixed NED axes at the origin."""
    rate = 7.292115e-5
    return rate * np.cos(latitude_rad), 0.0, -rate * np.sin(latitude_rad)


@dataclass(frozen=True)
class FusionConfig:
    initial_velocity_ned_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    initial_velocity_std_mps: float = 5.0
    initial_accel_bias_std_mps2: float = 0.1
    initial_gyro_bias_std_rad_s: float = 0.01
    gravity_mps2: float = 9.80665
    accel_noise_density: float = 0.005
    gyro_noise_density: float = 0.0002
    accel_bias_walk_density: float = 0.005
    gyro_bias_walk_density: float = 0.0002
    vision_position_std_m: float = 0.8
    vision_attitude_std_rad: float = 0.015
    innovation_gate: float = 16.812
    max_imu_gap_s: float = 0.1
    camera_outages_s: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        velocity = vector3(self.initial_velocity_ned_mps, "initial_velocity_ned_mps")
        object.__setattr__(self, "initial_velocity_ned_mps", tuple(map(float, velocity)))
        for field in fields(self):
            name = field.name
            if name in {"initial_velocity_ned_mps", "camera_outages_s"}:
                continue
            value = finite_number(name, getattr(self, name))
            if value < 0 or (value == 0 and not name.endswith("_density")):
                raise ValueError(f"'{name}' must be positive (noise densities can be zero)")
        outages = []
        if not isinstance(self.camera_outages_s, (list, tuple)):
            raise ValueError("'camera_outages_s' must contain [start, end] intervals")
        for interval in self.camera_outages_s:
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise ValueError("each camera outage must have a start and an end")
            start, end = (finite_number("camera outage time", value) for value in interval)
            if not 0 <= start < end or (outages and start < outages[-1][1]):
                raise ValueError("camera outages must be ordered, nonnegative and nonoverlapping")
            outages.append((start, end))
        object.__setattr__(self, "camera_outages_s", tuple(outages))

    @classmethod
    def load(cls, path: Path) -> "FusionConfig":
        values = read_json_object(path, "fusion configuration")
        if unknown := values.keys() - {field.name for field in fields(cls)}:
            raise ValueError(f"unknown fusion settings: {', '.join(sorted(unknown))}")
        return cls(**values)


def vector3(value, name: str) -> np.ndarray:
    if not isinstance(value, (tuple, list, np.ndarray)) or np.shape(value) != (3,):
        raise ValueError(f"'{name}' must be a three-axis vector")
    return np.array([finite_number(name, float(v) if isinstance(v, np.floating) else v) for v in value])


def _rotation_matrix(value) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-8, rtol=0)):
        raise ValueError("attitude must be a proper 3×3 rotation")
    return matrix.copy()


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))


def _exp(rotation_vector: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(rotation_vector)[0]


def _log(rotation: np.ndarray) -> np.ndarray:
    # Rodrigues' matrix-to-vector conversion rounds very small rotations to zero.
    if np.trace(rotation) > 3.0 - 1e-8:
        x, y, z = rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]
        return 0.5 * np.array((x, y, z))
    return cv2.Rodrigues(rotation)[0].ravel()


@dataclass(frozen=True)
class PoseUpdate:
    accepted: bool
    normalized_innovation_squared: float


class ErrorStateFilter:
    """Track position, velocity, body attitude, accelerometer bias and gyroscope bias.

    The error is [dp_NED, dv_NED, dtheta_body, dba_body, dbg_body]. The true
    rotation is R_nominal @ Exp(dtheta_body); both bias errors are additive.
    """

    def __init__(self, position_ned_m, body_to_ned, config: FusionConfig, *, earth_rate_ned_rad_s=(0.0, 0.0, 0.0)):
        self.position = vector3(position_ned_m, "initial position")
        self.velocity = vector3(config.initial_velocity_ned_mps, "initial velocity")
        self.body_to_ned = _rotation_matrix(body_to_ned)
        self.accel_bias = np.zeros(3)
        self.gyro_bias = np.zeros(3)
        self._gravity = np.array((0.0, 0.0, config.gravity_mps2))
        self._earth_rate = vector3(earth_rate_ned_rad_s, "earth rate")
        self._max_step = config.max_imu_gap_s
        self._gate = config.innovation_gate
        self._pose_noise = np.diag(np.repeat((config.vision_position_std_m, config.vision_attitude_std_rad), 3)**2)
        self._process_noise = np.diag(np.repeat((config.accel_noise_density, config.gyro_noise_density,
                                                config.accel_bias_walk_density, config.gyro_bias_walk_density), 3)**2)
        self._identity = np.eye(15)
        self._pose_jacobian = self._identity[[0, 1, 2, 6, 7, 8], :]
        self.covariance = np.diag(np.repeat((config.vision_position_std_m, config.initial_velocity_std_mps,
                                            config.vision_attitude_std_rad, config.initial_accel_bias_std_mps2,
                                            config.initial_gyro_bias_std_rad_s), 3)**2)

    def predict(self, dt: float, specific_force_mps2, angular_rate_rad_s) -> None:
        """Propagate with a held IMU sample in body axes."""
        if not 0 < finite_number("IMU interval", dt) <= self._max_step + 1e-12:
            raise ValueError("prediction interval must be positive and within max_imu_gap_s")
        force = vector3(specific_force_mps2, "specific force") - self.accel_bias
        omega = vector3(angular_rate_rad_s, "angular rate") - self.gyro_bias
        half_rotation = _exp(omega * (dt / 2))
        midpoint = _exp(-self._earth_rate * (dt / 2)) @ self.body_to_ned @ half_rotation
        coriolis = -2 * _skew(self._earth_rate)
        initial_accel = midpoint @ force + self._gravity + coriolis @ self.velocity
        acceleration = initial_accel + coriolis @ (initial_accel * (dt / 2))
        self.position += self.velocity * dt + acceleration * (dt * dt / 2)
        self.velocity += acceleration * dt
        self.body_to_ned = _exp(-self._earth_rate * dt) @ self.body_to_ned @ half_rotation @ half_rotation

        # Linearized continuous error dynamics, frozen at the midpoint.
        # An inertial left rotation cancels in the right attitude error.
        jacobian = np.zeros((15, 15))
        jacobian[:3, 3:6] = np.eye(3)
        jacobian[3:6, 3:6] = coriolis
        jacobian[3:6, 6:9] = -midpoint @ _skew(force)
        jacobian[3:6, 9:12] = -midpoint
        jacobian[6:9, 6:9] = -_skew(omega)
        jacobian[6:9, 12:15] = -np.eye(3)
        jacobian_dt = jacobian * dt
        transition = self._identity + jacobian_dt + (jacobian_dt @ jacobian_dt) / 2

        noise = np.zeros((15, 12))
        noise[3:6, :3] = midpoint
        noise[6:15, 3:12] = np.eye(9)
        continuous_covariance = noise @ self._process_noise @ noise.T
        # Integrate projected noise by two-point Gauss quadrature, preserving PSD.
        propagated = transition @ self.covariance @ transition.T
        for fraction in (0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6):
            interval = jacobian_dt * fraction
            projection = self._identity + interval + (interval @ interval) / 2
            propagated += (projection @ continuous_covariance @ projection.T) * (dt / 2)
        self.covariance = (propagated + propagated.T) / 2

    def correct(self, position_ned_m, body_to_ned) -> PoseUpdate:
        observed_position = vector3(position_ned_m, "vision position")
        observed_attitude = _rotation_matrix(body_to_ned)
        innovation = np.concatenate((observed_position - self.position,
                                     _log(self.body_to_ned.T @ observed_attitude)))
        jacobian = self._pose_jacobian
        cross = self.covariance @ jacobian.T
        innovation_covariance = jacobian @ cross + self._pose_noise
        whitened = np.linalg.solve(np.linalg.cholesky(innovation_covariance), innovation)
        nis = float(whitened @ whitened)
        if nis > self._gate:
            return PoseUpdate(False, nis)

        gain = np.linalg.solve(innovation_covariance, cross.T).T
        correction = gain @ innovation
        self.position += correction[:3]
        self.velocity += correction[3:6]
        self.body_to_ned = self.body_to_ned @ _exp(correction[6:9])
        self.accel_bias += correction[9:12]
        self.gyro_bias += correction[12:15]
        # Joseph covariance update and tangent-frame reset after attitude injection.
        posterior = self._identity - gain @ jacobian
        covariance = posterior @ self.covariance @ posterior.T + gain @ self._pose_noise @ gain.T
        reset = self._identity.copy()
        reset[6:9, 6:9] -= _skew(correction[6:9]) / 2
        covariance = reset @ covariance @ reset.T
        self.covariance = (covariance + covariance.T) / 2
        return PoseUpdate(True, nis)
