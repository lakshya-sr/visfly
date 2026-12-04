"""Body-mounted virtual accelerometer and gyroscope, independent of flight dynamics."""

import math
from dataclasses import dataclass

import numpy as np

from configuration import ImuConfig
from simulation.coordinates import Vector3, rotation_rpy


_IMU_STREAM = 0x494D55
_BIAS_WALK = 0
_WHITE_NOISE = 1


@dataclass(frozen=True)
class ImuObservation:
    tick: int
    timestamp_s: float
    specific_force_mps2: Vector3
    angular_velocity_rad_s: Vector3


class Imu:
    """Sample ideal body-frame inputs with a fixed sensor mount and configurable errors."""

    def __init__(self, config: ImuConfig, *, seed: int):
        if type(seed) is not int or seed < 0:
            raise ValueError("IMU seed must be a non-negative integer")
        self._seed = seed
        self._sensor_to_body = rotation_rpy(*map(math.radians, config.mount_rpy_deg))
        self._bias = np.array((config.accel_bias_mps2, config.gyro_bias_rad_s))
        self._noise = np.array((config.accel_noise_std_mps2, config.gyro_noise_std_rad_s))
        self._walk = np.array((config.accel_bias_walk_mps2_per_sqrt_s, config.gyro_bias_walk_rad_s_per_sqrt_s))
        self._last: ImuObservation | None = None

    def _draw(self, tick: int, stream: int) -> np.ndarray:
        sequence = np.random.SeedSequence(self._seed, spawn_key=(_IMU_STREAM, tick, stream))
        return np.random.Generator(np.random.PCG64(sequence)).standard_normal((2, 3))

    def sample(
        self, tick: int, timestamp_s: float, specific_force_body_mps2: Vector3, angular_velocity_body_rad_s: Vector3
    ) -> ImuObservation:
        """Measure specific force and inertial angular velocity along sensor axes."""
        if type(tick) is not int or tick < 0 or not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("IMU tick and timestamp must be non-negative and finite")
        if self._last is not None and (tick <= self._last.tick or timestamp_s <= self._last.timestamp_s):
            raise ValueError("IMU samples must have strictly increasing ticks and timestamps")
        try:
            ideal = np.array((specific_force_body_mps2, angular_velocity_body_rad_s), dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("ideal IMU inputs must be two finite three-axis vectors") from exc
        if ideal.shape != (2, 3) or not np.isfinite(ideal).all():
            raise ValueError("ideal IMU inputs must be two finite three-axis vectors")

        bias = self._bias
        try:
            with np.errstate(over="raise", invalid="raise"):
                if self._last is not None and self._walk.any():
                    interval = timestamp_s - self._last.timestamp_s
                    bias = bias + self._draw(tick, _BIAS_WALK) * self._walk * math.sqrt(interval)
                measurement = ideal @ self._sensor_to_body + bias
                if self._noise.any():
                    measurement += self._draw(tick, _WHITE_NOISE) * self._noise
        except FloatingPointError as exc:
            raise ValueError("IMU measurements exceed finite numerical range") from exc
        if not np.isfinite(measurement).all():
            raise ValueError("IMU measurements must be finite")

        observation = ImuObservation(tick, timestamp_s, tuple(map(float, measurement[0])), tuple(map(float, measurement[1])))
        self._bias = bias
        self._last = observation
        return observation
