"""Connect simulated observations and waypoint commands on the simulation clock."""

import math
from dataclasses import dataclass

import numpy as np

from localization.fusion import ErrorStateFilter, FusionConfig
from localization.global_position import SatelliteLocalizer
from navigation.controller import NavigationCommand, WaypointController
from simulation.dataset import CameraObservation
from simulation.imu import ImuObservation


@dataclass
class NavigationEstimate:
    position_ned_m: np.ndarray
    velocity_ned_mps: np.ndarray
    fix_age_s: float


class ClosedLoopNavigation:
    """Receive camera and IMU messages and return actuator offsets without truth state."""

    def __init__(self, localizer: SatelliteLocalizer, fusion: FusionConfig, controller: WaypointController,
                 camera_to_body: np.ndarray, imu_to_body: np.ndarray, earth_rate_ned_rad_s):
        self.localizer = localizer
        self.fusion = fusion
        self.controller = controller
        self.camera_to_body = camera_to_body
        self.imu_to_body = imu_to_body
        self.earth_rate = earth_rate_ned_rad_s
        self.filter: ErrorStateFilter | None = None
        self._held: ImuObservation | None = None
        self._state_time = self._last_fix = None
        self.vision_status = "awaiting_vision"

    def _propagate(self, timestamp_s: float) -> None:
        if self.filter is None:
            return
        if timestamp_s < self._state_time:
            raise ValueError("navigation observations must arrive in timestamp order")
        if self._held is None or timestamp_s - self._held.timestamp_s > self.fusion.max_imu_gap_s + 1e-12:
            raise ValueError(f"IMU gap exceeds max_imu_gap_s at {timestamp_s} s")
        if timestamp_s > self._state_time:
            force = self.imu_to_body @ self._held.specific_force_mps2
            rate = self.imu_to_body @ self._held.angular_velocity_rad_s
            self.filter.predict(timestamp_s - self._state_time, force, rate)
            self._state_time = timestamp_s

    def observe_imu(self, observation: ImuObservation) -> None:
        self._propagate(observation.timestamp_s)
        self._held = observation

    def observe_camera(self, observation: CameraObservation) -> None:
        timestamp_s = observation.timestamp_s
        self._propagate(timestamp_s)
        if any(begin <= timestamp_s < end for begin, end in self.fusion.camera_outages_s):
            self.vision_status = "withheld"
            return

        estimate = self.localizer.estimate(observation)
        self.vision_status = estimate.status
        if not estimate.valid:
            return
        body_to_ned = estimate.camera_to_ned @ self.camera_to_body.T
        if self.filter is None:
            if self._held is None or not 0 <= timestamp_s - self._held.timestamp_s <= self.fusion.max_imu_gap_s + 1e-12:
                raise ValueError(f"no recent IMU sample at first valid camera pose ({timestamp_s} s)")
            self.filter = ErrorStateFilter(estimate.position_ned_m, body_to_ned, self.fusion,
                                           earth_rate_ned_rad_s=self.earth_rate)
            self._state_time = self._last_fix = timestamp_s
            self.vision_status = "initialized"
        elif self.filter.correct(estimate.position_ned_m, body_to_ned).accepted:
            self._last_fix = timestamp_s
            self.vision_status = "accepted"
        else:
            self.vision_status = "rejected"

    def update(self, timestamp_s: float) -> tuple[NavigationCommand, NavigationEstimate | None]:
        if not math.isfinite(timestamp_s):
            raise ValueError("navigation update time must be finite")
        self._propagate(timestamp_s)
        if self.filter is None:
            return NavigationCommand("trim_awaiting_vision"), None
        filter_ = self.filter
        angular_rate = (self.imu_to_body @ self._held.angular_velocity_rad_s - filter_.gyro_bias
                        - filter_.body_to_ned.T @ self.earth_rate)
        fix_age = timestamp_s - self._last_fix
        command = self.controller.command(filter_.position, filter_.velocity, filter_.body_to_ned,
                                          angular_rate, fix_age)
        estimate = NavigationEstimate(filter_.position.copy(), filter_.velocity.copy(), fix_age)
        return command, estimate
