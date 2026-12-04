"""Convert sensor-only Visfly estimates to MAVLink 2 ExternalNav observations."""

import math
from collections import deque

import numpy as np

from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy
from sitl.protocol import attitude_quaternion


class PoseVelocity:
    """Fit local velocity from recent consecutive metric camera positions."""

    def __init__(self):
        self.positions = deque()

    def update(self, estimate):
        if not estimate.valid:
            self.positions.clear()
            return None
        time = estimate.timestamp_s
        if self.positions and time - self.positions[-1][0] > 0.45:
            self.positions.clear()
        self.positions.append((time, estimate.position_ned_m))
        while self.positions and time - self.positions[0][0] > 0.65:
            self.positions.popleft()
        if len(self.positions) < 3:
            return None
        times = np.array([point[0] - time for point in self.positions])
        times -= times.mean()
        variance = times @ times
        if variance <= 0:
            return None
        positions = np.array([point[1] for point in self.positions])
        velocity = times @ (positions - positions[-1]) / variance
        return velocity if math.hypot(*velocity) < 65 else None


def publish_pose(link, mavlink, estimate, camera_mount_rpy, *, map_to_ekf=None, ekf_offset=None,
                 position_std_m: float = 0.8, attitude_std_rad: float = 0.02, velocity_ned=None,
                 use_vision_velocity=False) -> bool:
    if not estimate.valid:
        return False
    camera_to_body = rotation_rpy(*camera_mount_rpy) @ NADIR_CAMERA_TO_FRD
    attitude = estimate.camera_to_ned @ camera_to_body.T
    position = estimate.position_ned_m
    if map_to_ekf is not None:
        attitude = map_to_ekf @ attitude
        position = map_to_ekf @ position + ekf_offset
        if velocity_ned is not None:
            velocity_ned = map_to_ekf @ velocity_ned
    quaternion = attitude_quaternion(attitude)
    pose_covariance = [0.0] * 21
    for diagonal in (0, 6, 11):
        pose_covariance[diagonal] = position_std_m**2
    for diagonal in (15, 18, 20):
        pose_covariance[diagonal] = attitude_std_rad**2
    timestamp = round(estimate.timestamp_s * 1_000_000)
    if use_vision_velocity and velocity_ned is None:
        # This message carries only pose. A zero ODOMETRY velocity would be a
        # real measurement to ArduPlane, including immediately after a gap.
        roll = math.atan2(attitude[2, 1], attitude[2, 2])
        pitch = math.asin(float(np.clip(-attitude[2, 0], -1, 1)))
        yaw = math.atan2(attitude[1, 0], attitude[0, 0])
        link.mav.vision_position_estimate_send(timestamp, *position, roll, pitch, yaw, pose_covariance, 0)
    else:
        body_velocity = attitude.T @ velocity_ned if velocity_ned is not None else (0, 0, 0)
        velocity_covariance = [math.nan] + [0.0] * 20
        link.mav.odometry_send(
            timestamp, mavlink.MAV_FRAME_LOCAL_FRD, mavlink.MAV_FRAME_BODY_FRD,
            *position, quaternion, *body_velocity, 0, 0, 0, pose_covariance, velocity_covariance,
            0, mavlink.MAV_ESTIMATOR_TYPE_VISION, 100,
        )
    return True
