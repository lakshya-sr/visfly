"""Waypoint and altitude control for the simulated C172P."""

import math
from dataclasses import dataclass, fields
from pathlib import Path

from configuration import finite_number, read_json_object


@dataclass(frozen=True)
class NavigationConfig:
    waypoints_ne_m: tuple[tuple[float, float], ...]
    target_down_m: float
    capture_radius_m: float = 22.0
    lookahead_m: float = 70.0
    maximum_fix_age_s: float = 1.0
    minimum_ground_speed_mps: float = 20.0
    max_bank_deg: float = 18.0
    nominal_pitch_deg: float = 1.65
    max_pitch_offset_deg: float = 5.0
    course_gain: float = 1.05
    roll_gain: float = 0.9
    roll_rate_gain_s: float = 0.16
    height_gain_rad_per_m: float = 0.016
    vertical_speed_gain_rad_per_mps: float = 0.035
    pitch_gain: float = 0.85
    pitch_rate_gain_s: float = 0.16
    max_aileron_offset: float = 0.3
    max_elevator_offset: float = 0.22

    def __post_init__(self):
        if not isinstance(self.waypoints_ne_m, (tuple, list)) or len(self.waypoints_ne_m) < 2:
            raise ValueError("waypoints_ne_m must contain at least two north/east pairs")
        points = []
        for point in self.waypoints_ne_m:
            if not isinstance(point, (tuple, list)) or len(point) != 2:
                raise ValueError("each waypoint must contain north and east in metres")
            points.append(tuple(finite_number("waypoint coordinate", value) for value in point))
        object.__setattr__(self, "waypoints_ne_m", tuple(points))
        for field in fields(self):
            name = field.name
            if name == "waypoints_ne_m":
                continue
            value = finite_number(name, getattr(self, name))
            if name not in {"target_down_m", "nominal_pitch_deg"} and value <= 0:
                raise ValueError(f"'{name}' must be positive")
        if any(math.dist(a, b) <= 2 * self.capture_radius_m for a, b in zip(points, points[1:])):
            raise ValueError("successive waypoint capture areas must be disjoint")
        if not (self.max_bank_deg < 90 and abs(self.nominal_pitch_deg) + self.max_pitch_offset_deg < 90
                and self.max_aileron_offset <= 1 and self.max_elevator_offset <= 1):
            raise ValueError("invalid attitude limits or normalized control limits")

    @classmethod
    def load(cls, path: Path) -> "NavigationConfig":
        values = read_json_object(path, "navigation configuration")
        names = {field.name for field in fields(cls)}
        if missing := {"waypoints_ne_m", "target_down_m"} - values.keys():
            raise ValueError(f"missing navigation settings: {', '.join(sorted(missing))}")
        if unknown := values.keys() - names:
            raise ValueError(f"unknown navigation settings: {', '.join(sorted(unknown))}")
        return cls(**values)


@dataclass(frozen=True)
class NavigationCommand:
    status: str
    aileron_offset: float = 0.0
    elevator_offset: float = 0.0
    reached_waypoint: int | None = None
    desired_course_rad: float | None = None


def _limit(value: float, magnitude: float) -> float:
    return max(-magnitude, min(magnitude, value))


class WaypointController:
    """Steer using estimated ground track and hold a fixed NED down coordinate."""

    def __init__(self, config: NavigationConfig):
        self.config = config
        self.next_waypoint = 0
        self._start_ne = None
        previous, last = config.waypoints_ne_m[-2:]
        self._final_course = math.atan2(last[1] - previous[1], last[0] - previous[0])

    def command(self, position, velocity, body_to_ned, body_rates, fix_age_s: float) -> NavigationCommand:
        config = self.config
        if fix_age_s > config.maximum_fix_age_s:
            return NavigationCommand("trim_stale_fix")
        north, east, down = position
        vn, ve, vd = velocity
        if math.hypot(vn, ve) < config.minimum_ground_speed_mps:
            return NavigationCommand("trim_low_ground_speed")

        reached = None
        waypoints = config.waypoints_ne_m
        if self._start_ne is None:
            self._start_ne = north, east
        if self.next_waypoint < len(waypoints):
            target = waypoints[self.next_waypoint]
            if math.hypot(target[0] - north, target[1] - east) <= config.capture_radius_m:
                reached = self.next_waypoint
                self.next_waypoint += 1
        if self.next_waypoint == len(waypoints):
            course = self._final_course
            steering_range = config.lookahead_m
            status = "route_complete"
        else:
            target = self._lookahead_target(north, east)
            course = math.atan2(target[1] - east, target[0] - north)
            steering_range = max(config.capture_radius_m, math.dist(target, (north, east)))
            status = "tracking"

        course_error = math.remainder(course - math.atan2(ve, vn), math.tau)
        # A circular arc through the lookahead point has curvature 2 sin(error) / range.
        curvature = 2 * math.sin(_limit(course_error, math.pi / 2)) / steering_range
        lateral_acceleration = config.course_gain * (vn * vn + ve * ve) * curvature
        desired_bank = _limit(math.atan(lateral_acceleration / 9.80665), math.radians(config.max_bank_deg))
        roll = math.atan2(body_to_ned[2, 1], body_to_ned[2, 2])
        pitch = math.atan2(-body_to_ned[2, 0], math.hypot(body_to_ned[2, 1], body_to_ned[2, 2]))
        p, q, _ = body_rates
        # C172P aileron is positive for right bank, elevator negative for pitch up.
        aileron = config.roll_gain * (desired_bank - roll) - config.roll_rate_gain_s * p
        pitch_offset = _limit(config.height_gain_rad_per_m * (down - config.target_down_m)
                              + config.vertical_speed_gain_rad_per_mps * vd, math.radians(config.max_pitch_offset_deg))
        desired_pitch = math.radians(config.nominal_pitch_deg) + pitch_offset
        elevator = -config.pitch_gain * (desired_pitch - pitch) + config.pitch_rate_gain_s * q
        return NavigationCommand(status, _limit(aileron, config.max_aileron_offset),
                                 _limit(elevator, config.max_elevator_offset), reached, course)

    def _lookahead_target(self, north: float, east: float) -> tuple[float, float]:
        points = self.config.waypoints_ne_m
        active = self.next_waypoint
        start = points[active - 1] if active else self._start_ne
        end = points[active]
        leg_north, leg_east = end[0] - start[0], end[1] - start[1]
        length = math.hypot(leg_north, leg_east)
        projection = ((north - start[0]) * leg_north + (east - start[1]) * leg_east) / length
        distance = max(0, min(length, projection)) + self.config.lookahead_m
        for target in points[active:]:
            length = math.dist(start, target)
            if distance < length:
                fraction = distance / length
                return (start[0] + (target[0] - start[0]) * fraction,
                        start[1] + (target[1] - start[1]) * fraction)
            distance -= length
            start = target
        return points[-1]
