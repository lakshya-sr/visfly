"""Waypoint sequencing from EKF positions and independent simulation checks."""

from dataclasses import dataclass
import math

from configuration import finite_number


@dataclass(frozen=True)
class Mission:
    waypoints: tuple[tuple[float, float], ...]
    capture_radius_m: float
    startup_timeout_s: float
    vision_switch_after_launch_s: float
    minimum_clearance_m: float

    @classmethod
    def parse(cls, values: dict, terrain) -> "Mission":
        route = values.get("waypoints_ne_m")
        if route is None and "waypoint_ne_m" in values:
            route = [values["waypoint_ne_m"]]
        if not isinstance(route, list) or not 1 <= len(route) <= 24:
            raise ValueError("provide a route with 1 to 24 waypoints")
        waypoints = []
        for index, item in enumerate(route, 1):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(f"waypoint {index} requires north and east coordinates")
            point = tuple(finite_number(f"waypoint {index}", coord) for coord in item)
            terrain.world_to_pixel(*point)
            waypoints.append(point)

        def positive(key, default=None):
            value = finite_number(key, values.get(key, default))
            if value <= 0:
                raise ValueError(f"{key} must be positive")
            return value

        radius = positive("capture_radius_m")
        clearance = positive("minimum_clearance_m", 55)
        for first, second in zip(waypoints, waypoints[1:]):
            if math.dist(first, second) <= 2 * radius:
                raise ValueError("consecutive waypoints must be more than two capture radii apart")
        return cls(tuple(waypoints), radius, positive("startup_timeout_s"),
                   positive("vision_switch_after_launch_s"), clearance)


class RouteProgress:
    def __init__(self, mission: Mission):
        self.mission = mission
        self.index = 0
        self.captures = []

    @property
    def target(self):
        return self.mission.waypoints[self.index] if self.index < len(self.mission.waypoints) else None

    def update(self, position, time_s):
        """Advance at most one waypoint per pose and preserve actual distances."""
        target = self.target
        if target is None:
            return False
        distance = math.dist(target, position)
        if distance > self.mission.capture_radius_m:
            return False
        self.index += 1
        self.captures.append({"waypoint": self.index, "time_s": time_s, "distance_m": distance})
        return True


def flight_envelope(clearance_m, airspeed_mps, roll_rad, pitch_rad, min_clearance_m, *, min_airspeed_mps=23):
    """Return the reason to stop a simulation before ground impact."""
    if clearance_m <= 0:
        return "terrain impact"
    if clearance_m < min_clearance_m:
        return "minimum terrain clearance"
    if airspeed_mps < min_airspeed_mps:
        return "low true airspeed"
    if abs(roll_rad) > math.radians(67) or abs(pitch_rad) > math.radians(35):
        return "excessive aircraft attitude"
    return None
