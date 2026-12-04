"""WGS 84 geodetic coordinates and a fixed North-East-Down tangent frame."""

import math

import numpy as np


Vector3 = tuple[float, float, float]
NADIR_CAMERA_TO_FRD = np.array(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
NADIR_CAMERA_TO_FRD.setflags(write=False)
_SEMI_MAJOR_M = 6_378_137.0
_FLATTENING = 1.0 / 298.257223563
_ECCENTRICITY_SQUARED = _FLATTENING * (2.0 - _FLATTENING)


def ned_axes(latitude_rad: float, longitude_rad: float) -> tuple[Vector3, Vector3, Vector3]:
    """Return the north, east and down unit vectors expressed in ECEF."""
    sin_lat, cos_lat = math.sin(latitude_rad), math.cos(latitude_rad)
    sin_lon, cos_lon = math.sin(longitude_rad), math.cos(longitude_rad)
    north = (-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat)
    east = (-sin_lon, cos_lon, 0.0)
    down = (-cos_lat * cos_lon, -cos_lat * sin_lon, -sin_lat)
    return north, east, down


def dot(a: Vector3, b: Vector3) -> float:
    return sum(x * y for x, y in zip(a, b))


def rotation_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return the right-handed Rz(yaw) @ Ry(pitch) @ Rx(roll) rotation."""
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    roll_matrix = np.array(((1, 0, 0), (0, cr, -sr), (0, sr, cr)))
    pitch_matrix = np.array(((cp, 0, sp), (0, 1, 0), (-sp, 0, cp)))
    yaw_matrix = np.array(((cy, -sy, 0), (sy, cy, 0), (0, 0, 1)))
    return yaw_matrix @ pitch_matrix @ roll_matrix


def _prime_vertical_radius(sin_latitude: float) -> float:
    return _SEMI_MAJOR_M / math.sqrt(1.0 - _ECCENTRICITY_SQUARED * sin_latitude**2)


def _geodetic_to_ecef(latitude: float, longitude: float, height: float) -> Vector3:
    if not -math.pi / 2 <= latitude <= math.pi / 2:
        raise ValueError("geodetic latitude must lie between -pi/2 and pi/2 radians")
    if not -math.pi <= longitude <= math.pi:
        raise ValueError("longitude must lie between -pi and pi radians")
    if not math.isfinite(height):
        raise ValueError("ellipsoid height must be finite")

    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    radius = _prime_vertical_radius(sin_lat)
    horizontal = (radius + height) * cos_lat
    return (
        horizontal * math.cos(longitude),
        horizontal * math.sin(longitude),
        (radius * (1.0 - _ECCENTRICITY_SQUARED) + height) * sin_lat,
    )


def _ecef_to_geodetic(x: float, y: float, z: float) -> Vector3:
    horizontal = math.hypot(x, y)
    if horizontal == 0.0 and z == 0.0:
        raise ValueError("the Earth centre has no geodetic latitude or longitude")

    latitude = math.atan2(z, horizontal * (1.0 - _ECCENTRICITY_SQUARED))
    for _ in range(12):
        sin_lat = math.sin(latitude)
        radius = _prime_vertical_radius(sin_lat)
        updated = math.atan2(z + _ECCENTRICITY_SQUARED * radius * sin_lat, horizontal)
        if abs(updated - latitude) < 1e-14:
            latitude = updated
            break
        latitude = updated
    else:
        raise ValueError("geodetic conversion did not converge")

    sin_lat, cos_lat = math.sin(latitude), math.cos(latitude)
    height = horizontal * cos_lat + z * sin_lat - _SEMI_MAJOR_M * math.sqrt(
        1.0 - _ECCENTRICITY_SQUARED * sin_lat**2
    )
    return latitude, math.atan2(y, x), height


class LocalNEDFrame:
    """Project geographic points onto fixed axes at a WGS 84 ellipsoidal origin."""

    def __init__(self, latitude_rad: float, longitude_rad: float, ellipsoid_height_m: float):
        self._origin = _geodetic_to_ecef(latitude_rad, longitude_rad, ellipsoid_height_m)
        self._axes = ned_axes(latitude_rad, longitude_rad)

    @property
    def origin_ecef_m(self) -> Vector3:
        return self._origin

    @property
    def axes_ecef(self) -> tuple[Vector3, Vector3, Vector3]:
        return self._axes

    def geographic_to_ned(self, latitude_rad: float, longitude_rad: float, ellipsoid_height_m: float) -> Vector3:
        point = _geodetic_to_ecef(latitude_rad, longitude_rad, ellipsoid_height_m)
        delta = tuple(value - origin for value, origin in zip(point, self._origin))
        return tuple(dot(axis, delta) for axis in self._axes)

    def ned_to_geographic(self, north_m: float, east_m: float, down_m: float) -> Vector3:
        position = (north_m, east_m, down_m)
        if not all(map(math.isfinite, position)):
            raise ValueError("NED coordinates must be finite")
        point = tuple(origin + dot(column, position) for origin, column in zip(self._origin, zip(*self._axes)))
        return _ecef_to_geodetic(*point)

    def geographic_angles(self, north_m: np.ndarray, east_m: np.ndarray,
                          down_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Convert broadcast local coordinates to WGS 84 latitude and longitude arrays."""
        x, y, z = (
            origin + n_axis * north_m + e_axis * east_m + d_axis * down_m
            for origin, (n_axis, e_axis, d_axis) in zip(self._origin, zip(*self._axes))
        )
        horizontal = np.hypot(x, y)
        latitude = np.arctan2(z, horizontal * (1.0 - _ECCENTRICITY_SQUARED))
        for _ in range(12):
            radius = _SEMI_MAJOR_M / np.sqrt(1.0 - _ECCENTRICITY_SQUARED * np.sin(latitude)**2)
            updated = np.arctan2(z + _ECCENTRICITY_SQUARED * radius * np.sin(latitude), horizontal)
            if np.all(np.abs(updated - latitude) < 1e-14):
                return updated, np.arctan2(y, x)
            latitude = updated
        raise ValueError("geodetic grid conversion did not converge")
