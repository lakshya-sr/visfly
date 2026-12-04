"""A single georeferenced image on a flat NED ground plane."""

import math
from pathlib import Path

import cv2
import numpy as np

from configuration import finite_number, read_json_object
from simulation.coordinates import LocalNEDFrame, Vector3


_REQUIRED = {"width_px", "height_px", "resolution_m_per_px", "pixel_00_ne_m", "terrain_down_m"}
_OPTIONAL = {"rotation_clockwise_deg", "geographic_origin", "attribution", "license", "provider"}


def _geographic_frame(value: object) -> LocalNEDFrame:
    fields = {"datum", "latitude_deg", "longitude_deg", "ellipsoid_height_m"}
    if not isinstance(value, dict) or value.keys() != fields:
        raise ValueError("'geographic_origin' requires datum, latitude_deg, longitude_deg and ellipsoid_height_m")
    if value["datum"] != "WGS84":
        raise ValueError("'geographic_origin.datum' must be WGS84 with ellipsoid heights")
    latitude = finite_number("geographic_origin.latitude_deg", value["latitude_deg"])
    longitude = finite_number("geographic_origin.longitude_deg", value["longitude_deg"])
    height = finite_number("geographic_origin.ellipsoid_height_m", value["ellipsoid_height_m"])
    if not -90 < latitude < 90:
        raise ValueError("'geographic_origin.latitude_deg' must lie strictly between -90 and 90 degrees")
    if not -180 <= longitude <= 180:
        raise ValueError("'geographic_origin.longitude_deg' must be between -180 and 180 degrees")
    return LocalNEDFrame(math.radians(latitude), math.radians(longitude), height)


def _snap_to_edge(value: float, size: int) -> float:
    # A rotated world-to-pixel round trip may land a few floating-point bits off an edge.
    for edge in (-0.5, size - 0.5):
        if math.isclose(value, edge, abs_tol=1e-9, rel_tol=0.0):
            return edge
    return value


class Terrain:
    """Raster pixels and their placement on the run's fixed horizontal plane."""

    def __init__(
        self,
        image: np.ndarray,
        resolution_m_per_px: float,
        pixel_00_ne_m: tuple[float, float],
        terrain_down_m: float,
        rotation_clockwise_rad: float,
        geographic_frame: LocalNEDFrame | None,
        *,
        metadata: dict | None = None,
    ):
        self.image = image
        self.height_px, self.width_px = image.shape[:2]
        self.resolution_m_per_px = resolution_m_per_px
        self.pixel_00_ne_m = pixel_00_ne_m
        self.terrain_down_m = terrain_down_m
        self.geographic_frame = geographic_frame
        self.metadata = metadata
        self._sin = math.sin(rotation_clockwise_rad)
        self._cos = math.cos(rotation_clockwise_rad)

    @classmethod
    def load(cls, image_path: Path, metadata_path: Path) -> "Terrain":
        """Load an 8-bit grayscale or BGR raster and validate its JSON sidecar."""
        try:
            metadata = read_json_object(metadata_path, "terrain metadata")
            missing = _REQUIRED - metadata.keys()
            if missing:
                raise ValueError(f"missing terrain settings: {', '.join(sorted(missing))}")
            unknown = metadata.keys() - _REQUIRED - _OPTIONAL
            if unknown:
                raise ValueError(f"unknown terrain settings: {', '.join(sorted(unknown))}")
            for field in ("attribution", "license", "provider"):
                if field in metadata and (not isinstance(metadata[field], str) or not metadata[field].strip()):
                    raise ValueError(f"'{field}' must be a non-blank string")

            width, height = metadata["width_px"], metadata["height_px"]
            if type(width) is not int or width <= 0 or type(height) is not int or height <= 0:
                raise ValueError("'width_px' and 'height_px' must be positive integers")
            resolution = finite_number("resolution_m_per_px", metadata["resolution_m_per_px"])
            if resolution <= 0:
                raise ValueError("'resolution_m_per_px' must be positive")
            origin = metadata["pixel_00_ne_m"]
            if not isinstance(origin, list) or len(origin) != 2:
                raise ValueError("'pixel_00_ne_m' must contain north and east in metres")
            north = finite_number("pixel_00_ne_m north", origin[0])
            east = finite_number("pixel_00_ne_m east", origin[1])
            down = finite_number("terrain_down_m", metadata["terrain_down_m"])
            rotation_deg = finite_number("rotation_clockwise_deg", metadata.get("rotation_clockwise_deg", 0))
            rotation = math.radians(rotation_deg % 360)
            frame = _geographic_frame(metadata["geographic_origin"]) if "geographic_origin" in metadata else None
        except ValueError as exc:
            raise ValueError(f"invalid terrain metadata {metadata_path}: {exc}") from exc

        if not image_path.is_file():
            raise FileNotFoundError(f"terrain image is missing or is not a file: {image_path}")
        try:
            image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        except cv2.error as exc:
            raise ValueError(f"could not decode terrain image {image_path}: {exc}") from exc
        if image is None:
            raise ValueError(f"could not decode terrain image {image_path}")
        if image.shape[:2] != (height, width):
            raise ValueError(
                f"terrain image {image_path} has size {image.shape[1]}×{image.shape[0]}, "
                f"metadata {metadata_path} declares {width}×{height}"
            )
        if image.dtype != np.uint8 or (image.ndim != 2 and (image.ndim != 3 or image.shape[2] != 3)):
            raise ValueError(f"terrain image {image_path} must be 8-bit grayscale or BGR without alpha")
        image.setflags(write=False)
        return cls(image, resolution, (north, east), down, rotation, frame, metadata=metadata)

    def crop(self, left: int, top: int, right: int, bottom: int) -> "Terrain":
        """Take a pixel-aligned subregion in the same local NED coordinate frame."""
        if not (0 <= left < right <= self.width_px and 0 <= top < bottom <= self.height_px):
            raise ValueError("terrain crop falls outside the source raster")
        north, east, _ = self.pixel_to_world(left, top)
        pixels = self.image[top:bottom, left:right]
        metadata = None if self.metadata is None else {
            **self.metadata, "pixel_00_ne_m": [north, east], "width_px": right - left, "height_px": bottom - top,
        }
        return Terrain(pixels, self.resolution_m_per_px, (north, east), self.terrain_down_m,
                       math.atan2(self._sin, self._cos), self.geographic_frame, metadata=metadata)

    def contains_pixel(
        self, column: float | np.ndarray, row: float | np.ndarray
    ) -> bool | np.ndarray:
        """Check the half-open raster extent measured from pixel centers."""
        return (
            (column >= -0.5) & (column < self.width_px - 0.5)
            & (row >= -0.5) & (row < self.height_px - 0.5)
        )

    def pixel_to_world(self, column: float, row: float) -> Vector3:
        """Map a raster point to the ground plane as north, east and down in metres."""
        if not self.contains_pixel(column, row):
            raise ValueError(f"pixel ({column}, {row}) is outside the terrain raster")
        north, east = self.pixel_00_ne_m
        scale = self.resolution_m_per_px
        return (
            north - scale * (self._sin * column + self._cos * row),
            east + scale * (self._cos * column - self._sin * row),
            self.terrain_down_m,
        )

    def raster_coordinates(self, north_m: float | np.ndarray, east_m: float | np.ndarray):
        """Map north/east scalars or arrays to unbounded raster coordinates."""
        north, east = self.pixel_00_ne_m
        return self.raster_displacement(north_m - north, east_m - east)

    def raster_displacement(self, north_m, east_m):
        """Convert north/east displacement to column/row displacement."""
        delta_north = north_m / self.resolution_m_per_px
        delta_east = east_m / self.resolution_m_per_px
        return (
            -self._sin * delta_north + self._cos * delta_east,
            -self._cos * delta_north - self._sin * delta_east,
        )

    def world_to_pixel(self, north_m: float, east_m: float) -> tuple[float, float]:
        """Map the north/east coordinates of a ground point to a raster column and row."""
        if not (math.isfinite(north_m) and math.isfinite(east_m)):
            raise ValueError("terrain north and east coordinates must be finite")
        column, row = self.raster_coordinates(north_m, east_m)
        column = _snap_to_edge(column, self.width_px)
        row = _snap_to_edge(row, self.height_px)
        if not self.contains_pixel(column, row):
            raise ValueError(f"world point ({north_m}, {east_m}) is outside the terrain raster")
        return column, row

    def pixel_to_geographic(self, column: float, row: float) -> Vector3:
        """Return geodetic latitude and longitude in radians and ellipsoid height in metres."""
        if self.geographic_frame is None:
            raise ValueError("terrain has no geographic_origin")
        return self.geographic_frame.ned_to_geographic(*self.pixel_to_world(column, row))

    def geographic_to_pixel(
        self, latitude_rad: float, longitude_rad: float, ellipsoid_height_m: float
    ) -> tuple[float, float]:
        """Project a geographic point down onto the ground plane along the fixed down axis."""
        if self.geographic_frame is None:
            raise ValueError("terrain has no geographic_origin")
        north, east, _ = self.geographic_frame.geographic_to_ned(latitude_rad, longitude_rad, ellipsoid_height_m)
        return self.world_to_pixel(north, east)
