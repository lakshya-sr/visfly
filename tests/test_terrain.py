import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from simulation.terrain import Terrain


class TerrainTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image_path = root / "grid.png"
        self.metadata_path = root / "metadata.json"
        row, column = np.indices((6, 8))
        self.checkerboard = ((row + column) % 2 * 255).astype(np.uint8)
        self.assertTrue(cv2.imwrite(str(self.image_path), self.checkerboard))
        self.metadata = {
            "width_px": 8,
            "height_px": 6,
            "resolution_m_per_px": 2.5,
            "pixel_00_ne_m": [100.0, -200.0],
            "terrain_down_m": 42.0,
        }

    def load(self, **settings):
        self.metadata_path.write_text(json.dumps(self.metadata | settings), encoding="utf-8")
        return Terrain.load(self.image_path, self.metadata_path)

    def test_loads_checkerboard_and_keeps_pixel_order(self):
        terrain = self.load()

        self.assertEqual((terrain.width_px, terrain.height_px), (8, 6))
        np.testing.assert_array_equal(terrain.image, self.checkerboard)
        self.assertFalse(terrain.image.flags.writeable)

    def test_north_aligned_axes_scale_and_plane_height(self):
        terrain = self.load()

        self.assertEqual(terrain.pixel_to_world(0, 0), (100, -200, 42))
        self.assertEqual(terrain.pixel_to_world(1, 0), (100, -197.5, 42))
        self.assertEqual(terrain.pixel_to_world(0, 1), (97.5, -200, 42))
        self.assertEqual(terrain.pixel_to_world(3, 2), (95, -192.5, 42))
        self.assertEqual(terrain.world_to_pixel(95, -192.5), (3, 2))
        self.assertAlmostEqual(
            math.dist(terrain.pixel_to_world(0, 0), terrain.pixel_to_world(3, 4)), 12.5,
        )

    def test_rotated_raster_axes_and_fractional_pixel_round_trips(self):
        terrain = self.load(rotation_clockwise_deg=30)

        np.testing.assert_allclose(terrain.pixel_to_world(4, 0), (95, -200 + 5 * math.sqrt(3), 42))
        np.testing.assert_allclose(terrain.pixel_to_world(0, 4), (100 - 5 * math.sqrt(3), -205, 42))
        for pixel in ((-0.5, -0.5), (7, 5), (2.25, 4.75), (7.499, 5.499)):
            with self.subTest(pixel=pixel):
                north, east, _ = terrain.pixel_to_world(*pixel)
                np.testing.assert_allclose(terrain.world_to_pixel(north, east), pixel, atol=1e-12)

    def test_half_open_extent_reports_out_of_bounds(self):
        terrain = self.load()

        self.assertTrue(terrain.contains_pixel(-0.5, -0.5))
        self.assertEqual(terrain.world_to_pixel(101.25, -201.25), (-0.5, -0.5))
        self.assertTrue(terrain.contains_pixel(7.499, 5.499))
        for pixel in ((-0.51, 0), (0, -0.51), (7.5, 0), (0, 5.5), (math.nan, 0)):
            with self.subTest(pixel=pixel):
                self.assertFalse(terrain.contains_pixel(*pixel))
                with self.assertRaisesRegex(ValueError, "outside the terrain raster"):
                    terrain.pixel_to_world(*pixel)
        for world in ((100, -181.25), (86.25, -200), (101.26, -200), (100, -201.26)):
            with self.subTest(world=world), self.assertRaisesRegex(ValueError, "outside the terrain raster"):
                terrain.world_to_pixel(*world)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            terrain.world_to_pixel(math.inf, -200)

    def test_exact_rotated_right_edge_is_outside(self):
        terrain = self.load(rotation_clockwise_deg=30)
        right_edge_m = 7.5 * 2.5
        point = (100 - right_edge_m / 2, -200 + right_edge_m * math.sqrt(3) / 2)

        with self.assertRaisesRegex(ValueError, "outside the terrain raster"):
            terrain.world_to_pixel(*point)

    def test_geographic_coordinates_match_equatorial_reference_and_height(self):
        terrain = self.load(
            pixel_00_ne_m=[0, 0], terrain_down_m=20, resolution_m_per_px=5,
            geographic_origin={"datum": "WGS84", "latitude_deg": 0, "longitude_deg": 0, "ellipsoid_height_m": 100},
        )
        equator_radius_at_ground = 6_378_137 + 80
        expected = (
            0,
            math.atan2(25, equator_radius_at_ground),
            math.hypot(25, equator_radius_at_ground) - 6_378_137,
        )

        self.assertEqual(terrain.pixel_to_geographic(0, 0), (0, 0, 80))
        np.testing.assert_allclose(terrain.pixel_to_geographic(5, 0), expected, atol=1e-9)
        self.assertLess(terrain.pixel_to_geographic(0, 1)[0], 0)
        np.testing.assert_allclose(terrain.geographic_to_pixel(*expected), (5, 0), atol=1e-9)

    def test_geographic_round_trip_across_antimeridian(self):
        terrain = self.load(
            pixel_00_ne_m=[0, 0],
            geographic_origin={
                "datum": "WGS84", "latitude_deg": 37, "longitude_deg": 179.99999, "ellipsoid_height_m": 850,
            },
        )

        coordinates = terrain.pixel_to_geographic(6.25, 3.75)
        self.assertLess(coordinates[1], 0)
        np.testing.assert_allclose(terrain.geographic_to_pixel(*coordinates), (6.25, 3.75), atol=1e-8)

    def test_local_only_raster_reports_missing_geographic_reference(self):
        terrain = self.load()

        self.assertIsNone(terrain.geographic_frame)
        with self.assertRaisesRegex(ValueError, "has no geographic_origin"):
            terrain.pixel_to_geographic(0, 0)
        with self.assertRaisesRegex(ValueError, "has no geographic_origin"):
            terrain.geographic_to_pixel(0, 0, 0)

    def test_rejects_invalid_metadata_with_field_and_path(self):
        cases = (
            ({"width_px": True}, "width_px"),
            ({"height_px": 9}, "declares 8×9"),
            ({"resolution_m_per_px": 0}, "resolution_m_per_px"),
            ({"pixel_00_ne_m": [0]}, "pixel_00_ne_m"),
            ({"terrain_down_m": math.nan}, "terrain_down_m"),
            ({"rotation_clockwise_deg": math.inf}, "rotation_clockwise_deg"),
            ({"geographic_origin": {"datum": "WGS84"}}, "requires datum"),
            ({"geographic_origin": {"datum": "MSL", "latitude_deg": 0, "longitude_deg": 0,
                                    "ellipsoid_height_m": 0}}, "must be WGS84"),
            ({"metres_per_px": 1}, "unknown terrain settings"),
        )
        for metadata, field in cases:
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(ValueError, field) as raised:
                    self.load(**metadata)
                self.assertIn(str(self.metadata_path), str(raised.exception))

    def test_reports_missing_metadata_fields_and_malformed_json(self):
        self.metadata_path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing terrain settings.*terrain_down_m"):
            Terrain.load(self.image_path, self.metadata_path)

        self.metadata_path.write_text("{\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid JSON at line 2"):
            Terrain.load(self.image_path, self.metadata_path)

    def test_reports_missing_corrupt_or_unsupported_image(self):
        self.image_path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "terrain image is missing"):
            self.load()

        self.image_path.write_bytes(b"not a PNG")
        with self.assertRaisesRegex(ValueError, "could not decode terrain image"):
            self.load()

        self.assertTrue(cv2.imwrite(str(self.image_path), np.zeros((6, 8, 4), dtype=np.uint8)))
        with self.assertRaisesRegex(ValueError, "8-bit grayscale or BGR without alpha"):
            self.load()
