import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.import_satellite import import_satellite, reproject_crop
from simulation.terrain import Terrain


class SatelliteImportTests(unittest.TestCase):
    def setUp(self):
        self.world_px = 65_536
        self.corner = (self.world_px // 2 - 4,) * 2
        row, column = np.indices((9, 9))
        self.crop = (20 * row + 10 * column).astype(np.float32)
        equatorial_pixel_m = math.tau * 6_378_137 / self.world_px
        self.metadata = {
            "width_px": 3, "height_px": 3, "resolution_m_per_px": equatorial_pixel_m,
            "terrain_down_m": 0, "pixel_00_ne_m": [equatorial_pixel_m, -equatorial_pixel_m],
            "geographic_origin": {"latitude_deg": 0, "longitude_deg": 0, "ellipsoid_height_m": 0},
        }

    def test_web_mercator_pixel_edges_and_local_north_east(self):
        raster = reproject_crop(self.crop, self.corner, self.world_px, self.metadata)

        # The equator and prime meridian fall between four source pixel centers.
        self.assertEqual(raster[1, 1], 105)
        # Northing uses the equatorial meridional radius a(1-f)^2, while easting uses a.
        north_step_dn = 20 / (1 - 1 / 298.257223563) ** 2
        expected = 105 + np.array([-north_step_dn, 0, north_step_dn])[:, None] + np.array([-10, 0, 10])
        # Allow half an interpolation-table step along each axis in OpenCV builds using fixed-point weights.
        np.testing.assert_allclose(raster, expected, atol=0.5, rtol=0)

    def test_rejects_pixels_without_source_coverage(self):
        self.metadata["pixel_00_ne_m"] = [20_000, 20_000]
        with self.assertRaisesRegex(ValueError, "outside the downloaded crop"):
            reproject_crop(self.crop, self.corner, self.world_px, self.metadata)

    def test_import_publishes_loadable_terrain_and_source_credit(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = {
            **self.metadata, "url": "https://example.com/{z}/{x}/{y}.jpg", "zoom": 8, "tile_size": 256,
            "northwest": [0.1, -0.1], "southeast": [-0.1, 0.1], "attribution": "Example credit",
            "license": "https://example.com/license",
        }
        settings["geographic_origin"]["datum"] = "WGS84"
        path = directory / "import.json"
        path.write_text(json.dumps(settings), encoding="utf-8")
        output = directory / "terrain"
        crop = np.repeat(self.crop.astype(np.uint8)[..., None], 3, axis=2)
        with patch("scripts.import_satellite._download", return_value=(crop, self.corner, self.world_px, 4)):
            import_satellite(path, directory, output)
        terrain = Terrain.load(output / "map.png", output / "metadata.json")

        self.assertEqual(terrain.pixel_to_world(1, 1), (0, 0, 0))
        self.assertEqual(terrain.metadata["attribution"], "Example credit")
        source = json.loads((output / "source.json").read_text(encoding="utf-8"))
        self.assertEqual(source["tile_count"], 4)
        self.assertEqual(source["web_mercator_crop_origin_px"], list(self.corner))
        with self.assertRaisesRegex(ValueError, "output directory already exists"):
            import_satellite(path, directory, output)
