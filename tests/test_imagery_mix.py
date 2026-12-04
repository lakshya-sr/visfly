from collections import Counter
import itertools
import math
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from evaluation.imagery_mix import crop_bounds, make_split
from localization.global_position import GlobalPositionConfig, RegionalSatelliteLocalizer
from simulation.coordinates import LocalNEDFrame
from simulation.terrain import Terrain


class ImageryMixTests(TestCase):
    def test_split_is_reproducible_balanced_and_geographically_disjoint(self):
        cases = make_split(42)
        self.assertEqual(cases, make_split(42))
        self.assertNotEqual(cases, make_split(43))
        expected = {(a, b): 2 for a, b in itertools.product(("esri", "google"), repeat=2)}
        for split in ("train", "test"):
            pairs = Counter((case["camera_provider"], case["reference_provider"]) for case in cases
                            if case["split"] == split)
            self.assertEqual(dict(pairs), expected)
        self.assertEqual(len({tuple(case["block"]) for case in cases}), 16)

        blocks = [crop_bounds(*case["block"], 3200, 3200) for case in cases]
        for (top, bottom, left, right), (t, b, l, r) in itertools.combinations(blocks, 2):
            self.assertTrue(bottom < t or b < top or right < l or r < left)

    def test_vectorized_geographic_projection_matches_scalar_at_pune(self):
        frame = LocalNEDFrame(math.radians(18.670675), math.radians(73.88858), 0)
        north, east = np.array([-1599.5, 0., 1599.5]), np.array([-1599.5, 0., 1599.5])
        latitude, longitude = frame.geographic_angles(north[:, None], east[None, :], 0)
        for row, column in itertools.product(range(3), repeat=2):
            expected = frame.ned_to_geographic(north[row], east[column], 0)
            np.testing.assert_allclose((latitude[row, column], longitude[row, column]),
                                       expected[:2], rtol=0, atol=1e-13)

    def test_regional_reference_preserves_world_pose_and_reuses_the_window(self):
        terrain = Terrain(np.zeros((1200, 1200), np.uint8), 1, (600., -600.), 0, 0.3, None)
        localizer = RegionalSatelliteLocalizer(terrain, GlobalPositionConfig())
        point = terrain.pixel_to_world(1000, 1000)[:2]
        observation = object()
        with patch("localization.global_position.SatelliteLocalizer") as build:
            first = localizer.estimate(observation, point)
            second = localizer.estimate(observation, point)
        build.assert_called_once()
        self.assertIs(first, second)
        crop = build.call_args.args[0]
        x, y = crop.world_to_pixel(*point)
        np.testing.assert_allclose(crop.pixel_to_world(x, y), (*point, 0))
        self.assertEqual((crop.width_px, crop.height_px), (1000, 1000))
