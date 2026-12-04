import math
import unittest

from simulation.coordinates import LocalNEDFrame


class CoordinateTests(unittest.TestCase):
    def test_wgs84_topocentric_reference_example(self):
        # EPSG Guidance Note 7-2, section 4.1.3, publishes East, North, Up.
        frame = LocalNEDFrame(math.radians(55), math.radians(5), 200)
        geographic = (math.radians(53 + 48 / 60 + 33.82 / 3600), math.radians(2 + 7 / 60 + 46.38 / 3600), 73)
        expected_ned = (-128_642.040, -189_013.869, 4_220.171)

        for coordinate, expected in zip(frame.geographic_to_ned(*geographic), expected_ned):
            self.assertAlmostEqual(coordinate, expected, delta=0.001)

        latitude, longitude, height = frame.ned_to_geographic(*expected_ned)
        self.assertAlmostEqual(latitude, geographic[0], delta=2e-10)
        self.assertAlmostEqual(longitude, geographic[1], delta=2e-10)
        self.assertAlmostEqual(height, geographic[2], delta=0.001)
