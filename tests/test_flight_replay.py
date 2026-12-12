import csv
import hashlib
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from simulation.coordinates import rotation_rpy
from visualization.flight_replay import export_replay, replay_is_current


class FlightReplayTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory()))
        terrain = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        self.image = self.run / "map.png"
        self.assertTrue(cv2.imwrite(str(self.image), terrain))
        self.metadata = self.run / "map.json"
        map_data = {"width_px": 4, "height_px": 4, "resolution_m_per_px": 2,
                    "rotation_clockwise_deg": 90, "pixel_00_ne_m": [10, -5], "terrain_down_m": 7,
                    "attribution": "</script> /*RENDERER*/"}
        self.metadata.write_text(json.dumps(map_data))
        (self.run / "metadata.json").write_text(json.dumps({
            "schema_version": 1, "ground_truth_count": 3,
            "terrain": {"metadata": map_data, "image_pixels_sha256": hashlib.sha256(terrain).hexdigest()},
        }))
        (self.run / "config.json").write_text(json.dumps({
            "dataset": {"terrain_image": "map.png", "terrain_metadata": "map.json"},
        }))
        rotation_fields = tuple(f"body_to_world_{i}{j}" for i in range(3) for j in range(3))
        with (self.run / "ground_truth.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("timestamp_s", "north_m", "east_m", "down_m", *rotation_fields))
            writer.writerow((0, 0, 0, -100, *np.eye(3).ravel()))
            writer.writerow((1, 0, 15, -120, *rotation_rpy(0, 0, math.pi / 2).ravel()))
            writer.writerow((2, 10, 15, -120, *rotation_rpy(math.pi / 6, 0, 0).ravel()))

    def test_embeds_recorded_track_with_north_east_climb_and_right_bank(self):
        output = export_replay(self.run, self.run / "replay.html")
        html = output.read_text()
        self.assertTrue(replay_is_current(output))
        self.assertIn("function createSoftwareRenderer", html)
        payload = html.split('<script id="replay-data" type="application/json">')[1].split("</script>")[0]
        data = json.loads(payload)
        self.assertNotIn("<", payload)
        self.assertEqual(data["attribution"], "</script> /*RENDERER*/")
        self.assertIn('src="data:image/png;base64,', html)
        self.assertIsNone(data["route"])
        flight = data["flight"]
        self.assertEqual(flight[0][2], [[0, 1, 0], [1, 0, 0], [0, 0, -1]])
        self.assertEqual(flight[1][1], [15, 0, 120])
        np.testing.assert_allclose(flight[1][2][0], [1, 0, 0], atol=1e-12)
        self.assertEqual(flight[2][1], [15, 10, 120])
        self.assertAlmostEqual(flight[2][2][1][2], -0.5)
        np.testing.assert_allclose(data["terrain"],
                                   [[-4, 11, -7], [-4, 3, -7], [-12, 3, -7], [-12, 11, -7]])

    def test_rejects_terrain_that_does_not_match_the_recording(self):
        self.assertTrue(cv2.imwrite(str(self.image), np.zeros((4, 4, 3), dtype=np.uint8)))
        output = self.run / "replay.html"
        with self.assertRaisesRegex(ValueError, "do not match"):
            export_replay(self.run, output)
        self.assertFalse(output.exists())
