import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sitl.audit import vision_timing
from sitl.realtime import VISION_FIELDS


class SitlTimingTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "vision.csv"

    def write(self, *rows):
        with self.path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=VISION_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def test_tracks_wall_time_and_delivery_tick_independently(self):
        self.write(
            dict(tick=60, timestamp_s=0.6, status="busy", sent=False, disposition="skipped_busy"),
            dict(tick=40, timestamp_s=0.4, status="valid", sent=True, available_s=0.49, published_s=0.65,
                 disposition="published", worker_latency_ms=85, render_ms=53, processing_ms=30),
            dict(tick=80, timestamp_s=0.8, status="valid", sent=False, available_s=1.07,
                 disposition="deadline_missed", worker_latency_ms=261),
        )
        timing, published = vision_timing(self.path, delay_ms=250)
        self.assertEqual(published, {400_000})
        self.assertEqual(timing["capture_count"], 3)
        self.assertEqual(timing["worker"]["p95_ms"], 261)
        self.assertEqual(timing["render"]["p95_ms"], 53)
        self.assertAlmostEqual(timing["delivery_age"]["p95_ms"], 250)

    def test_rejects_a_timely_fix_that_finishes_after_the_budget(self):
        self.write(dict(tick=40, timestamp_s=0.4, status="valid", sent=False, available_s=0.65,
                        disposition="measured", worker_latency_ms=251))
        with self.assertRaisesRegex(ValueError, "violates the deadline"):
            vision_timing(self.path, delay_ms=250)

    def test_rejects_a_fix_published_at_the_wrong_age(self):
        self.write(dict(tick=40, timestamp_s=0.4, status="valid", sent=True, available_s=0.50, published_s=0.64,
                        disposition="published", worker_latency_ms=88))
        with self.assertRaisesRegex(ValueError, "published at the wrong age"):
            vision_timing(self.path, delay_ms=250)
