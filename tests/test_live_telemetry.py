import json
import subprocess
from types import SimpleNamespace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from simulation.terrain import Terrain
from visualization.flight_live import open_in_chromium
from visualization.telemetry import FlightTelemetry, terrain_id


class LiveTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "live.jsonl"
        self.terrain = Terrain(np.zeros((4, 4), dtype=np.uint8), 1, (0, 0), 2, 0, None, metadata={"version": 1})
        self.waypoints = ((32, 46), (55, 75))

    def records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_live_packets_are_visible_before_the_writer_closes(self):
        with FlightTelemetry(self.path, self.terrain, self.waypoints, 18) as feed:
            header, = self.records()
            self.assertEqual(header["terrain_id"], terrain_id(self.terrain))
            self.assertEqual(header["route"], {"waypoints": [[46, 32, -2], [75, 55, -2]], "radius": 18})
            feed.frame(0.35, (10, 12, -100), np.eye(3), (0.3, (12, 10, 99), "withheld", 1, 0.2))
            self.assertEqual(self.records()[-1], {
                "type": "frame", "pose": [0.35, [12, 10, 100], [[0, 1, 0], [1, 0, 0], [0, 0, -1]]],
                "navigation": [0.3, [12, 10, 99], "withheld", 1, 0.2],
            })
        self.assertEqual(self.records()[-1], {"type": "end", "ok": True})
        with self.assertRaises(FileExistsError):
            with FlightTelemetry(self.path, self.terrain, self.waypoints, 18):
                self.fail("existing feed should be preserved")

    def test_pacing_waits_only_when_a_sample_is_ahead(self):
        with (patch("visualization.telemetry.monotonic", side_effect=(20, 20.1, 21)),
              patch("visualization.telemetry.sleep") as sleep,
              FlightTelemetry(self.path, self.terrain, self.waypoints, 18, pace=True) as feed):
            for timestamp in (0.0, 0.25, 0.5):
                feed.frame(timestamp, (0, 0, 0), np.eye(3), None)
        sleep.assert_called_once()
        self.assertAlmostEqual(sleep.call_args.args[0], 0.15)

    def test_failed_simulation_marks_end_unsuccessful(self):
        with self.assertRaisesRegex(RuntimeError, "simulation problem"):
            with FlightTelemetry(self.path, self.terrain, self.waypoints, 18):
                raise RuntimeError("simulation problem")
        self.assertEqual(self.records()[-1], {"type": "end", "ok": False})

    def test_desktop_launcher_passes_a_local_file_url(self):
        viewer = self.directory / "flight viewer.html"
        with (patch("visualization.flight_live.shutil.which", return_value="/bin/test-browser") as which,
              patch("visualization.flight_live.subprocess.Popen") as launch,
              patch.dict("visualization.flight_live.os.environ", {"DISPLAY": ":0"})):
            launch.return_value.wait.side_effect = subprocess.TimeoutExpired("test-browser", 1.5)
            open_in_chromium(viewer, "test-browser")
        which.assert_called_once_with("test-browser")
        command = launch.call_args.args[0]
        profile = viewer.resolve().parent / ".visfly-chromium"
        self.assertEqual(command[0], "/bin/test-browser")
        self.assertEqual(command[-1], viewer.resolve().as_uri())
        self.assertIn(f"--user-data-dir={profile}", command)
        self.assertTrue((profile / "browser.log").is_file())

    def test_desktop_launcher_reports_an_early_browser_exit(self):
        with (patch("visualization.flight_live.shutil.which", return_value="/bin/test-browser"),
              patch("visualization.flight_live.subprocess.Popen") as launch,
              patch.dict("visualization.flight_live.os.environ", {"DISPLAY": ":0"})):
            launch.return_value.wait.return_value = 2
            with self.assertRaisesRegex(RuntimeError, "status 2.*browser.log"):
                open_in_chromium(self.directory / "flight.html")

    def test_windows_launcher_finds_edge_in_program_files(self):
        viewer = self.directory / "flight viewer.html"
        edge = self.directory / "Program Files" / "Microsoft/Edge/Application/msedge.exe"
        edge.parent.mkdir(parents=True)
        edge.touch()
        with (patch("visualization.flight_live.sys", SimpleNamespace(platform="win32")),
              patch("visualization.flight_live.shutil.which", return_value=None),
              patch.dict("visualization.flight_live.os.environ", {"ProgramFiles": str(edge.parents[3])}, clear=True),
              patch("visualization.flight_live.subprocess.DETACHED_PROCESS", 8, create=True),
              patch("visualization.flight_live.subprocess.CREATE_NEW_PROCESS_GROUP", 512, create=True),
              patch("visualization.flight_live.subprocess.Popen") as launch):
            launch.return_value.wait.return_value = 0
            open_in_chromium(viewer)
        self.assertEqual(launch.call_args.args[0][0], str(edge))
        self.assertEqual(launch.call_args.args[0][-1], viewer.resolve().as_uri())
        self.assertEqual(launch.call_args.kwargs["creationflags"], 520)
