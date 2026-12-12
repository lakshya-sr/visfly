import json
import os
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2

from simulation.dataset import replay_camera


_ROOT = Path(__file__).resolve().parents[1]


class QuickstartTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.directory = root / "runs"
        self.checkout = root / "visfly"
        for name in ("visfly", "simulation", "visualization", "assets/jsbsim"):
            copytree(_ROOT / name, self.checkout / name, ignore=ignore_patterns("__pycache__"))
        for name in ("__main__.py", "main.py", "configuration.py", "cli_options.py"):
            copyfile(_ROOT / name, self.checkout / name)
        config = self.checkout / "config"
        config.mkdir()
        for name in ("camera_pune_hd.json", "camera_lighting_demo.json", "dataset_sitl_rascal.json"):
            copyfile(_ROOT / "config" / name, config / name)
        self.terrain_root = self.checkout / "outputs" / "terrain" / "pune_hd"

    def run_demo(self, *arguments, with_map=True, launcher=("-m", "visfly"), from_parent=False, provider="esri"):
        if with_map:
            terrain = self.terrain_root / provider
            terrain.mkdir(parents=True)
            copyfile(_ROOT / "assets" / "terrain" / "demo.png", terrain / "map.png")
            metadata = json.loads((_ROOT / "assets/terrain/demo.json").read_text())
            metadata["geographic_origin"].update(latitude_deg=18.670675, longitude_deg=73.88858)
            metadata["provider"] = provider
            (terrain / "metadata.json").write_text(json.dumps(metadata))
        environment = os.environ.copy()
        environment.pop("DISPLAY", None)
        environment.pop("WAYLAND_DISPLAY", None)
        environment.pop("PYTHONPATH", None)
        output_options = [] if from_parent else ["--output-dir", str(self.directory)]
        return subprocess.run(
            [sys.executable, *launcher, "demo", *output_options, *arguments],
            cwd=self.checkout.parent if from_parent else self.checkout,
            env=environment, capture_output=True, text=True, timeout=60,
        )

    def test_demo_prints_usable_preview_and_replay_paths(self):
        result = self.run_demo(launcher=("main.py",))
        self.assertEqual(result.returncode, 0, result.stderr)
        run, = self.directory.glob("run_*")
        preview = run / "preview.mp4"
        replay = run / "flight_replay.html"
        self.assertIn(str(preview), result.stdout)
        self.assertIn(str(replay), result.stdout)
        video = cv2.VideoCapture(str(preview))
        try:
            decoded = 0
            while video.grab():
                decoded += 1
        finally:
            video.release()
        self.assertEqual(decoded, 91)
        html = replay.read_text(encoding="utf-8")
        self.assertIn('id="replay-data"', html)
        self.assertIn("data:image/png;base64,", html)
        self.assertIn('"aircraft_model":"Rascal"', html)

    def test_module_demo_from_parent_saves_inside_the_checkout(self):
        result = self.run_demo(from_parent=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        run, = (self.checkout / "outputs").glob("run_*")
        self.assertIn(str(run / "flight_replay.html"), result.stdout)
        self.assertTrue((run / "preview.mp4").is_file())
        self.assertFalse((self.checkout.parent / "outputs").exists())

    def test_lighting_demo_accepts_google_and_writes_hd_color_frames(self):
        result = self.run_demo("--preset", "lighting", "--imagery", "google", provider="google")
        self.assertEqual(result.returncode, 0, result.stderr)
        run, = self.directory.glob("run_*")
        config = json.loads((run / "config.json").read_text())
        self.assertEqual(Path(config["dataset"]["terrain_image"]).resolve(), self.terrain_root / "google/map.png")
        self.assertGreater(config["dataset"]["imperfections"]["white_balance_variation"], 0)
        sample = next(replay_camera(run))
        self.assertEqual(sample.frame.image.shape, (480, 640, 3))
        self.assertTrue(sample.frame.valid_mask.all())

    def test_missing_esri_map_prints_setup_command(self):
        result = self.run_demo(with_map=False)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Missing terrain", result.stderr)
        self.assertIn(str(Path("pune_hd") / "esri"), result.stderr)
        self.assertIn("visfly fetch-map --help", result.stderr)
        self.assertFalse(self.directory.exists())

    @unittest.skipUnless(sys.platform == "linux", "desktop display check is Linux-specific")
    def test_open_without_a_display_keeps_the_finished_replay(self):
        result = self.run_demo("--open")
        self.assertEqual(result.returncode, 1, result.stderr)
        run, = self.directory.glob("run_*")
        self.assertTrue((run / "flight_replay.html").is_file())
        self.assertIn("Demo saved", result.stderr)
        self.assertIn("no desktop display is available", result.stderr)
