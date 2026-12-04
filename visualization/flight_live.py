"""Prepare an offline WebGL page that follows a live visualization telemetry file."""

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

from configuration import load_config
from simulation.terrain import Terrain
from visualization.flight_replay import _terrain_corners, write_viewer
from visualization.telemetry import terrain_id


def open_in_chromium(path: Path, browser: str | None = None) -> None:
    """Open a top-level local file in a desktop browser with live file access."""
    if sys.platform == "linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("no desktop display is available; copy the viewer to your desktop and open it in Chrome")
    candidates = (browser,) if browser else ("google-chrome", "chromium", "chromium-browser", "microsoft-edge")
    executable = next((found for name in candidates if (found := shutil.which(name))), None)
    if executable is None:
        raise ValueError("desktop Chrome or Chromium was not found; specify its executable with --browser")
    viewer = path.resolve()
    profile = viewer.parent / ".visfly-chromium"
    profile.mkdir(mode=0o700, exist_ok=True)
    log = profile / "browser.log"
    command = [executable, f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
               "--new-window", viewer.as_uri()]
    with log.open("ab") as diagnostics:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=diagnostics, stderr=diagnostics,
                                   start_new_session=True)
        try:
            exit_code = process.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            return
    if exit_code:
        raise RuntimeError(f"Chrome exited during startup (status {exit_code}); see {log}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", type=Path, help="export a viewer for this simulation")
    parser.add_argument("--output", type=Path, default=Path("outputs/flight_live.html"))
    parser.add_argument("--open", action="store_true", help="open the HTML file directly in desktop Chrome or Chromium")
    parser.add_argument("--browser", help="Chromium browser executable for --open")
    args = parser.parse_args()
    if args.simulation is None and not args.open:
        parser.error("specify --simulation to export a viewer or --open to open an existing one")
    if args.browser and not args.open:
        parser.error("--browser requires --open")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.simulation is not None:
            config = load_config(args.simulation)
            if config.dataset is None:
                raise ValueError("live visualization requires a dataset terrain")
            terrain = Terrain.load(config.dataset.terrain_image, config.dataset.terrain_metadata)
            payload = {
                "live": True, "terrain_id": terrain_id(terrain), "terrain": _terrain_corners(terrain),
                "attribution": terrain.metadata.get("attribution", ""),
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_viewer(terrain, payload, args.output)
        if args.open:
            if not args.output.is_file():
                raise FileNotFoundError(f"viewer does not exist: {args.output}")
            open_in_chromium(args.output, args.browser)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        logging.error("Live viewer failed: %s", exc)
        return 1
    if args.open:
        logging.info("Sent the viewer to desktop Chrome at %s", args.output.resolve())
    else:
        logging.info("Live flight viewer at %s", args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
