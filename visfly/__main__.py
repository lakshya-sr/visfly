"""Run Visfly simulations, import imagery, and launch Mission Control."""

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path

from cli_options import (CONFIG, DOWNLOADER, IMAGERY, PUNE_MAPS, RASCAL_PROFILE, ROOT,
                         add_benchmark_arguments, add_flight_arguments, add_imagery_arguments, add_mission_arguments,
                         add_shutter_argument, imagery_directory)

LOGGER = logging.getLogger(__name__)


def inspect_flight(args) -> int:
    from evaluation.sitl_metrics import inspect_run

    report = inspect_run(args.run)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    outcome = report["stop_reason"]
    reached, planned = len(report["truth_captures"]), len(report["waypoints_ne_m"])
    print(f"{outcome.capitalize()} · {reached}/{planned} waypoints · {report['simulation_seconds']:.2f} s simulated")
    if (clearance := report.get("minimum_clearance_m")) is not None:
        print(f"Minimum terrain clearance  {clearance:.1f} m")
    if (evaluation := report.get("vision_evaluation")) is not None:
        print(f"Timely vision fixes        {evaluation['timely_fixes']}/{evaluation['capture_slots']}")
        for field, label, unit, digits in (
            ("horizontal_rmse_m", "Horizontal RMSE", "m", 2),
            ("longest_fix_gap_s", "Longest fix gap", "s", 2),
            ("worker_p95_ms", "Camera worker p95", "ms", 1),
        ):
            if (value := evaluation[field]) is not None:
                print(f"{label:27s}{value:.{digits}f} {unit}")
    if report["source"] == "vision":
        print(f"Vision handoff             {'verified' if report.get('vision_handoff_ok') else 'unconfirmed'}")
    print(f"Run files                  {args.run.resolve()}")
    return 0


def demo(args) -> int:
    try:
        import cv2

        from configuration import load_config
        from simulation.flight_dataset import run_dataset
        from simulation.terrain import Terrain
        from visualization.flight_replay import export_replay
        from visualization.flight_live import open_in_chromium
    except ImportError as exc:
        LOGGER.error("Could not load simulation dependencies. Install requirements.txt in the project environment (%s)", exc)
        return 1

    try:
        config = load_config(RASCAL_PROFILE, output_base=ROOT)
        dataset = config.dataset
        if dataset is None:
            raise ValueError("the demo requires a camera dataset configuration")
        if terrain_directory := imagery_directory(args):
            terrain_directory = terrain_directory.resolve()
            dataset = replace(dataset, terrain_image=terrain_directory / "map.png",
                              terrain_metadata=terrain_directory / "metadata.json")
        if not dataset.terrain_image.is_file() or not dataset.terrain_metadata.is_file():
            LOGGER.error("Missing terrain at %s. For the HD Pune map, see python -m visfly fetch-map --help.",
                         dataset.terrain_image.parent)
            return 1
        if args.preset == "lighting":
            lighting = load_config(CONFIG / "camera_lighting_demo.json").dataset
            if lighting is None:
                raise ValueError("the lighting preset requires a dataset configuration")
            dataset = replace(dataset, imperfections=lighting.imperfections)
        if args.shutter_ms is not None:
            effects = replace(dataset.imperfections, shutter_exposure_s=args.shutter_ms / 1000)
            dataset = replace(dataset, imperfections=effects)
        config = replace(config, duration_s=6.0, update_rates_hz={"camera": 15},
                         output_dir=args.output_dir.resolve() if args.output_dir else config.output_dir,
                         dataset=replace(dataset, record_frames=True, record_video=True))
        terrain = Terrain.load(dataset.terrain_image, dataset.terrain_metadata)
        run = run_dataset(config, terrain=terrain).resolve()
        preview = run / "preview.mp4"
        replay = export_replay(run, run / "flight_replay.html", terrain=terrain)
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        LOGGER.error("Demo failed: %s", exc)
        return 1

    print(f"Run directory    {run}")
    print(f"Camera preview   {preview}")
    print(f"3D replay        {replay}", flush=True)
    if args.open:
        try:
            open_in_chromium(replay)
        except (OSError, ValueError, RuntimeError) as exc:
            LOGGER.error("Demo saved. Could not open the 3D replay: %s", exc)
            return 1
    return 0


def fetch_map(args) -> int:
    import cv2

    from scripts.import_satellite import import_satellite

    output = args.output_dir or PUNE_MAPS / args.provider
    if args.output_dir is None and all((output / name).is_file() for name in ("map.png", "metadata.json", "source.json")):
        print(f"HD {args.provider} map already available at {output}")
        return 0
    if not (args.downloader / "src/image_downloading.py").is_file():
        LOGGER.error("Downloader checkout missing at %s. See 'Google and Esri imagery around Pune' in README.md.",
                     args.downloader)
        return 1
    try:
        import_satellite(CONFIG / "preferences.json", args.downloader, output, provider=args.provider)
    except cv2.error as exc:
        LOGGER.error("Satellite import failed: %s", exc)
        return 1
    return 0


def main(argv=None, *, prog: str = "python -m visfly") -> int:
    parser = argparse.ArgumentParser(prog=prog, description="Run and inspect Rascal 110 flights over HD Pune imagery.")
    commands = parser.add_subparsers(dest="command")
    mission = commands.add_parser("mission", help="plan, fly and replay in a browser")
    add_mission_arguments(mission)
    flight = commands.add_parser("fly", help="run an ArduPlane flight headlessly")
    add_flight_arguments(flight)
    benchmark = commands.add_parser("benchmark", help="run and score a matrix of headless ArduPlane flights")
    add_benchmark_arguments(benchmark)
    inspect = commands.add_parser("inspect", help="read the outcome and vision metrics of a recorded SITL flight")
    inspect.add_argument("run", type=Path, help="completed flight directory")
    inspect.add_argument("--json", action="store_true", help="print the structured summary")
    demo_parser = commands.add_parser("demo", help="make a six-second camera video and 3D replay without ArduPlane")
    demo_parser.add_argument("--preset", choices=("clean", "lighting"), default="clean",
                             help="camera appearance (default: clean)")
    add_imagery_arguments(demo_parser)
    add_shutter_argument(demo_parser)
    demo_parser.add_argument("--output-dir", type=Path, help="parent directory for demo runs (default: outputs)")
    demo_parser.add_argument("--open", action="store_true", help="open the finished 3D replay in desktop Chrome or Chromium")
    download = commands.add_parser("fetch-map", help="import zoom 19 satellite tiles for Pune")
    download.add_argument("provider", choices=IMAGERY, nargs="?", default="esri", help="imagery provider (default: esri)")
    download.add_argument("--downloader", type=Path, default=DOWNLOADER, help="path to the satellite-imagery-downloader checkout")
    download.add_argument("--output-dir", type=Path, help="new map directory (default: outputs/terrain/pune_hd/PROVIDER)")
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "mission":
            from visualization.mission import serve

            return serve(args)
        if args.command == "fly":
            from sitl.__main__ import fly

            return fly(args)
        if args.command == "fetch-map":
            return fetch_map(args)
        if args.command == "benchmark":
            from evaluation import sitl_benchmark

            return sitl_benchmark.run(args)
        if args.command == "inspect":
            return inspect_flight(args)
        return demo(args)
    except ImportError as exc:
        LOGGER.error("A dependency is missing (%s). See installation in README.md.", exc)
    except (OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
