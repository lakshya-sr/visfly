"""Command-line entry point for the visfly simulator."""

import argparse
import csv
import logging
import sys
import tempfile
from pathlib import Path

from configuration import AircraftConfig, SimulationConfig, load_config
from simulation.engine import SimulationEngine


LOGGER = logging.getLogger(__name__)


def _run_aircraft(config: SimulationConfig, initial_conditions: AircraftConfig) -> None:
    from simulation.aircraft import AIRCRAFT_FIELDS, Aircraft, aircraft_row

    engine = SimulationEngine(config)
    states = engine.run(lambda: Aircraft(initial_conditions, config.timestep_s, config.random_seed))
    run_dir = Path(tempfile.mkdtemp(prefix="aircraft_", dir=config.output_dir))
    path = run_dir / "aircraft_states.csv"
    partial = path.with_suffix(".part")
    LOGGER.info("Running %s for %d dynamics steps", initial_conditions.model, engine.steps)
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(AIRCRAFT_FIELDS)
        for state in states:
            writer.writerow(aircraft_row(state, state.timestamp_s))
    partial.replace(path)
    LOGGER.info("Wrote %d flight states through t=%.9g s to %s", engine.steps + 1, state.timestamp_s, path)


def main() -> int:
    if sys.argv[1:2] and sys.argv[1] in {"demo", "mission", "fly", "fetch-map", "benchmark", "inspect"}:
        from visfly.__main__ import main as quickstart

        return quickstart(prog="python main.py")
    parser = argparse.ArgumentParser(description="Run visfly or replay recorded sensor observations.",
                                     epilog="For the main command menu, see python -m visfly --help.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--config", type=Path, help="path to a JSON configuration")
    action.add_argument("--replay", type=Path, help="directory of a lossless camera dataset")
    action.add_argument("--replay-imu", type=Path, help="directory of an IMU dataset")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.replay is not None or args.replay_imu is not None:
        try:
            from simulation.dataset import read_dataset_manifest, replay_camera, replay_imu

            if args.replay is not None:
                count = sum(1 for _ in replay_camera(args.replay))
                LOGGER.info("Replayed %d camera observations from %s", count, args.replay)
            imu_path = args.replay_imu
            if args.replay is not None and "imu" in read_dataset_manifest(args.replay):
                imu_path = args.replay
            if imu_path is not None:
                count = sum(1 for _ in replay_imu(imu_path))
                LOGGER.info("Replayed %d IMU observations from %s", count, imu_path)
        except (ImportError, OSError, ValueError) as exc:
            LOGGER.error("Sensor replay failed: %s", exc)
            return 1
        return 0

    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        LOGGER.error("Could not load configuration %s: %s", args.config, exc)
        return 1

    try:
        config.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        LOGGER.error("Could not create output directory %s: %s", config.output_dir, exc)
        return 1

    LOGGER.info(
        "Initialized with duration %s s, timestep %s s and random seed %d",
        config.duration_s,
        config.timestep_s,
        config.random_seed,
    )
    LOGGER.info("Output directory ready at %s", config.output_dir)
    if config.aircraft is not None:
        try:
            if config.dataset is None:
                _run_aircraft(config, config.aircraft)
            else:
                from simulation.flight_dataset import run_dataset

                run_dataset(config)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            LOGGER.error("Aircraft simulation failed: %s", exc)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
