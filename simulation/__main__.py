"""Command-line entry point for the visfly simulator."""

import argparse
import csv
import logging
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="path to a JSON simulation configuration")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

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
