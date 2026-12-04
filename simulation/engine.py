"""Fixed-timestep simulation and component scheduling."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from configuration import SimulationConfig

if TYPE_CHECKING:
    from simulation.aircraft import Aircraft, AircraftState


Update = Callable[[float], None]


@dataclass(frozen=True)
class SimulationTick:
    index: int
    timestamp_s: float
    aircraft_state: "AircraftState"
    updates: tuple[str, ...]


class SimulationEngine:
    """Run dynamics on a fixed grid and schedule named components on that grid."""

    def __init__(self, config: SimulationConfig):
        self._timestep = Fraction(str(config.timestep_s))
        duration = Fraction(str(config.duration_s))
        if not 0 < self._timestep <= duration:
            raise ValueError("simulation timing must satisfy 0 < timestep_s <= duration_s")
        self.steps = duration // self._timestep
        self._rates = {}
        for name, frequency in config.update_rates_hz.items():
            updates_per_tick = Fraction(str(frequency)) * self._timestep
            if not 0 < updates_per_tick <= 1:
                raise ValueError(f"'{name}' must update at a positive rate at most the dynamics rate")
            self._rates[name] = updates_per_tick

    def run(
        self,
        create_aircraft: Callable[[], "Aircraft"],
        components: Mapping[str, Callable[[], Update]] | None = None,
    ) -> Iterator["AircraftState"]:
        """Initialize the aircraft and component factories, then stream flight states.

        Each factory returns a callback that receives the actual simulation time
        of its update. Callbacks run in registration order before the state is yielded.
        """
        registered = tuple(components.items()) if components is not None else ()
        ticks = self.ticks(create_aircraft, tuple(name for name, _ in registered))
        callbacks = {name: create_update() for name, create_update in registered}
        return self._states(ticks, callbacks)

    def ticks(
        self, create_aircraft: Callable[[], "Aircraft"], component_names: tuple[str, ...] = ()
    ) -> Iterator[SimulationTick]:
        """Initialize dynamics and stream one truth snapshot per canonical tick."""
        for name in component_names:
            if name not in self._rates:
                raise ValueError(f"no update rate configured for component '{name}'")
        schedule = tuple((name, self._rates[name]) for name in component_names)
        return self._ticks(create_aircraft(), schedule)

    @staticmethod
    def _states(ticks: Iterator[SimulationTick], callbacks: dict[str, Update]) -> Iterator["AircraftState"]:
        for tick in ticks:
            for name in tick.updates:
                callbacks[name](tick.timestamp_s)
            yield tick.aircraft_state

    def _ticks(
        self, aircraft: "Aircraft", schedule: tuple[tuple[str, Fraction], ...]
    ) -> Iterator[SimulationTick]:
        for index in range(self.steps + 1):
            state = aircraft.step() if index else aircraft.state()
            updates = []
            for name, rate in schedule:
                # A deadline is due when its count increases between consecutive ticks.
                numerator, denominator = rate.numerator, rate.denominator
                phase = index * numerator
                if index == 0 or phase // denominator > (phase - numerator) // denominator:
                    updates.append(name)
            yield SimulationTick(index, float(index * self._timestep), state, tuple(updates))
