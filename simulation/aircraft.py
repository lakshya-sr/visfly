"""JSBSim aircraft dynamics and conversion to SI flight states."""

import math
from dataclasses import dataclass
from pathlib import Path

import jsbsim

from configuration import AircraftConfig
from simulation.coordinates import LocalNEDFrame, Vector3, dot, ned_axes
from simulation.rascal_trim import trim_rascal


_METRES_PER_FOOT = 0.3048
_FULL_TRIM = 1  # JSBSim tFull
RASCAL_MODEL = "Rascal"
_RASCAL_ASSETS = Path(__file__).resolve().parents[1] / "assets/jsbsim/rascal110"
AIRCRAFT_FIELDS = (
    "timestamp_s", "latitude_rad", "longitude_rad", "altitude_m",
    "north_m", "east_m", "down_m", "v_north_mps", "v_east_mps", "v_down_mps",
    "roll_rad", "pitch_rad", "yaw_rad", "p_rad_s", "q_rad_s", "r_rad_s",
)


@dataclass(frozen=True)
class AircraftState:
    timestamp_s: float
    latitude_rad: float
    longitude_rad: float
    altitude_m: float
    position_ned_m: Vector3
    velocity_ned_mps: Vector3
    attitude_rpy_rad: Vector3
    angular_velocity_body_rad_s: Vector3


def aircraft_row(state: AircraftState, timestamp_s: float) -> tuple[float, ...]:
    """Serialize aircraft state fields in CSV order, using the caller's clock."""
    return (
        timestamp_s, state.latitude_rad, state.longitude_rad, state.altitude_m,
        *state.position_ned_m, *state.velocity_ned_mps, *state.attitude_rpy_rad,
        *state.angular_velocity_body_rad_s,
    )


def read_ideal_imu(fdm: jsbsim.FGFDMExec) -> tuple[Vector3, Vector3]:
    """Read body-frame specific force at the CG and inertial angular velocity in SI units."""
    mass_slugs = fdm["inertia/mass-slugs"]
    if not math.isfinite(mass_slugs) or mass_slugs <= 0:
        raise RuntimeError("JSBSim returned invalid mass for the IMU")
    # JSBSim's total body-force channels exclude gravity and include ground friction.
    specific_force = tuple(fdm[f"forces/fb{axis}-total-lbs"] / mass_slugs * _METRES_PER_FOOT for axis in "xyz")
    angular_rate = tuple(fdm[f"velocities/{axis}i-rad_sec"] for axis in "pqr")
    if not all(map(math.isfinite, (*specific_force, *angular_rate))):
        raise RuntimeError("JSBSim returned non-finite ideal IMU inputs")
    return specific_force, angular_rate


class Aircraft:
    """Advance one bundled JSBSim aircraft from trimmed airborne conditions."""

    def __init__(
        self, config: AircraftConfig, timestep_s: float, random_seed: int, *, world_frame: LocalNEDFrame | None = None
    ):
        if not math.isfinite(timestep_s) or timestep_s <= 0:
            raise ValueError("'timestep_s' must be a finite positive number of seconds")

        fdm = jsbsim.FGFDMExec(None)
        fdm.set_debug_level(0)
        fdm.disable_input()
        fdm.disable_output()
        fdm["simulation/randomseed"] = random_seed % (2**31)
        if config.model == RASCAL_MODEL:
            fdm.set_aircraft_path(str(_RASCAL_ASSETS / "aircraft"))
            fdm.set_engine_path(str(_RASCAL_ASSETS / "engine"))
        try:
            if not fdm.load_model(config.model):
                raise RuntimeError(f"JSBSim could not load aircraft model '{config.model}'")
        except jsbsim.BaseError as exc:
            raise RuntimeError(f"JSBSim could not load aircraft model '{config.model}': {exc}") from exc

        fdm.set_dt(timestep_s)
        fdm["ic/lat-geod-deg"] = config.latitude_deg
        fdm["ic/long-gc-deg"] = config.longitude_deg
        fdm["ic/h-sl-ft"] = config.altitude_m / _METRES_PER_FOOT
        fdm["ic/psi-true-deg"] = config.heading_deg
        fdm["ic/vt-fps"] = config.true_airspeed_mps / _METRES_PER_FOOT
        try:
            if config.model == RASCAL_MODEL:
                trim_rascal(fdm, timestep_s)
            else:
                fdm["propulsion/set-running"] = -1  # Start all engines.
                if not fdm.run_ic():
                    raise RuntimeError(f"JSBSim could not initialize '{config.model}'")
                fdm.do_trim(_FULL_TRIM)
        except jsbsim.TrimFailureError as exc:
            raise RuntimeError(f"JSBSim could not trim '{config.model}' at the initial conditions") from exc
        except jsbsim.BaseError as exc:
            raise RuntimeError(f"JSBSim could not initialize '{config.model}': {exc}") from exc

        self._fdm = fdm
        self._trimmed_elevator = fdm["fcs/elevator-cmd-norm"]
        self._trimmed_aileron = fdm["fcs/aileron-cmd-norm"]
        self._aileron_commands = {command.tick: command.value for command in config.aileron_schedule}
        self._tick = 0
        if world_frame is None:
            self._origin_ecef_m = self._ecef_position_m()
            self._origin_axes = ned_axes(fdm["position/lat-geod-rad"], fdm["position/long-gc-rad"])
        else:
            self._origin_ecef_m = world_frame.origin_ecef_m
            self._origin_axes = world_frame.axes_ecef

    def _ecef_position_m(self) -> Vector3:
        return tuple(self._fdm[f"position/ecef-{axis}-ft"] * _METRES_PER_FOOT for axis in "xyz")

    def true_airspeed_mps(self) -> float:
        return self._fdm["velocities/vt-fps"] * _METRES_PER_FOOT

    def calibrated_airspeed_mps(self) -> float:
        return self._fdm["velocities/vc-fps"] * _METRES_PER_FOOT

    def imu_inputs(self) -> tuple[Vector3, Vector3]:
        return read_ideal_imu(self._fdm)

    def state(self) -> AircraftState:
        """Read the current state without advancing time."""
        fdm = self._fdm
        timestamp = fdm.get_sim_time()
        latitude = fdm["position/lat-geod-rad"]
        longitude = fdm["position/long-gc-rad"]
        altitude = fdm["position/h-sl-ft"] * _METRES_PER_FOOT
        position = self._ecef_position_m()
        velocity = tuple(
            fdm[f"velocities/v-{axis}-fps"] * _METRES_PER_FOOT for axis in ("north", "east", "down")
        )
        attitude = tuple(fdm[f"attitude/{angle}-rad"] for angle in ("phi", "theta", "psi"))
        angular_velocity = tuple(fdm[f"velocities/{axis}-rad_sec"] for axis in "pqr")
        components = (timestamp, latitude, longitude, altitude, *position, *velocity,
                      *attitude, *angular_velocity)
        if not all(map(math.isfinite, components)):
            raise RuntimeError(f"JSBSim returned a non-finite flight state at t={timestamp} s")

        displacement = tuple(point - origin for point, origin in zip(position, self._origin_ecef_m))
        local_axes = ned_axes(latitude, longitude)
        ecef_velocity = tuple(dot(column, velocity) for column in zip(*local_axes))
        return AircraftState(
            timestamp,
            latitude,
            longitude,
            altitude,
            tuple(dot(axis, displacement) for axis in self._origin_axes),
            tuple(dot(axis, ecef_velocity) for axis in self._origin_axes),
            attitude,
            angular_velocity,
        )

    def step(self) -> AircraftState:
        """Advance JSBSim by one configured timestep and read the resulting state."""
        previous_time = self._fdm.get_sim_time()
        if self._tick in self._aileron_commands:
            self.set_controls(aileron=self._aileron_commands[self._tick])
        try:
            if not self._fdm.run():
                raise RuntimeError(f"JSBSim stopped at t={previous_time} s")
        except jsbsim.BaseError as exc:
            raise RuntimeError(f"JSBSim step failed at t={previous_time} s: {exc}") from exc
        if self._fdm.get_sim_time() <= previous_time:
            raise RuntimeError(f"JSBSim did not advance from t={previous_time} s")
        self._tick += 1
        return self.state()

    def set_controls(
        self,
        *,
        aileron: float | None = None,
        elevator: float | None = None,
        rudder: float | None = None,
        throttle: float | None = None,
    ) -> None:
        """Set normalized commands, retaining the current value of omitted controls."""
        surfaces = {"aileron": aileron, "elevator": elevator, "rudder": rudder}
        for name, value in surfaces.items():
            if value is not None and (isinstance(value, bool) or not -1 <= value <= 1):
                raise ValueError(f"'{name}' must be between -1 and 1")
        if throttle is not None and (isinstance(throttle, bool) or not 0 <= throttle <= 1):
            raise ValueError("'throttle' must be between 0 and 1")

        for name, value in surfaces.items():
            if value is not None:
                self._fdm[f"fcs/{name}-cmd-norm"] = value
        if throttle is not None:
            for engine in range(self._fdm.get_propulsion().get_num_engines()):
                self._fdm[f"fcs/throttle-cmd-norm[{engine}]"] = throttle

    def set_trim_offsets(self, aileron: float, elevator: float) -> None:
        """Apply normalized aileron and elevator offsets from the initial trim."""
        if not all(math.isfinite(value) and -1 <= value <= 1 for value in (aileron, elevator)):
            raise ValueError("trim offsets must be finite and between -1 and 1")
        self.set_controls(
            aileron=max(-1.0, min(1.0, self._trimmed_aileron + aileron)),
            elevator=max(-1.0, min(1.0, self._trimmed_elevator + elevator)),
        )
