"""Load and validate the simulator's initialization settings."""

import json
import math
import os
import re
from dataclasses import dataclass, field, fields
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class AileronCommand:
    tick: int
    value: float

    def __post_init__(self):
        if type(self.tick) is not int or self.tick < 0:
            raise ValueError("aileron command tick must be a non-negative integer")
        if not -1 <= finite_number("aileron command value", self.value) <= 1:
            raise ValueError("aileron command value must be between -1 and 1")


@dataclass(frozen=True)
class AircraftConfig:
    model: str
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    heading_deg: float
    true_airspeed_mps: float
    aileron_schedule: tuple[AileronCommand, ...] = ()


@dataclass(frozen=True)
class CameraEffectsConfig:
    noise_std_dn: float = 0.0
    brightness_range_dn: float = 0.0
    contrast_range: float = 0.0
    gaussian_sigma_px: float = 0.0
    motion_length_px: int = 0
    motion_angle_deg: float = 0.0
    resolution_scale: float = 1.0
    exposure_variation_ev: float = 0.0
    white_balance_variation: float = 0.0
    lighting_gradient_strength: float = 0.0
    lighting_gradient_angle_deg: float = 0.0
    lighting_period_s: float = 6.0
    shutter_exposure_s: float = 0.0
    shutter_samples: int = 3

    def __post_init__(self):
        for name in ("noise_std_dn", "gaussian_sigma_px", "shutter_exposure_s"):
            value = finite_number(f"imperfections.{name}", getattr(self, name))
            if value < 0:
                raise ValueError(f"'imperfections.{name}' must be non-negative")
        for name, limit in (("brightness_range_dn", 255), ("contrast_range", 1), ("exposure_variation_ev", 8),
                            ("white_balance_variation", 1), ("lighting_gradient_strength", 1)):
            value = finite_number(f"imperfections.{name}", getattr(self, name))
            if not 0 <= value <= limit:
                raise ValueError(f"'imperfections.{name}' must be between 0 and {limit}")
        length = self.motion_length_px
        if type(length) is not int or (length != 0 and (length < 3 or length % 2 == 0)):
            raise ValueError("'imperfections.motion_length_px' must be zero or an odd integer of at least 3")
        if type(self.shutter_samples) is not int or self.shutter_samples not in (3, 5, 7, 9):
            raise ValueError("'imperfections.shutter_samples' must be 3, 5, 7, or 9")
        finite_number("imperfections.motion_angle_deg", self.motion_angle_deg)
        finite_number("imperfections.lighting_gradient_angle_deg", self.lighting_gradient_angle_deg)
        if finite_number("imperfections.lighting_period_s", self.lighting_period_s) <= 0:
            raise ValueError("'imperfections.lighting_period_s' must be positive")
        scale = finite_number("imperfections.resolution_scale", self.resolution_scale)
        if not 0 < scale <= 1:
            raise ValueError("'imperfections.resolution_scale' must be greater than 0 and at most 1")

    @property
    def enabled(self) -> bool:
        """Whether the captured frame needs image-space postprocessing."""
        return bool(self.noise_std_dn or self.brightness_range_dn or self.contrast_range
                    or self.gaussian_sigma_px or self.motion_length_px or self.resolution_scale < 1
                    or self.exposure_variation_ev or self.white_balance_variation or self.lighting_gradient_strength)


@dataclass(frozen=True)
class ImuConfig:
    mount_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_bias_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_bias_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_noise_std_mps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_noise_std_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accel_bias_walk_mps2_per_sqrt_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_bias_walk_rad_s_per_sqrt_s: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        for setting in fields(self):
            name = setting.name
            value = getattr(self, name)
            if not isinstance(value, (tuple, list)) or len(value) != 3:
                raise ValueError(f"'imu.{name}' must be a vector of three values")
            vector = tuple(finite_number(f"imu.{name}[{i}]", entry) for i, entry in enumerate(value))
            if ("_std_" in name or "_walk_" in name) and any(entry < 0 for entry in vector):
                raise ValueError(f"'imu.{name}' must have non-negative values")
            object.__setattr__(self, name, vector)


@dataclass(frozen=True)
class DatasetConfig:
    terrain_image: Path
    terrain_metadata: Path
    camera_config: Path
    record_frames: bool
    record_video: bool
    imperfections: CameraEffectsConfig = field(default_factory=CameraEffectsConfig)
    imu: ImuConfig | None = None


@dataclass(frozen=True)
class SimulationConfig:
    duration_s: float
    timestep_s: float
    random_seed: int
    output_dir: Path
    aircraft: AircraftConfig | None = None
    update_rates_hz: dict[str, float] = field(default_factory=dict)
    dataset: DatasetConfig | None = None


def finite_number(key: str, value: object, description: str = "a finite number") -> float:
    message = f"'{key}' must be {description}"
    if type(value) not in (int, float):
        raise ValueError(message)

    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(number):
        raise ValueError(message)
    return number


def _positive_seconds(key: str, value: object) -> float:
    description = "a finite positive number of seconds"
    seconds = finite_number(key, value, description)
    if seconds <= 0:
        raise ValueError(f"'{key}' must be {description}")
    return seconds


def _aircraft_config(values: object) -> AircraftConfig:
    if not isinstance(values, dict):
        raise ValueError("'aircraft' must be a JSON object")
    fields = {"model", "latitude_deg", "longitude_deg", "altitude_m", "heading_deg", "true_airspeed_mps"}
    missing = fields - values.keys()
    if missing:
        raise ValueError(f"missing required aircraft settings: {', '.join(sorted(missing))}")
    unknown = values.keys() - fields - {"aileron_schedule"}
    if unknown:
        raise ValueError(f"unknown aircraft settings: {', '.join(sorted(unknown))}")

    model = values["model"]
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model):
        raise ValueError("'aircraft.model' must be a bundled JSBSim model name")

    latitude = finite_number("aircraft.latitude_deg", values["latitude_deg"])
    longitude = finite_number("aircraft.longitude_deg", values["longitude_deg"])
    altitude = finite_number("aircraft.altitude_m", values["altitude_m"])
    heading = finite_number("aircraft.heading_deg", values["heading_deg"])
    airspeed = finite_number("aircraft.true_airspeed_mps", values["true_airspeed_mps"])
    if not -90 < latitude < 90:
        raise ValueError("'aircraft.latitude_deg' must lie strictly between -90 and 90 degrees")
    if not -180 <= longitude <= 180:
        raise ValueError("'aircraft.longitude_deg' must be between -180 and 180 degrees")
    if altitude <= 0:
        raise ValueError("'aircraft.altitude_m' must be positive for airborne initialization")
    if not 0 <= heading < 360:
        raise ValueError("'aircraft.heading_deg' must be at least 0 and less than 360 degrees")
    if airspeed <= 0:
        raise ValueError("'aircraft.true_airspeed_mps' must be positive")

    schedule = values.get("aileron_schedule", [])
    if not isinstance(schedule, list) or any(not isinstance(command, dict) or command.keys() != {"tick", "value"}
                                              for command in schedule):
        raise ValueError("'aircraft.aileron_schedule' must contain objects with tick and value")
    commands = tuple(AileronCommand(**command) for command in schedule)
    if any(first.tick >= second.tick for first, second in zip(commands, commands[1:])):
        raise ValueError("aileron command ticks must be strictly increasing")
    return AircraftConfig(model, latitude, longitude, altitude, heading, airspeed, commands)


def _update_rates(values: object, timestep_s: float) -> dict[str, float]:
    if not isinstance(values, dict):
        raise ValueError("'update_rates_hz' must be a JSON object")
    timestep = Fraction(str(timestep_s))
    rates = {}
    for name, value in values.items():
        if not name.strip():
            raise ValueError("'update_rates_hz' component names must be non-blank")
        key = f"update_rates_hz.{name}"
        rate = finite_number(key, value)
        if rate <= 0 or Fraction(str(rate)) * timestep > 1:
            raise ValueError(f"'{key}' must be positive and at most the dynamics frequency (1 / timestep_s)")
        rates[name] = rate
    return rates


def read_json_object(path: Path, description: str) -> dict:
    """Read a UTF-8 JSON file whose root must be an object."""
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"{description} must be UTF-8 text") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(values, dict):
        raise ValueError(f"{description} must be a JSON object")
    return values


def _dataset_config(values: object, directory: Path) -> DatasetConfig:
    if not isinstance(values, dict):
        raise ValueError("'dataset' must be a JSON object")
    inputs = ("terrain_image", "terrain_metadata", "camera_config")
    if missing := set(inputs) - values.keys():
        raise ValueError(f"missing dataset settings: {', '.join(sorted(missing))}")
    if unknown := values.keys() - set(inputs) - {"record_frames", "record_video", "imperfections", "imu"}:
        raise ValueError(f"unknown dataset settings: {', '.join(sorted(unknown))}")
    paths = []
    for key in inputs:
        value = values[key]
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError(f"'dataset.{key}' must be a non-blank path without null characters")
        try:
            os.fsencode(value)
        except UnicodeEncodeError as exc:
            raise ValueError(f"'dataset.{key}' contains characters unsupported by the filesystem") from exc
        paths.append(directory / value)
    frames = values.get("record_frames", True)
    video = values.get("record_video", False)
    if type(frames) is not bool or type(video) is not bool:
        raise ValueError("'dataset.record_frames' and 'dataset.record_video' must be boolean")
    effects = values.get("imperfections", {})
    if not isinstance(effects, dict):
        raise ValueError("'dataset.imperfections' must be a JSON object")
    if unknown := effects.keys() - {setting.name for setting in fields(CameraEffectsConfig)}:
        raise ValueError(f"unknown camera imperfection settings: {', '.join(sorted(unknown))}")
    imu_settings = values.get("imu")
    imu = None
    if imu_settings is not None:
        if not isinstance(imu_settings, dict):
            raise ValueError("'dataset.imu' must be a JSON object or null")
        if unknown := imu_settings.keys() - {setting.name for setting in fields(ImuConfig)}:
            raise ValueError(f"unknown IMU settings: {', '.join(sorted(unknown))}")
        imu = ImuConfig(**imu_settings)
    return DatasetConfig(*paths, frames, video, CameraEffectsConfig(**effects), imu)


def load_config(path: Path, *, output_base: Path | None = None) -> SimulationConfig:
    """Read JSON settings, resolving relative output paths against the supplied base or working directory."""
    values = read_json_object(path, "configuration")

    required = {"duration_s", "timestep_s", "random_seed", "output_dir"}
    missing = required - values.keys()
    if missing:
        raise ValueError(f"missing required settings: {', '.join(sorted(missing))}")
    unknown = values.keys() - required - {"aircraft", "update_rates_hz", "dataset"}
    if unknown:
        raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")

    duration_s = _positive_seconds("duration_s", values["duration_s"])
    timestep_s = _positive_seconds("timestep_s", values["timestep_s"])
    if timestep_s > duration_s:
        raise ValueError("'timestep_s' must be less than or equal to 'duration_s'")

    seed = values["random_seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("'random_seed' must be a non-negative integer")

    output = values["output_dir"]
    if not isinstance(output, str) or not output.strip() or "\0" in output:
        raise ValueError("'output_dir' must be a non-blank path without null characters")
    try:
        os.fsencode(output)
    except UnicodeEncodeError as exc:
        raise ValueError("'output_dir' contains characters unsupported by the filesystem") from exc

    aircraft = _aircraft_config(values["aircraft"]) if "aircraft" in values else None
    if aircraft is not None and aircraft.aileron_schedule:
        steps = Fraction(str(duration_s)) // Fraction(str(timestep_s))
        if aircraft.aileron_schedule[-1].tick >= steps:
            raise ValueError("aileron command ticks must precede the final dynamics tick")
    rates = _update_rates(values.get("update_rates_hz", {}), timestep_s)
    dataset = _dataset_config(values["dataset"], path.absolute().parent) if "dataset" in values else None
    if dataset is not None and (aircraft is None or "camera" not in rates):
        raise ValueError("'dataset' requires 'aircraft' and 'update_rates_hz.camera'")
    if dataset is not None and dataset.imu is not None and "imu" not in rates:
        raise ValueError("'dataset.imu' requires 'update_rates_hz.imu'")
    base = output_base if output_base is not None else Path.cwd()
    return SimulationConfig(duration_s, timestep_s, seed, base / output, aircraft, rates, dataset)
