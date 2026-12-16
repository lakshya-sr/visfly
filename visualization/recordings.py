"""Read recorded SITL telemetry and reconstruct camera frames offline."""

import json
import os

import numpy as np

from configuration import CameraEffectsConfig, read_json_object
from simulation.camera import BodyPose, Camera
from simulation.camera_effects import capture_camera_frame
from simulation.terrain import Terrain


def read_track(path, offset=0):
    """Read complete samples and return the byte offset for the next request."""
    try:
        with path.open("rb") as stream:
            if offset > os.fstat(stream.fileno()).st_size:
                raise ValueError("track cursor is past the end of the run")
            stream.seek(offset)
            chunk = stream.read()
    except FileNotFoundError:
        return [], offset
    complete = chunk.rfind(b"\n") + 1
    return [json.loads(line) for line in chunk[:complete].splitlines()], offset + complete


def read_camera_track(directory, offset, *, reconstruct):
    rows, cursor = read_track(directory / "track.jsonl", offset)
    if reconstruct and rows and not (directory / "camera").is_dir():
        config = read_json_object(directory / "config.json", "recorded SITL configuration")
        for sample in rows:
            if sample["flight_s"] is not None:
                sample["camera"] = {"tick": round(sample["t"] / config["timestep_s"]),
                                    "t": sample["t"], "reconstructed": True}
    return rows, cursor


def load_recorded_camera(directory, *, load_terrain=Terrain.load):
    config = read_json_object(directory / "config.json", "recorded SITL configuration")
    settings = config["dataset"]
    terrain = load_terrain(directory / settings["terrain_image"], directory / settings["terrain_metadata"])
    camera = Camera.load(directory / settings["camera_config"])
    rows, _ = read_track(directory / "track.jsonl")
    samples = {round(row["t"] / config["timestep_s"]): row for row in rows if row["flight_s"] is not None}
    return terrain, camera, samples, CameraEffectsConfig(**settings.get("imperfections", {})), config["random_seed"]


def reconstruct_camera_frame(tick, terrain, camera, samples, effects, seed):
    from sitl.camera_preview import encode_preview

    sample = samples.get(tick)
    if sample is None:
        raise FileNotFoundError("no aircraft pose at the requested camera time")
    pose = BodyPose((*sample["ne"], sample["down"]), body_to_world=np.asarray(sample["basis"]).reshape(3, 3))
    if effects.shutter_exposure_s:
        velocity = sample.get("velocity_ned_mps")
        angular = sample.get("angular_velocity_body_rad_s")
        if velocity is None or angular is None:
            raise ValueError("recording lacks the motion data required to reconstruct its shutter exposure")
    else:
        velocity = angular = (0.0, 0.0, 0.0)
    frame = capture_camera_frame(camera, terrain, pose, effects, velocity_ned_mps=velocity,
                                 angular_velocity_body_rad_s=angular, seed=seed, tick=tick, timestamp_s=sample["t"])
    return encode_preview(frame)
