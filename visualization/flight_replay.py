"""Export a self-contained 3D replay from a recorded flight dataset."""

import argparse
import base64
import csv
import hashlib
import json
import logging
import math
import re
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from configuration import finite_number, read_json_object
from simulation.dataset import read_dataset_manifest
from simulation.terrain import Terrain
from visualization.telemetry import ned_to_enu, pose_sample


_ASSETS = Path(__file__).parent
_MAX_EMBEDDED_TEXTURE_PX = 4096
_POSITION = ("north_m", "east_m", "down_m")
_ROTATION = tuple(f"body_to_world_{row}{column}" for row in range(3) for column in range(3))


def _rows(path: Path, required: tuple[str, ...]) -> Iterator[tuple[float, dict]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or ()
        if len(fields) != len(set(fields)) or not {"timestamp_s", *required}.issubset(fields):
            raise ValueError(f"{path.name} has missing or duplicate replay columns")
        last = -math.inf
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name} line {reader.line_num} does not match its header")
            timestamp = finite_number("timestamp_s", float(row["timestamp_s"]))
            if timestamp < 0 or timestamp <= last:
                raise ValueError(f"{path.name} timestamps must be nonnegative and strictly increasing")
            yield timestamp, row
            last = timestamp


def _numbers(row: dict, fields: tuple[str, ...]) -> tuple[float, ...]:
    return tuple(finite_number(field, float(row[field])) for field in fields)


def _flight(dataset: Path, count: int) -> list:
    samples = []
    for timestamp, row in _rows(dataset / "ground_truth.csv", (*_POSITION, *_ROTATION)):
        # Store the three body-axis columns in ENU. The mesh uses forward/right/down.
        matrix = np.array(_numbers(row, _ROTATION)).reshape(3, 3)
        if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6, rtol=0.0) or np.linalg.det(matrix) <= 0:
            raise ValueError(f"invalid aircraft rotation at {timestamp:g} s")
        samples.append(pose_sample(timestamp, _numbers(row, _POSITION), matrix))
    if not samples or len(samples) != count:
        raise ValueError("ground-truth sample count does not match the dataset manifest")
    return samples


def _route(dataset: Path, start: float, end: float, ground_down: float) -> dict | None:
    path = dataset / "navigation.csv"
    summary = dataset / "navigation_summary.json"
    if not path.exists() and not summary.exists():
        return None
    settings = read_json_object(summary, "navigation summary")["navigation"]
    waypoints = []
    for point in settings["waypoints_ne_m"]:
        north, east = point
        waypoints.append(ned_to_enu(finite_number("waypoint north", north),
                                    finite_number("waypoint east", east), ground_down))
    radius = finite_number("capture radius", settings["capture_radius_m"])
    if not waypoints or radius <= 0:
        raise ValueError("navigation summary requires waypoints and a positive capture radius")
    samples = []
    fields = (*_POSITION, "vision_status", "next_waypoint", "fix_age_s")
    for timestamp, row in _rows(path, fields):
        if not start <= timestamp <= end:
            raise ValueError("navigation timestamp is outside the recorded flight")
        position = ned_to_enu(*_numbers(row, _POSITION)) if any(row[key] for key in _POSITION) else None
        age = _numbers(row, ("fix_age_s",))[0] if row["fix_age_s"] else None
        waypoint = int(row["next_waypoint"])
        if not 0 <= waypoint <= len(waypoints) or (age is not None and age < 0):
            raise ValueError(f"invalid navigation state at {timestamp:g} s")
        samples.append((timestamp, position, row["vision_status"], waypoint, age))
    return {"waypoints": waypoints, "radius": radius, "samples": samples}


def _terrain_corners(terrain: Terrain) -> list[tuple[float, float, float]]:
    # Raster coverage runs from the outer edges of the first and last pixels.
    # Use the inside limit for Terrain's half-open right and bottom edges.
    right = math.nextafter(terrain.width_px - 0.5, -math.inf)
    bottom = math.nextafter(terrain.height_px - 0.5, -math.inf)
    return [ned_to_enu(*terrain.pixel_to_world(col, row))
            for col, row in ((-0.5, -0.5), (right, -0.5), (right, bottom), (-0.5, bottom))]


def export_replay(dataset: Path, output: Path, *, terrain_image: Path | None = None,
                  terrain_metadata: Path | None = None, terrain: Terrain | None = None) -> Path:
    dataset = dataset.resolve()
    manifest = read_dataset_manifest(dataset)
    config = read_json_object(dataset / "config.json", "recorded configuration")
    if terrain is None:
        if terrain_image is None or terrain_metadata is None:
            saved = config["dataset"]
            terrain_image = terrain_image or dataset / saved["terrain_image"]
            terrain_metadata = terrain_metadata or dataset / saved["terrain_metadata"]
        terrain = Terrain.load(terrain_image, terrain_metadata)
    recorded = manifest["terrain"]
    if (terrain.metadata != recorded["metadata"]
            or hashlib.sha256(terrain.image).hexdigest() != recorded["image_pixels_sha256"]):
        raise ValueError("terrain pixels or metadata do not match this recording")
    flight = _flight(dataset, manifest["ground_truth_count"])
    route = _route(dataset, flight[0][0], flight[-1][0], terrain.terrain_down_m)
    payload = {
        "run": dataset.name,
        "aircraft_model": (config.get("aircraft") or {}).get("model"),
        "terrain": _terrain_corners(terrain),
        "attribution": terrain.metadata.get("attribution", ""),
        "flight": flight,
        "route": route,
    }
    return write_viewer(terrain, payload, output)


def _viewer_sources() -> dict[str, str]:
    return {
        "TEMPLATE": (_ASSETS / "replay.html").read_text(encoding="utf-8"),
        "RENDERER": (_ASSETS / "replay.js").read_text(encoding="utf-8"),
        "SOFTWARE_RENDERER": (_ASSETS / "replay_software.js").read_text(encoding="utf-8"),
        "LIVE_FEED": (_ASSETS / "live_feed.js").read_text(encoding="utf-8"),
    }


def _viewer_revision(sources: dict[str, str]) -> str:
    return hashlib.sha256("\0".join(sources.values()).encode("utf-8")).hexdigest()


def replay_is_current(path: Path) -> bool:
    revision = _viewer_revision(_viewer_sources())
    marker = f'<meta name="visfly-replay-revision" content="{revision}">'.encode("ascii")
    try:
        with path.open("rb") as stream:
            return marker in stream.read(1024)
    except FileNotFoundError:
        return False


def write_viewer(terrain: Terrain, payload: dict, output: Path) -> Path:
    # A portable replay contains only data and this repository's renderer.
    image = terrain.image
    extension, mime, parameters = ".png", "image/png", []
    longest_side = max(image.shape[:2])
    if longest_side > _MAX_EMBEDDED_TEXTURE_PX:
        # A full 8000² texture can exhaust software WebGL and large data URLs.
        scale = _MAX_EMBEDDED_TEXTURE_PX / longest_side
        size = tuple(max(1, round(dimension * scale)) for dimension in image.shape[1::-1])
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        extension, mime = ".jpg", "image/jpeg"
        parameters = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                      cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, texture = cv2.imencode(extension, image, parameters)
    if not ok:
        raise ValueError("could not encode embedded terrain image")
    encoded = f"data:{mime};base64," + base64.b64encode(texture).decode("ascii")
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    sources = _viewer_sources()
    substitutions = {**sources, "REPLAY_DATA": data, "TERRAIN_SOURCE": encoded,
                     "REPLAY_REVISION": _viewer_revision(sources)}
    if not payload.get("live"):
        substitutions["LIVE_FEED"] = ""
    document = re.sub(r"/\*(REPLAY_DATA|TERRAIN_SOURCE|RENDERER|SOFTWARE_RENDERER|LIVE_FEED|REPLAY_REVISION)\*/",
                      lambda marker: substitutions[marker[1]], sources["TEMPLATE"])
    with output.open("x", encoding="utf-8") as stream:
        stream.write(document)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="new HTML file; defaults to flight_replay.html in the recording")
    parser.add_argument("--terrain-image", type=Path, help="path override for a copied recording")
    parser.add_argument("--terrain-metadata", type=Path, help="path override for a copied recording")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        output = export_replay(args.dataset, args.output or args.dataset / "flight_replay.html",
                               terrain_image=args.terrain_image, terrain_metadata=args.terrain_metadata)
    except (OSError, ValueError, TypeError, KeyError, csv.Error, cv2.error) as exc:
        logging.error("3D replay export failed: %s", exc)
        return 1
    logging.info("3D replay exported to %s", output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
