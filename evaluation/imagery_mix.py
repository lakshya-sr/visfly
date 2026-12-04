"""Generate geographically held-out mixed-imagery flights and benchmark SIFT."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import logging
import math
from pathlib import Path
import random
from tempfile import mkdtemp
from time import perf_counter

import cv2
import numpy as np

from configuration import load_config
from evaluation.__main__ import POSITION_FIELDS, _load_truth
from evaluation.metrics import PositionEstimate, evaluate_trajectory
from localization.global_position import GlobalPositionConfig, SatelliteLocalizer
from simulation.dataset import replay_camera
from simulation.flight_dataset import run_dataset
from simulation.terrain import Terrain


_ROOT = Path(__file__).resolve().parents[1]
_PROVIDERS = ("esri", "google")
_GRID = 4
_GAP_PX = 16


def make_split(seed: int) -> list[dict]:
    """Assign entire blocks and balance all ordered provider pairs in each split."""
    rng = random.Random(seed)
    cells = list(itertools.product(range(_GRID), repeat=2))
    rng.shuffle(cells)
    cases = []
    for split, blocks in (("train", cells[:8]), ("test", cells[8:])):
        pairs = list(itertools.product(_PROVIDERS, repeat=2)) * 2
        rng.shuffle(pairs)
        for (row, col), (camera, reference) in zip(blocks, pairs):
            cases.append({
                "split": split, "block": [row, col], "camera_provider": camera, "reference_provider": reference,
                "heading_deg": rng.randrange(360), "seed": rng.randrange(2**31),
            })
    return cases


def crop_bounds(row, col, height, width):
    """Return inset raster bounds so adjacent folds share no source pixels."""
    return (row * height // _GRID + _GAP_PX, (row + 1) * height // _GRID - _GAP_PX,
            col * width // _GRID + _GAP_PX, (col + 1) * width // _GRID - _GAP_PX)


def load_maps(root):
    maps = {key: Terrain.load(root / key / "map.png", root / key / "metadata.json") for key in _PROVIDERS}
    geometry_fields = ("height_px", "width_px", "resolution_m_per_px", "pixel_00_ne_m",
                       "terrain_down_m", "geographic_origin", "rotation_clockwise_deg")
    esri, google = (maps[key].metadata for key in _PROVIDERS)
    if any(esri.get(field) != google.get(field) for field in geometry_fields):
        raise ValueError("Esri and Google terrain must use the same local raster geometry")
    if any(maps[key].metadata.get("provider") != key for key in maps):
        raise ValueError("imagery metadata does not identify the requested provider")
    if maps["esri"].geographic_frame is None:
        raise ValueError("mixed imagery flights require a georeferenced terrain")
    if min(esri["width_px"], esri["height_px"]) // _GRID * esri["resolution_m_per_px"] < 500:
        raise ValueError("mixed imagery benchmark needs at least 500 m per block for the camera footprint")
    if np.array_equal(maps["esri"].image, maps["google"].image):
        raise ValueError("the two providers returned identical full-terrain pixels")
    return maps


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_crop(terrain, bounds, output):
    top, bottom, left, right = bounds
    tile = terrain.crop(left, top, right, bottom)
    output.mkdir()
    path, sidecar = output / "map.png", output / "metadata.json"
    if not cv2.imwrite(str(path), tile.image):
        raise OSError(f"could not write {path}")
    write_json(sidecar, tile.metadata)
    return path, sidecar


def score_dataset(dataset, terrain, settings, folder):
    localizer = SatelliteLocalizer(terrain, settings)
    estimates = []
    counts = Counter()
    with (folder / "estimates.csv").open("x", newline="", encoding="utf-8") as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(("timestamp_s", *POSITION_FIELDS, "valid", "runtime_ms", "tick", "status"))
        for observation in replay_camera(dataset):
            start = perf_counter()
            pose = localizer.estimate(observation)
            elapsed_ms = (perf_counter() - start) * 1000
            estimates.append(PositionEstimate(pose.timestamp_s, pose.position_ned_m, pose.valid, elapsed_ms))
            counts[pose.status] += 1
            csv_writer.writerow((pose.timestamp_s, *(pose.position_ned_m or (None,) * 3),
                                 pose.valid, elapsed_ms, pose.tick, pose.status))

    # The scorer reads truth only after the estimator has emitted every observation.
    truth = _load_truth(dataset / "ground_truth.csv", POSITION_FIELDS)
    result = evaluate_trajectory(truth, estimates, expected_times_s=[sample.timestamp_s for sample in estimates])
    errors = [row.position_error_m for row in result.measurements if row.position_error_m is not None]
    stats = {**result.summary, "status_counts": dict(counts), "within_10_m_count": sum(error <= 10 for error in errors)}
    write_json(folder / "metrics.json", stats)
    return stats


def run_mix(terrain_root, profile, settings, output, seed):
    maps = load_maps(terrain_root)
    base = load_config(profile)
    if base.aircraft is None or base.dataset is None:
        raise ValueError("the imagery mix needs an aircraft and camera dataset profile")
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="imagery_mix_", dir=output.resolve()))
    cases = make_split(seed)
    write_json(directory / "manifest.json", {
        "seed": seed, "grid": [_GRID, _GRID], "inset_px": _GAP_PX,
        "scope": "geographically held-out synthetic camera flights, with known georeferenced references per block",
        "localizer": asdict(settings),
        "maps": {key: {"metadata": terrain.metadata, "pixels_sha256": hashlib.sha256(terrain.image).hexdigest()}
                 for key, terrain in maps.items()},
        "cases": cases,
    })
    summary_rows = []
    for case in cases:
        row, col = case["block"]
        name = f"block_{row}_{col}"
        camera_key, reference_key = case["camera_provider"], case["reference_provider"]
        folder = directory / case["split"] / name
        folder.mkdir(parents=True)
        terrain = maps[camera_key]
        top, bottom, left, right = bounds = crop_bounds(row, col, terrain.height_px, terrain.width_px)
        camera_path, camera_metadata = write_crop(terrain, bounds, folder / camera_key)
        if reference_key == camera_key:
            reference_path, reference_metadata = camera_path, camera_metadata
        else:
            reference_path, reference_metadata = write_crop(maps[reference_key], bounds, folder / reference_key)
        north, east, down = terrain.pixel_to_world((left + right - 1) / 2, (top + bottom - 1) / 2)
        latitude, longitude, _ = terrain.geographic_frame.ned_to_geographic(north, east, down)
        aircraft = replace(base.aircraft, latitude_deg=math.degrees(latitude), longitude_deg=math.degrees(longitude),
                           heading_deg=case["heading_deg"])
        dataset_settings = replace(base.dataset, terrain_image=camera_path, terrain_metadata=camera_metadata,
                                   record_frames=True, record_video=False)
        config = replace(base, aircraft=aircraft, random_seed=case["seed"], output_dir=folder, dataset=dataset_settings)
        dataset = run_dataset(config)
        reference = Terrain.load(reference_path, reference_metadata)
        report = score_dataset(dataset, reference, settings, folder)
        result = {**case, "dataset": str(dataset.relative_to(directory)),
                  "reference": str(reference_path.relative_to(directory)),
                  "attempted": report["expected_count"], "valid": report["counts"]["valid"],
                  "within_10_m": report["within_10_m_count"], "rmse_m": report["position_error"]["rmse_m"]}
        summary_rows.append(result)
        logging.info("%s %s %s to %s · %d/%d valid", case["split"], name, camera_key, reference_key,
                     result["valid"], result["attempted"])
    with (directory / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    grouped = []
    for split in ("train", "test"):
        for camera, reference in itertools.product(_PROVIDERS, repeat=2):
            rows = [row for row in summary_rows if (row["split"], row["camera_provider"], row["reference_provider"])
                    == (split, camera, reference)]
            grouped.append({"split": split, "camera_provider": camera, "reference_provider": reference,
                            **{key: sum(row[key] for row in rows) for key in ("attempted", "valid", "within_10_m")}})
    write_json(directory / "summary.json", {"cases": summary_rows, "provider_pairs": grouped})
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain-root", type=Path, default=_ROOT / "outputs/terrain/pune_hd")
    parser.add_argument("--profile", type=Path, default=_ROOT / "config/dataset_imagery_mix.json")
    parser.add_argument("--settings", type=Path, default=_ROOT / "config/satellite_localization.json")
    parser.add_argument("--output-dir", type=Path, default=_ROOT / "outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        directory = run_mix(args.terrain_root, args.profile, GlobalPositionConfig.load(args.settings),
                            args.output_dir, args.seed)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        parser.exit(1, f"Imagery benchmark failed: {exc}\n")
    print(directory / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
