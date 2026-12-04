"""Calibrated map-relative positioning from individual camera frames."""

import math
from collections import OrderedDict
from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np

from configuration import finite_number, read_json_object
from simulation.coordinates import Vector3
from simulation.dataset import CameraObservation, camera_feature_inputs
from simulation.terrain import Terrain


@dataclass(frozen=True)
class GlobalPositionConfig:
    max_features: int = 2500
    ratio_threshold: float = 0.75
    min_inliers: int = 12
    min_inlier_fraction: float = 0.35
    min_image_support: float = 0.035
    ransac_threshold_px: float = 2.5
    max_reprojection_rmse_px: float = 2.0
    random_seed: int = 42

    def __post_init__(self) -> None:
        if (type(self.min_inliers) is not int or type(self.max_features) is not int
                or not 4 < self.min_inliers <= self.max_features):
            raise ValueError("feature counts must satisfy 5 <= min_inliers <= max_features")
        for field in ("ratio_threshold", "min_inlier_fraction", "min_image_support"):
            if not 0 < finite_number(field, getattr(self, field)) < 1:
                raise ValueError(f"'{field}' must lie in (0, 1)")
        for field in ("ransac_threshold_px", "max_reprojection_rmse_px"):
            if finite_number(field, getattr(self, field)) <= 0:
                raise ValueError(f"'{field}' must be positive")
        if type(self.random_seed) is not int or not 0 <= self.random_seed < 2**31:
            raise ValueError("'random_seed' must be an integer in [0, 2**31)")

    @classmethod
    def load(cls, path: Path) -> "GlobalPositionConfig":
        values = read_json_object(path, "satellite localization configuration")
        if unknown := values.keys() - {field.name for field in fields(cls)}:
            raise ValueError(f"unknown satellite localization settings: {', '.join(sorted(unknown))}")
        return cls(**values)


@dataclass(frozen=True)
class GlobalPositionEstimate:
    tick: int
    timestamp_s: float
    status: str
    position_ned_m: Vector3 | None
    camera_to_ned: np.ndarray | None
    diagnostics: dict

    @property
    def valid(self) -> bool:
        return self.position_ned_m is not None


def _ratio_matches(neighbors, threshold: float):
    return {pair[0].queryIdx: pair[0] for pair in neighbors
            if len(pair) == 2 and pair[0].distance < threshold * pair[1].distance}


def _reciprocal_sift_pairs(frame: np.ndarray, reference: np.ndarray, threshold: float) -> np.ndarray:
    """Compute exact L2 ratio tests in both directions from one distance matrix."""
    distances = cv2.gemm(frame, reference, -2, None, 0, flags=cv2.GEMM_2_T)
    distances += np.einsum("ij,ij->i", frame, frame)[:, None]
    distances += np.einsum("ij,ij->i", reference, reference)

    def best_two(matrix):
        rows = np.arange(len(matrix))
        best = matrix.argmin(axis=1)
        nearest = matrix[rows, best]
        matrix[rows, best] = np.inf
        passes = nearest < threshold ** 2 * matrix.min(axis=1)
        matrix[rows, best] = nearest
        return best, passes

    forward, forward_good = best_two(distances)
    reverse, reverse_good = best_two(distances.T.copy())
    rows = np.flatnonzero(forward_good & reverse_good[forward] & (reverse[forward] == np.arange(len(frame))))
    return np.column_stack((rows, forward[rows]))


class SatelliteLocalizer:
    """Match SIFT descriptors against a fixed reference and recover planar camera pose."""

    def __init__(self, terrain: Terrain, config: GlobalPositionConfig, *, vectorized_matching: bool = False):
        self.terrain = terrain
        self.config = config
        self.detector = cv2.SIFT_create(nfeatures=config.max_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.vectorized_matching = vectorized_matching
        image = terrain.image
        self.reference_gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.reference_points, self.descriptors = self.detector.detectAndCompute(self.reference_gray, None)
        self.reference_xy = np.asarray([point.pt for point in self.reference_points], np.float32).reshape(-1, 2)

    def estimate(
        self, observation: CameraObservation, *, match_image_path: Path | None = None,
        reference_indices: np.ndarray | None = None,
    ) -> GlobalPositionEstimate:
        gray, valid_mask, intrinsics = camera_feature_inputs(observation)
        reference_count = len(self.reference_points) if reference_indices is None else len(reference_indices)
        diagnostics = {"reference_features": reference_count}

        def rejected(status: str) -> GlobalPositionEstimate:
            return GlobalPositionEstimate(observation.tick, observation.timestamp_s, status, None, None, diagnostics)

        if not valid_mask.any():
            return rejected("no_valid_pixels")
        if reference_count < self.config.min_inliers:
            return rejected("insufficient_reference_features")
        keypoints, descriptors = self.detector.detectAndCompute(gray, valid_mask.astype(np.uint8))
        diagnostics["frame_features"] = len(keypoints)
        if len(keypoints) < self.config.min_inliers:
            return rejected("insufficient_frame_features")

        reference = self.descriptors if reference_indices is None else self.descriptors[reference_indices]
        if self.vectorized_matching:
            pairs = _reciprocal_sift_pairs(descriptors, reference, self.config.ratio_threshold)
        else:
            forward = _ratio_matches(self.matcher.knnMatch(descriptors, reference, k=2), self.config.ratio_threshold)
            reverse = _ratio_matches(self.matcher.knnMatch(reference, descriptors, k=2), self.config.ratio_threshold)
            pairs = np.array([(match.queryIdx, match.trainIdx) for match in forward.values()
                              if match.trainIdx in reverse and reverse[match.trainIdx].trainIdx == match.queryIdx],
                             dtype=np.intp).reshape(-1, 2)
        diagnostics["matches"] = len(pairs)
        if len(pairs) < self.config.min_inliers:
            return rejected("insufficient_matches")
        if reference_indices is not None:
            pairs[:, 1] = reference_indices[pairs[:, 1]]
        image_points = np.float32([keypoints[query].pt for query in pairs[:, 0]])
        map_points = self.reference_xy[pairs[:, 1]]

        cv2.setRNGSeed(self.config.random_seed)
        homography, inliers = cv2.findHomography(map_points, image_points, cv2.RANSAC, self.config.ransac_threshold_px)
        if homography is None or inliers is None or not np.isfinite(homography).all():
            return rejected("homography_failed")
        selected = inliers.ravel().astype(bool)
        count = int(selected.sum())
        fraction = count / len(pairs)
        diagnostics.update(inliers=count, inlier_fraction=fraction)
        if count < self.config.min_inliers or fraction < self.config.min_inlier_fraction:
            return rejected("insufficient_inliers")
        image_points = image_points[selected]
        support = cv2.contourArea(cv2.convexHull(image_points)) / gray.size
        diagnostics["image_support_fraction"] = support
        if support < self.config.min_image_support:
            return rejected("poor_spatial_support")

        world_points = np.array([self.terrain.pixel_to_world(*point) for point in map_points[selected]], dtype=np.float64)
        origin = world_points.mean(axis=0)
        object_points = world_points - origin
        # OpenCV's pose solver assumes zero skew. Normalize with the full calibration.
        homogeneous = np.column_stack((image_points, np.ones(count)))
        normalized = np.linalg.solve(intrinsics, homogeneous.T).T[:, :2].copy()
        try:
            ok, rotation, translation = cv2.solvePnP(
                object_points, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            return rejected("pose_failed")
        if not ok or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            return rejected("pose_failed")
        ned_to_camera = cv2.Rodrigues(rotation)[0]
        center = origin - ned_to_camera.T @ translation.ravel()
        camera_points = object_points @ ned_to_camera.T + translation.ravel()
        if (not np.isfinite(center).all() or center[2] >= self.terrain.terrain_down_m
                or np.any(camera_points[:, 2] <= 0)):
            return rejected("invalid_pose_geometry")

        projected = camera_points @ intrinsics.T
        residual = projected[:, :2] / projected[:, 2:] - image_points
        rmse = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        if not np.isfinite(rmse):
            return rejected("pose_failed")
        diagnostics["reprojection_rmse_px"] = rmse
        if rmse > self.config.max_reprojection_rmse_px:
            return rejected("high_reprojection_error")

        if match_image_path is not None:
            verified = [cv2.DMatch(int(query), int(reference), 0.0)
                        for (query, reference), keep in zip(pairs, selected) if keep]
            preview = cv2.drawMatches(gray, keypoints, self.reference_gray, self.reference_points,
                                      verified, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            if not cv2.imwrite(str(match_image_path), preview):
                raise OSError(f"could not write match image: {match_image_path}")
        return GlobalPositionEstimate(observation.tick, observation.timestamp_s, "valid",
                                      tuple(map(float, center)), ned_to_camera.T, diagnostics)


class RegionalSatelliteLocalizer:
    """Limit the SIFT reference to a region around a sensor-derived position prior."""

    def __init__(self, terrain: Terrain, config: GlobalPositionConfig, *,
                 search_span_m: float = 1000, match_radius_m: float | None = None,
                 vectorized_matching: bool = False):
        self.terrain = terrain
        self.config = config
        self.span_px = max(2, math.ceil(search_span_m / terrain.resolution_m_per_px))
        self.match_radius_px = None if match_radius_m is None else match_radius_m / terrain.resolution_m_per_px
        self.vectorized_matching = vectorized_matching
        self.references = OrderedDict()

    def _window(self, north: float, east: float) -> tuple[int, int, int, int]:
        col, row = self.terrain.raster_coordinates(north, east)
        step = self.span_px // 2

        def crop_axis(pixel, length):
            span = min(self.span_px, length)
            start = min(max(0, round((pixel - span / 2) / step) * step), length - span)
            return start, start + span

        left, right = crop_axis(col, self.terrain.width_px)
        top, bottom = crop_axis(row, self.terrain.height_px)
        return left, top, right, bottom

    def _reference(self, window):
        if window not in self.references:
            self.references[window] = SatelliteLocalizer(self.terrain.crop(*window), self.config,
                                                         vectorized_matching=self.vectorized_matching)
            if len(self.references) > 4:
                self.references.popitem(last=False)
        self.references.move_to_end(window)
        return self.references[window]

    def prepare(self, planned_points) -> None:
        """Index up to four regions along the planned route before real-time flight."""
        windows = dict.fromkeys(self._window(*point) for point in planned_points)
        for window in list(windows)[:4]:
            self._reference(window)

    def estimate(self, observation: CameraObservation, prior_ne: tuple[float, float]) -> GlobalPositionEstimate:
        reference = self._reference(self._window(*prior_ne))
        indices = None
        if self.match_radius_px is not None:
            offset = reference.reference_xy - reference.terrain.raster_coordinates(*prior_ne)
            indices = np.flatnonzero(np.einsum("ij,ij->i", offset, offset) <= self.match_radius_px ** 2)
        return reference.estimate(observation, reference_indices=indices)


def main() -> int:
    import argparse
    import csv
    import hashlib
    import json
    import logging
    from collections import Counter
    from dataclasses import asdict
    from tempfile import mkdtemp
    from time import perf_counter_ns

    from simulation.dataset import replay_camera

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference-image", type=Path, required=True)
    parser.add_argument("--reference-metadata", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--match-preview", action="store_true", help="save the first verified match as a PNG")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Keep headless CPU runs predictable and avoid a thread pool for small frames.
    cv2.setNumThreads(1)
    try:
        config = GlobalPositionConfig.load(args.config)
        terrain = Terrain.load(args.reference_image, args.reference_metadata)
        start = perf_counter_ns()
        localizer = SatelliteLocalizer(terrain, config)
        prepare_ms = (perf_counter_ns() - start) / 1e6
        args.output_dir.mkdir(parents=True, exist_ok=True)
        directory = Path(mkdtemp(prefix="satellite_", dir=args.output_dir.absolute()))
        counts: Counter[str] = Counter()
        preview = directory / "matches.png" if args.match_preview else None
        preview_tick = None
        partial = directory / "estimates.csv.part"
        with partial.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("timestamp_s", "north_m", "east_m", "down_m", "valid", "runtime_ms", "tick",
                             "status", "diagnostics_json"))
            for observation in replay_camera(args.dataset):
                start = perf_counter_ns()
                estimate = localizer.estimate(observation)
                runtime_ms = (perf_counter_ns() - start) / 1e6
                if estimate.valid and preview is not None:
                    # Produce the optional visualization outside the measured estimator update.
                    localizer.estimate(observation, match_image_path=preview)
                    preview_tick = observation.tick
                    preview = None
                counts[estimate.status] += 1
                writer.writerow((estimate.timestamp_s, *(estimate.position_ned_m or (None,) * 3),
                                 str(estimate.valid).lower(), runtime_ms, estimate.tick, estimate.status,
                                 json.dumps(estimate.diagnostics, sort_keys=True, allow_nan=False)))
        if not counts:
            raise ValueError("dataset contained no camera observations")
        partial.replace(directory / "estimates.csv")
        metadata = {
            "dataset": str(args.dataset.absolute()), "reference_image": str(args.reference_image.absolute()),
            "reference_metadata": terrain.metadata,
            "reference_image_pixels_sha256": hashlib.sha256(terrain.image).hexdigest(),
            "settings": asdict(config), "status_counts": dict(counts), "valid": counts["valid"],
            "count": sum(counts.values()), "match_preview_tick": preview_tick,
            "reference_feature_extraction_ms": prepare_ms,
            "runtime_scope": "estimator update, excluding PNG replay, CSV output and match preview",
            "frame": "fixed reference-map North-East-Down in metres",
        }
        with (directory / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, OverflowError, csv.Error, cv2.error, np.linalg.LinAlgError) as exc:
        logging.error("Satellite localization failed: %s", exc)
        return 1
    logging.info("Produced %d valid estimates for %d observations", counts["valid"], sum(counts.values()))
    logging.info("Satellite localization estimates at %s", directory / "estimates.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
