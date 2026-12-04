"""Append one-way visualization telemetry without involving the estimator."""

import hashlib
import json
import logging
from pathlib import Path
from time import monotonic, sleep


def ned_to_enu(north: float, east: float, down: float) -> tuple[float, float, float]:
    return east, north, -down


def pose_sample(timestamp: float, position, body_to_ned) -> tuple:
    """Serialize a viewer pose with forward, right and down axes expressed in ENU."""
    return timestamp, ned_to_enu(*position), tuple(ned_to_enu(*axis) for axis in body_to_ned.T)


def terrain_id(terrain) -> str:
    digest = hashlib.sha256(terrain.image)
    digest.update(json.dumps(terrain.metadata, sort_keys=True, allow_nan=False).encode("utf-8"))
    return digest.hexdigest()


class FlightTelemetry:
    """Publish complete JSON lines without connections or viewer acknowledgements."""

    def __init__(self, path: Path, terrain, waypoints, radius: float, *, pace: bool = False):
        self.path = path
        self._header = {
            "type": "header", "version": 1, "terrain_id": terrain_id(terrain),
            "route": {"waypoints": [ned_to_enu(north, east, terrain.terrain_down_m) for north, east in waypoints],
                      "radius": radius},
        }
        self._pace = pace
        self._wall_start = None
        self._stream = None
        self._failed = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("x", encoding="utf-8", buffering=1)
        try:
            self._write(self._header)
        except (OSError, ValueError):
            self._stream.close()
            raise
        logging.info("Live telemetry at %s", self.path.resolve())
        return self

    def _write(self, record: dict) -> None:
        self._stream.write(json.dumps(record, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n")

    def _publish(self, record: dict) -> None:
        if not self._failed:
            try:
                self._write(record)
            except (OSError, ValueError) as exc:
                self._failed = True
                logging.warning("Live telemetry stopped: %s", exc)

    def frame(self, timestamp: float, position, body_to_ned, navigation: tuple | None) -> None:
        if self._failed:
            return
        if self._pace:
            now = monotonic()
            if self._wall_start is None:
                self._wall_start = now - timestamp
            delay = self._wall_start + timestamp - now
            if delay > 0:
                sleep(delay)
        self._publish({"type": "frame", "pose": pose_sample(timestamp, position, body_to_ned), "navigation": navigation})

    def __exit__(self, error_type, error, traceback):
        self._publish({"type": "end", "ok": error_type is None})
        try:
            self._stream.close()
        except OSError as exc:
            logging.warning("Live telemetry could not close cleanly: %s", exc)
