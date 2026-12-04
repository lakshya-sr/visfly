"""Record the simulator's actual camera frames for the Mission Control player."""

from pathlib import Path

import cv2
import numpy as np

from simulation.camera import CameraFrame


def encode_preview(frame: CameraFrame) -> bytes:
    """Encode a display copy of the camera frame."""
    success, jpeg = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise OSError("could not encode camera preview")
    return jpeg.tobytes()


def record_frame(directory: Path, tick: int, timestamp_s: float, frame: CameraFrame) -> dict:
    """Publish the JPEG before advertising its simulation tick in the track."""
    target = directory / f"{tick}.jpg"
    temporary = directory / f"{tick}.part"
    temporary.write_bytes(encode_preview(frame))
    temporary.replace(target)
    return {"tick": tick, "t": timestamp_s, "status": frame.status, "coverage": float(np.mean(frame.valid_mask))}
