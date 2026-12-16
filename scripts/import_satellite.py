"""Download a Web Mercator crop and reproject it to visfly's local terrain grid."""

import argparse
from contextlib import ExitStack
import importlib.util
import json
import logging
import math
from pathlib import Path
from queue import LifoQueue
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from configuration import finite_number, read_json_object
from simulation.coordinates import LocalNEDFrame


_MAX_LATITUDE = 85.05112878
_DOWNLOAD_CONNECTIONS = 6
LOG = logging.getLogger(__name__)


def reproject_crop(
    crop: np.ndarray, crop_corner_px: tuple[int, int], world_px: int, metadata: dict
) -> np.ndarray:
    """Sample a Web Mercator crop at the centers of a square-pixel NED raster."""
    origin = metadata["geographic_origin"]
    frame = LocalNEDFrame(math.radians(origin["latitude_deg"]), math.radians(origin["longitude_deg"]),
                          origin["ellipsoid_height_m"])
    resolution = metadata["resolution_m_per_px"]
    down = metadata["terrain_down_m"]
    north, east = metadata["pixel_00_ne_m"]
    height, width = metadata["height_px"], metadata["width_px"]
    left, top = crop_corner_px
    terrain = np.empty((height, width, *crop.shape[2:]), dtype=crop.dtype)
    columns = east + np.arange(width, dtype=float)[None, :] * resolution
    for start in range(0, height, 256):
        end = min(start + 256, height)
        rows = north - np.arange(start, end, dtype=float)[:, None] * resolution
        latitude, longitude = frame.geographic_angles(rows, columns, down)
        # The downloader crops on integer pixel edges. OpenCV indexes pixel centers.
        map_x = (world_px * (0.5 + longitude / (2 * math.pi)) - left - 0.5).astype(np.float32)
        map_y = (world_px * (0.5 - np.arcsinh(np.tan(latitude)) / (2 * math.pi)) - top - 0.5).astype(np.float32)
        if (map_x.min() < 0 or map_x.max() > crop.shape[1] - 1
                or map_y.min() < 0 or map_y.max() > crop.shape[0] - 1):
            raise ValueError("local grid extends outside the downloaded crop; expand the bounds or reduce the local grid")
        terrain[start:end] = cv2.remap(crop, map_x, map_y, cv2.INTER_LINEAR)
    return terrain


def _download(checkout: Path, settings: dict) -> tuple[np.ndarray, tuple[int, int], int, int]:
    path = checkout / "src" / "image_downloading.py"
    if not path.is_file():
        raise ValueError(f"downloader checkout is missing {path}")
    spec = importlib.util.spec_from_file_location("andolg_image_downloading", path)
    downloader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(downloader)

    zoom, tile_size = settings["zoom"], settings["tile_size"]
    northwest, southeast = settings["northwest"], settings["southeast"]
    zoom_scale = 1 << zoom
    left, top = (int(x * tile_size) for x in downloader.project_with_scale(*northwest, zoom_scale))
    right, bottom = (int(x * tile_size) for x in downloader.project_with_scale(*southeast, zoom_scale))
    if not 0 < right - left < 32767 or not 0 < bottom - top < 32767:
        raise ValueError("Web Mercator crop dimensions must lie between 1 and 32766 pixels")
    expected_tiles = (right // tile_size - left // tile_size + 1) * (bottom // tile_size - top // tile_size + 1)
    LOG.info("Downloading %d %s satellite tiles at zoom %d", expected_tiles, settings.get("provider", "configured"), zoom)
    failures, loaded = [], []
    connections = LifoQueue()

    def checked_tile(url, headers, channels):
        # Propagate failures from upstream's worker threads before writing terrain assets.
        session = connections.get()
        try:
            response = session.get(url, headers=headers, timeout=(8, 15))
            response.raise_for_status()
            image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (tile_size, tile_size, channels):
                raise ValueError("unexpected tile format or dimensions")
        except (downloader.requests.RequestException, cv2.error, ValueError) as exc:
            failures.append(f"{url}: {exc}")
            return None
        finally:
            connections.put(session)
        loaded.append(url)
        if expected_tiles >= 500 and len(loaded) % 500 == 0:
            LOG.info("Downloaded %d/%d satellite tiles", len(loaded), expected_tiles)
        return image

    downloader.download_tile = checked_tile
    # Upstream starts one worker per tile row. Reuse and cap the actual HTTP connections.
    requests = downloader.requests
    retries = requests.adapters.Retry(total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    url_template = settings["url"]
    if settings.get("provider") == "esri":
        url_template += ("&" if "?" in url_template else "?") + "blankTile=false"
    with ExitStack() as stack:
        for _ in range(min(_DOWNLOAD_CONNECTIONS, expected_tiles)):
            session = stack.enter_context(requests.Session())
            session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retries))
            connections.put(session)
        crop = downloader.download_image(*northwest, *southeast, zoom, url_template,
                                         {"User-Agent": "visfly terrain importer"}, tile_size, 3)
    if failures or len(loaded) != expected_tiles:
        raise ValueError(f"downloaded {len(loaded)}/{expected_tiles} tiles. First errors: {'; '.join(failures[:5])}")
    if crop.shape != (bottom - top, right - left, 3):
        raise ValueError("downloader returned an unexpected crop size")
    return crop, (left, top), zoom_scale * tile_size, expected_tiles


def prepare_satellite_settings(settings: dict, provider: str | None) -> tuple[dict, dict]:
    """Validate the import settings and describe the output raster before downloading."""
    settings = settings.copy()
    providers = settings.pop("providers", None)
    if providers is not None:
        if not isinstance(providers, dict) or provider not in providers or not isinstance(providers[provider], dict):
            raise ValueError("select a provider defined in the satellite import configuration")
        settings.update(providers[provider], provider=provider)
    elif provider is not None:
        raise ValueError("this satellite import configuration defines a single URL without a provider name")
    try:
        north, west = settings["northwest"]
        south, east = settings["southeast"]
        north, west, south, east = (finite_number("bounds", v) for v in (north, west, south, east))
        if not -_MAX_LATITUDE <= south < north <= _MAX_LATITUDE or not -180 <= west < east < 180:
            raise ValueError("bounds must define a northwest-to-southeast rectangle in Web Mercator")
        origin = settings["geographic_origin"]
        if (origin["datum"] != "WGS84" or not south < origin["latitude_deg"] < north
                or not west < origin["longitude_deg"] < east):
            raise ValueError("a WGS84 geographic origin inside the bounds is required")
        finite_number("ellipsoid_height_m", origin["ellipsoid_height_m"])
        width, height = settings["width_px"], settings["height_px"]
        if any(type(v) is not int or not 0 < v < 32767 for v in (width, height)):
            raise ValueError("local raster dimensions must lie between 1 and 32766 pixels")
        resolution = finite_number("resolution_m_per_px", settings["resolution_m_per_px"])
        if resolution <= 0:
            raise ValueError("resolution_m_per_px must be positive")
        down = finite_number("terrain_down_m", settings["terrain_down_m"])
        zoom, tile_size = settings["zoom"], settings["tile_size"]
        if type(zoom) is not int or zoom < 0 or type(tile_size) is not int or tile_size <= 0:
            raise ValueError("zoom and tile_size must be non-negative and positive integers, respectively")
        url = settings["url"]
        if not isinstance(url, str) or any(key not in url for key in ("{z}", "{x}", "{y}")):
            raise ValueError("tile URL must contain the {z}, {x}, and {y} placeholders")
        url.format(z=zoom, x=0, y=0)
        credit = {}
        for field in ("attribution", "license"):
            if field in settings:
                if not isinstance(settings[field], str) or not settings[field].strip():
                    raise ValueError(f"'{field}' must be a non-blank string")
                credit[field] = settings[field]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid satellite import setting: {exc}") from exc

    metadata = {
        "width_px": width, "height_px": height, "resolution_m_per_px": resolution,
        "pixel_00_ne_m": [(height - 1) * resolution / 2, -(width - 1) * resolution / 2],
        "terrain_down_m": down, "geographic_origin": origin, **credit,
    }
    if provider is not None:
        metadata["provider"] = provider
    return settings, metadata


def import_satellite(config_path: Path, downloader: Path, output_dir: Path,
                     *, provider: str | None = None) -> None:
    settings, metadata = prepare_satellite_settings(read_json_object(config_path, "satellite import configuration"), provider)
    if output_dir.exists():
        raise ValueError(f"terrain output directory already exists: {output_dir}")
    crop, corner, world_px, tile_count = _download(downloader, settings)
    LOG.info("Reprojecting terrain to %d × %d pixels at %.3g m/px",
             metadata["width_px"], metadata["height_px"], metadata["resolution_m_per_px"])
    image = reproject_crop(crop, corner, world_px, metadata)
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("could not encode local terrain PNG")
    source = {
        **settings, "web_mercator_crop_origin_px": corner, "web_mercator_crop_size_px": [crop.shape[1], crop.shape[0]],
        "tile_count": tile_count, "processing": "downloaded crop, bilinearly reprojected to fixed WGS84 local NED",
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".satellite_", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "terrain"
        staging.mkdir()
        (staging / "map.png").write_bytes(png.tobytes())
        for filename, value in (("metadata.json", metadata), ("source.json", source)):
            with (staging / filename).open("x", encoding="utf-8") as target:
                json.dump(value, target, indent=2, allow_nan=False)
                target.write("\n")
        if output_dir.exists():
            raise ValueError(f"terrain output directory already exists: {output_dir}")
        staging.rename(output_dir)
    print(f"Prepared {metadata['width_px']}×{metadata['height_px']} terrain from {tile_count} satellite tiles in {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--downloader", required=True, type=Path, help="andolg/satellite-imagery-downloader checkout")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--provider", choices=("esri", "google"), help="provider to import from a shared settings file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        import_satellite(args.config, args.downloader, args.output_dir, provider=args.provider)
    except (OSError, ValueError, ImportError, cv2.error) as exc:
        parser.exit(1, f"Satellite import failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
