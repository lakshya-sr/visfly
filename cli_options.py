"""Shared command-line defaults for the Pune flight profiles."""

import argparse
from itertools import product
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config"
PUNE_MAPS = ROOT / "outputs/terrain/pune_hd"
RASCAL_PROFILE = CONFIG / "dataset_sitl_rascal.json"
ARDUPLANE = ROOT / "outputs/tools" / ("arduplane.exe" if sys.platform == "win32" else "arduplane")
DOWNLOADER = ROOT / "outputs/tools/satellite-imagery-downloader"
IMAGERY = ("esri", "google")
IMAGERY_PAIRS = tuple(f"{camera}-{reference}" for camera, reference in product(IMAGERY, repeat=2))
ROUTES = ("straight", "left", "right")


def validate_arduplane_binary(path: Path) -> None:
    if not path.is_file() or (sys.platform != "win32" and not os.access(path, os.X_OK)):
        raise ValueError(f"ArduPlane executable unavailable at {path}. See SITL setup in README.md.")
    if sys.platform == "win32":
        with path.open("rb") as binary:
            if binary.read(2) != b"MZ":
                raise ValueError(f"Expected a Windows ArduPlane executable at {path}. See docs/windows.md.")


def add_imagery_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--imagery", choices=IMAGERY, help="use an imported HD Pune map (default: the selected profile's map)")
    group.add_argument("--terrain-directory", type=Path, help="use a directory containing map.png and metadata.json")


def imagery_directory(args):
    return PUNE_MAPS / args.imagery if args.imagery else args.terrain_directory


def _shutter_milliseconds(value):
    milliseconds = float(value)
    if not math.isfinite(milliseconds) or milliseconds < 0:
        raise argparse.ArgumentTypeError("shutter duration must be finite and non-negative")
    return milliseconds


def add_shutter_argument(parser, *, repeatable=False,
                         help_text="global-shutter exposure in milliseconds (0 disables motion blur)"):
    parser.add_argument("--shutter-ms", type=_shutter_milliseconds,
                        action="append" if repeatable else "store", help=help_text)


def add_benchmark_arguments(parser):
    parser.add_argument("--route", action="append", choices=ROUTES,
                        help="route to include (repeatable, default: straight and left)")
    parser.add_argument("--pairing", action="append", choices=IMAGERY_PAIRS,
                        help="camera-reference imagery pair (repeatable, default: both cross-provider pairs)")
    add_shutter_argument(parser, repeatable=True, help_text="exposure to include (repeatable, default: 0 and 16.667 ms)")
    parser.add_argument("--source", choices=("gps", "vision"),
                        help="flight control source (default: GPS with vision measured separately)")
    parser.add_argument("--config", type=Path, help="flight profile (default: Rascal 110 in Pune)")
    parser.add_argument("--binary", type=Path, help=f"ArduPlane executable (default: outputs/tools/{ARDUPLANE.name})")
    parser.add_argument("--base-port", type=int, help="base ArduPlane port (default: 5990)")
    parser.add_argument("--plan", type=Path, help="repeat a prior suite's plan.json")
    parser.add_argument("--baseline", type=Path, help="previous benchmark or directory of recorded SITL runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs", help="parent directory for the new suite")


def add_mission_arguments(parser):
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765, 0 chooses a free port)")
    parser.add_argument("--binary", type=Path, default=ARDUPLANE,
                        help=f"ArduPlane executable (default: outputs/tools/{ARDUPLANE.name})")
    parser.add_argument("--config", type=Path, default=RASCAL_PROFILE, help="flight profile (default: Rascal 110 in Pune)")
    add_imagery_arguments(parser)
    add_shutter_argument(parser)
    parser.add_argument("--output-dir", type=Path, help="directory for mission history and data")
    parser.add_argument("--base-port", type=int, default=6350, help="base ArduPlane port (default: 6350)")


def add_flight_arguments(parser):
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--route", choices=ROUTES, help="route preset (default for Rascal: straight)")
    route.add_argument("--guidance", type=Path, help="custom waypoint settings JSON")
    add_imagery_arguments(parser)
    add_shutter_argument(parser)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--reference-imagery", choices=IMAGERY, help="HD Pune map for localization (default: camera map)")
    reference.add_argument("--reference-terrain-directory", type=Path, help="custom localization map on the camera map's NED frame")
    parser.add_argument("--source", choices=("gps", "vision"), default="vision", help="position source (default: vision after GPS initialization)")
    parser.add_argument("--measure-vision", action="store_true", help="log vision estimates without aiding ArduPlane (requires --source gps)")
    parser.add_argument("--duration", type=float, help="flight time limit in simulated seconds")
    parser.add_argument("--record-camera-preview", action="store_true", help="save timestamped camera JPEGs")
    parser.add_argument("--run-directory", type=Path, help="new directory for this run")
    parser.add_argument("--binary", type=Path, default=ARDUPLANE,
                        help=f"ArduPlane executable (default: outputs/tools/{ARDUPLANE.name})")
    parser.add_argument("--config", type=Path, default=RASCAL_PROFILE, help="flight profile (default: Rascal 110 in Pune)")
    parser.add_argument("--vision-config", type=Path, default=CONFIG / "satellite_localization.json", help="localizer settings JSON")
    parser.add_argument("--vision-method", choices=("auto", "sift", "gradient"), default="auto",
                        help="position matcher (default: gradient for a separate map, SIFT otherwise)")
    parser.add_argument("--gradient-config", type=Path, default=CONFIG / "satellite_gradient.json",
                        help="pose-aided gradient matcher settings JSON")
    parser.add_argument("--realtime-config", type=Path, default=CONFIG / "sitl_realtime.json", help="camera processing and delivery settings JSON")
    parser.add_argument("--base-port", type=int, default=5990, help="base ArduPlane port (default: 5990)")
    parser.add_argument("--extra-params", type=Path, action="append", default=[], help="additional SITL parameter file")
    parser.add_argument("--observe-only", action="store_true", help="collect estimates during trimmed simulation")
    parser.add_argument("--vision-velocity", action="store_true", help="also use camera-derived horizontal velocity")
