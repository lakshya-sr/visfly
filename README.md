# Visfly

Headless fixed-wing simulation for vision-based localization during simulated GPS outages. Visfly combines JSBSim flight dynamics, a virtual camera over satellite imagery, and optional ArduPlane SITL. Mission Control provides waypoint editing, onboard camera playback, and a 3D replay.

The simulation and localization feature set is frozen. Maintenance focuses on usability, reliability, and reproducible runs.

## Quick start

On Windows, use the [PowerShell setup](docs/windows.md). For a browser-based workspace, use the [GitHub Codespaces setup](docs/codespaces.md). The steps below use a Linux shell.

From the repository root, activate the existing environment and launch Mission Control.

```bash
source .venv/bin/activate
python -m control
```

Open the address printed in the terminal, usually `http://127.0.0.1:8765`. Choose a route and position source, then select **Start simulation**. Open **Onboard camera** for the live feed. After the flight, select **3D replay** to play, scrub, orbit, tilt, pan, and zoom. The playback time carries between views, and the renderer falls back to software when WebGL is unavailable. Select **New flight** to return to the planner with the current profile's defaults.

The Mission Control terminal shows which workflow or flight is running, its progress, and the path to its full log. Standalone simulation, imagery import, and replay commands report progress directly in the terminal.

| Dashboard tab | What you can do |
| --- | --- |
| Mission | Set waypoints, fly a route, and review telemetry, camera frames, and 3D replay |
| Workflows | Set the interactive flight profile and terrain, download imagery, generate datasets, run headless flights and benchmarks, score localization, and export replays |
| Configuration | Browse JSON and ArduPlane parameter files and save edited copies under `config/dashboard-*` |
| Outputs | Browse and download run data, reports, logs, plots, and replay files |

On a fresh checkout, open **Workflows → Download Pune imagery** to install Esri or Google terrain. For a quick check with bundled terrain, choose **Generate a simulation dataset**. Workflow inputs use project-relative paths such as `config/dataset_demo.json` and `outputs/run_EXAMPLE`. Keep the dashboard local, or use a private forwarded port in Codespaces. Use the CLI when selecting a custom executable or launching a desktop browser.

Choose **Workflows → Download custom imagery** to change the geographic bounds, origin, zoom, and terrain grid. Give each map a new directory under `outputs/`. In **Mission setup**, choose **Custom terrain directory**, enter the map path, and select a flight profile that launches inside it. Click **Apply and open planner** to set waypoints and fly from the dashboard.

## Standalone programs

| Program | Command |
| --- | --- |
| Control dashboard | `python -m control` |
| Headless JSBSim dataset | `python -m simulation --config config/dataset_demo.json` |
| ArduPlane SITL flight | `python -m sitl --route straight` |
| Offline 3D replay | `python -m visualization.flight_replay --dataset outputs/run_EXAMPLE` |

The replay command accepts JSBSim datasets and completed SITL run directories. The exported HTML includes terrain and telemetry for offline viewing. Existing `python -m visfly` and `python main.py` commands remain available.

## Flight paths

The Pune presets use the Rascal 110 at **80 m** above the terrain and **22 m/s**. Waypoints are listed in flight order as **(north, east)** in metres from the map origin, with a **45 m** capture radius.

| Mission Control preset | CLI flag | Ordered waypoints |
| --- | --- | --- |
| Straight route | `--route straight` | `(-75, 0)`, `(145, 0)`, `(365, 0)` |
| Hard left turns | `--route left` | `(-75, 0)`, `(75, -42)`, `(185, -160)`, `(130, -300)`, `(-15, -335)`, `(-150, -248)` |
| Hard right turns | `--route right` | `(-75, 0)`, `(75, 42)`, `(185, 160)`, `(212, 295)`, `(103, 400)`, `(-80, 315)` |

Straight is the default. The left and right routes bank over different terrain and exercise the camera through turns. For a custom route, click the map to add waypoints and drag to move them, or edit a copy of a [route JSON](config/sitl_route_straight.json) and supply it with `--guidance PATH`. Custom routes accept up to 24 waypoints. With the default capture radius, consecutive points must be more than 90 m apart. [Rascal flight profile](config/dataset_sitl_rascal.json)

## Headless flights and benchmarks

```bash
python -m visfly fly --route straight
python -m visfly fly --route left
python -m visfly fly --route right
```

| Position source in Mission Control | Headless flags | Behavior |
| --- | --- | --- |
| Vision after GPS init | `--source vision` (default) | Initializes with simulated GPS and switches when the vision handoff checks pass |
| GPS + vision measurement | `--source gps --measure-vision` | Flies with GPS and logs vision estimates for comparison |
| GPS only | `--source gps` | Runs a GPS-controlled baseline |

This flight renders the camera from Google imagery, matches against Esri, and uses a 16.667 ms exposure.

```bash
python -m visfly fly --route right --source gps --measure-vision \
  --imagery google --reference-imagery esri --shutter-ms 16.667 --record-camera-preview
```

Esri is the default camera map. The reference defaults to the camera map, and `--shutter-ms 0` disables exposure blur. Switch the interactive camera map in **Workflows → Mission setup**.

```bash
python -m visfly benchmark                                  # 8 runs with straight and left
python -m visfly benchmark --route straight --route left --route right
python -m visfly inspect outputs/sitl_vision_EXAMPLE
```

The default benchmark uses both cross-provider pairings and two exposures with GPS flight control. Adding right expands it to 12 runs. Open the suite's `summary.csv` for comparisons. For `inspect`, substitute the run directory printed by `fly`. The report includes waypoint captures, clearance, handoff status, vision accuracy, and timing. [Benchmark options](docs/reference.md#repeatable-sitl-benchmark)

## Setup on a fresh Linux checkout

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To verify JSBSim and the bundled synthetic terrain, run `python -m simulation --config config/dataset_demo.json`. Run the Python tests with `python -m unittest discover -v` and the browser playback unit tests with `node --test tests/test_playback.cjs`. For the six-second Pune camera video and replay, import Esri and run `python -m visfly demo`.

### Google and Esri imagery around Pune

```bash
mkdir -p outputs/tools
git clone https://github.com/andolg/satellite-imagery-downloader.git outputs/tools/satellite-imagery-downloader
git -C outputs/tools/satellite-imagery-downloader checkout a77d0a17f23f32e5f2c0b5ca85378cd0353fbdbf
python -m pip install requests
python -m visfly fetch-map esri
python -m visfly fetch-map google
```

Google is optional for default flights. Both maps are required for the default benchmark. Downloads, run outputs, and the local environment are Git-ignored. [Map import details](docs/reference.md#google-and-esri-imagery-around-pune)

### ArduPlane SITL

Mission Control, `fly`, and `benchmark` use ArduPlane. The command below downloads the tested Linux x86-64 SITL executable.

```bash
python -m pip install -r requirements-sitl.txt
mkdir -p outputs/tools
curl -fL https://firmware.ardupilot.org/Plane/stable-4.7.3/SITL_x86_64_linux_gnu/arduplane \
  -o outputs/tools/arduplane
chmod u+x outputs/tools/arduplane
```

## Other presets and reference

- **Legacy single-target SITL routes** use `--guidance` with [forward](config/sitl_guidance.json), [left](config/sitl_turn_left.json), or [right](config/sitl_turn_right.json).
- **C172P navigation experiments** use the built-in controller on the [California Esri map](docs/reference.md#import-the-legacy-california-esri-map). Available presets include the [gentle three-waypoint route](docs/reference.md#closed-loop-waypoint-simulation) and the [left and right bank stress tests](docs/reference.md#hard-turn-stress-test).
- **Technical reference** covers [dataset recording and replay](docs/reference.md#record-and-replay-a-camera-dataset), [camera settings](docs/reference.md#camera-imperfections), [localization and fusion](docs/reference.md#satellite-localization), [live 3D playback](docs/reference.md#live-3d-flight-view), and [simulation limitations](docs/reference.md#simulation-limitations).
