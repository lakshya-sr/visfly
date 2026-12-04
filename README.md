# visfly

visfly is a headless simulator project for evaluating vision-based localization of fixed-wing aircraft without continuous GNSS. It generates synchronized camera and inertial datasets from JSBSim flights, estimates camera motion from the images, and benchmarks position estimates against ground truth.

## Quick start on Linux

Run these commands from the repository root. The validation environment used Python 3.13.5 on x86-64 Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The six-second demo flies the Rascal 110 over the HD Esri map in Pune. [Set up the downloader and import the map](#google-and-esri-imagery-around-pune) once on a fresh checkout, then run the demo headlessly or on a desktop.

```bash
python -m visfly demo
```

If your checkout is named `visfly`, you can run the same command from its parent directory. Inside the checkout, `python main.py demo` also works. Both forms save default runs under the checkout's `outputs/` directory.

The terminal prints the run directory, onboard camera video `preview.mp4`, and interactive `flight_replay.html`. Open the video to see the onboard camera or open the HTML file in a WebGL browser to inspect the flight in 3D. The demo runs offline after the map import.

```bash
python -m visfly demo --preset lighting     # Add warm and cool lighting to the camera video
python -m visfly demo --open                # Open the 3D replay in desktop Chrome or Chromium
python -m visfly demo --imagery google      # Use the imported HD Google map
```

Use `--output-dir PATH` to save runs somewhere other than `outputs/`. Run `python -m visfly --help` to list the commands.

| Command | Use |
| --- | --- |
| `python -m visfly demo` | Generate a short camera video and a portable 3D replay |
| `python -m visfly mission` | Plan flights and inspect map, camera, and 3D views in the browser |
| `python -m visfly fly` | Run the straight vision-assisted route headlessly |
| `python -m visfly benchmark` | Compare localization across routes, imagery pairs, and shutter exposures |
| `python -m visfly inspect RUN_DIR` | Inspect the outcome and timing metrics of a recorded flight |
| `python -m visfly fetch-map` | Import the default HD Esri map |

Mission Control and headless flights require the optional [ArduPlane SITL setup](#arduplane-sitl).

The clean environment passed installation and import checks with these versions.

| Dependency | Tested version |
| --- | --- |
| JSBSim | `1.3.3` |
| NumPy | `2.5.5` |
| OpenCV Headless | `5.1.0.95` |
| Matplotlib | `3.11.2` |

## Run and test

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --config config/simulation.json
env -u DISPLAY -u WAYLAND_DISPLAY python -m unittest discover -v
```

The CLI logs the path to the completed `aircraft_states.csv` in a new `outputs/aircraft_*` directory. The CSV includes the initial state at time zero and one state per completed timestep. If the duration falls between timesteps, the run ends at the last whole step within the duration. Each run gets its own directory, and an interrupted write has the `.part` extension.

The CLI writes status and error messages to standard error. Exit status `0` means success, `1` means a configuration, simulation, output, or replay error, and `2` means a command-line usage error. Tests use temporary files and run offline.

## Repository layout

| Path | Contents |
| --- | --- |
| `config/` | Flight profiles, camera calibration, route presets, and matcher settings |
| `simulation/` | JSBSim adapter, terrain projection, virtual sensors, and dataset recording |
| `localization/`, `navigation/` | Position estimation, camera–IMU fusion, and waypoint simulation |
| `sitl/`, `visualization/` | ArduPlane bridge, Mission Control, and 3D playback |
| `evaluation/`, `tests/` | Benchmark tools and offline regression tests |
| `assets/`, `scripts/` | Bundled test terrain, Rascal model, and imagery importer |

Keep downloaded maps, the ArduPlane binary, recorded flights, and benchmark reports under `outputs/`. Git ignores this directory and the local Python environment.

## Record and replay a camera dataset

From the repository root, run the bundled flight over a synthetic georeferenced map. The terminal prints the new dataset directory. Use that path for replay.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --config config/dataset_demo.json
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --replay outputs/run_EXAMPLE
```

The six-second sample produces 601 ground truth states and 91 camera samples at 15 Hz, including time zero. Open `preview.mp4` for a visual check. `frames/00000000.png` and `masks/00000000.png` are the first lossless frame and its mask. The preview plays at the nominal camera rate. Use the CSV timestamps for analysis of the actual sample timing.

To run with your own map, set `dataset.terrain_image`, `dataset.terrain_metadata`, and `dataset.camera_config`. These input paths are relative to the simulation configuration file. Flight datasets use a terrain sidecar with a WGS 84 `geographic_origin` and require `aircraft` and `update_rates_hz.camera` settings. `dataset.record_frames` defaults to `true` and writes PNG frames and masks. `dataset.record_video` defaults to `false` and enables the MP4 preview independently. The preview pads odd image dimensions by one pixel for the encoder. [OpenCV video writer](https://docs.opencv.org/doc/doxygen/html/dd/d9e/classcv_1_1VideoWriter.html)

| File or directory | Contents |
| --- | --- |
| `config.json` | Resolved simulation settings and input paths |
| `metadata.json` | Schema version, frame conventions, terrain metadata and pixel digest, resolved camera calibration, counts, and dependency versions |
| `ground_truth.csv` | One state per dynamics tick, with position, velocity, and the body-to-world rotation in the terrain's fixed NED frame |
| `camera.csv` | Camera tick, simulation timestamp, status, and count of valid pixels |
| `imu.csv` | Optional IMU tick, simulation timestamp, specific force, and inertial angular velocity along the three sensor axes |
| `frames/`, `masks/` | Optional lossless PNGs named by zero-padded dynamics tick |
| `preview.mp4` | Optional constant-rate visual preview |

The manifest is published when recording finishes and the writers close. Ground truth and camera rows use the exact same tick and simulation timestamp. Camera projection uses the body-to-world rotation from that tick. The ground truth Euler columns still describe attitude in the aircraft's current local NED frame, and the altitude field uses JSBSim sea level.

`simulation.dataset.replay_camera(path)` streams `CameraObservation` records containing the tick, timestamp, image, validity mask, status, and intrinsics. The same record type is available from the optional `on_observation` callback during a live run. Replay uses the manifest, camera CSV, and lossless PNGs. It can run with only those files available and raises an error if the lossless recording is missing or inconsistent. Runs with both recording options disabled still generate camera observations and record both CSVs.

## Camera imperfections

Run the camera-imperfection demo with blur, noise, brightness, contrast, and resolution changes. The clean reference uses `config/dataset_demo.json`.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --config config/dataset_effects_demo.json
env -u DISPLAY -u WAYLAND_DISPLAY python -m unittest tests.test_camera_effects tests.test_dataset -v
```

Set effects independently in `dataset.imperfections`. Omit the object for clean frames. DN means one digital intensity level on the camera's 0–255 scale.

| Setting | Value that disables the effect | Effect |
| --- | --- | --- |
| `noise_std_dn` | `0` | Non-negative standard deviation of zero-mean Gaussian noise, sampled independently per pixel and channel |
| `brightness_range_dn` | `0` | Uniform, frame-wide offset within plus or minus this value, up to 255 DN |
| `contrast_range` | `0` | Uniform gain within `1 ± range`, applied around mid-gray. The range is between 0 and 1 |
| `gaussian_sigma_px` | `0` | Positive Gaussian blur standard deviation in pixels |
| `motion_length_px` | `0` | Approximate linear motion blur length. Use an odd integer of at least 3 pixels |
| `motion_angle_deg` | — | Image-plane direction of the motion blur, clockwise from image right |
| `resolution_scale` | `1` | Downsample by a factor greater than 0 and at most 1, then resample to the original dimensions |
| `exposure_variation_ev` | `0` | Smooth exposure swing in stops. One stop doubles or halves linear brightness at the extremes |
| `white_balance_variation` | `0` | Smooth warm-to-cool swing in the BGR camera. The value sets the maximum red and blue gain change from 0 to 1 |
| `lighting_gradient_strength` | `0` | Image-space light gradient. The linear gain at opposite edges ranges from `1 − strength` to `1 + strength` |
| `lighting_gradient_angle_deg` | — | Direction toward the brighter edge, clockwise from image right |
| `lighting_period_s` | — | Cycle period for exposure and white balance, in seconds |

The image-space pipeline applies lighting in linear light, followed by Gaussian blur, fixed-direction motion blur, resolution degradation, contrast, brightness, and Gaussian noise. It clips and rounds the output to 8-bit intensity. Spatial filters normalize over valid samples so masked pixels do not darken adjacent terrain. These filters preserve output dimensions, calibration, timestamps, and masks. [OpenCV image filtering](https://docs.opencv.org/4.0.0-alpha/d4/d86/group__imgproc__filter.html)

Brightness, contrast, and noise use separate deterministic random streams derived from `random_seed`, the dynamics tick, and the effect. The settings are saved in the dataset configuration and manifest. Replay reads the affected lossless PNGs directly. Motion blur is a fixed image-space approximation, and resolution degradation preserves the nominal camera calibration.

To see color and lighting changes over the Esri imagery, compare the lighting demo with the clean `config/satellite_esri_demo.json` run.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --config config/camera_lighting_demo.json
```

Exposure and white balance use independent phases derived from the run seed and advance with simulation time. These effects change the camera observations while the reference map stays unchanged. The gradient represents uneven illumination across the image.

### Simulate motion during exposure

Use `--shutter-ms` on `demo`, `fly`, or `mission` to set a global-shutter exposure. A value of zero selects instantaneous projection. JSON profiles can set `dataset.imperfections.shutter_exposure_s` in seconds and `shutter_samples` to 3, 5, 7, or 9. Three samples are the default.

```bash
python -m visfly demo --shutter-ms 16.667
python -m visfly fly --route left --shutter-ms 16.667 \
  --imagery esri --reference-imagery google --source gps --measure-vision
```

The camera samples poses symmetrically around the frame timestamp using JSBSim's fixed-NED velocity and body angular rates. It averages the samples in linear light before applying image-space effects. This short-exposure approximation holds velocity and angular rate constant within each frame. A pixel is valid only when every exposure sample sees terrain there. The frame timestamp stays at the exposure midpoint, and the localizer receives the blended image and its mask. Pose-driven exposure runs on the existing background camera worker and uses the same vision deadline.

## Virtual IMU

Run the camera and IMU demo from the repository root. For replay, replace `outputs/run_EXAMPLE` with the new directory printed by the first command.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --config config/dataset_imu_demo.json
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --replay outputs/run_EXAMPLE
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --replay-imu outputs/run_EXAMPLE
env -u DISPLAY -u WAYLAND_DISPLAY python -m unittest tests.test_imu tests.test_dataset -v
```

Enable the IMU by adding `dataset.imu` and setting `update_rates_hz.imu`. An empty `dataset.imu` object produces ideal measurements. The demo uses 40 Hz IMU sampling and 15 Hz camera sampling on a 100 Hz dynamics grid. It produces 241 IMU samples and 91 camera samples over six seconds, including time zero. Every IMU row uses the simulation timestamp of its dynamics tick. The 40 Hz schedule alternates between 0.03 s and 0.02 s sample intervals.

The accelerometer measures specific force at the aircraft center of gravity. The JSBSim adapter divides the applied non-gravitational body force by mass and converts it to metres per second squared. An upright, stationary sensor on the ground measures about −9.8 m/s² along its down axis. The gyroscope measures the body's inertial angular velocity in radians per second, including Earth's rotation. Both measurements are expressed along sensor axes. [JSBSim force model](https://jsbsim-team.github.io/jsbsim/classJSBSim_1_1FGAccelerations.html) · [JSBSim inertial rate properties](https://jsbsim-team.github.io/jsbsim/FGPropagate_8cpp_source.html)

Each `dataset.imu` setting is an `[x, y, z]` vector and defaults to `[0, 0, 0]`. The default sensor axes align with the body forward, right, and down axes.

| Settings | Meaning |
| --- | --- |
| `mount_rpy_deg` | Roll, pitch, and yaw in degrees. The sensor-to-body rotation is `Rz(yaw) @ Ry(pitch) @ Rx(roll)` |
| `accel_bias_mps2`, `gyro_bias_rad_s` | Constant signed offsets in sensor axes |
| `accel_noise_std_mps2`, `gyro_noise_std_rad_s` | Non-negative standard deviations of independent Gaussian measurement noise per sample |
| `accel_bias_walk_mps2_per_sqrt_s`, `gyro_bias_walk_rad_s_per_sqrt_s` | Non-negative bias random-walk standard deviations per square root second |

The random walk starts at the configured bias and scales each subsequent increment by the square root of the actual sample interval. Independent random streams use the simulation seed and tick. The error model captures fixed offsets, white noise, and bias drift at a single sensor location.

`simulation.imu.Imu` accepts ideal body-frame inputs for standalone tests. During a flight, `run_dataset(..., on_imu_observation=callback)` delivers only the resulting `ImuObservation` records. `simulation.dataset.replay_imu(path)` delivers the same records from `metadata.json` and `imu.csv`. This also works when image recording is disabled.

## Evaluate recorded position estimates

The evaluator uses three CSV inputs. `ground_truth.csv` and `camera.csv` can come from a visfly dataset. For the estimates, supply positions in the same metric coordinates, a validity flag, and the measured processing time per attempt in milliseconds. Here is an example input with one valid estimate and one failed attempt.

```csv
timestamp_s,north_m,east_m,down_m,valid,runtime_ms
0.00,2.0,1.0,-180,true,1.4
0.07,,,,false,1.1
```

Run the evaluator from the repository root. Replace `outputs/run_EXAMPLE` with the recorded dataset directory.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python -m evaluation \
  --ground-truth outputs/run_EXAMPLE/ground_truth.csv \
  --expected-timestamps outputs/run_EXAMPLE/camera.csv \
  --estimates estimates.csv --dimensions 3 --output-dir outputs
```

- Inputs use strictly increasing `timestamp_s` values. Use `--dimensions 2` for north/east or `--dimensions 3` to include down. Each trajectory must already use the same metric frame. The evaluator compares positions directly.
- The expected timeline defaults to ground-truth timestamps. Pass a camera or sensor schedule when the estimator runs at a different rate. Each estimate goes to its closest expected timestamp within the inclusive `--time-tolerance-s` window, which defaults to zero. When several estimates select the same timestamp, the closest one is scored. An exact tie selects the earlier timestamp. Excess and out-of-window attempts are reported as `unmatched`.
- Ground truth is sampled at the expected timestamp. The evaluator uses linear interpolation between bracketing truth samples and marks those rows. A timestamp outside the truth coverage produces an error.
- Success rate is the number of valid matches divided by all expected samples. Mark failed attempts with `valid=false` and supply their runtime. Their coordinates may be blank. Each absent expected attempt is reported as `missing`. Runtime statistics use all attempted rows, including invalid and unmatched estimates.
- Position error is the Euclidean distance at each valid match. Final position error uses the last expected sample. Final drift is the magnitude of the change in the position error vector between the first and last expected samples. Both endpoints must be valid to calculate drift. Relative translation error measures the difference between the estimated and true displacement over `--relative-step` expected intervals, with one interval as the default. Both endpoints of each pair must be valid. Unavailable metrics are `null` in JSON.

Each report goes into a new `evaluation_*` directory containing `measurements.csv`, `summary.json`, `trajectory.png`, and `position_error.png`. The CSV keeps every expected sample and unmatched attempt. The summary includes mean, median, maximum and RMS position error, the relative pair count, and mean, P50, P95, and P99 latency. The plots use Matplotlib Agg. Pass `--no-plots` for CSV and JSON only. [Matplotlib backends](https://matplotlib.org/stable/users/explain/figure/backends.html)

The Python entry point is `evaluation.metrics.evaluate_trajectory()`. Run the hand-calculated and headless CLI tests with `python -m unittest tests.test_evaluation -v`.

## Visual odometry

Run the baseline on a lossless camera dataset, then pass its estimates to the independent evaluator. Substitute the dataset and odometry directories printed by your runs.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python -m localization \
  --dataset outputs/run_EXAMPLE --config config/odometry_demo.json
env -u DISPLAY -u WAYLAND_DISPLAY python -m evaluation \
  --ground-truth outputs/run_EXAMPLE/ground_truth.csv \
  --expected-timestamps outputs/run_EXAMPLE/camera.csv \
  --estimates outputs/odometry_EXAMPLE/estimates.csv --dimensions 2
env -u DISPLAY -u WAYLAND_DISPLAY python -m unittest tests.test_odometry -v
```

`VisualOdometry.update(observation)` accepts the same camera observations from live recording and replay. It uses Shi–Tomasi corners, pyramidal Lucas–Kanade tracking, forward/backward agreement, the camera validity mask, and RANSAC homography fitting. Each output has a validity flag, status, camera position and orientation when valid, and diagnostic counts. Failed updates leave the last accepted image and pose available for tracking the next frame. Valid tracks with median pixel motion at or below `stationary_threshold_px` hold the current pose. [OpenCV optical flow](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)

The output origin is the camera center at the first usable observation. `initial_camera_rpy_deg` rotates the nominal north-up, downward-facing camera into the fixed NED axes using `Rz(yaw) @ Ry(pitch) @ Rx(roll)`. The demo prior assumes a level camera at 25 degrees of heading with an initial perpendicular distance of 180 m to the ground plane. These values are supplied as experiment settings. The estimator reads images, masks, and intrinsics during replay. The evaluator reads flight truth separately. For metric evaluation, the truth positions and camera estimates must refer to the same origin and axes. The demo evaluates horizontal position directly in its shared startup frame.

For coordinates in camera frames *i* and *j*, the calibrated planar homography has the form `H ~ R_ji + (t_ji / d_i) n_i^T`, where `n_i` is the plane normal in camera frame *i* and `d_i` is the perpendicular distance to the plane. The startup attitude defines the initial normal. The solver recovers rotation from the action of the homography on plane-tangent directions, then estimates translation and updates the plane distance for the next image. Use `initial_plane_distance_m` for a known startup distance. Leave it out to obtain coordinates in units of the initial plane distance. Those results have their own column names in `estimates.csv`. [OpenCV homography decomposition](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)

With `essential_diagnostic` enabled, each accepted moving update also records essential-matrix RANSAC inliers, positive-depth support after pose recovery, and the difference between recovered and planar translation directions when available. Positive-depth support below `min_tracks` is labeled weak. The standard OpenCV pose recovery also filters far triangulated points. A planar scene and small inter-frame parallax can yield many epipolar inliers with low support for a unique pose. The homography estimate drives the trajectory. Startup tilt error can couple horizontal motion into vertical drift, and the method assumes a single flat plane for the run. [OpenCV calibrated geometry](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) · [OpenCV pose recovery implementation](https://github.com/opencv/opencv/blob/4.x/modules/calib3d/src/five-point.cpp)

The CLI writes `estimates.csv` and `metadata.json` to a new `odometry_*` directory. The CSV records measured per-frame estimator runtime in milliseconds, including feature extraction and enabled diagnostics. PNG decoding and CSV writing are outside that timing.

## Baseline experiment suite

Run the clean baseline and six one-factor variants over the bundled synthetic terrain. The suite changes camera resolution, Gaussian image noise, Gaussian blur, brightness variation, aileron commands, and flight duration in separate cases. It uses the same map, seed, startup priors, estimator settings, and 15 Hz camera rate throughout. The default scores horizontal position directly in the common startup frame.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python -m evaluation.experiments \
  --plan config/baseline_experiments.json
```

Each `outputs/baselines_*` directory contains the saved `plan.json`, copied inputs, `summary.csv`, and `summary.json`. Each case contains its simulation, camera, and odometry settings, `run.log`, a camera dataset, estimates with diagnostics, and an evaluation report with plots. `tracking_loss` identifies cases with incomplete tracking. `pipeline_error` identifies an execution failure and includes its error in the case summary. Estimator failures and unavailable final metrics are preserved in the reports.

To rerun the suite from the saved inputs, use the plan inside the completed run directory.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python -m evaluation.experiments \
  --plan outputs/baselines_EXAMPLE/plan.json
```

The simulator, odometry, and evaluator run in separate processes. The odometry process receives camera data and its configuration. The evaluator reads the ground-truth CSV after the estimate CSV has been written. Wall-clock latency is measured again on each run. To replay a single case, use the simulation command from its case directory and the odometry and evaluation commands from the repository root, as recorded in `run.log`. Substitute the new dataset and estimate paths printed by each command.

The bank case uses a timed, open-loop aileron pulse and reports the resulting maximum roll change from flight truth. The 14-second case uses the same finite raster as the six-second baseline. As coverage shrinks, failures can reflect terrain availability as well as odometry behavior. Its valid-only errors and tracking coverage should be read together. The suite measures sensitivity for this map and seed.

## Configuration

`config/simulation.json` is a UTF-8 JSON object. Relative output paths resolve against the directory from which you invoke the CLI.

| Setting | Meaning | Valid values |
| --- | --- | --- |
| `duration_s` | Simulation duration in seconds | Finite positive number |
| `timestep_s` | Simulation timestep in seconds | Finite positive number at most `duration_s` |
| `random_seed` | Seed for reproducible experiments, passed to JSBSim modulo 2³¹ | Non-negative integer |
| `output_dir` | Directory for generated files | Non-blank relative or absolute path |
| `aircraft` | Airborne flight settings | Optional object containing all settings below |
| `update_rates_hz` | Update frequencies for named components | Optional object with positive rates at or below `1 / timestep_s` |
| `dataset` | Terrain, camera, and recording settings | Optional object described above |

Configurations with the original four settings perform initialization and prepare the output directory. To run the flight, include the `aircraft` object.

| Aircraft setting | Meaning |
| --- | --- |
| `model` | Bundled JSBSim aircraft name, tested with `c172p` (Cessna 172P) |
| `latitude_deg` | Geodetic latitude in degrees, strictly between −90 and 90 |
| `longitude_deg` | East-positive longitude in degrees, from −180 to 180 |
| `altitude_m` | Positive initial altitude in metres above JSBSim sea level |
| `heading_deg` | True heading clockwise from north in degrees, from 0 up to 360 |
| `true_airspeed_mps` | Positive initial true airspeed in metres per second |
| `aileron_schedule` | Optional ordered list of `{"tick": ..., "value": ...}` normalized aileron commands for open-loop flight experiments |

JSBSim starts the engines and uses its full trim mode to find the initial attitude and control settings for steady flight. A scheduled aileron command applies just after its dynamics tick and stays in effect until the next command. Command ticks must increase strictly and precede the final dynamics tick. The adapter's `set_controls()` method accepts optional normalized aileron, elevator and rudder commands in `[-1, 1]` and throttle in `[0, 1]`. Omitted commands retain their current values. A model or flight condition that cannot be trimmed produces an error. [JSBSim trim documentation](https://jsbsim-team.github.io/jsbsim/python/FGTrim.html)

## Component scheduling

Dynamics advances once per `timestep_s`. The flight-only configuration provides example rates of 15 Hz for the camera, 50 Hz for the IMU, and 7.5 Hz for localization. A dataset run activates the camera. The Python API can also register callbacks for configured component names.

The engine calls registered components at time zero and at the first dynamics tick at or after each subsequent deadline. It calculates deadlines from the configured rate, so delays from rounding to a dynamics tick do not accumulate. When several deadlines land on the same tick, their callbacks run in registration order. The engine advances dynamics before those callbacks and yields the aircraft state afterward. Callbacks receive the scheduled tick's simulation time in seconds. Streamed aircraft states retain JSBSim's elapsed time.

To inspect the camera schedule using the sample configuration, register a callback that records update times.

```python
from pathlib import Path

from configuration import load_config
from simulation.aircraft import Aircraft
from simulation.engine import SimulationEngine

config = load_config(Path("config/simulation.json"))
engine = SimulationEngine(config)
camera_times = []

def create_aircraft():
    return Aircraft(config.aircraft, config.timestep_s, config.random_seed)

for state in engine.run(create_aircraft, {"camera": lambda: camera_times.append}):
    pass

print(camera_times[:4])  # [0.0, 0.07, 0.14, 0.2]
```

## Aircraft state and reference frames

- Timestamps are elapsed simulation seconds. Latitude and longitude in the state and CSV are radians. Latitude is geodetic, longitude is east-positive, and `altitude_m` is JSBSim altitude above sea level in metres.
- World position and velocity use the same fixed North-East-Down (NED) axes at the initial aircraft position. North and east are tangent to the local ellipsoid at that origin. Down points inward along the ellipsoid normal. Position projects the difference of Earth-centered, Earth-fixed (ECEF) positions into those axes. Velocity rotates from the aircraft's current tangent frame into the fixed axes. The starting position is `(0, 0, 0)` at the initial flight altitude. The tangent-plane down coordinate includes Earth curvature.
- The aircraft body axes are forward, right and down. Roll, pitch and yaw are JSBSim's right-handed Euler angles in radians relative to the NED frame at the **current** aircraft location. The body-to-local rotation for column vectors is `Rz(yaw) @ Ry(pitch) @ Rx(roll)`. Positive roll lowers the right wing, positive pitch raises the nose, and positive yaw turns clockwise from north. Rates `p`, `q` and `r` describe rotation about the body axes relative to ECEF in radians per second.
- Camera and image frames will be defined with the camera stage.

## Flat terrain

Prepare one orthorectified image with a constant ground resolution over a small area and a UTF-8 JSON sidecar. `Terrain.load()` reads 8-bit grayscale or BGR imagery in stored pixel order. The declared dimensions must match the image. Here is an example sidecar for an 8 by 6 raster.

```json
{
  "width_px": 8,
  "height_px": 6,
  "resolution_m_per_px": 2.5,
  "pixel_00_ne_m": [100.0, -200.0],
  "terrain_down_m": 20.0,
  "rotation_clockwise_deg": 0.0,
  "geographic_origin": {
    "datum": "WGS84",
    "latitude_deg": 37.0,
    "longitude_deg": -122.0,
    "ellipsoid_height_m": 100.0
  }
}
```

- The sidecar defines the terrain's fixed North-East-Down world frame in metres. `pixel_00_ne_m` is the north/east position of the upper-left **pixel center**. The surface lies at the constant `terrain_down_m`, which is positive below the local origin.
- Raster coordinates are `(column, row)`. For a north-aligned map, columns increase east and rows increase south. `rotation_clockwise_deg` rotates the image's up direction clockwise from north and defaults to zero. The raster covers `[-0.5, width_px - 0.5)` by `[-0.5, height_px - 0.5)`. Transform queries outside that extent raise `ValueError`.
- `geographic_origin` is optional for local-only maps. When present, it anchors local `(0, 0, 0)` to WGS 84 geodetic latitude, longitude, and **ellipsoid height**. Geographic methods use radians and metres. They transform via Earth-centered, Earth-fixed coordinates. The raster surface is a single tangent-parallel plane intended for small regions. [EPSG guidance on geographic and topocentric conversions](https://www.iogp.org/bookstore/wp-content/uploads/sites/2/woocommerce_uploads/2017/01/373-07-02.pdf)
- Dataset generation converts the aircraft position and attitude into the terrain's fixed frame before projection. The flight-only CSV uses the starting aircraft position as its local origin.

With `map.png` and `metadata.json` in the working directory, run the standalone transforms using the project Python environment.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python - <<'PY'
from pathlib import Path
from simulation.terrain import Terrain

terrain = Terrain.load(Path("map.png"), Path("metadata.json"))
north, east, down = terrain.pixel_to_world(3, 2)
print(north, east, down)  # 95.0, -192.5, 20.0 with the example sidecar
print(terrain.world_to_pixel(north, east))  # (3.0, 2.0)
PY
```

The terrain test generates its checkerboard locally and covers metadata, bounds, rotation and geographic conversion. Run it with `python -m unittest tests.test_terrain tests.test_coordinates -v`.

## Import the legacy California Esri map

The legacy importer profile reads the Esri tile URL and zoom 17 bounds from [preferences_esri_legacy.json](config/preferences_esri_legacy.json). It builds a 901 × 901 local terrain raster at 1 m per pixel around 37° N, 122° W. The output grid spacing describes the reprojected raster. The source imagery's native resolution can vary. The importer needs a local checkout of the downloader, the optional `requests` package, and a new output directory. [Upstream downloader](https://github.com/andolg/satellite-imagery-downloader)

```bash
git clone https://github.com/andolg/satellite-imagery-downloader.git /tmp/satellite-imagery-downloader
git -C /tmp/satellite-imagery-downloader checkout a77d0a17f23f32e5f2c0b5ca85378cd0353fbdbf
python -m pip install requests
python -m scripts.import_satellite --config config/preferences_esri_legacy.json \
  --downloader /tmp/satellite-imagery-downloader --output-dir outputs/terrain/esri_world_imagery
```

The legacy `config/satellite_esri_demo.json` flight starts at 180 m and writes PNG frames, masks, and a preview MP4. Attribution and source details are recorded next to the terrain PNG. To run visual odometry on a recorded flight, use `python -m localization --dataset outputs/run_EXAMPLE --config config/odometry_satellite_demo.json`. [Esri World Imagery](https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9)

## Google and Esri imagery around Pune

The Google and Esri URLs in [preferences.json](config/preferences.json) cover the same 3.2 × 3.2 km area centered at `18.670675, 73.88858`. The importer downloads zoom 19 imagery from each provider and reprojects it onto a shared WGS 84 local grid at 0.4 m per pixel (8000 × 8000). The grid spacing describes the output raster. Actual source detail varies by location and provider. Esri returns empty tiles for parts of this area at zoom 20. Each download saves attribution and source details beside the PNG.

```bash
mkdir -p outputs/tools
git clone https://github.com/andolg/satellite-imagery-downloader.git outputs/tools/satellite-imagery-downloader
git -C outputs/tools/satellite-imagery-downloader checkout a77d0a17f23f32e5f2c0b5ca85378cd0353fbdbf
python -m pip install requests
python -m visfly fetch-map
python -m visfly fetch-map google
```

Esri is the default. Pass `--imagery google` to `demo`, `mission`, or `fly` to select Google. Pass `--downloader PATH` to `fetch-map` if you already have the downloader in another directory. Both maps use the same geographic origin, and runs work offline after the map import. Run the mixed-imagery benchmark after importing both maps.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python -m evaluation.imagery_mix --seed 42
```

The benchmark shuffles whole geographic blocks into eight training/development flights and eight held-out test flights. Each split contains two flights for each camera/reference pairing. A 32-pixel gap separates neighboring block crops. Each flight records frames, validity masks, truth, estimates and metrics. The top-level manifest records the split seed, provider assignments and raster hashes. The report includes valid estimates and estimates within 10 m of truth separately.

The baseline is the existing classical SIFT localizer, which has no learned parameters. Each flight searches the reference crop for its assigned block. This measures provider transfer within a known region on synthetic camera images. The benchmark also includes same-provider cases to measure performance under same-image render and reference conditions.

## Satellite localization

The classical baseline estimates each camera pose independently using SIFT, reciprocal descriptor matching with a ratio test, and RANSAC homography verification. It fits a calibrated planar pose to the verified correspondences and rejects solutions with weak spatial support, invalid geometry, or high reprojection error. Metric scale comes from the reference grid. The estimated camera center is expressed in the reference map's fixed North-East-Down frame. The estimator reads recorded frames, masks, intrinsics, and an explicitly supplied map. The benchmark reads ground truth in a separate command.

Generate or pick a recorded Esri demo run. Set `dataset` to that run and `reference` to the directory containing the reference map and sidecar. Run each command in the activated project environment.

```bash
dataset=outputs/run_EXAMPLE
reference=outputs/terrain/esri_world_imagery
env -u DISPLAY -u WAYLAND_DISPLAY python -m localization.global_position \
  --dataset "$dataset" --reference-image "$reference/map.png" \
  --reference-metadata "$reference/metadata.json" \
  --config config/satellite_localization.json --match-preview

estimates=outputs/satellite_EXAMPLE/estimates.csv
env -u DISPLAY -u WAYLAND_DISPLAY python -m evaluation \
  --ground-truth "$dataset/ground_truth.csv" --estimates "$estimates" \
  --expected-timestamps "$dataset/camera.csv" --dimensions 2
```

Use the estimates path printed by the first command. The reference map and ground truth must share a metric coordinate frame for scoring. The estimator writes one CSV row per attempted observation, including failed estimates, and records reference provenance and timing in a JSON sidecar. The optional PNG shows the first verified match.

The six-second Esri control run localized 91 of 91 frames with 0.184 m horizontal RMSE. With the same frames, settings, and map grid, a 2022 NAIP aerial reference sourced separately from the California Department of Fish and Wildlife yielded insufficient matches in all 91 frames. The local NAIP export and its request URL, original hash, and reprojection parameters are under `outputs/terrain/naip_2022`. The control measures geometry under same-image conditions. The NAIP test measures transfer between imagery sources with synthetic camera frames. Low-texture and unrelated-reference rejection are covered by offline tests. [California NAIP data](https://data.ca.gov/@california-department-of-fish-and-wildlife/naip-2022-60cm-california)

## Camera–IMU fusion

The error-state Kalman filter propagates position, velocity, body attitude, accelerometer bias, and gyroscope bias. Position and velocity use the reference map's fixed NED frame. Attitude maps aircraft body axes to NED. Its right-multiplicative rotation error and both bias errors use body axes. Replay converts the known camera and IMU mounts to body axes and assumes both sensors are at the aircraft center of gravity. It holds each IMU reading until the next and applies visual corrections at their recorded capture timestamps. The inertial model uses constant NED gravity, Earth rotation at the map origin, and Coriolis acceleration.

Initialization uses the first valid absolute camera pose and an explicitly configured NED velocity prior. Each later camera pose supplies a position and attitude correction subject to a six-dimensional normalized innovation gate. The noise densities in the fusion settings specify acceleration and angular-rate noise per √Hz and bias random-walk increments in m/s² or rad/s per √s. Fused estimates include the latest innovation statistic when a correction was attempted, elapsed time since the last accepted pose, and the marginal position standard deviations in metres. A valid output indicates the filter produced a position. Uncertainty can grow while it coasts. Excessive IMU gaps abort replay with a timestamped error.

```bash
# Generate a synchronized camera–IMU dataset using the downloaded Esri demo map.
env -u DISPLAY -u WAYLAND_DISPLAY python main.py --config config/dataset_fusion_demo.json

dataset=outputs/run_EXAMPLE
reference=outputs/terrain/esri_world_imagery
env -u DISPLAY -u WAYLAND_DISPLAY python -m localization.fusion_replay \
  --dataset "$dataset" --reference-image "$reference/map.png" \
  --reference-metadata "$reference/metadata.json" \
  --vision-config config/satellite_localization.json --config config/fusion_demo.json

comparison=outputs/fusion_EXAMPLE
for model in fused vision_only imu_only; do
  env -u DISPLAY -u WAYLAND_DISPLAY python -m evaluation \
    --ground-truth "$dataset/ground_truth.csv" --estimates "$comparison/$model.csv" \
    --expected-timestamps "$dataset/camera.csv" --dimensions 3 --output-dir "$comparison/${model}_score"
done
```

Use the directories printed by the preceding commands. The IMU-only baseline shares the initial camera pose and velocity prior, then runs without corrections. Vision-only reports a position only at frames with a valid camera fix. The demo withholds camera fixes from 2.0 s through 4.5 s, excluding the end timestamp. In the six-second Esri control, fusion and IMU-only covered 91 of 91 timestamps with 3D RMSE of 0.219 m and 9.748 m respectively. Vision-only covered 53 timestamps with 0.206 m RMSE. On those same 53 timestamps fusion had 0.189 m RMSE. During the outage fusion had 0.255 m RMSE across the 38 withheld timestamps.

These values depend on the demo velocity prior and simulated IMU errors. The reference is the same imagery used to render the camera frames. Absolute pose initialization still depends on successful map matching, and the filter assumes independent camera pose errors. The replay applies corrections at their capture times and does not model online processing delays.

## Closed-loop waypoint simulation

The navigation demo steers the simulated C172P through three local metric waypoints using the live camera–IMU estimate. The controller follows a lookahead point along the route, limits the requested bank, and commands aileron and elevator offsets around the JSBSim trim. Throttle and rudder stay at their trimmed settings. Ground speed and course come from the estimated NED velocity. The demo uses the Esri map already downloaded above as both the camera terrain and the localization reference.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python -m navigation \
  --simulation config/dataset_navigation_demo.json --plot
```

The simulation uses 100 Hz dynamics, 40 Hz IMU observations, 4 Hz camera observations, and 20 Hz navigation updates. At a shared timestamp, the controller receives the sensor observations before setting offsets for the next dynamics step. It returns to trimmed commands before initialization or when the last accepted camera fix is too old or the estimated ground speed is too low. The demo withholds camera fixes during `[2.8, 3.5)` seconds. After the last waypoint the controller follows the final outbound course until the configured end time.

The run directory contains `navigation.csv` with estimates, commands, and waypoint events, plus `navigation_summary.json` with distances scored independently against the recorded flight trajectory. With `--plot`, `route.png` shows the estimated and true paths and the waypoint capture circles. The example verified all three captures in order at 1.40, 3.45, and 6.20 seconds within the configured 22 m radius. The closest approach to the last waypoint was 14.23 m.

To run the same initial conditions with JSBSim's trimmed controls, use `python main.py --config config/dataset_navigation_demo.json`. This comparison passed 36.94 m from the final waypoint. The navigation demo validates a short airborne route with same-map imagery and simulated timing. Its control settings are specific to this C172P experiment.

### Hard-turn stress test

The stress preset uses the Esri map, a 110 m initial clearance, and a 52° commanded bank limit. It records camera images and masks during the 15.2 s run. The fusion configuration leaves the camera active throughout, so missing fixes come from the imagery or estimator. Use `config/navigation_turn_stress_right.json` in place of the navigation configuration for the mirrored route.

```bash
python -m navigation --simulation config/dataset_turn_stress.json \
  --navigation config/navigation_turn_stress.json --fusion config/turn_stress_fusion.json --plot

python -m evaluation.turn_stress --dataset outputs/run_EXAMPLE
python -m visualization.flight_replay --dataset outputs/run_EXAMPLE
```

The report compares camera-fix acceptance and terrain coverage above and below 35° of absolute bank. It measures the camera pointing angle from straight down using the recorded aircraft attitude and mount calibration. Use `turn_stress.png` for the time series and `preview.mp4` for the onboard view.

### ArduPlane SITL

Run the optional Linux x86-64 integration from the checkout with the Esri map imported. The example uses ArduPlane 4.7.3 and runs headlessly.

```bash
python -m pip install -r requirements-sitl.txt
mkdir -p outputs/tools
curl -fL https://firmware.ardupilot.org/Plane/stable-4.7.3/SITL_x86_64_linux_gnu/arduplane \
  -o outputs/tools/arduplane
chmod u+x outputs/tools/arduplane
python -m visfly fly
```

Visfly runs the **Rascal 110 RC aircraft** by default and exchanges actuator and sensor frames with ArduPlane over its JSON physics interface. It bundles the FlightGear-derived Rascal model from ArduPilot with the electric propulsion and 18-inch propeller definitions. The Python adapter trims it at the configured airspeed using JSBSim’s forces and moments, with a smaller propulsion timestep during trim so the light propeller can settle. The [asset credits and license](assets/jsbsim/rascal110/README.md) identify the source revision.

The camera localizer sends valid pose estimates to EKF3 on a separate MAVLink connection. EKF3 uses those estimates for horizontal position, with simulated barometer and compass as the height and heading sources. Recorded runs include the selected aircraft model.

The example holds the initial pose during simulated GPS and IMU initialization, then starts from the trimmed airborne state. SITL paces its 100 Hz physics steps against a monotonic wall clock. The camera and localizer run on a background worker. When the worker is busy, the bridge skips that capture and logs it. SIFT reference indexing for the planned route runs before the real-time clock starts.

The Rascal camera is scheduled at 5 Hz. The same-map SIFT localizer uses a calibrated 256-pixel-wide copy of the frame and an EKF-position prior to limit the descriptor search. Recorded previews retain the 640 × 480 camera resolution. At the default 250 ms delivery age, the bridge sends a valid estimate with its original capture timestamp. ArduPlane's `VISO_DELAY_MS` is set to the same delay so EKF3 can apply the update to buffered inertial state. Results that finish too late are logged and withheld. Host load can change which captures meet the deadline. The GPS handoff is eligible eight seconds into flight once the health checks and time-aligned camera and EKF estimates agree.

Each run records JSBSim state, servo commands and scheduler lag in `physics.csv`. In `vision.csv`, `timestamp_s` is the capture time, `available_s` is when the flight loop collected the result, and `published_s` is when it sent the estimate. These times use the simulation clock. The worker queue, render, matcher, and optional preview durations use the host monotonic clock. Asynchronous dispositions may appear out of capture order. The timing audit checks that delivered estimates use the original capture timestamp and the configured delivery age. `summary.json` reports latency distributions and matches published capture IDs to the onboard DataFlash `VISP` records. The onboard capture-time residual compares the firmware's transport-corrected timestamp minus its configured delay with the transmitted capture timestamp. It describes the observed clock alignment, including the offset between the simulator and ArduPlane clocks. MAVLink telemetry goes to `mavlink.jsonl` and DataFlash logs to `logs/`.

To change the delivery budget or matching resolution, supply a copy of [the real-time settings](config/sitl_realtime.json) with `python -m visfly fly --realtime-config PATH`. Mission Control uses the default settings. Recorded dataset generation outside SITL continues to run offline at the fastest available speed.

### Compare the camera and reference maps

`--imagery` selects the map used to render the camera. `--reference-imagery` sets the reference used for localization. The reference defaults to the camera map. A custom reference supplied with `--reference-terrain-directory` may use different raster dimensions, resolution, or rotation, with the same WGS 84 local NED origin and ground-plane elevation.

Selecting a separate reference enables the pose-aided gradient matcher by default. It extrapolates the latest usable onboard position and attitude to capture time using ArduPlane's velocity and body rates. The rectified gradients are matched near the predicted position. After two correlation or search-edge failures, the next capture can search up to 115 m from its prior. A failed wide search can retry rectification at ±4° yaw within the nominal 40 m search. All candidates use the same correlation and peak-separation checks. Disagreeing yaw candidates are rejected. The camera still reports a north/east position, with altitude and output attitude supplied by the onboard prior. Use `--vision-method sift` for the feature-matching baseline or `--gradient-config PATH` to adjust the [gradient settings](config/satellite_gradient.json).

`--source gps --measure-vision` keeps ArduPlane on GPS and records vision measurements without sending them to its EKF. Use this mode to finish the flight even when cross-provider matches are scarce. The vision log marks valid results that made the delivery budget as `measured` and records late, busy, and invalid samples separately. `imagery.json` records both source paths and providers.

```bash
python -m visfly fly --source gps --measure-vision --route straight \
  --imagery google --reference-imagery esri
python -m visfly fly --source gps --measure-vision --route left \
  --imagery esri --reference-imagery google
```

Compare each cross-provider flight with the same route and camera provider using its own map as the reference. Report valid fixes within budget as a fraction of all airborne capture slots, and score positions against JSBSim truth at capture time. The two tile providers may share imagery in some areas. Independent aerial footage provides a separate test.

The default is a straight three-waypoint route with vision after GPS initialization. Use `--route left` or `--route right` for the six-waypoint hard-turn presets, `--guidance PATH` for a custom route, or `--source gps` for a GPS-only comparison. Different `--base-port` values let the runs use distinct MAVLink ports.

### Mission Control

With the Pune Esri terrain and ArduPlane installed using the steps above, start the local interface from the activated project environment. The browser plans flights on the 3.2 km Pune map at 0.4 m per pixel. New Rascal flights use a 640 × 480 camera.

```bash
python -m visfly mission
```

Open the Mission Control address printed in the terminal. The planner starts with the straight route. Choose either hard-turn preset, or add your own waypoints on the terrain map. Drag a pin or edit its north/east coordinates to move it. The pins are visited in list order. Use the mouse wheel to zoom and Shift-drag to pan. Custom routes support up to 24 waypoints, and consecutive waypoints must be more than 90 m apart with the supplied 45 m capture radius.

Choose **Vision after GPS init**, **GPS + vision measurement**, or **GPS only**. With vision enabled, select the camera map or an imported reference that shares its origin and ground plane. Set exposure in milliseconds for the run. **Onboard camera** starts during preflight and shows the simulated frames, capture time, and valid terrain coverage. Mission Control saves JPEG previews up to five times per simulated second. For older flights, it reconstructs the view from the recorded pose when the original settings and terrain are available. Headless flights can save JPEG previews with `--record-camera-preview`.

After the run, select **3D replay** to expand the player across the tab. The current playback time carries between the map, camera, and 3D views. The result panel reports timely fixes, horizontal RMSE, the longest fix gap, and worker p95 for new vision runs. **Use this route for a new run** copies the flight settings into the planner. The portable 3D replay limits its display texture to 4096 pixels per side for software WebGL. The planner and camera simulation use the full terrain raster. Default Pune runs are saved under `outputs/mission_control_pune/`.

Use `python -m visfly mission --imagery google` for Google. To select the C172P on the Pune map, use `python -m visfly mission --config config/dataset_sitl_pune.json`. The California terrain and its run history are available with `--config config/dataset_sitl_route.json`. Older Pune recordings retain their original terrain and camera settings.

The interface uses Python's standard-library HTTP server on loopback. The simulation runs in a separate process without a display server. With an SSH connection to the simulation host, forward port 8765 to use the browser on your own computer. `--port` changes the UI port and `--base-port` changes the ArduPlane ports.

The hard-route presets use ArduPlane AUTO missions. The Rascal profile starts at 80 m above the flat terrain with a 22 m/s cruise target, a simulated pitot sensor, stall prevention, and roll and pitch gains based on ArduPilot’s Rascal settings. Each route has six waypoints. EKF3 switches to camera-derived horizontal position and velocity in flight. The bridge waits for fresh estimates, position and velocity agreement, and healthy EKF innovations before switching and before disabling simulated GPS. The position localizer receives camera observations and the satellite reference. Its velocity estimate uses recent camera poses. JSBSim ground truth independently verifies waypoint capture and checks flight limits.

The flight monitor stops the simulation if clearance drops below 55 m, true airspeed falls below 12 m/s for the Rascal or 23 m/s for the C172P, or bank or pitch exceeds 67° or 35°. A stop is reported as an incomplete flight with its reason. These thresholds apply to the bundled flat-terrain simulation.

Run the same route headlessly from the command line.

```bash
python -m visfly fly --route left
python -m visfly inspect outputs/sitl_vision_EXAMPLE
```

The summary records ordered captures from both the EKF estimate and ground truth, flight-envelope status, and evidence of the vision handoff. `track.jsonl` contains the sampled view of the flight. On the larger map, the reference search window follows the autopilot's position estimate, with the latest vision fix or GPS-initialized EKF origin as a fallback. The geographically held-out mixed-imagery benchmark is a separate command.

### Repeatable SITL benchmark

Install the optional ArduPlane SITL dependencies and import both HD maps before running the benchmark. The default suite flies the straight and hard-left Rascal routes with both cross-provider camera/reference pairings, at 0 ms and 16.667 ms exposure. These eight flights run sequentially at real-time pace and take several minutes. ArduPlane flies with GPS and supplies the localizer with its onboard position and attitude as a prior. The camera estimates are logged for evaluation. Use `--source vision` to test the simulated GNSS handoff as part of the flight.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python -m visfly benchmark
python -m visfly benchmark --route right --pairing esri-google --shutter-ms 0 --shutter-ms 16.667
python -m visfly benchmark --plan outputs/sitl_benchmark_EXAMPLE/plan.json
python -m visfly benchmark --plan outputs/sitl_benchmark_EXAMPLE/plan.json --baseline outputs/sitl_benchmark_EXAMPLE
```

The terminal prints the suite directory. Start with `summary.csv` or `summary.json`. Each row shows route outcome, waypoint captures, minimum terrain clearance, real-time factor, and vision metrics. The timely fix rate uses all capture slots after guided flight starts. The horizontal RMSE compares timely fixes with JSBSim truth at the exact capture timestamp. The longest fix gap includes the start and end of the guided segment. Worker p95 uses logged capture-to-finish latency for completed jobs, including late and invalid results. Busy skips, late results, invalid results, and work left at shutdown are counted separately.

`plan.json` records the exact case order and flight inputs. `inputs.json` stores SHA-256 hashes for the configured files, maps, and ArduPlane executable so you can check for changed inputs on a rerun. Each flight preserves its resolved settings, command log, physics truth, and vision observations under `runs/`. By default, exposure cases show deltas against their matching 0 ms case in the same suite. With `--baseline PATH`, the deltas use prior flights that have the same route settings, imagery pairing, flight source, and exposure. Keep the profile and map inputs consistent when comparing suites. Deltas are current minus baseline.

The summary updates after each case. A failed case retains its outcome and log, and the benchmark runs the remaining cases. The command exits with status 1 when a case fails, stops for safety, misses a waypoint, or fails a requested vision handoff.

### 3D flight replay

Export a recorded dataset to a standalone HTML file from the activated project environment. Use the run directory printed by the simulation.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python -m visualization.flight_replay --dataset outputs/run_EXAMPLE
```

Open `flight_replay.html` from the run directory in a browser with WebGL support. The file embeds the terrain image and recorded telemetry, so it can be opened offline or copied to a laptop. Playback offers overview, chase, and north-up top-down views with speed controls and a time slider. Drag horizontally to rotate the view and vertically to tilt. Shift-drag, right-drag, or select **Pan** to move the scene without rotating it. Scroll or use **−** and **+** to zoom. The **Tilt** slider sets an angle from 5° above the horizon to 90° overhead. **Reset view** restores the current camera preset. The same camera controls are available in the live viewer. For waypoint runs, the viewer shows capture circles, camera-fix age and outages, and a toggle for the fused trail.

The exporter checks the terrain against the image hash and georeferencing saved in the run manifest. For moved datasets whose input paths no longer resolve, provide `--terrain-image` and `--terrain-metadata` pointing to the matching map files. The display converts fixed North-East-Down to East-North-Up and uses the recorded body-to-world rotation for the aircraft mesh. The mesh is displayed at three times its nominal size. The replay uses the JSBSim trajectory for the aircraft model and draws the estimated trajectory separately when available.

### Live 3D flight view

Prepare the viewer and start the navigation demo from the activated environment. Choose a new path for each telemetry file.

```bash
python -m visualization.flight_live --simulation config/dataset_navigation_demo.json --output outputs/flight_live.html
env -u DISPLAY -u WAYLAND_DISPLAY python -m navigation \
  --simulation config/dataset_navigation_demo.json --live-telemetry outputs/new_flight.jsonl --pace
```

Open the HTML file directly in a desktop Chrome or Chromium window. The launcher below opens the generated file in the installed browser and accepts `--browser` if it needs an explicit executable path.

```bash
python -m visualization.flight_live --open --output outputs/flight_live.html
```

The launcher uses a dedicated Chromium profile in `.visfly-chromium` next to the HTML file. If the browser exits during startup, the command reports the exit status and the path to the browser log. You can also open the HTML file directly from the browser using **Ctrl+O**.

Select **Open telemetry** and choose `new_flight.jsonl` as soon as the simulator prints its path. You can also drop the file onto the 3D view. The viewer follows the latest available sample, keeps up to 1,600 recent flight samples in memory, and retains the last scene when the flight ends. Play, pause, or drag the timeline to review that retained history while the feed continues. Select **Follow latest** to return to the newest sample. In an embedded preview or browser without live file access, **Load snapshot** makes the same controls available for the loaded samples. Select the file again to refresh. Use the replay exporter to review the full recording.

The simulator appends complete records to the feed and runs independently of the page. Set `update_rates_hz.telemetry` to override the navigation update rate for publishing. Omit `--pace` to run at the simulator's normal speed. Pacing makes faster runs easier to watch, and the browser can also follow a slower run as samples arrive. The viewer checks that the feed matches its terrain before drawing it.

For a remote simulation, copy the prepared HTML to your laptop and mirror the append-only feed over SSH. Then select the local copy in the page. The viewer and simulator communicate through the file alone.

```bash
ssh your-server 'tail -n +1 -f /path/to/new_flight.jsonl' > new_flight.jsonl
```

## Virtual camera

The sample [camera configuration](config/camera.json) sets the output to 320 by 240 pixels with a 70-degree horizontal field of view. Field of view is measured between the left and right image edges. This option uses square pixels and centers the principal point at `((width_px - 1) / 2, (height_px - 1) / 2)`. For calibrated imagery, supply `intrinsic_matrix` in place of `horizontal_fov_deg`. Its rows are `[fx, skew, cx]`, `[0, fy, cy]`, and `[0, 0, 1]`, with `fx` and `fy` positive. [OpenCV pinhole model](https://docs.opencv.org/4.12.0/dc/dbb/tutorial_py_calibration.html)

`BodyPose` takes a position in metres and roll, pitch, and yaw in radians, all relative to the terrain's **fixed** NED frame. The camera optical center is at the body origin. Camera axes are right, image down, and optical forward. The default mount maps those axes to body right, aft, and down. In the JSON file `mount_rpy_deg` applies a fixed right-handed rotation to that default mount about the body axes, using `Rz(yaw) @ Ry(pitch) @ Rx(roll)`.

The camera back-projects each output pixel through the intrinsic matrix, intersects the resulting ray with the terrain plane, and samples the matching raster coordinates with bilinear interpolation. It returns a frame in the terrain's image format and a boolean mask. Cleared mask pixels appear black in the frame. The status is `valid`, `partial`, `outside_terrain`, `no_ground_intersection`, or `at_or_below_terrain`. Invalid or numerically singular calibration and pose geometry raise `ValueError`. Source and output dimensions must each be below 32,767 pixels for OpenCV remapping. [OpenCV remapping](https://docs.opencv.org/4.7.0/d6/d91/group__gapi__transform.html)

To export a frame using the terrain sidecar example above, run this from the repository root with `map.png` and `metadata.json` present. The example pose puts the camera 8 m above the example plane.

```bash
env -u DISPLAY -u WAYLAND_DISPLAY python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp

import cv2

from simulation.camera import BodyPose, Camera
from simulation.terrain import Terrain

terrain = Terrain.load(Path("map.png"), Path("metadata.json"))
camera = Camera.load(Path("config/camera.json"))
pose = BodyPose((93.75, -191.25, 12.0), (0.0, 0.0, 0.0))
frame = camera.render(terrain, pose)
Path("outputs").mkdir(exist_ok=True)
output = Path(mkdtemp(prefix="camera_", dir="outputs"))
if not cv2.imwrite(str(output / "frame.png"), frame.image):
    raise OSError("could not write camera frame")
if not cv2.imwrite(str(output / "mask.png"), frame.valid_mask.astype("uint8") * 255):
    raise OSError("could not write camera mask")
print(f"{frame.status}: {frame.valid_mask.mean():.1%} coverage in {output}")
PY
```

Run the standalone checkerboard and known-pose tests with `python -m unittest tests.test_camera -v`.

## Simulation limitations

The flat terrain model omits elevation variation and three-dimensional geometry for buildings and vegetation. A planar scene can make relative pose estimation degenerate, and monocular visual odometry has ambiguous translation scale.

Artificial degradation captures only some differences between satellite imagery and aerial camera frames. Using the source satellite image to generate frames and then match against them creates favorable evaluation conditions. The simplified IMU model represents only some physical sensor characteristics.

The simulator is intended for functional validation, debugging and controlled benchmarking. Assessing real-world localization reliability requires independent real-world aerial datasets.
