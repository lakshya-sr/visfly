"""Plan flights and manage the independent SITL process and its run files."""

from functools import lru_cache
import json
import logging
import math
import subprocess
import sys
from uuid import uuid4

from cli_options import CONFIG, IMAGERY, PUNE_MAPS, RASCAL_PROFILE, ROOT, ROUTES, validate_arduplane_binary
from configuration import finite_number, load_config, read_json_object
from control.processes import ChildProgress, kill_tree, launch_command, request_stop
from simulation.terrain import Terrain
from sitl.route import Mission
from visualization.flight_replay import export_sitl_replay
from visualization.recordings import load_recorded_camera, read_camera_track, reconstruct_camera_frame


LOG = logging.getLogger(__name__)


class Missions:
    def __init__(self, binary, output, base_port, *, profile=RASCAL_PROFILE, terrain_directory=None, shutter_ms=None):
        self.profile = profile.resolve()
        self.terrain_directory = terrain_directory.resolve() if terrain_directory is not None else None
        self.binary = binary.resolve()
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.base_port = base_port
        self.active = None
        self.process = None
        self.progress = None
        self.stopping = False
        self.terrain = None
        self.shutter_override_ms = shutter_ms

    def load_planner(self):
        if self.terrain is not None:
            return
        config = load_config(self.profile)
        if config.dataset is None or config.aircraft is None:
            raise ValueError("Mission Control requires an aircraft and camera dataset profile")
        self.shutter_ms = self.shutter_override_ms
        if self.shutter_ms is None:
            self.shutter_ms = config.dataset.imperfections.shutter_exposure_s * 1000
        if self.terrain_directory is None:
            self.terrain_path = config.dataset.terrain_image
            sidecar = config.dataset.terrain_metadata
        else:
            self.terrain_path, sidecar = (self.terrain_directory / name for name in ("map.png", "metadata.json"))
        self.terrain_sidecar = sidecar.resolve()
        terrain = Terrain.load(self.terrain_path, sidecar)
        if terrain.geographic_frame is None:
            raise ValueError("Mission Control requires a georeferenced terrain")
        self.reference_providers = []
        for provider in IMAGERY:
            image, metadata = (PUNE_MAPS / provider / name for name in ("map.png", "metadata.json"))
            if image.is_file() and metadata.is_file():
                reference = read_json_object(metadata, f"{provider} terrain metadata")
                if all(reference.get(key) == terrain.metadata.get(key)
                       for key in ("geographic_origin", "terrain_down_m")):
                    self.reference_providers.append(provider)
        routes = {name: read_json_object(CONFIG / f"sitl_route_{name}.json", f"{name} route") for name in ROUTES}
        self.default_route = "straight" if config.aircraft.model == "Rascal" else "left"
        self.defaults = routes[self.default_route]
        self.presets = {name: settings["waypoints_ne_m"] for name, settings in routes.items()
                        if all(terrain.contains_pixel(*terrain.raster_coordinates(*point))
                               for point in settings["waypoints_ne_m"])}
        if self.default_route not in self.presets:
            self.default_route = next(iter(self.presets), "custom")
        self.duration_s = min(180, max(8, config.duration_s))
        aircraft = config.aircraft
        self.aircraft_model = aircraft.model
        self.launch = terrain.geographic_frame.geographic_to_ned(
            math.radians(aircraft.latitude_deg), math.radians(aircraft.longitude_deg), aircraft.altitude_m)[:2]
        if not terrain.contains_pixel(*terrain.raster_coordinates(*self.launch)):
            raise ValueError("The selected flight profile launches outside the camera terrain")
        self.terrain = terrain

    def planner(self):
        self.load_planner()
        return {
            "map": self.terrain.metadata,
            "camera_feed": True,
            "aircraft_model": self.aircraft_model,
            "launch": self.launch,
            "presets": self.presets,
            "default_route": self.default_route,
            "duration_s": self.duration_s,
            "capture_radius_m": self.defaults["capture_radius_m"],
            "minimum_clearance_m": self.defaults["minimum_clearance_m"],
            "shutter_ms": self.shutter_ms,
            "reference_providers": self.reference_providers,
        }

    def reap(self):
        if self.process is None:
            return
        code = self.process.poll()
        if self.progress is not None:
            self.progress.relay(finished=code is not None)
        if code is None:
            return
        run_id = self.active
        temporary = self.output / f"{run_id}.exit.tmp"
        temporary.write_text(json.dumps({"code": code, "cancelled": self.stopping}))
        temporary.replace(self.output / f"{run_id}.exit.json")
        if code != 0 and not self.stopping:
            LOG.error("Flight %s failed (exit %d). Log: %s", run_id, code, self.output / f"{run_id}.log")
        else:
            LOG.info("Flight %s %s (exit %d)", run_id, "stopped" if self.stopping else "finished", code)
        self.active = self.process = None
        self.progress = None
        self.stopping = False

    def stop(self):
        self.reap()
        if self.process is not None and not self.stopping:
            request_stop(self.process)
            self.stopping = True
            LOG.info("Stop requested for flight %s", self.active)

    def start(self, request):
        self.load_planner()
        validate_arduplane_binary(self.binary)
        if not isinstance(request, dict):
            raise ValueError("the run must be a JSON object")
        self.reap()
        if self.process is not None:
            raise ValueError("a flight is already running")
        waypoints = request.get("waypoints_ne_m")
        mission = {**self.defaults, "waypoints_ne_m": waypoints}
        Mission.parse(mission, self.terrain)
        duration = finite_number("duration", request.get("duration_s", self.duration_s))
        if not 8 <= duration <= 180:
            raise ValueError("duration must be between 8 and 180 simulated seconds")
        source = request.get("source", "vision")
        if source not in ("vision", "gps"):
            raise ValueError("source must be vision or gps")
        measure_vision = request.get("measure_vision", False)
        if type(measure_vision) is not bool or (measure_vision and source != "gps"):
            raise ValueError("vision measurement mode requires GPS flight control")
        reference = request.get("reference_imagery")
        if reference is not None and (reference not in self.reference_providers
                                      or (source != "vision" and not measure_vision)):
            raise ValueError("select an available reference map and enable vision")
        shutter_ms = finite_number("exposure (ms)", request.get("shutter_ms", self.shutter_ms))
        if shutter_ms < 0:
            raise ValueError("camera exposure must be non-negative")
        run_id = uuid4().hex[:12]
        specification = self.output / f"{run_id}.request.json"
        specification.write_text(json.dumps({**mission, "duration_s": duration, "source": source,
                                             "aircraft_model": self.aircraft_model, "measure_vision": measure_vision,
                                             "reference_imagery": reference, "shutter_ms": shutter_ms,
                                             "launch_ne_m": self.launch}))
        command = [
            sys.executable, "-m", "sitl", "--binary", str(self.binary), "--config", str(self.profile),
            "--guidance", str(specification),
            "--run-directory", str(self.output / run_id), "--base-port", str(self.base_port),
            "--duration", str(duration), "--source", source, "--record-camera-preview", "--shutter-ms", str(shutter_ms),
        ]
        if measure_vision:
            command.append("--measure-vision")
        if reference is not None:
            command.extend(("--reference-imagery", reference))
        if source == "vision" and (reference is None or reference == self.terrain.metadata.get("provider")):
            command.append("--vision-velocity")
        if self.aircraft_model == "c172p":
            command.extend(["--extra-params", str(ROOT / "config/sitl_route.parm")])
        if self.terrain_directory is not None:
            command.extend(["--terrain-directory", str(self.terrain_directory)])
        log_path = self.output / f"{run_id}.log"
        self.process = launch_command(command, ROOT, log_path)
        self.active = run_id
        self.progress = ChildProgress(f"Flight {run_id}", log_path)
        LOG.info("Started flight %s (%s, %s, %d waypoints). Log: %s",
                 run_id, self.aircraft_model, "GPS + vision" if measure_vision else source, len(waypoints), log_path)
        return run_id

    def status(self, run_id):
        self.reap()
        config = self.output / f"{run_id}.request.json"
        if not config.is_file():
            raise FileNotFoundError("run not found")
        directory = self.output / run_id
        summary_path = directory / "summary.json"
        exit_path = self.output / f"{run_id}.exit.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
        if summary is not None:
            state = ("safety stop" if summary["safety_stop"] else "complete" if summary["mission_complete"]
                     else "incomplete")
        elif run_id == self.active:
            state = "running"
        elif exit_path.is_file() and json.loads(exit_path.read_text()).get("cancelled"):
            state = "cancelled"
        else:
            state = "failed"
        message = None
        if state == "failed" and (log := self.output / f"{run_id}.log").is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 2000))
                lines = stream.read().decode("utf-8", errors="replace").splitlines()
            message = next((line for line in reversed(lines) if line.startswith("ERROR ")), None)
        request = json.loads(config.read_text())
        if "aircraft_model" not in request and (directory / "config.json").is_file():
            recorded = read_json_object(directory / "config.json", "recorded SITL configuration")
            request["aircraft_model"] = recorded["aircraft"]["model"]
        return {"id": run_id, "state": state, "request": request,
                "summary": summary, "message": message}

    def track(self, run_id, status, offset):
        directory = self.output / run_id
        return read_camera_track(directory, offset, reconstruct=status["state"] != "running")

    def recorded_map(self, run_id):
        directory = self.output / run_id
        config = directory / "config.json"
        if not config.is_file() and run_id == self.active:
            self.load_planner()
            return self.terrain_path, self.terrain_sidecar
        settings = read_json_object(config, "recorded SITL configuration")["dataset"]
        return directory / settings["terrain_image"], directory / settings["terrain_metadata"]

    def _terrain_for_recording(self, image, sidecar):
        if (getattr(self, "terrain", None) is not None
                and (image.resolve(), sidecar.resolve()) == (self.terrain_path.resolve(), self.terrain_sidecar)):
            return self.terrain
        return Terrain.load(image, sidecar)

    @lru_cache(maxsize=1)
    def _recorded_camera(self, run_id):
        return load_recorded_camera(self.output / run_id, load_terrain=self._terrain_for_recording)

    def camera_frame(self, run_id, tick):
        directory = self.output / run_id / "camera"
        if directory.is_dir():
            return (directory / f"{tick}.jpg").read_bytes()
        if self.status(run_id)["state"] == "running":
            raise FileNotFoundError("camera is waiting for a recorded frame")
        return reconstruct_camera_frame(tick, *self._recorded_camera(run_id))

    def replay(self, run_id):
        status = self.status(run_id)
        if status["state"] == "running":
            raise ValueError("3D replay is available after the flight ends")
        directory = self.output / run_id
        return export_sitl_replay(directory, directory / "flight_replay.html", guidance=status["request"],
                                  load_terrain=self._terrain_for_recording)

    def close(self):
        self.stop()
        if self.process is not None:
            try:
                self.process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                kill_tree(self.process)
                self.process.wait()
            self.reap()
