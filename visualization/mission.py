"""Serve the Visfly mission planner and ArduPlane runner on loopback."""

import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import math
import os
from pathlib import Path
import re
from shutil import copyfileobj
import signal
import subprocess
import sys
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import numpy as np

from cli_options import (CONFIG, IMAGERY, PUNE_MAPS, RASCAL_PROFILE, ROOT, ROUTES,
                         add_mission_arguments, imagery_directory, validate_arduplane_binary)
from configuration import CameraEffectsConfig, finite_number, load_config, read_json_object
from simulation.camera import BodyPose, Camera
from simulation.camera_effects import capture_camera_frame
from simulation.terrain import Terrain
from sitl.camera_preview import encode_preview
from sitl.route import Mission
from visualization.flight_replay import _terrain_corners, replay_is_current, write_viewer
from visualization.telemetry import ned_to_enu, pose_sample


PUNE_C172_PROFILE = CONFIG / "dataset_sitl_pune.json"
LEGACY_PROFILE = CONFIG / "dataset_sitl_route.json"
UI = Path(__file__).parent / "mission_ui"
RUN_ID = re.compile(r"[0-9a-f]{12}")
LOG = logging.getLogger(__name__)
_DNS_LABEL = r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"


def codespaces_host(port: int) -> str | None:
    if os.environ.get("CODESPACES") != "true":
        return None
    name = os.environ.get("CODESPACE_NAME", "")
    domain = os.environ.get("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN", "")
    if re.fullmatch(_DNS_LABEL, name) and re.fullmatch(rf"(?:{_DNS_LABEL}\.)+{_DNS_LABEL}", domain):
        return f"{name}-{port}.{domain}"
    return None


def kill_flight(process) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        # Terminate the Python runner and its ArduPlane child together.
        result = subprocess.run(
            ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if result.returncode and process.poll() is None:
            raise OSError(f"Could not stop flight process tree {process.pid} (taskkill exit {result.returncode})")
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def read_track(path, offset=0):
    """Read complete samples and return the byte offset for the next request."""
    try:
        with path.open("rb") as stream:
            if offset > os.fstat(stream.fileno()).st_size:
                raise ValueError("track cursor is past the end of the run")
            stream.seek(offset)
            chunk = stream.read()
    except FileNotFoundError:
        return [], offset
    complete = chunk.rfind(b"\n") + 1
    return [json.loads(line) for line in chunk[:complete].splitlines()], offset + complete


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
        self.stopping = False
        config = load_config(self.profile)
        if config.dataset is None or config.aircraft is None:
            raise ValueError("Mission Control requires an aircraft and camera dataset profile")
        self.shutter_ms = config.dataset.imperfections.shutter_exposure_s * 1000 if shutter_ms is None else shutter_ms
        if self.terrain_directory is None:
            self.terrain_path = config.dataset.terrain_image
            sidecar = config.dataset.terrain_metadata
        else:
            self.terrain_path, sidecar = (self.terrain_directory / name for name in ("map.png", "metadata.json"))
        self.terrain_sidecar = sidecar.resolve()
        self.terrain = Terrain.load(self.terrain_path, sidecar)
        if self.terrain.geographic_frame is None:
            raise ValueError("Mission Control requires a georeferenced terrain")
        self.reference_providers = []
        for provider in IMAGERY:
            image, metadata = (PUNE_MAPS / provider / name for name in ("map.png", "metadata.json"))
            if image.is_file() and metadata.is_file():
                reference = read_json_object(metadata, f"{provider} terrain metadata")
                if all(reference.get(key) == self.terrain.metadata.get(key)
                       for key in ("geographic_origin", "terrain_down_m")):
                    self.reference_providers.append(provider)
        routes = {name: read_json_object(CONFIG / f"sitl_route_{name}.json", f"{name} route") for name in ROUTES}
        self.default_route = "straight" if config.aircraft.model == "Rascal" else "left"
        self.defaults = routes[self.default_route]
        self.presets = {name: settings["waypoints_ne_m"] for name, settings in routes.items()}
        self.duration_s = config.duration_s
        aircraft = config.aircraft
        self.aircraft_model = aircraft.model
        self.launch = self.terrain.geographic_frame.geographic_to_ned(
            math.radians(aircraft.latitude_deg), math.radians(aircraft.longitude_deg), aircraft.altitude_m)[:2]

    def planner(self):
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
        if self.process is None or (code := self.process.poll()) is None:
            return
        run_id = self.active
        temporary = self.output / f"{run_id}.exit.tmp"
        temporary.write_text(json.dumps({"code": code, "cancelled": self.stopping}))
        temporary.replace(self.output / f"{run_id}.exit.json")
        self.active = self.process = None
        self.stopping = False

    def stop(self):
        self.reap()
        if self.process is not None and not self.stopping:
            if sys.platform == "win32":
                try:
                    self.process.send_signal(signal.CTRL_BREAK_EVENT)
                except OSError:
                    # A service or detached host may have no console for Ctrl+Break.
                    kill_flight(self.process)
            else:
                self.process.terminate()
            self.stopping = True

    def start(self, request):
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
                                             "reference_imagery": reference, "shutter_ms": shutter_ms}))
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
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                 else {"start_new_session": True})
        with (self.output / f"{run_id}.log").open("wb") as log:
            self.process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **group)
        self.active = run_id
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
        rows, cursor = read_track(directory / "track.jsonl", offset)
        if status["state"] != "running" and not (directory / "camera").is_dir() and rows:
            config = read_json_object(directory / "config.json", "recorded SITL configuration")
            for sample in rows:
                if sample["flight_s"] is not None:
                    sample["camera"] = {"tick": round(sample["t"] / config["timestep_s"]),
                                        "t": sample["t"], "reconstructed": True}
        return rows, cursor

    def _terrain_for_recording(self, settings):
        image_path, metadata_path = (Path(settings[key]) for key in ("terrain_image", "terrain_metadata"))
        if (image_path.resolve(), metadata_path.resolve()) == (self.terrain_path.resolve(), self.terrain_sidecar):
            return self.terrain
        return Terrain.load(image_path, metadata_path)

    @lru_cache(maxsize=1)
    def _recorded_camera(self, run_id):
        directory = self.output / run_id
        config = read_json_object(directory / "config.json", "recorded SITL configuration")
        settings = config["dataset"]
        terrain = self._terrain_for_recording(settings)
        camera = Camera.load(Path(settings["camera_config"]))
        rows, _ = read_track(directory / "track.jsonl")
        samples = {round(row["t"] / config["timestep_s"]): row for row in rows if row["flight_s"] is not None}
        return terrain, camera, samples, CameraEffectsConfig(**settings.get("imperfections", {})), config["random_seed"]

    def camera_frame(self, run_id, tick):
        directory = self.output / run_id / "camera"
        if directory.is_dir():
            return (directory / f"{tick}.jpg").read_bytes()
        if self.status(run_id)["state"] == "running":
            raise FileNotFoundError("camera is waiting for a recorded frame")
        terrain, camera, samples, effects, seed = self._recorded_camera(run_id)
        sample = samples.get(tick)
        if sample is None:
            raise FileNotFoundError("no aircraft pose at the requested camera time")
        pose = BodyPose((*sample["ne"], sample["down"]), body_to_world=np.asarray(sample["basis"]).reshape(3, 3))
        if effects.shutter_exposure_s:
            velocity = sample.get("velocity_ned_mps")
            angular = sample.get("angular_velocity_body_rad_s")
            if velocity is None or angular is None:
                raise ValueError("recording lacks the motion data required to reconstruct its shutter exposure")
        else:
            velocity = angular = (0.0, 0.0, 0.0)
        frame = capture_camera_frame(camera, terrain, pose, effects, velocity_ned_mps=velocity,
                                     angular_velocity_body_rad_s=angular, seed=seed, tick=tick, timestamp_s=sample["t"])
        return encode_preview(frame)

    def replay(self, run_id):
        directory = self.output / run_id
        status = self.status(run_id)
        if status["state"] == "running":
            raise ValueError("3D replay is available after the flight ends")
        output = directory / "flight_replay.html"
        if replay_is_current(output):
            return output
        rows, _ = read_track(directory / "track.jsonl")
        rows = [row for row in rows if row["flight_s"] is not None]
        if not rows:
            if output.is_file():
                return output
            raise ValueError("this run contains no airborne track")
        try:
            config = read_json_object(directory / "config.json", "recorded SITL configuration")
            terrain = self._terrain_for_recording(config["dataset"])
        except FileNotFoundError:
            if output.is_file():
                # A previously exported offline replay can still open without its source map.
                return output
            raise
        flight, navigation = [], []
        for row in rows:
            flight.append(pose_sample(row["flight_s"], (*row["ne"], row["down"]),
                                      np.asarray(row["basis"]).reshape(3, 3)))
            estimate_down = row.get("estimate_down", terrain.terrain_down_m)
            estimate = ned_to_enu(*row["estimate_ne"], estimate_down) if row["estimate_ne"] is not None else None
            navigation.append((row["flight_s"], estimate, row["vision_status"], row["waypoint"], row["pose_age_s"]))
        payload = {"run": run_id, "aircraft_model": status["request"].get("aircraft_model"),
                   "terrain": _terrain_corners(terrain),
                   "attribution": terrain.metadata.get("attribution", ""), "flight": flight,
                   "route": {"waypoints": [ned_to_enu(*point, terrain.terrain_down_m)
                                           for point in status["request"]["waypoints_ne_m"]],
                             "radius": status["request"]["capture_radius_m"], "samples": navigation}}
        temporary = directory / f".{uuid4().hex}.html"
        try:
            write_viewer(terrain, payload, temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        return output


class MissionHTTP(HTTPServer):
    def __init__(self, port, missions):
        super().__init__(("127.0.0.1", port), Handler)
        self.missions = missions
        port = self.server_port
        self.allowed_origins = {host: {None, f"http://{host}"} for host in (f"127.0.0.1:{port}", f"localhost:{port}")}
        self.forwarded_url = None
        if host := codespaces_host(port):
            self.forwarded_url = f"https://{host}"
            # The tunnel can preserve the Host or rewrite it to a loopback address.
            for origins in self.allowed_origins.values():
                origins.add(self.forwarded_url)
            self.allowed_origins[host] = {None, self.forwarded_url}
            self.allowed_origins[f"{host}:443"] = self.allowed_origins[host]

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(5)
        return connection, address


class Handler(BaseHTTPRequestHandler):
    def response(self, body, mime, status=200, *, remaining=None):
        try:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            length = len(body)
            if remaining is not None:
                length += os.fstat(remaining.fileno()).st_size - remaining.tell()
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            self.wfile.write(body)
            if remaining is not None:
                copyfileobj(remaining, self.wfile, length=256 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            # Scrubbing and opening the full-page player can cancel an image request.
            self.close_connection = True

    def json(self, payload, status=200):
        self.response(json.dumps(payload, allow_nan=False).encode(), "application/json", status)

    def allowed_request(self):
        host = (self.headers.get("Host") or "").lower()
        return self.headers.get("Origin") in self.server.allowed_origins.get(host, ())

    def do_GET(self):
        if not self.allowed_request():
            return self.json({"error": "unexpected Mission Control host or origin"}, 403)
        url = urlsplit(self.path)
        path = url.path
        missions = self.server.missions
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/style.css": ("style.css", "text/css"), "/app.js": ("app.js", "text/javascript"),
                  "/replay-embed.css": ("replay-embed.css", "text/css")}
        try:
            if path in static:
                name, mime = static[path]
                return self.response((UI / name).read_bytes(), mime)
            if path == "/map.png":
                with missions.terrain_path.open("rb") as image:
                    return self.response(b"", "image/png", remaining=image)
            if path == "/api/planner":
                return self.json(missions.planner())
            if path == "/api/runs":
                runs = sorted(missions.output.glob("*.request.json"), key=lambda f: f.stat().st_mtime, reverse=True)
                return self.json([missions.status(p.name[:12]) for p in runs[:15] if RUN_ID.fullmatch(p.name[:12])])
            camera = re.fullmatch(r"/api/runs/([0-9a-f]{12})/camera/([0-9]{1,10})\.jpg", path)
            if camera is not None:
                run_id, tick = camera.groups()
                return self.response(missions.camera_frame(run_id, int(tick)), "image/jpeg")
            match = re.fullmatch(r"/api/runs/([0-9a-f]{12})(?:/(track|replay|summary))?", path)
            if match is None:
                raise FileNotFoundError("page not found")
            run_id, action = match.groups()
            status = missions.status(run_id)
            if action == "replay":
                with missions.replay(run_id).open("rb") as document:
                    header = document.read(16 * 1024)
                    if parse_qs(url.query).get("embedded") == ["1"]:
                        header = header.replace(b"</head>", b'<link rel="stylesheet" href="/replay-embed.css"></head>', 1)
                    else:
                        back_link = f'<p style="margin:0 0 12px"><a style="color:var(--cyan)" href="/?run={run_id}">← Mission Control</a></p>'
                        header = header.replace(b"<main>", b"<main>" + back_link.encode(), 1)
                    return self.response(header, "text/html; charset=utf-8", remaining=document)
            if action == "summary":
                if status["summary"] is None:
                    raise FileNotFoundError("run summary is not available")
                return self.json(status["summary"])
            if action == "track":
                offset = int(parse_qs(url.query).get("offset", ["0"])[0])
                if offset < 0:
                    raise ValueError("invalid track cursor")
                rows, offset = missions.track(run_id, status, offset)
                return self.json({"run": status, "track": rows, "offset": offset})
            return self.json(status)
        except FileNotFoundError as exc:
            self.json({"error": str(exc)}, 404)
        except (TypeError, ValueError) as exc:
            self.json({"error": str(exc)}, 400)
        except OSError as exc:
            LOG.error("Could not read a run: %s", exc)
            self.json({"error": "could not read the run"}, 500)

    def do_POST(self):
        if not self.allowed_request():
            return self.json({"error": "unexpected Mission Control host or origin"}, 403)
        missions = self.server.missions
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 1 <= size <= 8192:
                raise ValueError("send a JSON object of at most 8 KiB")
            request = json.loads(self.rfile.read(size))
            if self.path == "/api/runs":
                return self.json({"id": missions.start(request)}, 202)
            match = re.fullmatch(r"/api/runs/([0-9a-f]{12})/stop", self.path)
            if match:
                if match[1] != missions.active:
                    raise ValueError("this run is no longer active")
                missions.stop()
                return self.json({"id": match[1]}, 202)
            self.json({"error": "page not found"}, 404)
        except (TypeError, ValueError) as exc:
            self.json({"error": str(exc)}, 400)
        except OSError as exc:
            LOG.error("Could not start or stop a run: %s", exc)
            self.json({"error": "could not start or stop the run"}, 500)

    def log_message(self, fmt, *args):
        LOG.debug(fmt, *args)


def serve(args):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        validate_arduplane_binary(args.binary)
        if not 1024 <= args.base_port <= 65530 or not 0 <= args.port <= 65535:
            raise ValueError("invalid HTTP or SITL port")
        profile = args.config.resolve()
        terrain_directory = imagery_directory(args)
        pune_profile = profile in {RASCAL_PROFILE, PUNE_C172_PROFILE}
        if pune_profile:
            default_output = "mission_control_pune"
        elif profile == LEGACY_PROFILE:
            default_output = "mission_control"
        else:
            default_output = f"mission_control_{profile.stem}"
        if terrain_directory is not None and not (pune_profile and terrain_directory.resolve() == PUNE_MAPS / "esri"):
            default_output += f"_{terrain_directory.resolve().name}"
        output = args.output_dir or ROOT / "outputs" / default_output
        missions = Missions(args.binary, output, args.base_port, profile=profile,
                            terrain_directory=terrain_directory, shutter_ms=args.shutter_ms)
        with MissionHTTP(args.port, missions) as server:
            address = server.forwarded_url or f"http://127.0.0.1:{server.server_port}"
            LOG.info("Open %s in your browser", address)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                missions.stop()
                if missions.process is not None:
                    try:
                        missions.process.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        kill_flight(missions.process)
                        missions.process.wait()
                    missions.reap()
    except (OSError, ValueError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_mission_arguments(parser)
    return serve(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
