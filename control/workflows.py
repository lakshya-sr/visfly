"""The dashboard runs existing CLI workflows and exposes their project files."""

import json
import logging
from pathlib import Path
import re
import sys
from uuid import uuid4

from cli_options import ARDUPLANE, DOWNLOADER, IMAGERY, IMAGERY_PAIRS, ROOT, ROUTES
from configuration import read_json_object
from control.processes import ChildProgress, kill_tree, launch_command
from scripts.import_satellite import prepare_satellite_settings


def field(name, kind="input", *, choices=(), required=False, repeat=False, default=None):
    return dict(name=name, kind=kind, choices=choices, required=required, repeat=repeat, default=default)


DATASET = field("dataset", required=True)
CONFIG = field("config", required=True)
OUTPUT = field("output-dir", "output")
PROVIDER = field("imagery", "choice", choices=IMAGERY)
REFERENCE = (field("reference-image", required=True), field("reference-metadata", required=True))
WORKFLOWS = {
    "demo": ("Camera demo", ("-m", "visfly", "demo"),
             (field("preset", "choice", choices=("clean", "lighting")), PROVIDER, field("terrain-directory"),
              field("shutter-ms", "number"), OUTPUT)),
    "map": ("Download Pune imagery", ("-m", "visfly", "fetch-map"),
            (field("provider", "choice", choices=IMAGERY, default="esri"),)),
    "map-import": ("Import terrain from a settings file", ("-m", "scripts.import_satellite", "--downloader", str(DOWNLOADER)),
                   (CONFIG, field("provider", "choice", choices=IMAGERY), field("output-dir", "output", required=True))),
    "flight": ("Run headless SITL flight", ("-m", "visfly", "fly"),
               (field("route", "choice", choices=ROUTES), field("guidance"), field("config"), PROVIDER,
                field("terrain-directory"), field("reference-imagery", "choice", choices=IMAGERY),
                field("reference-terrain-directory"), field("source", "choice", choices=("gps", "vision")),
                field("measure-vision", "flag"), field("duration", "number"), field("shutter-ms", "number"),
                field("record-camera-preview", "flag"), field("run-directory", "output"), field("vision-config"),
                field("vision-method", "choice", choices=("auto", "sift", "gradient")), field("gradient-config"),
                field("realtime-config"), field("base-port", "number"), field("extra-params", repeat=True),
                field("observe-only", "flag"), field("vision-velocity", "flag"))),
    "benchmark": ("Benchmark SITL flights", ("-m", "visfly", "benchmark"),
                  (field("route", "choice", choices=ROUTES, repeat=True),
                   field("pairing", "choice", choices=IMAGERY_PAIRS, repeat=True),
                   field("shutter-ms", "number", repeat=True), field("source", "choice", choices=("gps", "vision")),
                   field("config"), field("base-port", "number"), field("plan"), field("baseline"), OUTPUT)),
    "inspect": ("Inspect a SITL run", ("-m", "visfly", "inspect"),
                (field("run", required=True), field("json", "flag"))),
    "dataset": ("Generate a simulation dataset", ("-m", "simulation"),
                (field("config", required=True, default="config/dataset_demo.json"),)),
    "camera-replay": ("Read recorded camera and IMU observations", ("-m", "visualization.flight_replay"), (field("replay", required=True),)),
    "imu-replay": ("Read recorded IMU observations", ("-m", "visualization.flight_replay"), (field("replay-imu", required=True),)),
    "odometry": ("Evaluate visual odometry", ("-m", "localization"), (DATASET, CONFIG, OUTPUT)),
    "global": ("Evaluate satellite localization", ("-m", "localization.global_position"),
               (DATASET, *REFERENCE, CONFIG, OUTPUT, field("match-preview", "flag"))),
    "fusion": ("Compare camera and IMU fusion", ("-m", "localization.fusion_replay"),
               (DATASET, *REFERENCE, field("vision-config", required=True), CONFIG, OUTPUT)),
    "metrics": ("Score estimated positions", ("-m", "evaluation"),
                (field("ground-truth", required=True), field("estimates", required=True), field("expected-timestamps"),
                 field("dimensions", "choice", choices=("2", "3")), field("time-tolerance-s", "number"),
                 field("relative-step", "number"), OUTPUT, field("no-plots", "flag"))),
    "experiments": ("Run baseline experiments", ("-m", "evaluation.experiments"), (field("plan", required=True), OUTPUT)),
    "imagery-mix": ("Benchmark mixed imagery", ("-m", "evaluation.imagery_mix"),
                    (field("terrain-root"), field("profile"), field("settings"), OUTPUT, field("seed", "number"))),
    "navigation": ("Run closed-loop JSBSim navigation", ("-m", "navigation"),
                   (field("simulation", required=True), field("navigation"), field("fusion"), field("vision"),
                    field("plot", "flag"), field("live-telemetry", "output"), field("pace", "flag"))),
    "turn-stress": ("Inspect a banked flight", ("-m", "evaluation.turn_stress"),
                    (DATASET, field("bank-threshold-deg", "number"))),
    "3d-replay": ("Export a 3D replay", ("-m", "visualization.flight_replay"),
                  (DATASET, field("output", "output"), field("terrain-image"), field("terrain-metadata"))),
    "live-view": ("Export a live flight viewer", ("-m", "visualization.flight_live"),
                  (field("simulation", required=True), field("output", "output"))),
}
CUSTOM_TERRAIN_SETTINGS = (
    ("north", "Northern latitude (°)", "Coverage bounds", ("northwest", 0), float),
    ("west", "Western longitude (°)", "Coverage bounds", ("northwest", 1), float),
    ("south", "Southern latitude (°)", "Coverage bounds", ("southeast", 0), float),
    ("east", "Eastern longitude (°)", "Coverage bounds", ("southeast", 1), float),
    ("origin-latitude", "Origin latitude (°)", "WGS84 origin", ("geographic_origin", "latitude_deg"), float),
    ("origin-longitude", "Origin longitude (°)", "WGS84 origin", ("geographic_origin", "longitude_deg"), float),
    ("origin-height", "Ellipsoid height (m)", "WGS84 origin", ("geographic_origin", "ellipsoid_height_m"), float),
    ("zoom", "Provider zoom level", "Raster and tiles", ("zoom",), int),
    ("tile-size", "Provider tile size (px)", "Raster and tiles", ("tile_size",), int),
    ("width", "Raster width (px)", "Raster and tiles", ("width_px",), int),
    ("height", "Raster height (px)", "Raster and tiles", ("height_px",), int),
    ("resolution", "Ground spacing (m/px)", "Raster and tiles", ("resolution_m_per_px",), float),
    ("terrain-down", "Terrain down from origin (m)", "Raster and tiles", ("terrain_down_m",), float),
)
POSITIONAL = {("map", "provider"), ("inspect", "run")}
JSON_OR_PARAMS = {".json", ".parm"}
FILE_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
JOB_ID = re.compile(r"[0-9a-f]{12}")
LOG = logging.getLogger(__name__)


class Dashboard:
    def __init__(self, root=ROOT):
        self.root = root.resolve()
        self.jobs = self.root / "outputs" / "dashboard" / "jobs"
        self.process = None
        self.progress = None
        self.active = None
        self.cancelled = False

    def manifest(self):
        workflows = [{"id": key, "name": name, "fields": fields} for key, (name, _, fields) in WORKFLOWS.items()]
        defaults = read_json_object(self.root / "config" / "preferences.json", "satellite import configuration")
        fields = [field("provider", "choice", choices=IMAGERY, required=True, default="esri"),
                  {**field("output-dir", "output", required=True), "label": "New terrain directory"}]
        for name, label, group, keys, convert in CUSTOM_TERRAIN_SETTINGS:
            parent, key = (defaults, keys[0]) if len(keys) == 1 else (defaults[keys[0]], keys[1])
            fields.append({**field(name, "number", required=True, default=parent[key]),
                           "label": label, "group": group, "step": "1" if convert is int else "any"})
        workflows.insert(2, {"id": "map-custom", "name": "Download custom imagery",
                             "description": "Start from the Pune defaults. Bounds must cover the whole raster, and the output directory must be new.",
                             "fields": fields})
        return workflows

    def custom_terrain(self, values):
        if not isinstance(values, dict) or values.keys() - {"provider", "output-dir", *(row[0] for row in CUSTOM_TERRAIN_SETTINGS)}:
            raise ValueError("Unrecognized imagery option")
        provider = values.get("provider")
        if provider not in IMAGERY:
            raise ValueError("Choose Esri or Google imagery")
        output = self.path(values.get("output-dir"), ("outputs",))
        if output.exists():
            raise ValueError(f"Terrain output directory already exists: {output.relative_to(self.root).as_posix()}")
        settings = read_json_object(self.root / "config" / "preferences.json", "satellite import configuration")
        for name, label, _, keys, convert in CUSTOM_TERRAIN_SETTINGS:
            raw = values.get(name)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{label} is required")
            try:
                number = convert(raw)
            except ValueError as exc:
                raise ValueError(f"{label} must be {'a whole number' if convert is int else 'a number'}") from exc
            parent, key = (settings, keys[0]) if len(keys) == 1 else (settings[keys[0]], keys[1])
            parent[key] = number
        if not 0 <= settings["zoom"] <= 30:
            raise ValueError("Provider zoom level must be between 0 and 30")
        prepare_satellite_settings(settings, provider)
        return settings, provider, output

    def path(self, value, roots):
        if not isinstance(value, str) or not value.strip() or "\0" in value or Path(value).is_absolute():
            raise ValueError("Use a project-relative path")
        path = (self.root / value).resolve()
        if not any(path.is_relative_to(self.root / name) for name in roots):
            raise ValueError(f"Path must be inside {', '.join(roots)}")
        return path

    def configs(self):
        return [path.name for path in sorted((self.root / "config").iterdir())
                if path.suffix in JSON_OR_PARAMS and path.is_file() and not path.is_symlink()]

    def config(self, name):
        if not FILE_NAME.fullmatch(name) or name not in self.configs():
            raise FileNotFoundError("Configuration file not found")
        return (self.root / "config" / name).read_text(encoding="utf-8")

    def save_config(self, payload):
        name, content = payload.get("name"), payload.get("content")
        if (not isinstance(name, str) or not FILE_NAME.fullmatch(name) or Path(name).suffix not in JSON_OR_PARAMS
                or not isinstance(content, str) or not content.strip()):
            raise ValueError("Enter a file name ending in .json or .parm and configuration text")
        if name.endswith(".json"):
            def bad_number(value):
                raise ValueError(f"Invalid JSON number {value}")

            if not isinstance(json.loads(content, parse_constant=bad_number), dict):
                raise ValueError("The JSON configuration must be an object")
        path = self.root / "config" / f"dashboard-{name}"
        encoded = content.encode("utf-8")
        try:
            with path.open("xb") as stream:
                stream.write(encoded)
        except FileExistsError as exc:
            raise ValueError("That configuration copy already exists. Choose another name.") from exc
        return path.name

    def command(self, workflow, values):
        if not isinstance(workflow, str) or workflow not in WORKFLOWS or not isinstance(values, dict):
            raise ValueError("Choose a supported workflow")
        _, arguments, fields = WORKFLOWS[workflow]
        if values.keys() - {option["name"] for option in fields}:
            raise ValueError("Unrecognized workflow option")
        command = [sys.executable, *arguments]
        for option in fields:
            name, kind = option["name"], option["kind"]
            value = values.get(name)
            if value in (None, "", []):
                if option["required"]:
                    raise ValueError(f"{name.replace('-', ' ')} is required")
                continue
            if kind == "flag":
                if type(value) is not bool:
                    raise ValueError(f"{name} must be true or false")
                if value:
                    command.append(f"--{name}")
                continue
            entries = value if option["repeat"] else [value]
            if not isinstance(entries, list) or not 1 <= len(entries) <= 24:
                raise ValueError(f"{name} has an invalid number of values")
            for entry in entries:
                if not isinstance(entry, str) or not entry.strip():
                    raise ValueError(f"Enter a value for {name}")
                if kind in ("input", "output"):
                    path = self.path(entry, ("outputs",) if kind == "output" else ("config", "outputs", "assets"))
                    if kind == "input" and not path.exists():
                        raise ValueError(f"Input does not exist: {entry}")
                    if workflow == "benchmark" and name == "plan":
                        plan = json.loads(path.read_text(encoding="utf-8"))
                        binary = plan.get("binary") if isinstance(plan, dict) else None
                        if not isinstance(binary, str) or (path.parent / binary).resolve() != ARDUPLANE.resolve():
                            raise ValueError("Dashboard benchmark plans must use the installed ArduPlane executable")
                    entry = str(path)
                elif kind == "choice" and entry not in option["choices"]:
                    raise ValueError(f"Unsupported {name}: {entry}")
                command.append(entry if (workflow, name) in POSITIONAL else f"--{name}={entry}")
        return command

    def job_path(self, identifier, suffix):
        if not JOB_ID.fullmatch(identifier):
            raise FileNotFoundError("Workflow run not found")
        return self.jobs / f"{identifier}.{suffix}"

    def reap(self):
        if self.process is None:
            return
        code = self.process.poll()
        self.progress.relay(finished=code is not None)
        if code is None:
            return
        status = "cancelled" if self.cancelled else "complete" if code == 0 else "failed"
        self.job_path(self.active, "exit").write_text(status, encoding="utf-8")
        if status == "failed":
            LOG.error("Workflow %s failed (exit %d). Log: %s", self.active, code, self.progress.path)
        else:
            LOG.info("Workflow %s %s (exit %d)", self.active, status, code)
        self.process = self.active = self.progress = None
        self.cancelled = False

    def start(self, payload):
        self.reap()
        if self.active:
            raise ValueError("A dashboard workflow is already running")
        workflow = payload.get("workflow")
        identifier = uuid4().hex[:12]
        if workflow == "map-custom":
            settings, provider, output = self.custom_terrain(payload.get("values"))
            configuration = self.job_path(identifier, "terrain.json")
            command = [sys.executable, *WORKFLOWS["map-import"][1], "--config", str(configuration),
                       "--provider", provider, "--output-dir", str(output)]
        else:
            command = self.command(workflow, payload.get("values"))
        self.jobs.mkdir(parents=True, exist_ok=True)
        if workflow == "map-custom":
            configuration.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        self.job_path(identifier, "json").write_text(json.dumps({"id": identifier, "workflow": workflow}), encoding="utf-8")
        log_path = self.job_path(identifier, "log")
        try:
            self.process = launch_command(command, self.root, log_path)
        except OSError:
            self.job_path(identifier, "exit").write_text("failed", encoding="utf-8")
            raise
        self.active = identifier
        self.progress = ChildProgress(f"Workflow {identifier}", log_path)
        LOG.info("Started workflow %s (%s). Log: %s", identifier, workflow, log_path)
        return identifier

    def job(self, identifier):
        self.reap()
        record = json.loads(self.job_path(identifier, "json").read_text(encoding="utf-8"))
        exit_file = self.job_path(identifier, "exit")
        record["state"] = ("running" if identifier == self.active else
                           exit_file.read_text(encoding="utf-8") if exit_file.is_file() else "interrupted")
        with self.job_path(identifier, "log").open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 32768))
            record["log"] = stream.read().decode("utf-8", errors="replace")
        return record

    def cancel(self, identifier):
        self.reap()
        if self.active is None or self.active != identifier:
            raise ValueError("This workflow is no longer running")
        kill_tree(self.process)
        self.cancelled = True
        LOG.info("Stop requested for workflow %s", identifier)

    def close(self):
        if self.process is not None:
            kill_tree(self.process)
            self.process.wait()
            self.reap()

    def latest(self):
        if self.active:
            return self.job(self.active)
        history = sorted((path for path in self.jobs.glob("*.json") if JOB_ID.fullmatch(path.stem)),
                         key=lambda path: path.stat().st_mtime, reverse=True)
        return self.job(history[0].stem) if history else None

    def artifacts(self, directory):
        folder = self.path(directory, ("outputs",))
        if not folder.exists() and directory == "outputs":
            return []
        entries = []
        for child in sorted(folder.iterdir(), key=lambda path: (not path.is_dir(), path.name.casefold())):
            if not child.is_symlink() and (child.is_dir() or child.is_file()):
                entries.append({"name": child.name, "path": child.relative_to(self.root).as_posix(),
                                "directory": child.is_dir()})
        return entries
