"""Serve the Visfly dashboard on loopback or a private Codespaces port."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
import re
from shutil import copyfileobj
from urllib.parse import parse_qs, quote, urlsplit

from cli_options import CONFIG, IMAGERY, PUNE_MAPS, RASCAL_PROFILE, ROOT, imagery_directory
from configuration import read_json_object
from control.missions import Missions
from control.workflows import Dashboard


PUNE_C172_PROFILE = CONFIG / "dataset_sitl_pune.json"
LEGACY_PROFILE = CONFIG / "dataset_sitl_route.json"
UI = Path(__file__).parent / "ui"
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


class MissionHTTP(HTTPServer):
    def __init__(self, port, missions, *, dashboard=None, mission_factory=None):
        super().__init__(("127.0.0.1", port), Handler)
        self.missions = missions
        self.dashboard = dashboard
        self.mission_factory = mission_factory
        self.planner_selection = {}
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

    def service_actions(self):
        for runner in (self.missions, self.dashboard):
            if runner is not None:
                try:
                    runner.reap()
                except OSError as exc:
                    LOG.error("Could not update process status: %s", exc)

    def get_missions(self):
        if self.missions is None:
            self.missions = self.mission_factory()
        return self.missions


class Handler(BaseHTTPRequestHandler):
    def response(self, body, mime, status=200, *, remaining=None, attachment=None):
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
            if attachment is not None:
                self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(attachment, safe=""))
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

    def dashboard_get(self, path, query):
        dashboard = self.server.dashboard
        if dashboard is None:
            raise FileNotFoundError("Dashboard is unavailable")
        if path == "/api/dashboard":
            return self.json({"workflows": dashboard.manifest(), "configs": dashboard.configs(),
                              "planner_selection": self.server.planner_selection,
                              "maps": [provider for provider in IMAGERY
                                       if all((PUNE_MAPS / provider / name).is_file() for name in ("map.png", "metadata.json"))]})
        if path == "/api/dashboard/config":
            return self.json({"content": dashboard.config(query.get("name", [""])[0])})
        if path == "/api/dashboard/job":
            identifier = query.get("id", [None])[0]
            return self.json(dashboard.latest() if identifier is None else dashboard.job(identifier))
        if path == "/api/dashboard/artifacts":
            return self.json(dashboard.artifacts(query.get("path", ["outputs"])[0]))
        if path == "/api/dashboard/download":
            file = dashboard.path(query.get("path", [""])[0], ("outputs",))
            if not file.is_file():
                raise FileNotFoundError("Output file not found")
            with file.open("rb") as stream:
                return self.response(b"", "application/octet-stream", remaining=stream, attachment=file.name)
        raise FileNotFoundError("Dashboard endpoint not found")

    def dashboard_post(self, path, payload):
        dashboard = self.server.dashboard
        if dashboard is None:
            raise FileNotFoundError("Dashboard is unavailable")
        if path == "/api/dashboard/config":
            return self.json({"name": dashboard.save_config(payload)}, 201)
        if path == "/api/dashboard/job":
            return self.json({"id": dashboard.start(payload)}, 202)
        if path == "/api/dashboard/stop":
            identifier = payload.get("id")
            dashboard.cancel(identifier)
            return self.json({"id": identifier}, 202)
        if path == "/api/dashboard/planner":
            profile = payload.get("profile", "")
            source = payload.get("imagery", "profile")
            directory = payload.get("terrain_directory", "")
            if source not in (*IMAGERY, "profile", "custom"):
                raise ValueError("Choose a camera terrain source")
            profile_path = dashboard.path(profile, ("config",)) if profile else None
            if source == "custom":
                terrain = dashboard.path(directory, ("outputs", "assets"))
            else:
                terrain = PUNE_MAPS / source if source in IMAGERY else None
            missions = self.server.missions
            if missions is not None:
                missions.reap()
                if missions.active is not None:
                    raise ValueError("Finish the active flight before changing the mission setup")
            candidate = self.server.mission_factory(profile_path, terrain, use_launch=False)
            planner = candidate.planner()
            self.server.missions = candidate
            self.server.planner_selection = {"profile": profile, "imagery": source, "terrain_directory": directory}
            LOG.info("Mission setup applied: %s over %s", candidate.profile, candidate.terrain_path)
            return self.json(planner)
        raise FileNotFoundError("Dashboard endpoint not found")

    def do_GET(self):
        if not self.allowed_request():
            return self.json({"error": "unexpected Mission Control host or origin"}, 403)
        url = urlsplit(self.path)
        path = url.path
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/style.css": ("style.css", "text/css"), "/app.js": ("app.js", "text/javascript"),
                  "/dashboard.js": ("dashboard.js", "text/javascript"),
                  "/replay-embed.css": ("replay-embed.css", "text/css")}
        try:
            if path == "/playback.js":
                return self.response((ROOT / "visualization" / "playback.js").read_bytes(), "text/javascript")
            if path in static:
                name, mime = static[path]
                return self.response((UI / name).read_bytes(), mime)
            if path.startswith("/api/dashboard"):
                return self.dashboard_get(path, parse_qs(url.query))
            if path != "/map.png" and not path.startswith("/api/"):
                raise FileNotFoundError("Page not found")
            missions = self.server.get_missions()
            if path == "/map.png":
                missions.load_planner()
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
            match = re.fullmatch(r"/api/runs/([0-9a-f]{12})(?:/(track|replay|summary|map|map\.png))?", path)
            if match is None:
                raise FileNotFoundError("page not found")
            run_id, action = match.groups()
            status = missions.status(run_id)
            if action in ("map", "map.png"):
                image, sidecar = missions.recorded_map(run_id)
                if action == "map.png":
                    with image.open("rb") as stream:
                        return self.response(b"", "image/png", remaining=stream)
                return self.json({"map": read_json_object(sidecar, "recorded terrain metadata"),
                                  "launch": status["request"].get("launch_ne_m"),
                                  "url": ("/map.png" if missions.terrain is not None and
                                          image.resolve() == missions.terrain_path.resolve() else f"/api/runs/{run_id}/map.png")})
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
        except (KeyError, TypeError, ValueError) as exc:
            self.json({"error": str(exc)}, 400)
        except OSError as exc:
            LOG.error("Could not read a run: %s", exc)
            self.json({"error": "could not read the run"}, 500)

    def do_POST(self):
        if not self.allowed_request():
            return self.json({"error": "unexpected Mission Control host or origin"}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            dashboard_route = self.path.startswith("/api/dashboard/")
            if dashboard_route and self.headers.get("Origin") is None:
                return self.json({"error": "Dashboard changes require a same-origin request"}, 403)
            limit = 128 * 1024 if dashboard_route else 8192
            if self.headers.get_content_type() != "application/json" or not 1 <= size <= limit:
                raise ValueError(f"send a JSON object of at most {limit // 1024} KiB")
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError("send a JSON object")
            if dashboard_route:
                return self.dashboard_post(self.path, request)
            missions = self.server.get_missions()
            if self.path == "/api/runs":
                return self.json({"id": missions.start(request)}, 202)
            match = re.fullmatch(r"/api/runs/([0-9a-f]{12})/stop", self.path)
            if match:
                if match[1] != missions.active:
                    raise ValueError("this run is no longer active")
                missions.stop()
                return self.json({"id": match[1]}, 202)
            self.json({"error": "page not found"}, 404)
        except FileNotFoundError as exc:
            self.json({"error": str(exc)}, 404)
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
        def mission_factory(selected_profile=None, terrain=None, *, use_launch=True):
            return Missions(args.binary, output, args.base_port, profile=selected_profile or profile,
                            terrain_directory=terrain_directory if use_launch else terrain,
                            shutter_ms=args.shutter_ms)

        dashboard = Dashboard()
        with MissionHTTP(args.port, None, dashboard=dashboard, mission_factory=mission_factory) as server:
            address = server.forwarded_url or f"http://127.0.0.1:{server.server_port}"
            LOG.info("Open %s in your browser", address)
            LOG.info("Mission records: %s", output)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                LOG.info("Stopping Mission Control")
            finally:
                try:
                    dashboard.close()
                finally:
                    if server.missions is not None:
                        server.missions.close()
    except (OSError, ValueError) as exc:
        LOG.error("%s", exc)
        return 1
    return 0
