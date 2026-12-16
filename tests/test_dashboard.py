from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from cli_options import CONFIG
from control.missions import Missions
from control.processes import ChildProgress
from control.workflows import Dashboard
from control.server import MissionHTTP


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for name in ("config", "outputs", "assets"):
            (self.root / name).mkdir()
        (self.root / "config" / "example.json").write_text('{"duration_s": 1}', encoding="utf-8")
        (self.root / "config" / "preferences.json").write_bytes((CONFIG / "preferences.json").read_bytes())
        self.dashboard = Dashboard(self.root)

    def test_child_progress_relays_complete_messages_once_and_keeps_the_raw_log(self):
        path = self.root / "outputs" / "child.log"
        start = b"raw tool output\nINFO Preparing terrain\nWARNING Half"
        path.write_bytes(start)
        progress = ChildProgress("Workflow test", path)
        with self.assertLogs("control.processes", level="INFO") as messages:
            progress.relay()
            with path.open("ab") as stream:
                stream.write(b"way\nERROR Tile failed\n")
            progress.relay()
            progress.relay()
        self.assertEqual(messages.output, ["INFO:control.processes:Workflow test | Preparing terrain",
                                           "WARNING:control.processes:Workflow test | Halfway",
                                           "ERROR:control.processes:Workflow test | Tile failed"])
        self.assertEqual(path.read_bytes(), start + b"way\nERROR Tile failed\n")

    def test_workflow_arguments_use_the_existing_cli_and_confine_inputs(self):
        command = self.dashboard.command("flight", {
            "route": "straight", "config": "config/example.json", "source": "gps",
            "measure-vision": True, "record-camera-preview": False, "shutter-ms": "2.5",
        })
        self.assertEqual(command[1:], ["-m", "visfly", "fly", "--route=straight",
                                       f"--config={self.root / 'config/example.json'}", "--source=gps",
                                       "--measure-vision", "--shutter-ms=2.5"])
        self.assertEqual(self.dashboard.command("map", {"provider": "google"})[1:], ["-m", "visfly", "fetch-map", "google"])
        for workflow, values in (("flight", {"binary": "/bin/sh"}),
                                 ("dataset", {"config": "config/../../outside.json"}),
                                 ("demo", {"output-dir": "config"}),
                                 ("map", {"provider": "--help"})):
            with self.subTest(workflow=workflow, values=values), self.assertRaises(ValueError):
                self.dashboard.command(workflow, values)

    def test_benchmark_plan_cannot_replace_the_executable(self):
        (self.root / "outputs" / "plan.json").write_text(json.dumps({"binary": "other"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "installed ArduPlane"):
            self.dashboard.command("benchmark", {"plan": "outputs/plan.json"})

    def custom_terrain_form(self):
        workflow = next(item for item in self.dashboard.manifest() if item["id"] == "map-custom")
        values = {option["name"]: str(option["default"]) for option in workflow["fields"]}
        values.update({"provider": "google", "output-dir": "outputs/terrain/custom", "north": "37.01",
                       "west": "-122.01", "south": "36.99", "east": "-121.99", "origin-latitude": "37",
                       "origin-longitude": "-122", "origin-height": "12.5", "zoom": "17", "tile-size": "256",
                       "width": "512", "height": "384", "resolution": "0.75", "terrain-down": "2"})
        return values

    def test_custom_terrain_writes_selected_settings_and_runs_the_existing_importer(self):
        preset = self.root / "config" / "preferences.json"
        before = preset.read_bytes()
        with patch("control.processes.subprocess.Popen") as launch:
            identifier = self.dashboard.start({"workflow": "map-custom", "values": self.custom_terrain_form()})
        path = self.dashboard.job_path(identifier, "terrain.json")
        settings = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(settings["northwest"], [37.01, -122.01])
        self.assertEqual(settings["southeast"], [36.99, -121.99])
        self.assertEqual(settings["geographic_origin"], {"datum": "WGS84", "latitude_deg": 37,
                                                         "longitude_deg": -122, "ellipsoid_height_m": 12.5})
        self.assertEqual([settings[key] for key in ("zoom", "width_px", "height_px", "resolution_m_per_px", "terrain_down_m")],
                         [17, 512, 384, 0.75, 2])
        self.assertEqual(launch.call_args.args[0][-6:],
                         ["--config", str(path), "--provider", "google", "--output-dir",
                          str(self.root / "outputs/terrain/custom")])
        self.assertEqual(preset.read_bytes(), before)
        launch.return_value.poll.return_value = 0
        self.assertEqual(self.dashboard.latest()["id"], identifier)

    def test_custom_terrain_rejects_invalid_bounds_or_origin_before_starting_a_job(self):
        for overrides, problem in (({"north": "36.5"}, "northwest-to-southeast"),
                                   ({"origin-latitude": "36"}, "origin inside the bounds"),
                                   ({"zoom": "19.5"}, "whole number"),
                                   ({"output-dir": "outputs"}, "already exists")):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, problem):
                self.dashboard.start({"workflow": "map-custom", "values": {**self.custom_terrain_form(), **overrides}})
        self.assertFalse(self.dashboard.jobs.exists())

    def test_config_copies_leave_the_preset_intact(self):
        name = self.dashboard.save_config({"name": "example.json", "content": '{"duration_s": 2}'})
        self.assertEqual(name, "dashboard-example.json")
        self.assertEqual(json.loads(self.dashboard.config(name)), {"duration_s": 2})
        self.assertEqual(json.loads(self.dashboard.config("example.json")), {"duration_s": 1})
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.dashboard.save_config({"name": "example.json", "content": "{}"})
        with self.assertRaisesRegex(ValueError, "Invalid JSON number"):
            self.dashboard.save_config({"name": "bad.json", "content": '{"duration_s": NaN}'})

    def test_dashboard_remains_available_without_mission_assets(self):
        def missing():
            raise FileNotFoundError("terrain unavailable")

        server = self.enterContext(MissionHTTP(0, None, dashboard=self.dashboard, mission_factory=missing))
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"

        def request(path, body=None, *, include_origin=True):
            headers = {"Origin": origin} if include_origin else {}
            with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=3)) as connection:
                if body is None:
                    connection.request("GET", path, headers=headers)
                else:
                    headers["Content-Type"] = "application/json"
                    connection.request("POST", path, json.dumps(body), headers)
                with connection.getresponse() as response:
                    return response.status, response.read()

        self.assertEqual(request("/api/planner")[0], 404)
        self.assertIn(b"Generate a simulation dataset", request("/api/dashboard")[1])
        payload = {"name": "spare.json", "content": "{}"}
        self.assertEqual(request("/api/dashboard/config", payload, include_origin=False)[0], 403)
        self.assertEqual(request("/api/dashboard/config", payload)[0], 201)
        self.assertEqual(request("/api/dashboard/download?path=config%2Fexample.json")[0], 400)
        (self.root / "outputs" / "report.csv").write_bytes(b"metric,value\n")
        self.assertEqual(request("/api/dashboard/download?path=outputs%2Freport.csv"), (200, b"metric,value\n"))

    def test_planner_can_switch_to_a_custom_terrain_and_profile_in_the_browser(self):
        terrain = self.root / "outputs" / "custom"
        terrain.mkdir()
        assets = CONFIG.parent / "assets" / "terrain"
        copyfile(assets / "demo.png", terrain / "map.png")
        copyfile(assets / "demo.json", terrain / "metadata.json")
        profile = self.root / "config" / "chosen.json"
        copyfile(CONFIG / "dataset_demo.json", profile)
        output = self.root / "outputs" / "history"

        def factory(selected_profile=None, selected_terrain=None, *, use_launch=True):
            return Missions(self.root / "arduplane", output, 6350,
                            profile=selected_profile or profile, terrain_directory=selected_terrain)

        server = self.enterContext(MissionHTTP(0, None, dashboard=self.dashboard, mission_factory=factory))
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        origin = f"http://127.0.0.1:{server.server_port}"
        headers = {"Origin": origin, "Content-Type": "application/json"}
        selection = {"profile": "config/chosen.json", "imagery": "custom", "terrain_directory": "outputs/custom"}
        with closing(HTTPConnection("127.0.0.1", server.server_port, timeout=3)) as connection:
            connection.request("POST", "/api/dashboard/planner", json.dumps(selection), headers)
            with connection.getresponse() as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response)["aircraft_model"], "c172p")
            connection.request("POST", "/api/dashboard/planner",
                               json.dumps({**selection, "terrain_directory": "outputs/missing"}), headers)
            with connection.getresponse() as response:
                self.assertEqual(response.status, 404)
                response.read()
            connection.request("GET", "/map.png")
            with connection.getresponse() as response:
                self.assertEqual(response.read(), (terrain / "map.png").read_bytes())
        self.assertEqual(server.planner_selection, selection)
