from contextlib import closing
from http.client import HTTPConnection
import json
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from cli_options import validate_arduplane_binary
from localization.global_position import GlobalPositionEstimate, _ratio_matches, _reciprocal_sift_pairs
from configuration import CameraEffectsConfig
from simulation.camera import BodyPose, Camera, CameraFrame
from simulation.camera_effects import capture_camera_frame
from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy
from simulation.dataset import CameraObservation
from simulation.terrain import Terrain
from sitl.__main__ import validate_reference_terrain
from sitl.camera_preview import encode_preview, record_frame
from sitl.protocol import ServoFrame, attitude_quaternion, sensor_datagram
from sitl.realtime import pace, resize_observation
from sitl.route import Mission, RouteProgress, flight_envelope
from sitl.vision import PoseVelocity, publish_pose
from control.missions import Missions
from control.server import MissionHTTP
from visualization.flight_replay import export_sitl_replay
from visualization.recordings import read_track


class SITLProtocolTests(unittest.TestCase):
    def test_pwm_packets_support_both_sizes_and_c172p_signs(self):
        for magic, channels in ((18458, 16), (29569, 32)):
            packet = struct.pack(f"<HHI{channels}H", magic, 100, 707,
                                 1600, 1750, 1660, 1250, *([0] * (channels - 4)))
            decoded = ServoFrame.decode(packet)
            self.assertEqual((decoded.rate_hz, decoded.index), (100, 707))
            self.assertEqual(decoded.aircraft_controls(), {
                "aileron": 0.2, "elevator": -0.5, "throttle": 0.66, "rudder": 0.5,
            })
            with self.assertRaisesRegex(ValueError, "invalid SITL"):
                ServoFrame.decode(packet[:-1])

    def test_sensor_datagram_uses_framed_json_and_si_values(self):
        state = SimpleNamespace(position_ned_m=(2, 4, -150), velocity_ned_mps=(40, 1, 0))
        fields = sensor_datagram(0.02, state, (1, 0, 0, 0), np.array([0, 0, -9.81]), (0.1, 0.2, 0.3))
        self.assertTrue(fields.startswith(b"\n") and fields.endswith(b"\n"))
        self.assertEqual(json.loads(fields), {"timestamp": 0.02, "position": [2, 4, -150],
                                             "velocity": [40, 1, 0], "quaternion": [1, 0, 0, 0],
                                             "imu": {"accel_body": [0, 0, -9.81], "gyro": [0.1, 0.2, 0.3]}})

    def test_quaternion_returns_wxyz_from_body_orientation(self):
        q = attitude_quaternion(rotation_rpy(0, 0, math.pi / 2))
        np.testing.assert_allclose(q, (math.sqrt(0.5), 0, 0, math.sqrt(0.5)))
        self.assertEqual(attitude_quaternion(np.eye(3)), (1, 0, 0, 0))

    def test_vision_sends_only_valid_estimates_in_ekf_frame(self):
        link = SimpleNamespace(mav=Mock())
        ids = SimpleNamespace(MAV_FRAME_LOCAL_FRD=20, MAV_FRAME_BODY_FRD=12, MAV_ESTIMATOR_TYPE_VISION=2)
        self.assertFalse(publish_pose(link, ids, GlobalPositionEstimate(0, 1, "rejected", None, None, {}), (0, 0, 0)))
        link.mav.odometry_send.assert_not_called()
        mount = (0.02, -0.01, 0.05)
        estimate = GlobalPositionEstimate(0, 1.25, "valid", (12, 13, -150),
                                          rotation_rpy(*mount) @ NADIR_CAMERA_TO_FRD, {})
        self.assertTrue(publish_pose(link, ids, estimate, mount, map_to_ekf=np.eye(3), ekf_offset=np.array([100, 0, 10])))
        values = link.mav.odometry_send.call_args.args
        self.assertEqual(values[:6], (1250000, 20, 12, 112, 13, -140))
        np.testing.assert_allclose(values[6], (1, 0, 0, 0))
        self.assertGreater(values[13][0], 0)


    def test_vision_velocity_fit_uses_camera_positions_and_resets_on_gaps(self):
        fitter = PoseVelocity()
        initial = GlobalPositionEstimate(0, 0.0, "valid", (0, 0, -150), NADIR_CAMERA_TO_FRD, {})
        second = GlobalPositionEstimate(1, 0.2, "valid", (6, 2, -150), NADIR_CAMERA_TO_FRD, {})
        third = GlobalPositionEstimate(2, 0.4, "valid", (12, 4, -150), NADIR_CAMERA_TO_FRD, {})
        self.assertIsNone(fitter.update(initial))
        self.assertIsNone(fitter.update(second))
        np.testing.assert_allclose(fitter.update(third), (30, 10, 0))
        self.assertIsNone(fitter.update(GlobalPositionEstimate(3, 0.6, "rejected", None, None, {})))
        self.assertIsNone(fitter.update(third))

    def test_publisher_rotates_velocity_and_uses_pose_only_during_reacquisition(self):
        link = SimpleNamespace(mav=Mock())
        ids = SimpleNamespace(MAV_FRAME_LOCAL_FRD=20, MAV_FRAME_BODY_FRD=12, MAV_ESTIMATOR_TYPE_VISION=2)
        attitude = rotation_rpy(0, 0, math.pi / 2)
        estimate = GlobalPositionEstimate(0, 1, "valid", (0, 0, -150), attitude @ NADIR_CAMERA_TO_FRD, {})
        self.assertTrue(publish_pose(link, ids, estimate, (0, 0, 0), use_vision_velocity=True))
        link.mav.odometry_send.assert_not_called()
        link.mav.vision_position_estimate_send.assert_called_once()
        publish_pose(link, ids, estimate, (0, 0, 0), velocity_ned=np.array([0., 32., 0.]), use_vision_velocity=True)
        np.testing.assert_allclose(link.mav.odometry_send.call_args.args[7:10], (32., 0., 0.), atol=1e-12)


class RealtimeTests(unittest.TestCase):
    def test_reference_maps_may_use_different_pixels_but_need_the_same_world_frame(self):
        pixels = np.zeros((4, 4), dtype=np.uint8)
        origin = {"datum": "WGS84", "latitude_deg": 18.6, "longitude_deg": 73.9, "ellipsoid_height_m": 0}
        metadata = {"geographic_origin": origin}
        camera = Terrain(pixels, 0.4, (0, 0), 0, 0, None, metadata=metadata)
        reference = Terrain(pixels + 10, 0.8, (1, -1), 0, 0.2, None, metadata=metadata)
        validate_reference_terrain(camera, reference)
        shifted = Terrain(pixels, 0.8, (1, -1), 2, 0, None, metadata=metadata)
        with self.assertRaisesRegex(ValueError, "ground-plane elevation"):
            validate_reference_terrain(camera, shifted)
        wrong_origin = {"geographic_origin": {**origin, "latitude_deg": 18.7}}
        shifted = Terrain(pixels, 0.8, (1, -1), 0, 0, None, metadata=wrong_origin)
        with self.assertRaisesRegex(ValueError, "WGS 84 NED origin"):
            validate_reference_terrain(camera, shifted)

    def test_clock_uses_absolute_deadlines_and_reports_lag(self):
        with (patch("sitl.realtime.perf_counter", side_effect=[100.005, 100.012, 100.032]),
              patch("sitl.realtime.sleep") as sleep):
            self.assertAlmostEqual(pace(100, 0.01), 0.002)
            self.assertAlmostEqual(pace(100, 0.02), 0.012)
            self.assertAlmostEqual(sleep.call_args.args[0], 0.005)
            sleep.assert_called_once()

    def test_resize_preserves_capture_time_and_calibrated_pixel_centers(self):
        image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        mask = np.ones((4, 4), dtype=bool)
        mask[0, 0] = False
        calibration = np.array([[20, 2, 1.5], [0, 22, 1.5], [0, 0, 1]])
        observation = CameraObservation(20, 0.2, CameraFrame(image, mask, "partial"), calibration)
        sampled = resize_observation(observation, 2)
        self.assertEqual((sampled.tick, sampled.timestamp_s), (20, 0.2))
        self.assertEqual(sampled.frame.image.shape, (2, 2, 3))
        np.testing.assert_array_equal(sampled.frame.valid_mask, [[False, True], [True, True]])
        np.testing.assert_allclose(sampled.intrinsic_matrix, [[10, 1, 0.5], [0, 11, 0.5], [0, 0, 1]])

    def test_vectorized_sift_ratio_matches_brute_force_including_ties(self):
        rng = np.random.default_rng(42)
        reference = rng.integers(0, 100, (28, 128)).astype(np.float32)
        frame = reference[:25] + rng.integers(-4, 5, (25, 128)).astype(np.float32)
        reference[27] = reference[0]
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        forward = _ratio_matches(matcher.knnMatch(frame, reference, k=2), 0.75)
        reverse = _ratio_matches(matcher.knnMatch(reference, frame, k=2), 0.75)
        pairs = [(q, m.trainIdx) for q, m in forward.items()
                 if m.trainIdx in reverse and reverse[m.trainIdx].trainIdx == q]
        self.assertEqual(len(pairs), 24)
        np.testing.assert_array_equal(_reciprocal_sift_pairs(frame, reference, 0.75), pairs)


class MissionHTTPTests(unittest.TestCase):
    def start_server(self, environment):
        self.missions = Mock()
        self.missions.planner.return_value = {"presets": {}}
        self.missions.start.return_value = "53e1e82e3433"
        with patch.dict("control.server.os.environ", environment, clear=True):
            server = self.enterContext(MissionHTTP(0, self.missions))
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def request(self, host, origin=None, *, start=False):
        headers = {"Host": host}
        if origin is not None:
            headers["Origin"] = origin
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=3)) as connection:
            if start:
                headers["Content-Type"] = "application/json"
                connection.request("POST", "/api/runs", "{}", headers)
            else:
                connection.request("GET", "/api/planner", headers=headers)
            with connection.getresponse() as response:
                return response.status, json.load(response)

    def test_allows_exact_codespaces_route_and_rejects_foreign_post_origins(self):
        self.start_server({"CODESPACES": "true", "CODESPACE_NAME": "visfly-test",
                           "GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN": "app.github.dev"})
        host = f"visfly-test-{self.port}.app.github.dev"
        origin = f"https://{host}"
        self.assertEqual(self.request(host), (200, {"presets": {}}))
        self.assertEqual(self.request(host, origin, start=True)[0], 202)
        self.assertEqual(self.request(f"localhost:{self.port}", origin, start=True)[0], 202)
        self.assertEqual(self.request(host, "https://another.example", start=True)[0], 403)
        self.assertEqual(self.request(host + ".another.example", origin, start=True)[0], 403)
        self.assertEqual(self.missions.start.call_count, 2)

    def test_regular_launch_keeps_the_loopback_host_policy(self):
        self.start_server({"CODESPACE_NAME": "visfly-test", "GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN": "app.github.dev"})
        self.assertEqual(self.request(f"localhost:{self.port}")[0], 200)
        self.assertEqual(self.request(f"visfly-test-{self.port}.app.github.dev")[0], 403)


class MissionTests(unittest.TestCase):
    def test_windows_rejects_a_linux_arduplane_binary(self):
        with TemporaryDirectory() as directory, patch("cli_options.sys", SimpleNamespace(platform="win32")):
            binary = Path(directory) / "arduplane.exe"
            binary.write_bytes(b"\x7fELF")
            with self.assertRaisesRegex(ValueError, "Expected a Windows ArduPlane executable"):
                validate_arduplane_binary(binary)
            binary.write_bytes(b"MZ")
            validate_arduplane_binary(binary)

    def test_windows_stop_signals_the_flight_group(self):
        output = Path(self.enterContext(TemporaryDirectory()))
        missions = Missions(output / "arduplane.exe", output, 6350)
        missions.active = "test-flight"
        missions.process = Mock()
        missions.process.poll.return_value = None
        missions.stopping = False
        with (patch("control.processes.sys", SimpleNamespace(platform="win32")),
              patch("control.processes.signal.CTRL_BREAK_EVENT", 1, create=True)):
            missions.stop()
            missions.stop()
        missions.process.send_signal.assert_called_once_with(1)
        missions.process.terminate.assert_not_called()
        self.assertTrue(missions.stopping)

    def test_windows_stop_kills_the_tree_without_a_console(self):
        output = Path(self.enterContext(TemporaryDirectory()))
        missions = Missions(output / "arduplane.exe", output, 6350)
        missions.active = "test-flight"
        missions.process = Mock(pid=123)
        missions.process.poll.return_value = None
        missions.process.send_signal.side_effect = OSError("no console")
        missions.stopping = False
        with (patch("control.processes.sys", SimpleNamespace(platform="win32")),
              patch("control.processes.signal.CTRL_BREAK_EVENT", 1, create=True),
              patch("control.processes.subprocess.run", return_value=SimpleNamespace(returncode=0)) as run):
            missions.stop()
        self.assertEqual(run.call_args.args[0], ["taskkill.exe", "/PID", "123", "/T", "/F"])
        self.assertTrue(missions.stopping)

    def test_camera_reconstruction_preserves_the_recorded_exposure(self):
        with TemporaryDirectory() as directory:
            missions = Missions.__new__(Missions)
            missions.output = Path(directory)
            missions.status = Mock(return_value={"state": "complete"})
            camera = Camera(32, 24, horizontal_fov_rad=math.radians(70))
            stripe = np.tile(np.array([0, 0, 255, 255], np.uint8), 60)
            terrain = Terrain(np.broadcast_to(stripe, (240, 240)), 1, (119.5, -119.5), 0, 0, None)
            pose = BodyPose((0, 0, -30), body_to_world=np.eye(3))
            velocity, angular = (0, 40, 0), (0, 0, 0)
            sample = {"t": 1, "ne": [0, 0], "down": -30, "basis": list(np.eye(3).ravel()),
                      "velocity_ned_mps": velocity, "angular_velocity_body_rad_s": angular}
            effects = CameraEffectsConfig(shutter_exposure_s=0.15)
            missions._recorded_camera = Mock(return_value=(terrain, camera, {100: sample}, effects, 42))

            jpeg = missions.camera_frame("0123456789ab", 100)
            expected = capture_camera_frame(camera, terrain, pose, effects, velocity_ned_mps=velocity,
                                            angular_velocity_body_rad_s=angular, seed=42, tick=100, timestamp_s=1)
            self.assertEqual(jpeg, encode_preview(expected))
            self.assertNotEqual(jpeg, encode_preview(camera.render(terrain, pose)))

    def test_replay_uses_the_recorded_terrain_when_the_planner_map_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_id = "0123456789ab"
            run = root / run_id
            run.mkdir()
            image, sidecar = root / "historical.png", root / "historical.json"
            self.assertTrue(cv2.imwrite(str(image), np.full((16, 16, 3), 96, np.uint8)))
            sidecar.write_text(json.dumps({
                "width_px": 16, "height_px": 16, "pixel_00_ne_m": [7.5, -7.5],
                "resolution_m_per_px": 1, "terrain_down_m": 0, "attribution": "Recorded provider",
            }))
            (run / "config.json").write_text(json.dumps({"dataset": {
                "terrain_image": str(image), "terrain_metadata": str(sidecar),
            }}))
            (run / "track.jsonl").write_text(json.dumps({
                "flight_s": 1, "ne": [0, 0], "down": -80, "basis": list(np.eye(3).ravel()),
                "estimate_ne": None, "vision_status": "pending", "waypoint": 0, "pose_age_s": None,
            }) + "\n")
            missions = Missions.__new__(Missions)
            missions.output = root
            missions.terrain_path = root / "current.png"
            missions.terrain_sidecar = root / "current.json"
            missions.status = Mock(return_value={"state": "complete", "request": {
                "waypoints_ne_m": [[0, 0]], "capture_radius_m": 45,
            }})

            replay = run / "flight_replay.html"
            replay.write_text("<html>Replay from an older viewer</html>", encoding="utf-8")
            regenerated = missions.replay(run_id).read_text()
            self.assertIn('"attribution":"Recorded provider"', regenerated)
            self.assertIn("function createSoftwareRenderer", regenerated)
            (run / "guidance.json").write_text(json.dumps({"waypoint_ne_m": [0, 0], "capture_radius_m": 45}))
            standalone = export_sitl_replay(run, run / "standalone.html").read_text()
            self.assertEqual(standalone, regenerated)
            image.unlink()
            self.assertEqual(missions.replay(run_id).read_text(), regenerated)

    def test_older_track_exposes_reconstructed_camera_at_the_recorded_pose(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run_id = "0123456789ab"
            run = root / run_id
            run.mkdir()
            settings = {"terrain_image": str(root / "map.png"), "terrain_metadata": str(root / "metadata.json"),
                        "camera_config": str(root / "camera.json")}
            (run / "config.json").write_text(json.dumps({"dataset": settings, "timestep_s": 0.01, "random_seed": 42}))
            (root / "camera.json").write_text(json.dumps({"width_px": 32, "height_px": 24, "horizontal_fov_deg": 70}))
            pose = {"t": 22.5, "flight_s": 1.5, "ne": [0, 0], "down": -100, "basis": list(np.eye(3).ravel())}
            original = (json.dumps(pose) + "\r\n").encode("utf-8")
            track = run / "track.jsonl"
            track.write_bytes(original)
            missions = Missions.__new__(Missions)
            missions.output = root
            missions.terrain_path = root / "map.png"
            missions.terrain_sidecar = (root / "metadata.json").resolve()
            missions.terrain = Terrain(np.full((240, 240, 3), 96, np.uint8), 1, (119.5, -119.5), 0, 0, None)
            missions.status = Mock(return_value={"state": "complete"})

            rows, cursor = missions.track(run_id, {"state": "complete"}, 0)
            self.assertEqual(rows[0]["camera"], {"tick": 2250, "t": 22.5, "reconstructed": True})
            self.assertEqual(cursor, len(original))
            jpeg = missions.camera_frame(run_id, 2250)
            pixels = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(pixels.shape, (24, 32, 3))
            np.testing.assert_allclose(pixels, 96, atol=1)
            self.assertEqual(track.read_bytes(), original)

    def test_camera_preview_preserves_sample_tick_coverage_and_dimensions(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            pixels = np.full((24, 32, 3), (32, 96, 192), dtype=np.uint8)
            mask = np.zeros((24, 32), dtype=bool)
            mask[:, :16] = True
            camera = CameraFrame(pixels, mask, "partial")
            result = record_frame(folder, 2350, 23.5, camera)
            self.assertEqual(result, {"tick": 2350, "t": 23.5, "status": "partial", "coverage": 0.5})
            self.assertEqual([path.name for path in folder.iterdir()], ["2350.jpg"])
            image = cv2.imread(str(folder / "2350.jpg"))
            self.assertEqual(image.shape, pixels.shape)
            np.testing.assert_allclose(image, pixels, atol=3)

    def test_encounters_are_ordered_and_invalid_routes_are_rejected(self):
        terrain = Mock()
        values = {"waypoints_ne_m": [[0, 0], [100, 0]], "capture_radius_m": 30,
                  "startup_timeout_s": 35, "vision_switch_after_launch_s": 8}
        progress = RouteProgress(Mission.parse(values, terrain))
        self.assertFalse(progress.update((100, 0), 2))
        self.assertTrue(progress.update((10, 0), 3))
        self.assertTrue(progress.update((100, 20), 4))
        self.assertIsNone(progress.target)
        self.assertEqual([event["time_s"] for event in progress.captures], [3, 4])
        with self.assertRaisesRegex(ValueError, "more than two capture radii"):
            Mission.parse({**values, "waypoints_ne_m": [[0, 0], [20, 0]]}, terrain)
        with self.assertRaisesRegex(ValueError, "finite"):
            Mission.parse({**values, "waypoints_ne_m": [[math.nan, 0]]}, terrain)

    def test_simulated_flight_guard_checks_clearance_speed_and_attitude(self):
        self.assertIsNone(flight_envelope(140, 30, 0.9, 0.1, 55))
        self.assertEqual(flight_envelope(50, 33, 0, 0, 55), "minimum terrain clearance")
        self.assertEqual(flight_envelope(140, 21, 0, 0, 55), "low true airspeed")
        self.assertEqual(flight_envelope(140, 33, math.radians(70), 0, 55), "excessive aircraft attitude")

    def test_live_cursor_preserves_partially_written_samples(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "track.jsonl"
            path.write_bytes(b'{"t":1}\n{"t":')
            first, cursor = read_track(path)
            self.assertEqual(first, [{"t": 1}])
            with path.open("ab") as stream:
                stream.write(b'2}\n')
            second, next_cursor = read_track(path, cursor)
            self.assertEqual(second, [{"t": 2}])
            self.assertEqual(next_cursor, path.stat().st_size)
