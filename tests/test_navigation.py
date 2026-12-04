import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from evaluation.navigation import score_route
from evaluation.turn_stress import analyze
from localization.fusion import FusionConfig
from localization.global_position import GlobalPositionEstimate
from navigation.closed_loop import ClosedLoopNavigation
from navigation.controller import NavigationConfig, WaypointController
from simulation.camera import CameraFrame
from simulation.coordinates import NADIR_CAMERA_TO_FRD, rotation_rpy
from simulation.dataset import CameraObservation
from simulation.imu import ImuObservation


class NavigationTests(unittest.TestCase):
    def test_stress_metrics_pair_camera_bank_and_fix_at_the_capture_tick(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            mount_roll = math.radians(3)
            (run / "metadata.json").write_text(json.dumps({
                "schema_version": 1,
                "camera": {"mount_rpy_rad": (mount_roll, 0, 0), "width_px": 20, "height_px": 10, "count": 2},
            }))
            with (run / "ground_truth.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("timestamp_s", "north_m", "east_m", "down_m", "roll_rad",
                                 *(f"body_to_world_{i}{j}" for i in range(3) for j in range(3))))
                for time, bank in ((0, 0), (0.25, math.radians(40))):
                    writer.writerow((time, 0, 0, -110, bank, *rotation_rpy(bank, 0, 0).ravel()))
            (run / "camera.csv").write_text("timestamp_s,status,valid_pixels\n0,valid,200\n0.25,partial,120\n")
            (run / "navigation.csv").write_text(
                "timestamp_s,vision_status,north_m,east_m,down_m,fix_age_s\n"
                "0,initialized,0,0,-110,0\n0.25,insufficient_matches,1,0,-110,0.25\n")
            (run / "navigation_summary.json").write_text(json.dumps({
                "command_counts": {"tracking": 2}, "truth_confirmed_captures": 0, "waypoints": [],
                "max_abs_height_error_m": 0, "navigation_position_rmse_m": math.sqrt(0.5),
            }))
            summary, samples = analyze(run, 35)
        self.assertAlmostEqual(summary["peak_camera_off_nadir_deg"], 43)
        self.assertEqual(summary["below_bank_threshold"]["accepted_fixes"], 1)
        self.assertEqual(summary["at_or_above_bank_threshold"]["accepted_fixes"], 0)
        self.assertEqual(summary["at_or_above_bank_threshold"]["mean_valid_coverage_fraction"], 0.6)
        self.assertAlmostEqual(samples[1]["position_error_m"], 1)

    def test_capture_order_and_final_outbound_course(self):
        config = NavigationConfig(((60, 0), (120, 60), (180, 120)), -180)
        controller = WaypointController(config)

        def command(point):
            return controller.command((*point, -180), (45, 0, 0), np.eye(3), (0, 0, 0), 0)

        self.assertIsNone(command((120, 60)).reached_waypoint)
        for index, point in enumerate(config.waypoints_ne_m):
            self.assertEqual(command(point).reached_waypoint, index)
        final = command((230, 140))
        self.assertEqual(final.status, "route_complete")
        self.assertEqual(final.desired_course_rad, math.pi / 4)

    def test_lookahead_turns_before_capturing_first_waypoint(self):
        config = NavigationConfig(((90, 0), (150, 60)), -180, lookahead_m=70)
        controller = WaypointController(config)
        first = controller.command((0, 0, -180), (45, 0, 0), np.eye(3), (0, 0, 0), 0)
        ahead = controller.command((45, 0, -180), (45, 0, 0), np.eye(3), (0, 0, 0), 0)
        self.assertEqual(first.desired_course_rad, 0)
        self.assertIsNone(ahead.reached_waypoint)
        self.assertGreater(ahead.desired_course_rad, 0)
        self.assertGreater(ahead.aileron_offset, 0)

    def test_control_limits_course_wrap_and_height_sign(self):
        # Current course is +179 degrees, target is -179 degrees.
        course = math.radians(179)
        velocity = (45 * math.cos(course), 45 * math.sin(course), 0)
        config = NavigationConfig(((-90, -1.57), (-180, -3.14)), -182, nominal_pitch_deg=0,
                                  max_elevator_offset=0.025)
        controller = WaypointController(config)
        below = controller.command((0, 0, -170), velocity, np.eye(3), (0, 0, 0), 0)
        self.assertGreater(below.aileron_offset, 0)
        expected_bank = math.atan(config.course_gain * 45**2 * 2 * math.sin(below.desired_course_rad - course)
                                  / config.lookahead_m / 9.80665)
        self.assertAlmostEqual(below.aileron_offset, config.roll_gain * expected_bank)
        self.assertEqual(below.elevator_offset, -config.max_elevator_offset)
        above = controller.command((0, 0, -194), velocity, np.eye(3), (0, 0, 0), 0)
        self.assertEqual(above.elevator_offset, config.max_elevator_offset)

    def test_stale_fix_and_low_speed_never_advance_route(self):
        config = NavigationConfig(((60, 0), (120, 0)), -180)
        controller = WaypointController(config)
        below = controller.command((60, 0, -180), (45, 0, 0), np.eye(3), (0, 0, 0), 2)
        self.assertEqual((below.status, below.aileron_offset, below.elevator_offset), ("trim_stale_fix", 0, 0))
        slow = controller.command((60, 0, -180), (0, 2, 0), np.eye(3), (0, 0, 0), 0)
        self.assertEqual(slow.status, "trim_low_ground_speed")
        self.assertEqual(controller.next_waypoint, 0)

    def test_invalid_capture_geometry_rejected(self):
        with self.assertRaisesRegex(ValueError, "capture areas"):
            NavigationConfig(((0, 0), (10, 10)), -180)

    def test_capture_is_confirmed_only_at_the_reported_time(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            truth = folder / "ground_truth.csv"
            truth.write_text("timestamp_s,north_m,east_m,down_m\n0,0,0,-180\n1,40,0,-180\n2,100,0,-180\n")
            controls = folder / "navigation.csv"
            controls.write_text(
                "timestamp_s,north_m,east_m,down_m,reached_waypoint\n0,40,0,-180,0\n2,100,0,-180,1\n")
            result = score_route(folder, controls, ((40, 0), (100, 0)), -180, 10)
        self.assertTrue(result["completed_in_estimator"])
        self.assertEqual(result["truth_visited_waypoints"], 2)
        self.assertEqual(result["truth_confirmed_captures"], 1)
        self.assertEqual(result["waypoints"][0]["true_distance_at_capture_m"], 40)

    def test_observation_only_loop_initializes_coasts_and_disengages(self):
        config = FusionConfig(initial_velocity_ned_mps=(45, 0, 0), camera_outages_s=((0.05, 1.0),))
        localizer = Mock()
        localizer.estimate.return_value = GlobalPositionEstimate(
            0, 0.0, "valid", (0, 0, -180), NADIR_CAMERA_TO_FRD, {})
        controller = WaypointController(NavigationConfig(((60, 0), (120, 0)), -180, maximum_fix_age_s=0.12))
        loop = ClosedLoopNavigation(localizer, config, controller, NADIR_CAMERA_TO_FRD, np.eye(3), (0, 0, 0))

        def imu(tick: int):
            loop.observe_imu(ImuObservation(tick, tick / 100, (0, 0, -config.gravity_mps2), (0, 0, 0)))

        def camera(tick: int):
            frame = CameraFrame(np.zeros((1, 1), dtype=np.uint8), np.ones((1, 1), dtype=bool), "valid")
            loop.observe_camera(CameraObservation(tick, tick / 100, frame, np.eye(3)))

        self.assertEqual(loop.update(0)[0].status, "trim_awaiting_vision")
        imu(0)
        camera(0)
        self.assertEqual(loop.update(0)[0].status, "tracking")
        imu(5)
        camera(5)
        command, estimate = loop.update(0.075)
        self.assertEqual(loop.vision_status, "withheld")
        localizer.estimate.assert_called_once()
        self.assertEqual(command.status, "tracking")
        np.testing.assert_allclose(estimate.position_ned_m, (3.375, 0, -180), atol=1e-12)
        imu(10)
        self.assertEqual(loop.update(0.15)[0].status, "trim_stale_fix")
        with self.assertRaisesRegex(ValueError, "IMU gap"):
            loop.update(0.23)
