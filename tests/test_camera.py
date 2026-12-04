import json
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from simulation.camera import BodyPose, Camera
from simulation.terrain import Terrain


LEVEL = BodyPose((0, 0, -2), (0, 0, 0))
INTRINSICS = np.array(((4, 0, 2), (0, 4, 2), (0, 0, 1)))


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        row, column = np.indices((21, 21))
        self.pattern = (9 * row + 3 * column).astype(np.uint8)
        self.camera = Camera(5, 5, intrinsic_matrix=INTRINSICS)

    def load_terrain(self, image=None, **settings):
        image = self.pattern if image is None else image
        raster = self.root / "map.png"
        self.assertTrue(cv2.imwrite(str(raster), image))
        metadata = self.root / "metadata.json"
        metadata.write_text(json.dumps({
            "width_px": image.shape[1], "height_px": image.shape[0], "resolution_m_per_px": 1,
            "pixel_00_ne_m": [10, -10], "terrain_down_m": 2, **settings,
        }), encoding="utf-8")
        return Terrain.load(raster, metadata)

    def test_nadir_frame_samples_expected_checkerboard_crop(self):
        row, column = np.indices(self.pattern.shape)
        checker = ((row + column) % 2 * 255).astype(np.uint8)
        terrain = self.load_terrain(checker)
        frame = self.camera.render(terrain, LEVEL)

        self.assertEqual(frame.status, "valid")
        self.assertEqual(frame.valid_mask.dtype, np.dtype(bool))
        self.assertTrue(frame.valid_mask.all())
        np.testing.assert_array_equal(frame.image, checker[8:13, 8:13])
        self.assertEqual(frame.image[0, 0], 0)
        self.assertTrue(frame.valid_mask[0, 0])

    def test_camera_at_higher_altitude_covers_twice_the_ground_width(self):
        terrain = self.load_terrain()
        high = BodyPose((0, 0, -6), (0, 0, 0))
        frame = self.camera.render(terrain, high)

        self.assertEqual(frame.status, "valid")
        self.assertEqual(frame.image.shape, (5, 5))
        np.testing.assert_array_equal(frame.image, self.pattern[6:15:2, 6:15:2])
        self.assertEqual(self.camera.project_world_point(LEVEL, (0, 2, 2)), (4, 2))
        self.assertEqual(self.camera.project_world_point(high, (0, 2, 2)), (3, 2))

    def test_translation_changes_crop_and_feature_coordinates(self):
        terrain = self.load_terrain()
        translated = BodyPose((2, 3, -2), (0, 0, 0))
        frame = self.camera.render(terrain, translated)

        np.testing.assert_array_equal(frame.image, self.pattern[6:11, 11:16])
        self.assertEqual(self.camera.project_world_point(translated, (2, 3, 2)), (2, 2))
        self.assertEqual(self.camera.project_world_point(translated, (0, 0, 2)), (-1, 4))

    def test_yaw_rotates_frame_through_expected_quarter_turn(self):
        terrain = self.load_terrain()
        yawed = BodyPose(LEVEL.position_ned_m, (0, 0, math.pi / 2))
        frame = self.camera.render(terrain, yawed)

        np.testing.assert_array_equal(frame.image, np.rot90(self.pattern[8:13, 8:13]))
        np.testing.assert_allclose(self.camera.project_world_point(yawed, (1, 0, 2)), (1, 2), atol=1e-12)

    def test_roll_and_pitch_shift_boresight_and_change_perspective(self):
        terrain = self.load_terrain()
        tilt = math.atan(0.5)
        rolled = BodyPose(LEVEL.position_ned_m, (tilt, 0, 0))
        pitched = BodyPose(LEVEL.position_ned_m, (0, tilt, 0))

        self.assertEqual(self.camera.render(terrain, rolled).image[2, 2], self.pattern[10, 8])
        self.assertEqual(self.camera.render(terrain, pitched).image[2, 2], self.pattern[8, 10])
        for pose, boresight, origin_pixel in ((rolled, (0, -2, 2), (4, 2)), (pitched, (2, 0, 2), (2, 4))):
            with self.subTest(pose=pose):
                np.testing.assert_allclose(self.camera.project_world_point(pose, boresight), (2, 2), atol=1e-12)
                np.testing.assert_allclose(self.camera.project_world_point(pose, (0, 0, 2)), origin_pixel, atol=1e-12)

        # Under pitch, the two ground intervals of one metre project to different lengths.
        rows = [self.camera.project_world_point(pitched, (north, 0, 2))[1] for north in (3, 2, 1)]
        self.assertAlmostEqual(rows[1] - rows[0], 4 / 5.5)
        self.assertAlmostEqual(rows[2] - rows[1], 4 / 4.5)

    def test_fixed_mount_and_terrain_rotation(self):
        terrain = self.load_terrain(rotation_clockwise_deg=90, pixel_00_ne_m=[10, 10])
        level = self.camera.render(terrain, LEVEL)
        np.testing.assert_array_equal(level.image, np.rot90(self.pattern[8:13, 8:13], -1))

        mounted = Camera(5, 5, intrinsic_matrix=INTRINSICS, mount_rpy_rad=(0, 0, math.pi / 2))
        reference = self.camera.render(terrain, BodyPose(LEVEL.position_ned_m, (0, 0, math.pi / 2)))
        np.testing.assert_array_equal(mounted.render(terrain, LEVEL).image, reference.image)

    def test_combined_body_rotation_uses_yaw_pitch_roll_order(self):
        pose = BodyPose(LEVEL.position_ned_m, (math.pi / 6, math.pi / 6, math.pi / 2))
        # The rotated optical axis is (1/2, sqrt(3)/4, 3/4) in world NED.
        ground = (8 / 3, 4 * math.sqrt(3) / 3, 2)

        np.testing.assert_allclose(self.camera.project_world_point(pose, ground), (2, 2), atol=1e-12)

    def test_mask_handles_raster_boundary(self):
        terrain = self.load_terrain()
        frame = self.camera.render(terrain, BodyPose((0, 10, -2), (0, 0, 0)))

        self.assertEqual(frame.status, "partial")
        self.assertTrue(frame.valid_mask[:, :3].all())
        self.assertFalse(frame.valid_mask[:, 3:].any())
        np.testing.assert_array_equal(frame.image[:, :3], self.pattern[8:13, 18:21])
        self.assertFalse(frame.image[:, 3:].any())

    def test_mask_handles_horizon_and_parallel_rays(self):
        terrain = self.load_terrain()
        frame = self.camera.render(terrain, BodyPose((-8, 0, 1), (0, math.pi / 2, 0)))

        self.assertEqual(frame.status, "partial")
        self.assertFalse(frame.valid_mask[:3].any())
        self.assertTrue(frame.valid_mask[3:].all())
        self.assertFalse(frame.image[:3].any())

    def test_wholly_invalid_views_keep_output_shape_and_reason(self):
        terrain = self.load_terrain(cv2.cvtColor(self.pattern, cv2.COLOR_GRAY2BGR))
        cases = (
            (BodyPose((0, 0, -2), (math.pi, 0, 0)), "no_ground_intersection"),
            (BodyPose((0, 100, -2), (0, 0, 0)), "outside_terrain"),
            (BodyPose((0, 0, 2), (0, 0, 0)), "at_or_below_terrain"),
            (BodyPose((0, 0, 3), (0, 0, 0)), "at_or_below_terrain"),
        )
        for pose, status in cases:
            with self.subTest(status=status, pose=pose):
                frame = self.camera.render(terrain, pose)
                self.assertEqual(frame.status, status)
                self.assertEqual(frame.image.shape, (5, 5, 3))
                self.assertEqual(frame.valid_mask.shape, (5, 5))
                self.assertFalse(frame.valid_mask.any())
                self.assertFalse(frame.image.any())

    def test_rejects_invalid_geometry(self):
        terrain = self.load_terrain()

        with self.assertRaisesRegex(ValueError, "intrinsic matrix.*singular"):
            Camera(5, 5, intrinsic_matrix=np.diag((1e-15, 4, 1)))
        with self.assertRaisesRegex(ValueError, "positive focal lengths"):
            Camera(5, 5, intrinsic_matrix=np.diag((0, 4, 1)))
        with self.assertRaisesRegex(ValueError, "numerically singular"):
            Camera(5, 5, horizontal_fov_rad=5e-324)
        with self.assertRaisesRegex(ValueError, "camera-to-plane distance is numerically invalid"):
            self.camera.render(terrain, BodyPose((0, 0, 2 - 1e-10), (0, 0, 0)))
        with self.assertRaisesRegex(ValueError, "attitude_rpy_rad.*finite"):
            self.camera.render(terrain, BodyPose(LEVEL.position_ned_m, (0, math.nan, 0)))
        with self.assertRaisesRegex(ValueError, "must be in front of the camera"):
            self.camera.project_world_point(LEVEL, (0, 0, -3))

    def test_loads_field_of_view_config_and_explicit_skewed_intrinsics(self):
        root = Path(__file__).resolve().parents[1]
        camera = Camera.load(root / "config" / "camera.json")
        focal = 160 / math.tan(math.radians(35))
        np.testing.assert_allclose(camera.intrinsic_matrix, ((focal, 0, 159.5), (0, focal, 119.5), (0, 0, 1)))
        terrain = self.load_terrain()
        frame = camera.render(terrain, LEVEL)
        self.assertEqual(frame.image.shape, (240, 320))
        self.assertEqual(frame.valid_mask.shape, (240, 320))
        self.assertTrue(frame.valid_mask.all())

        path = self.root / "camera.json"
        settings = {"width_px": 5, "height_px": 3, "intrinsic_matrix": [[5, 1, 2], [0, 6, 2], [0, 0, 1]]}
        path.write_text(json.dumps(settings), encoding="utf-8")
        calibrated = Camera.load(path)
        self.assertEqual(calibrated.project_world_point(LEVEL, (-1, 1, 2)), (3.5, 3.5))

        path.write_text(json.dumps({**settings, "horizontal_fov_deg": 90}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "specify exactly one"):
            Camera.load(path)
