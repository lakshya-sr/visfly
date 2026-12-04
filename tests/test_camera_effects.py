import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from configuration import CameraEffectsConfig, load_config
from simulation.camera import CameraFrame
from simulation.camera_effects import apply_camera_effects


class CameraEffectsTests(unittest.TestCase):
    def frame(self, image, mask=None):
        if mask is None:
            mask = np.ones(image.shape[:2], dtype=bool)
        status = "valid" if mask.all() else "partial" if mask.any() else "outside_terrain"
        return CameraFrame(image, mask, status)

    def apply_effects(self, frame, *, seed=42, tick=7, timestamp_s=0.0, **settings):
        return apply_camera_effects(frame, CameraEffectsConfig(**settings), seed=seed, tick=tick, timestamp_s=timestamp_s)

    def test_disabled_effects_return_the_original_frame(self):
        source = self.frame(np.arange(36, dtype=np.uint8).reshape(6, 6))
        self.assertIs(self.apply_effects(source), source)
        self.assertIs(self.apply_effects(source, motion_angle_deg=40), source)
        self.assertIs(self.apply_effects(source, lighting_gradient_angle_deg=30, lighting_period_s=4), source)

    def test_exposure_uses_simulation_time_and_seed(self):
        source = self.frame(np.full((8, 8), 100, dtype=np.uint8))
        def level(t, seed=42, tick=7):
            return int(self.apply_effects(source, exposure_variation_ev=1, lighting_period_s=4,
                                          timestamp_s=t, seed=seed, tick=tick).image[0, 0])

        levels = [level(t / 4) for t in range(16)]
        self.assertLess(min(levels), 80)
        self.assertGreater(max(levels), 125)
        self.assertEqual(level(0.75), level(4.75))
        self.assertEqual(level(0.75), level(0.75, tick=123))
        self.assertNotEqual(levels, [level(t / 4, seed=43) for t in range(16)])
        self.assertLessEqual(abs(level(0.75) - level(0.76)), 2)

    def test_white_balance_moves_between_warm_and_cool_without_changing_green(self):
        source = self.frame(np.full((8, 8, 3), 128, dtype=np.uint8))
        settings = {"white_balance_variation": 0.4, "lighting_period_s": 4}
        channels = [self.apply_effects(source, timestamp_s=t, **settings).image[0, 0].astype(int)
                    for t in (0, 1, 2, 3)]
        balance = [red - blue for blue, green, red in channels]
        self.assertGreater(max(balance), 25)
        self.assertLess(min(balance), -25)
        self.assertTrue(all(green == 128 for _, green, _ in channels))
        gray = self.frame(source.image[:, :, 0])
        np.testing.assert_array_equal(self.apply_effects(gray, **settings).image, gray.image)

    def test_lighting_gradient_follows_image_axes_and_preserves_the_mask(self):
        mask = np.ones((7, 7), dtype=bool)
        mask[0, 0] = False
        source = self.frame(np.full((7, 7, 3), 100, dtype=np.uint8), mask)
        horizontal = self.apply_effects(source, lighting_gradient_strength=0.5)
        vertical = self.apply_effects(source, lighting_gradient_strength=0.5, lighting_gradient_angle_deg=90)
        self.assertIs(horizontal.valid_mask, mask)
        self.assertEqual(horizontal.status, "partial")
        self.assertEqual(int(horizontal.image[0, 0, 0]), 0)
        self.assertTrue(np.all(source.image == 100))
        self.assertLess(horizontal.image[3, 0, 0], horizontal.image[3, -1, 0])
        self.assertEqual(horizontal.image[1, 3, 0], horizontal.image[-1, 3, 0])
        np.testing.assert_array_equal(horizontal.image, vertical.image.transpose(1, 0, 2))

    def test_gaussian_noise_reproducibility_and_strength(self):
        source = self.frame(np.full((64, 96, 3), 127, dtype=np.uint8))
        small = self.apply_effects(source, noise_std_dn=5).image
        big = self.apply_effects(source, noise_std_dn=15).image

        np.testing.assert_array_equal(self.apply_effects(source, noise_std_dn=5).image, small)
        self.assertFalse(np.array_equal(self.apply_effects(source, noise_std_dn=5, seed=43).image, small))
        self.assertFalse(np.array_equal(self.apply_effects(source, noise_std_dn=5, tick=8).image, small))
        self.assertAlmostEqual(float(small.std()), 5, delta=0.3)
        self.assertAlmostEqual(float(big.std()), 15, delta=0.9)
        self.assertTrue((source.image == 127).all())

    def test_brightness_varies_by_tick_and_uses_an_independent_random_stream(self):
        source = self.frame(np.full((12, 12), 120, dtype=np.uint8))
        offsets = []
        for tick in range(6):
            brightness = self.apply_effects(source, tick=tick, brightness_range_dn=10).image.astype(int)
            noise = self.apply_effects(source, tick=tick, noise_std_dn=7).image.astype(int)
            combined = self.apply_effects(source, tick=tick, brightness_range_dn=10, noise_std_dn=7).image.astype(int)
            offset = int(brightness[0, 0] - 120)
            self.assertTrue((brightness - 120 == offset).all())
            self.assertLessEqual(int(np.max(np.abs(combined - noise - offset))), 1)
            offsets.append(offset)
        self.assertGreater(len(set(offsets)), 1)

    def test_contrast_varies_about_mid_gray(self):
        source = self.frame(np.array([[40, 128, 215]], dtype=np.uint8))
        spans = []
        for tick in range(6):
            low, center, high = self.apply_effects(source, tick=tick, contrast_range=0.5).image[0].astype(int)
            self.assertEqual(center, 128)
            self.assertEqual(low + high, 255)
            spans.append(high - low)
        self.assertGreater(len(set(spans)), 1)
        self.assertTrue(all(87 <= span <= 255 for span in spans))

    def test_gaussian_blur_spreads_the_impulse_with_strength(self):
        image = np.zeros((21, 21), dtype=np.uint8)
        image[10, 10] = 255
        source = self.frame(image)
        narrow = self.apply_effects(source, gaussian_sigma_px=0.65).image
        wide = self.apply_effects(source, gaussian_sigma_px=2.5).image

        self.assertGreater(narrow[10, 10], wide[10, 10])
        self.assertGreater(wide[10, 13], narrow[10, 13])
        self.assertEqual(wide[10, 13], wide[13, 10])

    def test_motion_blur_preserves_direction_and_responds_to_length(self):
        image = np.zeros((15, 15), dtype=np.uint8)
        image[7, 7] = 255
        source = self.frame(image)
        horizontal = self.apply_effects(source, motion_length_px=5).image
        vertical = self.apply_effects(source, motion_length_px=5, motion_angle_deg=90).image
        long = self.apply_effects(source, motion_length_px=9).image

        np.testing.assert_array_equal(horizontal[7, 5:10], [51] * 5)
        np.testing.assert_array_equal(vertical, horizontal.T)
        self.assertEqual(np.count_nonzero(horizontal), 5)
        self.assertEqual(np.count_nonzero(long), 9)
        self.assertLess(long[7, 7], horizontal[7, 7])

    def test_resolution_reduces_checkerboard_detail_without_resizing_output(self):
        checkerboard = (np.indices((8, 8)).sum(axis=0) % 2 * 255).astype(np.uint8)
        reduced = self.apply_effects(self.frame(checkerboard), resolution_scale=0.5).image

        self.assertEqual(reduced.shape, checkerboard.shape)
        np.testing.assert_array_equal(reduced, np.full((8, 8), 128, dtype=np.uint8))

    def test_spatial_effects_exclude_invalid_samples_and_preserve_the_mask(self):
        mask = np.zeros((18, 19), dtype=bool)
        mask[3:15, 4:16] = True
        mask[8, 9] = False
        image = np.full((18, 19, 3), 255, dtype=np.uint8)
        image[mask] = [79, 123, 200]
        source = self.frame(image, mask)
        result = self.apply_effects(source, gaussian_sigma_px=2, motion_length_px=7, resolution_scale=0.55)

        self.assertIs(result.valid_mask, mask)
        self.assertEqual(result.status, "partial")
        np.testing.assert_array_equal(result.image[mask], source.image[mask])
        self.assertFalse(result.image[~mask].any())
        self.assertTrue((source.image[~mask] == 255).all())
        invalid = self.frame(np.zeros((18, 19), dtype=np.uint8), np.zeros_like(mask))
        self.assertIs(self.apply_effects(invalid, noise_std_dn=10), invalid)

    def test_output_clips_to_eight_bit_range_and_keeps_invalid_pixels_black(self):
        mask = np.ones((40, 40), dtype=bool)
        mask[:, -1] = False
        source = self.frame(np.full((40, 40), 128, dtype=np.uint8), mask)
        result = self.apply_effects(source, noise_std_dn=1000, brightness_range_dn=255, contrast_range=1)

        self.assertEqual(result.image.dtype, np.uint8)
        self.assertEqual(int(result.image[mask].min()), 0)
        self.assertEqual(int(result.image[mask].max()), 255)
        self.assertFalse(result.image[~mask].any())

    def test_loads_effect_settings_and_rejects_invalid_fields(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = directory / "simulation.json"
        example = Path(__file__).resolve().parents[1] / "config" / "dataset_effects_demo.json"
        settings = json.loads(example.read_text(encoding="utf-8"))
        path.write_text(json.dumps(settings), encoding="utf-8")
        self.assertEqual(load_config(path).dataset.imperfections.motion_length_px, 9)

        invalid = (
            ([], "must be a JSON object"),
            ({"noise_std_dn": -1}, "noise_std_dn"),
            ({"brightness_range_dn": 260}, "brightness_range_dn"),
            ({"contrast_range": 1.1}, "contrast_range"),
            ({"gaussian_sigma_px": math.inf}, "gaussian_sigma_px"),
            ({"motion_length_px": 4}, "motion_length_px"),
            ({"motion_angle_deg": math.nan}, "motion_angle_deg"),
            ({"resolution_scale": 0}, "resolution_scale"),
            ({"exposure_variation_ev": -1}, "exposure_variation_ev"),
            ({"white_balance_variation": 1.01}, "white_balance_variation"),
            ({"lighting_gradient_strength": 1.01}, "lighting_gradient_strength"),
            ({"lighting_gradient_angle_deg": math.inf}, "lighting_gradient_angle_deg"),
            ({"lighting_period_s": 0}, "lighting_period_s"),
            ({"shutter_exposure_s": -0.01}, "shutter_exposure_s"),
            ({"shutter_exposure_s": math.inf}, "shutter_exposure_s"),
            ({"shutter_samples": 2}, "shutter_samples"),
            ({"gausian_sigma_px": 1}, "unknown camera imperfection settings"),
        )
        for value, message in invalid:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                settings["dataset"]["imperfections"] = value
                path.write_text(json.dumps(settings), encoding="utf-8")
                load_config(path)
