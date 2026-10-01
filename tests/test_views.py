import random
import unittest
from dataclasses import replace

import numpy as np
from PIL import Image

from multi_roi.views import (
    CROP_METHODS,
    ROIConfig,
    crop_with_padding,
    fixed_view_specs,
    generate_views,
    letterbox,
    sample_training_view,
    sample_view_spec,
    single_view,
    validate_bbox,
)


class ViewTests(unittest.TestCase):
    def setUp(self):
        grid = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
        self.image = Image.fromarray(grid)
        self.bbox = (10, 10, 50, 40)

    def test_order_center_and_output_sizes(self):
        for method in CROP_METHODS:
            with self.subTest(method=method):
                config = ROIConfig(image_size=32, crop_method=method)
                views = generate_views(self.image, self.bbox, config)
                self.assertEqual(len(views), 27)
                self.assertTrue(all(view.size == (32, 32) for view in views))
                np.testing.assert_array_equal(views[13], single_view(self.image, self.bbox, config))
        specs = fixed_view_specs()
        self.assertEqual(
            (specs[0].scale, specs[0].offset_x, specs[0].offset_y), (0.8, -0.15, -0.15)
        )
        self.assertEqual(
            (specs[26].scale, specs[26].offset_x, specs[26].offset_y), (1.2, 0.15, 0.15)
        )

    def test_crop_keeps_dimensions_and_padding_colors(self):
        image = Image.new("RGB", (10, 10), (255, 0, 0))
        crop = crop_with_padding(image, 0, 0, 10, 10, (0, 0, 255))
        self.assertEqual(crop.size, (10, 10))
        self.assertEqual(crop.getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(crop.getpixel((9, 9)), (255, 0, 0))
        outside = crop_with_padding(image, -100, -100, 8, 8, (0, 0, 255))
        self.assertEqual(outside.getpixel((7, 7)), (0, 0, 255))

    def test_letterbox_preserves_aspect_ratio(self):
        image = Image.new("RGB", (40, 20), (255, 0, 0))
        result = letterbox(image, 20)
        self.assertEqual(result.getpixel((0, 0)), (124, 116, 104))
        self.assertEqual(result.getpixel((0, 5)), (255, 0, 0))
        self.assertEqual(result.getpixel((19, 14)), (255, 0, 0))
        self.assertEqual(result.getpixel((19, 19)), (124, 116, 104))

    def test_random_view_is_seeded_and_within_bounds(self):
        first, second = random.Random(10), random.Random(10)
        config = ROIConfig(image_size=16)
        specs = [sample_view_spec(config, first) for _ in range(100)]
        self.assertEqual(specs, [sample_view_spec(config, second) for _ in range(100)])
        self.assertTrue(all(abs(s.offset_x) <= 0.15 and abs(s.offset_y) <= 0.15 for s in specs))
        self.assertTrue(any(s.offset_x == s.offset_y == 0 for s in specs))
        view = sample_training_view(self.image, self.bbox, config, random.Random(10))
        self.assertIsInstance(view, Image.Image)
        self.assertEqual(view.size, (16, 16))

    def test_full_image_and_small_roi_are_valid(self):
        self.assertEqual(validate_bbox(self.image, None), (0, 0, 80, 60))
        for bbox in (None, (0, 0, 80, 60), (0, 0, 1, 1)):
            self.assertEqual(len(generate_views(self.image, bbox)), 27)

    def test_invalid_roi_and_config_raise(self):
        for bbox in ((10, 10, 0, 0), (100, 0, 110, 10), (0, 0, float("nan"), 10)):
            with self.assertRaises(ValueError):
                validate_bbox(self.image, bbox)
        for change in ({"shift_ratio": -1}, {"scales": (0,)}, {"crop_method": "wrong"}):
            with self.assertRaises(ValueError):
                replace(ROIConfig(), **change)
