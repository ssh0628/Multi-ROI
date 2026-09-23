from __future__ import annotations

import unittest

import numpy as np
import torch
from PIL import Image

from data_preprocess.to_npy import calculate_sqrt_targets
from serving.config import ServingConfig
from serving.inference import (
    aspect_letterbox,
    create_27view,
    fusion_result,
    image_to_tensor,
    logit_average,
    validate_bbox,
)


class MultiRoiPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ServingConfig(device="cpu", use_channels_last=False)
        pixels = np.zeros((80, 120, 3), dtype=np.uint8)
        pixels[:, :, 1] = 127
        self.image = Image.fromarray(pixels, mode="RGB")
        self.bbox = (20, 10, 80, 60)

    def test_validate_bbox_clips_to_image(self) -> None:
        bbox = validate_bbox(self.image, (-10, -5, 200, 100))
        self.assertEqual(bbox, (0.0, 0.0, 120.0, 80.0))

    def test_27view_pipeline_shape(self) -> None:
        views = create_27view(self.image, self.bbox, self.config)
        self.assertEqual(len(views), 27)

        letterboxed = aspect_letterbox(views, self.config)
        self.assertTrue(
            all(
                view.size == (self.config.image_size, self.config.image_size)
                for view in letterboxed
            )
        )

        tensor = image_to_tensor(letterboxed, self.config)
        self.assertEqual(tuple(tensor.shape), (27, 3, 224, 224))

    def test_logit_average_and_fusion(self) -> None:
        logits = torch.zeros((27, self.config.num_classes))
        logits[:, 3] = 2.0
        averaged = logit_average(logits)
        result = fusion_result(averaged, self.config)
        self.assertEqual(result["predicted_class"], "A4")
        self.assertGreater(result["confidence"], 1.0 / self.config.num_classes)

    def test_sqrt_target_preserves_minority_class(self) -> None:
        targets = calculate_sqrt_targets({"A1": 100, "A2": 25, "A3": 0})
        self.assertEqual(targets, {"A1": 50, "A2": 25, "A3": 0})


if __name__ == "__main__":
    unittest.main()
