import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from multi_roi.__main__ import run_fuse, write_fusion_metrics
from multi_roi.inference import infer_roi
from multi_roi.views import ROIConfig


class ConstantClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.tensor([2.0, 1.0]))
        self.seen = 0

    def forward(self, images):
        self.seen += images.shape[0]
        return self.scores.expand(images.shape[0], -1)


class CacheTests(unittest.TestCase):
    def test_cached_metrics_match_without_model_inference(self):
        logits = torch.tensor([[[3.0, 0.0], [2.0, 0.0]], [[0.0, 2.0], [0.0, 3.0]]])
        labels = np.array([0, 1], dtype=np.int64)
        classes = ("A1", "A2")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = write_fusion_metrics(logits, labels, classes, root / "direct")
            cache = root / "view_logits.npz"
            np.savez_compressed(cache, view_logits=logits.numpy(), labels=labels, classes=classes)
            with patch(
                "multi_roi.model.build_model", side_effect=AssertionError("No forward needed")
            ):
                run_fuse(argparse.Namespace(cache=cache, output=root / "cached"))
            actual = json.loads((root / "cached" / "metrics.json").read_text())
            self.assertEqual(actual, expected)

    def test_single_mode_does_not_generate_27_views(self):
        model = ConstantClassifier()
        image = Image.new("RGB", (30, 20), "red")
        config = ROIConfig(image_size=16)
        with patch("multi_roi.inference.generate_views", side_effect=AssertionError("Not needed")):
            logits = infer_roi(model, image, (5, 5, 20, 15), config, mode="single")
        self.assertEqual(tuple(logits.shape), (1, 2))
        self.assertEqual(model.seen, 1)
        multi_logits = infer_roi(model, image, None, config, mode="multi", batch_size=5)
        self.assertEqual(tuple(multi_logits.shape), (27, 2))
        self.assertEqual(model.seen, 28)

    def test_invalid_cache_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            write_fusion_metrics(torch.zeros(2, 27, 2), np.array([0]), ("A1", "A2"), Path("unused"))
