import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from multi_roi.inference import MultiROIPredictor, checkpoint_settings
from multi_roi.model import resolve_device
from multi_roi.views import ROIConfig


class FixedClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        self.seen = 0

    def forward(self, images):
        self.seen += images.shape[0]
        return self.scores.expand(images.shape[0], -1)


class PredictorTests(unittest.TestCase):
    def test_model_is_loaded_once_and_metadata_is_restored(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "model.pth"
            checkpoint.write_bytes(b"fixture")
            roi = ROIConfig(image_size=16, crop_method="roi_resize", shift_ratio=0.075)
            (root / "config.json").write_text(
                json.dumps({"roi": asdict(roi), "classes": ["lesion", "normal"]})
            )
            model = FixedClassifier()
            with patch("multi_roi.inference.build_model", return_value=model) as loader:
                predictor = MultiROIPredictor.from_checkpoint(checkpoint, device="cpu")
                image = Image.new("RGB", (20, 20), "red")
                first = predictor.predict(image)
                second = predictor.predict(image, mode="single")
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(predictor.config, roi)
            self.assertEqual(predictor.classes, ("lesion", "normal"))
            self.assertEqual(first["class_name"], "normal")
            self.assertEqual(first["num_views"], 27)
            self.assertEqual(second["num_views"], 1)
            self.assertEqual(model.seen, 28)
            json.dumps(first)

    def test_fusion_reuses_logits_without_forward(self):
        model = FixedClassifier()
        predictor = MultiROIPredictor(model, ("A1", "A2"), ROIConfig(image_size=8), device="cpu")
        logits = predictor.view_logits(Image.new("RGB", (20, 20)))
        for method in ("logit_average", "probability_average", "majority_vote"):
            self.assertEqual(predictor.fuse(logits, method)["class_name"], "A2")
        self.assertEqual(model.seen, 27)

    def test_legacy_settings_and_explicit_class_order(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pth"
            checkpoint.write_bytes(b"fixture")
            (checkpoint.parent / "config.json").write_text(
                json.dumps(
                    {
                        "img_size": 32,
                        "roi_crop_method": "square_context",
                        "train_shift_ratio": 0.1,
                        "train_scales": {"small": 0.8, "medium": 1.0, "large": 1.2},
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "No class metadata"):
                checkpoint_settings(checkpoint)
            roi, classes = checkpoint_settings(checkpoint, classes=("A1", "A2"))
            self.assertEqual(
                roi, ROIConfig(image_size=32, crop_method="square_context", shift_ratio=0.1)
            )
            self.assertEqual(classes, ("A1", "A2"))

    def test_class_mismatch_and_explicit_roi_override(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pth"
            checkpoint.write_bytes(b"fixture")
            (checkpoint.parent / "config.json").write_text(json.dumps({"classes": ["A1", "A2"]}))
            with self.assertRaisesRegex(ValueError, "Class order"):
                checkpoint_settings(checkpoint, classes=("A2", "A1"))
            with self.assertRaisesRegex(ValueError, "num_classes"):
                checkpoint_settings(checkpoint, num_classes=3)
            roi, _ = checkpoint_settings(checkpoint, roi_overrides={"shift_ratio": 0.075})
            self.assertEqual(roi.shift_ratio, 0.075)

    def test_auto_device_and_invalid_cuda_are_handled(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(str(resolve_device()), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"):
                resolve_device("cuda:0")
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count", return_value=1),
        ):
            self.assertEqual(str(resolve_device()), "cuda:0")
            with self.assertRaisesRegex(ValueError, "index"):
                resolve_device("cuda:1")

    def test_image_path_and_invalid_class_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.png"
            Image.new("RGB", (20, 20)).save(path)
            predictor = MultiROIPredictor(
                FixedClassifier(), ("A1", "A2"), ROIConfig(image_size=8), device="cpu"
            )
            self.assertEqual(predictor.predict(path, mode="single")["class_name"], "A2")
            with self.assertRaisesRegex(ValueError, "configured classes"):
                predictor.fuse(torch.zeros(27, 3))
