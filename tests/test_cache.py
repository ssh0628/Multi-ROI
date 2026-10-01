import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from multi_roi.__main__ import _prepare_output, run_evaluate, run_fuse, write_fusion_metrics
from multi_roi.cache import cache_fingerprint, load_view_cache
from multi_roi.data import load_manifest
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

    def test_evaluation_cache_reuse_skips_model_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "image.png"
            Image.new("RGB", (20, 20)).save(image)
            checkpoint = root / "model.pth"
            checkpoint.write_bytes(b"fixture weights")
            manifest = root / "test.json"
            manifest.write_text(
                json.dumps(
                    {"classes": ["A1", "A2"], "samples": [{"image": "image.png", "label": 0}]}
                )
            )
            classes, samples = load_manifest(manifest)
            fingerprint = cache_fingerprint(checkpoint, manifest, samples, ROIConfig(), "multi")
            output = root / "results"
            output.mkdir()
            np.savez_compressed(
                output / "view_logits.npz",
                view_logits=np.ones((1, 27, 2), dtype=np.float32),
                labels=np.array([0]),
                classes=np.asarray(classes),
                fingerprint=np.asarray(fingerprint),
            )
            args = argparse.Namespace(
                checkpoint=checkpoint,
                manifest=manifest,
                output=output,
                mode="multi",
                crop_method=None,
                image_size=None,
                shift_ratio=None,
                device="cpu",
                forward_batch=27,
                reuse_cache=True,
                overwrite=False,
            )
            with (
                patch("multi_roi.model.build_model", side_effect=AssertionError("No model needed")),
                patch("PIL.Image.open", side_effect=AssertionError("No image decoding needed")),
            ):
                run_evaluate(args)
            self.assertTrue((output / "metrics.json").is_file())
            args.shift_ratio = 0.075
            with self.assertRaisesRegex(ValueError, "does not match"):
                run_evaluate(args)

    def test_cache_fingerprint_tracks_checkpoint_and_image_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (20, 20)).save(root / "image.png")
            checkpoint = root / "model.pth"
            checkpoint.write_bytes(b"initial weights")
            manifest = root / "test.json"
            manifest.write_text(
                json.dumps(
                    {"classes": ["A1", "A2"], "samples": [{"image": "image.png", "label": 0}]}
                )
            )
            _, samples = load_manifest(manifest)
            original = cache_fingerprint(checkpoint, manifest, samples, ROIConfig(), "multi")
            checkpoint.write_bytes(b"changed weights")
            changed = cache_fingerprint(checkpoint, manifest, samples, ROIConfig(), "multi")
            self.assertNotEqual(original, changed)
            Image.new("RGB", (30, 30)).save(root / "image.png")
            self.assertNotEqual(
                changed, cache_fingerprint(checkpoint, manifest, samples, ROIConfig(), "multi")
            )

    def test_output_guard_and_unlabeled_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "existing.txt").write_text("keep")
            with self.assertRaises(FileExistsError):
                _prepare_output(argparse.Namespace(output=root, overwrite=False))
            self.assertEqual((root / "existing.txt").read_text(), "keep")
            path = root / "prediction.npz"
            np.savez_compressed(path, view_logits=np.zeros((27, 2)))
            with self.assertRaisesRegex(ValueError, "labeled"):
                load_view_cache(path)
