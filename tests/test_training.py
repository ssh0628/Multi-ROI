import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from multi_roi.data import ROIDataset, Sample, load_manifest
from multi_roi.training import TrainConfig, fit, freeze_backbone, inverse_sqrt_weights
from multi_roi.views import ROIConfig


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.AdaptiveAvgPool2d(1)
        )
        self.head = torch.nn.Linear(4, 2)

    def forward(self, inputs):
        return self.head(self.backbone(inputs).flatten(1))


class TrainingTests(unittest.TestCase):
    def test_weights_and_freeze(self):
        weights = inverse_sqrt_weights([0, 0, 0, 0, 1], 2)
        torch.testing.assert_close(weights, torch.tensor([2 / 3, 4 / 3]))
        model = TinyClassifier()
        freeze_backbone(model)
        self.assertTrue(all(not p.requires_grad for p in model.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.head.parameters()))

    def test_manifest_and_two_stage_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            samples = []
            for index in range(8):
                path = root / f"{index}.png"
                Image.new("RGB", (12, 12), (200, 30, 30) if index % 2 else (30, 200, 30)).save(path)
                samples.append(Sample(path, index % 2, (1, 1, 11, 11)))
            manifest = root / "train.json"
            manifest.write_text(
                json.dumps(
                    {
                        "classes": ["A1", "A2"],
                        "samples": [
                            {"image": s.image_path.name, "label": f"A{s.label + 1}", "bbox": s.bbox}
                            for s in samples[:4]
                        ],
                    }
                )
            )
            classes, loaded = load_manifest(manifest)
            self.assertEqual(loaded, tuple(samples[:4]))
            roi = ROIConfig(image_size=8)
            train = ROIDataset(loaded, roi, training=True)
            validation = ROIDataset(tuple(samples[4:]), roi)
            model = TinyClassifier()
            config = TrainConfig(epochs=2, freeze_epochs=1, workers=0, batch_size=2, device="cpu")
            summary = fit(model, train, validation, classes, root / "run", config)
            self.assertEqual(summary["epochs_run"], 2)
            self.assertTrue(all(p.requires_grad for p in model.parameters()))
            checkpoint = root / "run" / "best_val_macro_f1.pth"
            restored = TinyClassifier()
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))
            self.assertTrue((root / "run" / "train_log.csv").is_file())
            with self.assertRaises(FileExistsError):
                fit(model, train, validation, classes, root / "run", config)

    def test_split_overlap_is_rejected(self):
        samples = (Sample(Path("same.jpg"), 0, None),)
        training = ROIDataset(samples, training=True)
        validation = ROIDataset(samples)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            fit(TinyClassifier(), training, validation, ("A1", "A2"), "unused")
