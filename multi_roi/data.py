"""Manifest-based ROI data without application-specific paths or annotation parsing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .inference import images_to_tensor
from .model import IMAGE_MEAN, IMAGE_STD
from .views import DEFAULT_ROI_CONFIG, BBox, ROIConfig, sample_training_view, single_view


@dataclass(frozen=True)
class Sample:
    image_path: Path
    label: int
    bbox: BBox | None


def load_manifest(path: str | Path) -> tuple[tuple[str, ...], tuple[Sample, ...]]:
    """Read classes and samples; relative image paths resolve beside the manifest."""
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    classes = tuple(payload["classes"])
    if len(classes) < 2 or not all(isinstance(c, str) for c in classes):
        raise ValueError("classes must contain at least two class names")
    if len(set(classes)) != len(classes):
        raise ValueError("class names must be unique")
    samples = []
    for row in payload["samples"]:
        image_path = (path.parent / row["image"]).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        label = row["label"]
        if isinstance(label, str):
            label = classes.index(label)
        if type(label) is not int or not 0 <= label < len(classes):
            raise ValueError(f"Invalid label for {image_path}: {label}")
        bbox = row.get("bbox")
        if bbox is not None:
            if len(bbox) != 4:
                raise ValueError(f"bbox must be xyxy: {image_path}")
            bbox = tuple(float(v) for v in bbox)
            if not all(isfinite(v) for v in bbox):
                raise ValueError(f"bbox must be finite: {image_path}")
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                raise ValueError(f"bbox must have positive area: {image_path}")
        samples.append(Sample(image_path, label, bbox))
    if not samples:
        raise ValueError("manifest must contain samples")
    return classes, tuple(samples)


class ROIDataset(Dataset):
    def __init__(
        self,
        samples: tuple[Sample, ...],
        roi: ROIConfig = DEFAULT_ROI_CONFIG,
        training: bool = False,
        mode: str = "multi",
    ) -> None:
        if mode not in ("single", "multi"):
            raise ValueError("mode must be single or multi")
        self.samples, self.roi, self.training, self.mode = samples, roi, training, mode
        self.transform = (
            transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(15),
                    transforms.ColorJitter(0.1, 0.1, 0.05, 0.02),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
                ]
            )
            if training
            else None
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample.image_path) as source:
            image = source.convert("RGB")
        if self.training and self.mode == "multi":
            view = sample_training_view(image, sample.bbox, self.roi)
        else:
            view = single_view(image, sample.bbox, self.roi)
        tensor = self.transform(view) if self.transform else images_to_tensor([view])[0]
        return tensor, sample.label
