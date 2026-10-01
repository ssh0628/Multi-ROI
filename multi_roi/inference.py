"""Batched ROI inference reusable with any classification model."""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from .model import IMAGE_MEAN, IMAGE_STD, MODEL_NAME, build_model, resolve_device
from .views import DEFAULT_ROI_CONFIG, ROIConfig, generate_views, single_view


def images_to_tensor(images: Sequence[Image.Image]) -> torch.Tensor:
    if not images:
        raise ValueError("images must not be empty")
    return torch.stack(
        [
            TF.normalize(TF.to_tensor(image.convert("RGB")), IMAGE_MEAN, IMAGE_STD)
            for image in images
        ]
    )


@torch.inference_mode()
def forward_views(
    model: torch.nn.Module, views: torch.Tensor, batch_size: int = 27
) -> torch.Tensor:
    """Forward each view once, in bounded batches, and return FP32 CPU logits."""
    if views.ndim != 4 or views.shape[0] == 0 or views.shape[1] != 3:
        raise ValueError("views must have nonempty shape [views, 3, height, width]")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    model.eval()
    output = []
    for chunk in views.split(batch_size):
        logits = model(chunk.to(device))
        if logits.ndim != 2 or logits.shape[0] != chunk.shape[0]:
            raise ValueError("model must return [batch, classes] logits")
        output.append(logits.float().cpu())
    return torch.cat(output, dim=0)


def infer_roi(
    model: torch.nn.Module,
    image: Image.Image,
    bbox: Sequence[float] | None,
    config: ROIConfig = DEFAULT_ROI_CONFIG,
    mode: str = "multi",
    batch_size: int = 27,
) -> torch.Tensor:
    """Return raw view logits for reuse by all fusion methods."""
    if mode == "multi":
        images = generate_views(image, bbox, config)
    elif mode == "single":
        images = [single_view(image, bbox, config)]
    else:
        raise ValueError("mode must be single or multi")
    return forward_views(model, images_to_tensor(images), batch_size)


def checkpoint_settings(
    checkpoint: str | Path,
    classes: Sequence[str] | None = None,
    num_classes: int | None = None,
    roi_overrides: dict | None = None,
) -> tuple[ROIConfig, tuple[str, ...]]:
    """Read new or legacy training metadata without loading model weights."""
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    config_path = checkpoint.parent / "config.json"
    metadata = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if not isinstance(metadata, dict):
        raise TypeError("Checkpoint config.json must contain an object")
    if metadata.get("model_name", MODEL_NAME) != MODEL_NAME:
        raise ValueError(f"Checkpoint model must be {MODEL_NAME}")
    if "roi" in metadata:
        roi_data = dict(metadata["roi"])
        for name in ("scales", "boundary_fill", "letterbox_fill"):
            if name in roi_data:
                roi_data[name] = tuple(roi_data[name])
        roi = ROIConfig(**roi_data)
    else:
        roi = ROIConfig(
            image_size=metadata.get("img_size", 224),
            crop_method=metadata.get("roi_crop_method", "aspect_letterbox"),
            scales=tuple(
                metadata.get("train_scales", {"small": 0.8, "medium": 1.0, "large": 1.2}).values()
            ),
            shift_ratio=metadata.get("train_shift_ratio", 0.15),
        )
    saved_classes = tuple(metadata["classes"]) if "classes" in metadata else None
    if classes is not None and saved_classes is not None and tuple(classes) != saved_classes:
        raise ValueError("Class order does not match checkpoint config.json")
    names = tuple(classes) if classes is not None else saved_classes
    if names is None:
        if num_classes is None:
            raise ValueError(
                "No class metadata; provide --classes or --num-classes for legacy checkpoints"
            )
        names = tuple(str(index) for index in range(num_classes))
    if (
        len(names) < 2
        or any(not isinstance(name, str) or not name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("classes must contain at least two unique, nonempty names")
    if num_classes is not None and num_classes != len(names):
        raise ValueError("num_classes does not match checkpoint class metadata")
    return replace(roi, **(roi_overrides or {})), names


class MultiROIPredictor:
    """Load once and reuse across images or requests; no web framework is required."""

    def __init__(
        self,
        model: torch.nn.Module,
        classes: Sequence[str],
        config: ROIConfig = DEFAULT_ROI_CONFIG,
        device: str = "auto",
        forward_batch: int = 27,
    ) -> None:
        if forward_batch <= 0:
            raise ValueError("forward_batch must be positive")
        if (
            len(classes) < 2
            or any(not isinstance(name, str) or not name for name in classes)
            or len(set(classes)) != len(classes)
        ):
            raise ValueError("classes must contain at least two unique, nonempty names")
        self.device = resolve_device(device)
        self.model = model.to(self.device).eval()
        self.classes, self.config, self.forward_batch = tuple(classes), config, forward_batch

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        classes: Sequence[str] | None = None,
        num_classes: int | None = None,
        roi_overrides: dict | None = None,
        device: str = "auto",
        forward_batch: int = 27,
    ) -> "MultiROIPredictor":
        config, names = checkpoint_settings(checkpoint, classes, num_classes, roi_overrides)
        return cls(
            build_model(len(names), checkpoint=checkpoint), names, config, device, forward_batch
        )

    def view_logits(
        self,
        image: Image.Image | str | Path,
        bbox: Sequence[float] | None = None,
        mode: str = "multi",
    ) -> torch.Tensor:
        if not isinstance(image, Image.Image):
            with Image.open(image) as source:
                image = source.convert("RGB")
        logits = infer_roi(self.model, image, bbox, self.config, mode, self.forward_batch)
        if logits.shape[-1] != len(self.classes):
            raise ValueError("Model output does not match the configured class order")
        return logits

    def fuse(self, logits: torch.Tensor, method: str = "logit_average") -> dict:
        from .fusion import fuse_logits, predict_class

        if logits.ndim != 2 or logits.shape[-1] != len(self.classes):
            raise ValueError("Expected [views, configured classes] logits")
        scores = fuse_logits(logits, method)
        index = int(predict_class(logits, method))
        return {
            "class_index": index,
            "class_name": self.classes[index],
            "score": float(scores[index]),
            "scores": dict(zip(self.classes, scores.tolist(), strict=True)),
            "fusion": method,
            "num_views": logits.shape[0],
        }

    def predict(
        self,
        image: Image.Image | str | Path,
        bbox: Sequence[float] | None = None,
        *,
        mode: str = "multi",
        method: str = "logit_average",
    ) -> dict:
        return self.fuse(self.view_logits(image, bbox, mode), method)
