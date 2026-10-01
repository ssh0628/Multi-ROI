"""Batched ROI inference reusable with any classification model."""

from collections.abc import Sequence

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from .model import IMAGE_MEAN, IMAGE_STD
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
