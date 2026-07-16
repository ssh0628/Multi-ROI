from __future__ import annotations

from contextlib import nullcontext
from math import isfinite
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from timm import create_model
from torchvision.transforms import functional as transform_functional

try:
    from .config import DEFAULT_CONFIG, ServingConfig
except ImportError:
    from config import DEFAULT_CONFIG, ServingConfig


BBox = tuple[float, float, float, float]


def _resolve_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def load_model(config: ServingConfig = DEFAULT_CONFIG) -> torch.nn.Module:
    """Create ConvNeXt V2 and load the validation Macro F1 checkpoint."""
    checkpoint_path = Path(config.checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = create_model(
        config.model_name,
        pretrained=False,
        num_classes=config.num_classes,
        drop_path_rate=config.drop_path_rate,
    )
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True)

    device = _resolve_device(config.device)
    if config.use_channels_last and device.type == "cuda":
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    model.eval()
    return model


def validate_bbox(image: Image.Image, bbox: Sequence[float]) -> BBox:
    """Validate an x1, y1, x2, y2 box and clamp it to the image."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image")
    if image.width <= 0 or image.height <= 0:
        raise ValueError(f"image has invalid size: {image.size}")
    if len(bbox) != 4:
        raise ValueError("bbox must contain exactly four values: x1, y1, x2, y2")

    try:
        x1, y1, x2, y2 = (float(value) for value in bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError("bbox values must be numeric") from exc
    if not all(isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("bbox values must be finite")

    x1 = max(0.0, min(x1, float(image.width)))
    y1 = max(0.0, min(y1, float(image.height)))
    x2 = max(0.0, min(x2, float(image.width)))
    y2 = max(0.0, min(y2, float(image.height)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"bbox has no valid area after clipping: {(x1, y1, x2, y2)}"
        )
    return x1, y1, x2, y2


def crop_with_boundary_padding(
    image: Image.Image,
    center_x: float,
    center_y: float,
    crop_width: int,
    crop_height: int,
    fill: int | tuple[int, int, int] = 0,
) -> Image.Image:
    """Crop around a center and pad portions that extend beyond the image."""
    crop_width = max(1, int(crop_width))
    crop_height = max(1, int(crop_height))
    left = int(round(center_x - crop_width / 2.0))
    top = int(round(center_y - crop_height / 2.0))
    right = left + crop_width
    bottom = top + crop_height

    cropped = image.crop(
        (
            max(0, left),
            max(0, top),
            min(image.width, right),
            min(image.height, bottom),
        )
    )
    border = (
        max(0, -left),
        max(0, -top),
        max(0, right - image.width),
        max(0, bottom - image.height),
    )
    if any(border):
        cropped = ImageOps.expand(cropped, border=border, fill=fill)
    return cropped


def create_27view(
    image: Image.Image,
    bbox: Sequence[float],
    config: ServingConfig = DEFAULT_CONFIG,
) -> list[Image.Image]:
    """Create fixed 3-scale by 3x3-offset ROI crops in evaluation order."""
    image = image.convert("RGB")
    x1, y1, x2, y2 = validate_bbox(image, bbox)
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    views: list[Image.Image] = []
    for scale_factor in config.scale_factors:
        crop_width = max(1, int(round(scale_factor * bbox_width)))
        crop_height = max(1, int(round(scale_factor * bbox_height)))
        for direction_x, direction_y in config.offset_directions:
            views.append(
                crop_with_boundary_padding(
                    image=image,
                    center_x=(
                        center_x
                        + direction_x * config.shift_ratio * crop_width
                    ),
                    center_y=(
                        center_y
                        + direction_y * config.shift_ratio * crop_height
                    ),
                    crop_width=crop_width,
                    crop_height=crop_height,
                    fill=config.boundary_fill,
                )
            )

    if len(views) != config.num_views:
        raise RuntimeError(
            f"Expected {config.num_views} views, but generated {len(views)}"
        )
    return views


def aspect_letterbox(
    views: Sequence[Image.Image],
    config: ServingConfig = DEFAULT_CONFIG,
) -> list[Image.Image]:
    """Resize ROI crops with preserved aspect ratio and center padding."""
    letterboxed_views: list[Image.Image] = []
    for view in views:
        if not isinstance(view, Image.Image):
            raise TypeError("every view must be a PIL.Image.Image")
        view = view.convert("RGB")
        width, height = view.size
        if width <= 0 or height <= 0:
            raise ValueError(f"view has invalid size: {view.size}")

        scale = config.image_size / float(max(width, height))
        resized_width = max(1, int(round(width * scale)))
        resized_height = max(1, int(round(height * scale)))
        resized = view.resize(
            (resized_width, resized_height),
            resample=Image.BICUBIC,
        )
        canvas = Image.new(
            "RGB",
            (config.image_size, config.image_size),
            config.letterbox_fill,
        )
        canvas.paste(
            resized,
            (
                (config.image_size - resized_width) // 2,
                (config.image_size - resized_height) // 2,
            ),
        )
        letterboxed_views.append(canvas)
    return letterboxed_views


def image_to_tensor(
    images: Sequence[Image.Image],
    config: ServingConfig = DEFAULT_CONFIG,
) -> torch.Tensor:
    """Convert RGB images to one normalized NCHW tensor batch."""
    if not images:
        raise ValueError("images must not be empty")

    tensors = []
    for image in images:
        if not isinstance(image, Image.Image):
            raise TypeError("every image must be a PIL.Image.Image")
        if image.size != (config.image_size, config.image_size):
            raise ValueError(
                "image_to_tensor expects letterboxed images with size "
                f"{config.image_size}x{config.image_size}; got {image.size}"
            )
        tensor = transform_functional.to_tensor(image.convert("RGB"))
        tensor = transform_functional.normalize(
            tensor,
            mean=config.image_mean,
            std=config.image_std,
        )
        tensors.append(tensor)
    return torch.stack(tensors, dim=0)


def inference_27view(
    model: torch.nn.Module,
    view_tensor: torch.Tensor,
    config: ServingConfig = DEFAULT_CONFIG,
) -> torch.Tensor:
    """Run 27-view inference and return CPU logits with shape [27, C]."""
    expected_shape = (
        config.num_views,
        3,
        config.image_size,
        config.image_size,
    )
    if tuple(view_tensor.shape) != expected_shape:
        raise ValueError(
            f"view_tensor must have shape {expected_shape}; got {tuple(view_tensor.shape)}"
        )
    if config.forward_batch_size <= 0:
        raise ValueError("forward_batch_size must be greater than zero")

    try:
        device = next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError("model has no parameters") from exc

    model.eval()
    output_parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for chunk in view_tensor.split(config.forward_batch_size):
            chunk = chunk.to(device, non_blocking=device.type == "cuda")
            if config.use_channels_last and device.type == "cuda":
                chunk = chunk.contiguous(memory_format=torch.channels_last)

            if config.use_amp and device.type == "cuda":
                amp_dtype = (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                )
                autocast_context = torch.autocast(
                    device_type="cuda",
                    dtype=amp_dtype,
                )
            else:
                autocast_context = nullcontext()

            with autocast_context:
                logits = model(chunk)
            output_parts.append(logits.detach().float().cpu())

    view_logits = torch.cat(output_parts, dim=0)
    expected_logit_shape = (config.num_views, config.num_classes)
    if tuple(view_logits.shape) != expected_logit_shape:
        raise RuntimeError(
            f"model returned shape {tuple(view_logits.shape)}; "
            f"expected {expected_logit_shape}"
        )
    return view_logits


def logit_average(view_logits: torch.Tensor) -> torch.Tensor:
    """Average raw logits over the view dimension."""
    if view_logits.ndim != 2 or view_logits.shape[0] == 0:
        raise ValueError(
            "view_logits must have shape [num_views, num_classes]"
        )
    return view_logits.float().mean(dim=0)


def fusion_result(
    averaged_logits: torch.Tensor,
    config: ServingConfig = DEFAULT_CONFIG,
) -> dict[str, object]:
    """Apply softmax and return the final class and class probabilities."""
    if averaged_logits.ndim != 1 or averaged_logits.numel() != config.num_classes:
        raise ValueError(
            f"averaged_logits must have shape ({config.num_classes},); "
            f"got {tuple(averaged_logits.shape)}"
        )

    probabilities = F.softmax(averaged_logits.float(), dim=0)
    predicted_index = int(probabilities.argmax().item())
    return {
        "predicted_index": predicted_index,
        "predicted_class": config.class_names[predicted_index],
        "confidence": float(probabilities[predicted_index].item()),
        "probabilities": {
            class_name: float(probability)
            for class_name, probability in zip(
                config.class_names,
                probabilities.tolist(),
            )
        },
    }


__all__ = [
    "aspect_letterbox",
    "create_27view",
    "crop_with_boundary_padding",
    "fusion_result",
    "image_to_tensor",
    "inference_27view",
    "load_model",
    "logit_average",
    "validate_bbox",
]