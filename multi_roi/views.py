"""ROI geometry shared by training and inference."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from PIL import Image

BBox = tuple[float, float, float, float]
Color = tuple[int, int, int]
CROP_METHODS = ("roi_resize", "aspect_letterbox", "square_context")
OFFSET_DIRECTIONS = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (0, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)


@dataclass(frozen=True)
class ROIConfig:
    image_size: int = 224
    crop_method: str = "aspect_letterbox"
    scales: tuple[float, ...] = (0.8, 1.0, 1.2)
    shift_ratio: float = 0.15
    boundary_fill: Color = (0, 0, 0)
    letterbox_fill: Color = (124, 116, 104)

    def __post_init__(self) -> None:
        if self.image_size <= 0 or self.crop_method not in CROP_METHODS:
            raise ValueError("Invalid image size or crop method")
        if not self.scales or any(not isfinite(s) or s <= 0 for s in self.scales):
            raise ValueError("scales must be finite and positive")
        if not isfinite(self.shift_ratio) or not 0 <= self.shift_ratio <= 1:
            raise ValueError("shift_ratio must be between 0 and 1")
        for color in (self.boundary_fill, self.letterbox_fill):
            if len(color) != 3 or any(not isinstance(c, int) or not 0 <= c <= 255 for c in color):
                raise ValueError("padding colors must contain three integers in [0, 255]")

    @property
    def num_views(self) -> int:
        return len(self.scales) * len(OFFSET_DIRECTIONS)


DEFAULT_ROI_CONFIG = ROIConfig()


@dataclass(frozen=True)
class ViewSpec:
    scale: float
    offset_x: float
    offset_y: float


def validate_bbox(image: Image.Image, bbox: Sequence[float] | None) -> BBox:
    """Clip an xyxy box to the image; None selects the entire image."""
    if image.width <= 0 or image.height <= 0:
        raise ValueError("image must have a positive width and height")
    if bbox is None:
        return 0.0, 0.0, float(image.width), float(image.height)
    if len(bbox) != 4:
        raise ValueError("bbox must contain x1, y1, x2, y2")
    values = tuple(float(v) for v in bbox)
    if not all(isfinite(v) for v in values):
        raise ValueError("bbox coordinates must be finite")
    x1, y1, x2, y2 = values
    x1, x2 = max(0.0, min(x1, image.width)), max(0.0, min(x2, image.width))
    y1, y2 = max(0.0, min(y1, image.height)), max(0.0, min(y2, image.height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox has no area after clipping")
    return x1, y1, x2, y2


def crop_with_padding(
    image: Image.Image,
    center_x: float,
    center_y: float,
    width: int,
    height: int,
    fill: Color = (0, 0, 0),
) -> Image.Image:
    """Keep the requested crop dimensions even when the crop crosses a boundary."""
    if width <= 0 or height <= 0:
        raise ValueError("crop dimensions must be positive")
    left = round(center_x - width / 2.0)
    top = round(center_y - height / 2.0)
    bounds = (
        max(0, left),
        max(0, top),
        min(image.width, left + width),
        min(image.height, top + height),
    )
    canvas = Image.new("RGB", (width, height), fill)
    if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
        canvas.paste(image.crop(bounds), (bounds[0] - left, bounds[1] - top))
    return canvas


def letterbox(image: Image.Image, size: int, fill: Color = (124, 116, 104)) -> Image.Image:
    """Resize without changing aspect ratio, then pad to a square."""
    if size <= 0 or image.width <= 0 or image.height <= 0:
        raise ValueError("image and output dimensions must be positive")
    ratio = size / max(image.size)
    dimensions = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
    resized = image.resize(dimensions, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def fixed_view_specs(config: ROIConfig = DEFAULT_ROI_CONFIG) -> tuple[ViewSpec, ...]:
    """Scale-major, row-major order; the default center view has index 13."""
    return tuple(
        ViewSpec(scale, dx * config.shift_ratio, dy * config.shift_ratio)
        for scale in config.scales
        for dx, dy in OFFSET_DIRECTIONS
    )


def sample_view_spec(config: ROIConfig, rng: random.Random | None = None) -> ViewSpec:
    """Choose a direction uniformly, then sample magnitudes within that direction."""
    rng = rng if rng is not None else random
    index = rng.randrange(config.num_views)
    dx, dy = OFFSET_DIRECTIONS[index % 9]
    return ViewSpec(
        config.scales[index // 9],
        dx * rng.uniform(0.0, config.shift_ratio) if dx else 0.0,
        dy * rng.uniform(0.0, config.shift_ratio) if dy else 0.0,
    )


def render_view(image: Image.Image, bbox: BBox, spec: ViewSpec, config: ROIConfig) -> Image.Image:
    x1, y1, x2, y2 = bbox
    width, height = x2 - x1, y2 - y1
    if config.crop_method == "square_context":
        width = height = max(width, height)
    crop_w, crop_h = max(1, round(width * spec.scale)), max(1, round(height * spec.scale))
    crop = crop_with_padding(
        image,
        (x1 + x2) / 2 + spec.offset_x * crop_w,
        (y1 + y2) / 2 + spec.offset_y * crop_h,
        crop_w,
        crop_h,
        config.boundary_fill,
    )
    if config.crop_method == "aspect_letterbox":
        return letterbox(crop, config.image_size, config.letterbox_fill)
    return crop.resize((config.image_size, config.image_size), Image.Resampling.BICUBIC)


def generate_views(
    image: Image.Image, bbox: Sequence[float] | None, config: ROIConfig = DEFAULT_ROI_CONFIG
) -> list[Image.Image]:
    image = image.convert("RGB")
    box = validate_bbox(image, bbox)
    return [render_view(image, box, spec, config) for spec in fixed_view_specs(config)]


def single_view(
    image: Image.Image, bbox: Sequence[float] | None, config: ROIConfig = DEFAULT_ROI_CONFIG
) -> Image.Image:
    """Render only the original ROI without generating the other 26 views."""
    image = image.convert("RGB")
    return render_view(image, validate_bbox(image, bbox), ViewSpec(1.0, 0.0, 0.0), config)


def sample_training_view(
    image: Image.Image,
    bbox: Sequence[float] | None,
    config: ROIConfig = DEFAULT_ROI_CONFIG,
    rng: random.Random | None = None,
) -> Image.Image:
    """Generate one crop, not the complete view pool, for each training sample."""
    image = image.convert("RGB")
    return render_view(image, validate_bbox(image, bbox), sample_view_spec(config, rng), config)
