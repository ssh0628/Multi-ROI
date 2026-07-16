from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from PIL import Image, ImageOps


DEFAULT_LETTERBOX_FILL = (124, 116, 104)


@dataclass(frozen=True)
class View27Config:
    min_side_threshold: int = 20
    small_scale: float = 0.8
    base_scale: float = 1.0
    large_scale: float = 1.2
    shift_ratio: float = 0.15
    pad_fill: int = 0
    crop_mode: str = "roi_resize"

    @property
    def scale_factors(self) -> tuple[float, float, float]:
        return (self.small_scale, self.base_scale, self.large_scale)


def _clamp_crop_with_padding(
    image: Image.Image,
    center_x: float,
    center_y: float,
    crop_w: int,
    crop_h: int,
    pad_fill: int,
) -> Image.Image:
    half_w = crop_w / 2.0
    half_h = crop_h / 2.0
    left = int(round(center_x - half_w))
    top = int(round(center_y - half_h))
    right = left + crop_w
    bottom = top + crop_h

    img_w, img_h = image.size
    crop_left = max(0, left)
    crop_top = max(0, top)
    crop_right = min(img_w, right)
    crop_bottom = min(img_h, bottom)

    cropped = image.crop((crop_left, crop_top, crop_right, crop_bottom))

    pad_left = max(0, -left)
    pad_top = max(0, -top)
    pad_right = max(0, right - img_w)
    pad_bottom = max(0, bottom - img_h)

    if pad_left or pad_top or pad_right or pad_bottom:
        cropped = ImageOps.expand(
            cropped,
            border=(pad_left, pad_top, pad_right, pad_bottom),
            fill=pad_fill,
        )
    return cropped


def _compute_crop_dims(
    bbox_w: float,
    bbox_h: float,
    scale_factor: float,
    crop_mode: str,
) -> tuple[int, int]:
    if crop_mode in {"aspect_letterbox", "roi_resize"}:
        crop_w = max(1, int(round(scale_factor * bbox_w)))
        crop_h = max(1, int(round(scale_factor * bbox_h)))
    elif crop_mode == "square_context":
        base_len = max(bbox_w, bbox_h)
        crop_size = max(1, int(round(scale_factor * base_len)))
        crop_w = crop_size
        crop_h = crop_size
    else:
        raise ValueError(f"Unsupported crop_mode: {crop_mode}")
    return crop_w, crop_h


def resize_view(
    image: Image.Image,
    size: int,
    config: View27Config,
) -> Image.Image:
    crop_mode = config.crop_mode
    if crop_mode == "roi_resize":
        return image.resize((size, size), resample=Image.BICUBIC)
    return resize_with_letterbox(image, size)


def resize_with_letterbox(
    image: Image.Image,
    size: int,
    fill: tuple[int, int, int] = DEFAULT_LETTERBOX_FILL,
) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        return Image.new("RGB", (size, size), fill)

    scale = float(size) / float(max(width, height))
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    resized = image.resize((resized_w, resized_h), resample=Image.BICUBIC)

    canvas = Image.new("RGB", (size, size), fill)
    paste_x = (size - resized_w) // 2
    paste_y = (size - resized_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def generate_27_views(
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    config: View27Config | None = None,
) -> list[Image.Image]:
    cfg = config or View27Config()
    crop_mode = cfg.crop_mode

    x1, y1, x2, y2 = bbox
    w = float(x2) - float(x1)
    h = float(y2) - float(y1)
    min_side = min(w, h)
    if min_side < cfg.min_side_threshold:
        return []

    cx = (float(x1) + float(x2)) / 2.0
    cy = (float(y1) + float(y2)) / 2.0
    views: list[Image.Image] = []
    for scale_factor in cfg.scale_factors:
        crop_w, crop_h = _compute_crop_dims(w, h, scale_factor, crop_mode)
        shift_delta_x = int(round(cfg.shift_ratio * crop_w))
        shift_delta_y = int(round(cfg.shift_ratio * crop_h))
        shift_values_x = (-shift_delta_x, 0, shift_delta_x)
        shift_values_y = (-shift_delta_y, 0, shift_delta_y)

        for dy in shift_values_y:
            for dx in shift_values_x:
                shifted_cx = cx + dx
                shifted_cy = cy + dy
                crop = _clamp_crop_with_padding(
                    image=image,
                    center_x=shifted_cx,
                    center_y=shifted_cy,
                    crop_w=crop_w,
                    crop_h=crop_h,
                    pad_fill=cfg.pad_fill,
                )
                views.append(crop)

    return views


def generate_view_by_index(
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    view_index: int,
    config: View27Config | None = None,
) -> Image.Image | None:
    cfg = config or View27Config()
    crop_mode = cfg.crop_mode
    if view_index < 0 or view_index >= 27:
        raise ValueError(f"view_index must be in [0, 26], got {view_index}")

    x1, y1, x2, y2 = bbox
    w = float(x2) - float(x1)
    h = float(y2) - float(y1)
    min_side = min(w, h)
    if min_side < cfg.min_side_threshold:
        return None

    cx = (float(x1) + float(x2)) / 2.0
    cy = (float(y1) + float(y2)) / 2.0
    scale_index = view_index // 9
    shift_index = view_index % 9
    scale_factor = cfg.scale_factors[scale_index]
    crop_w, crop_h = _compute_crop_dims(w, h, scale_factor, crop_mode)
    shift_delta_x = int(round(cfg.shift_ratio * crop_w))
    shift_delta_y = int(round(cfg.shift_ratio * crop_h))
    shift_values_x = (-shift_delta_x, 0, shift_delta_x)
    shift_values_y = (-shift_delta_y, 0, shift_delta_y)
    dy = shift_values_y[shift_index // 3]
    dx = shift_values_x[shift_index % 3]

    shifted_cx = cx + dx
    shifted_cy = cy + dy
    return _clamp_crop_with_padding(
        image=image,
        center_x=shifted_cx,
        center_y=shifted_cy,
        crop_w=crop_w,
        crop_h=crop_h,
        pad_fill=cfg.pad_fill,
    )
