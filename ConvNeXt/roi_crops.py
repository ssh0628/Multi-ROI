from __future__ import annotations

import random

from PIL import Image, ImageOps


ROI_CROP_METHODS = ("roi_resize", "aspect_letterbox", "square_context")
DEFAULT_LETTERBOX_FILL = (124, 116, 104)


def _crop_with_padding(
    image: Image.Image,
    center_x: float,
    center_y: float,
    crop_w: int,
    crop_h: int,
    fill: int | tuple[int, int, int],
) -> Image.Image:
    crop_w = max(1, int(crop_w))
    crop_h = max(1, int(crop_h))
    left = int(round(center_x - crop_w / 2.0))
    top = int(round(center_y - crop_h / 2.0))
    right = left + crop_w
    bottom = top + crop_h

    img_w, img_h = image.size
    cropped = image.crop(
        (
            max(0, left),
            max(0, top),
            min(img_w, right),
            min(img_h, bottom),
        )
    )
    border = (
        max(0, -left),
        max(0, -top),
        max(0, right - img_w),
        max(0, bottom - img_h),
    )
    if any(border):
        cropped = ImageOps.expand(cropped, border=border, fill=fill)
    return cropped


def _crop_clamped(
    image: Image.Image,
    center_x: float,
    center_y: float,
    crop_w: int,
    crop_h: int,
) -> Image.Image:
    crop_w = max(1, min(int(crop_w), image.width))
    crop_h = max(1, min(int(crop_h), image.height))
    center_x = _clamp_center(center_x, crop_w, image.width)
    center_y = _clamp_center(center_y, crop_h, image.height)
    left = int(round(center_x - crop_w / 2.0))
    top = int(round(center_y - crop_h / 2.0))
    left = max(0, min(left, image.width - crop_w))
    top = max(0, min(top, image.height - crop_h))
    return image.crop((left, top, left + crop_w, top + crop_h))


def _resize_with_letterbox(
    image: Image.Image,
    output_size: int,
    fill: tuple[int, int, int],
) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        return Image.new("RGB", (output_size, output_size), fill)

    scale = output_size / float(max(width, height))
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    resized = image.resize((resized_w, resized_h), resample=Image.BICUBIC)
    canvas = Image.new("RGB", (output_size, output_size), fill)
    canvas.paste(resized, ((output_size - resized_w) // 2, (output_size - resized_h) // 2))
    return canvas


def _clamp_center(center: float, crop_size: int, image_size: int) -> float:
    if crop_size >= image_size:
        return image_size / 2.0
    half = crop_size / 2.0
    return max(half, min(center, image_size - half))


def apply_roi_crop(
    image: Image.Image,
    roi_box: tuple[int, int, int, int] | None,
    roi_mode: str,
    crop_method: str,
    is_train: bool,
    output_size: int,
    drop_min_side: int,
    ext_ratio: float,
    offset_ratio: float,
    pad_fill: int = 0,
    letterbox_fill: tuple[int, int, int] = DEFAULT_LETTERBOX_FILL,
) -> Image.Image:
    if crop_method not in ROI_CROP_METHODS:
        raise ValueError(f"Unsupported ROI crop method: {crop_method}")
    if roi_mode == "full" or roi_box is None:
        return image

    x1, y1, x2, y2 = roi_box
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    if bbox_w <= 0 or bbox_h <= 0:
        return image

    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    crop_w = bbox_w
    crop_h = bbox_h

    if roi_mode in {"extended", "offset"}:
        if min(bbox_w, bbox_h) < drop_min_side:
            return image
        crop_w = max(1, int(round(ext_ratio * bbox_w)))
        crop_h = max(1, int(round(ext_ratio * bbox_h)))
        if roi_mode == "offset" and is_train:
            center_x += random.uniform(-offset_ratio * crop_w, offset_ratio * crop_w)
            center_y += random.uniform(-offset_ratio * crop_h, offset_ratio * crop_h)
    elif roi_mode != "roi":
        raise ValueError(f"Unsupported ROI mode: {roi_mode}")

    if crop_method == "square_context":
        side = max(crop_w, crop_h)
        crop_w = side
        crop_h = side

    if crop_method == "square_context":
        crop = _crop_with_padding(image, center_x, center_y, crop_w, crop_h, pad_fill)
    else:
        crop = _crop_clamped(image, center_x, center_y, crop_w, crop_h)

    if crop_method == "aspect_letterbox":
        return _resize_with_letterbox(crop, output_size, letterbox_fill)
    return crop.resize((output_size, output_size), resample=Image.BICUBIC)
