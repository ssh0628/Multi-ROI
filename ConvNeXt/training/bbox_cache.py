from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from tqdm import tqdm


CACHE_VERSION = 1
MISSING_BBOX = (-1, -1, -1, -1)


def _path_strings(paths: Iterable[object]) -> list[str]:
    return [str(path.item()) if isinstance(path, np.generic) else str(path) for path in paths]


def _fingerprint(paths: list[str]) -> str:
    digest = hashlib.sha256(f"bbox-cache-v{CACHE_VERSION}\n".encode("ascii"))
    for path in paths:
        digest.update(path.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _read_raw_bbox(
    image_path: str,
    find_json_for_image: Callable[[Path], Path | None],
) -> tuple[int, int, int, int] | None:
    json_path = find_json_for_image(Path(image_path))
    if json_path is None:
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for info_item in data.get("labelingInfo", []):
            box = info_item.get("box")
            if not box:
                continue
            locations = box.get("location") or []
            if not locations:
                continue
            location = locations[0]
            x = int(location.get("x"))
            y = int(location.get("y"))
            width = int(location.get("width"))
            height = int(location.get("height"))
            if width > 0 and height > 0:
                return x, y, x + width, y + height
    except Exception:
        return None
    return None


def _decode_bbox_array(array: np.ndarray) -> list[tuple[int, int, int, int] | None]:
    return [
        None if tuple(int(value) for value in row) == MISSING_BBOX else tuple(int(value) for value in row)
        for row in array
    ]


def load_or_build_bbox_cache(
    paths: Iterable[object],
    cache_path: Path,
    find_json_for_image: Callable[[Path], Path | None],
    workers: int,
    split: str,
) -> list[tuple[int, int, int, int] | None]:
    path_strings = _path_strings(paths)
    fingerprint = _fingerprint(path_strings)

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                array = cached["bboxes"]
                cached_fingerprint = str(cached["paths_sha256"].item())
                cached_version = int(cached["version"].item())
            if (
                cached_version == CACHE_VERSION
                and cached_fingerprint == fingerprint
                and array.shape == (len(path_strings), 4)
            ):
                print(f"[{split.upper()}] Loaded bbox cache: {cache_path}")
                return _decode_bbox_array(array)
            print(f"[{split.upper()}] Bbox cache is stale; rebuilding: {cache_path}")
        except Exception as exc:
            print(f"[{split.upper()}] Failed to load bbox cache ({exc}); rebuilding")

    def read_one(path: str):
        return _read_raw_bbox(path, find_json_for_image)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        raw_bboxes = list(
            tqdm(
                executor.map(read_one, path_strings),
                total=len(path_strings),
                desc=f"Cache {split} bboxes",
            )
        )

    array = np.asarray(
        [bbox if bbox is not None else MISSING_BBOX for bbox in raw_bboxes],
        dtype=np.int32,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        with temporary_path.open("wb") as file:
            np.savez(
                file,
                bboxes=array,
                paths_sha256=np.asarray(fingerprint),
                version=np.asarray(CACHE_VERSION, dtype=np.int32),
            )
        os.replace(temporary_path, cache_path)
        print(f"[{split.upper()}] Saved bbox cache: {cache_path}")
    except OSError as exc:
        print(f"[{split.upper()}] Could not save bbox cache: {exc}")
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
    return raw_bboxes


def clamp_bbox(
    bbox: tuple[int, int, int, int] | None,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int] | None:
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(image_width, x2)
    y2 = min(image_height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2
