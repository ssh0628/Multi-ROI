"""Labeled view-logit cache with explicit source and preprocessing validation."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from .data import Sample
from .model import IMAGE_MEAN, IMAGE_STD, MODEL_NAME
from .views import OFFSET_DIRECTIONS, ROIConfig


def file_digest(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_fingerprint(
    checkpoint: Path,
    manifest: Path,
    samples: tuple[Sample, ...],
    roi: ROIConfig,
    mode: str,
) -> str:
    # File stats detect ordinary image changes without decoding the dataset again.
    images = []
    for sample in samples:
        stat = sample.image_path.stat()
        images.append((str(sample.image_path), stat.st_size, stat.st_mtime_ns))
    payload = {
        "version": 1,
        "checkpoint": file_digest(checkpoint),
        "manifest": file_digest(manifest),
        "images": images,
        "roi": asdict(roi),
        "mode": mode,
        "normalization": (IMAGE_MEAN, IMAGE_STD),
        "view_directions": OFFSET_DIRECTIONS,
        "model": MODEL_NAME,
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_view_cache(path: Path, expected_fingerprint: str | None = None) -> dict:
    with np.load(path, allow_pickle=False) as source:
        required = {"view_logits", "labels", "classes"}
        if not required.issubset(source.files):
            raise ValueError(
                "Expected a labeled evaluation cache, not a single-image prediction cache"
            )
        if expected_fingerprint is not None and (
            "fingerprint" not in source or str(source["fingerprint"].item()) != expected_fingerprint
        ):
            raise ValueError(
                "Cache does not match checkpoint/data/ROI settings; use --overwrite to rebuild"
            )
        cache = {key: source[key] for key in source.files}
    logits, labels, classes = cache["view_logits"], cache["labels"], cache["classes"]
    if logits.ndim != 3 or labels.ndim != 1 or classes.ndim != 1:
        raise ValueError("Invalid cache dimensions; expected logits [samples, views, classes]")
    if (
        logits.shape[0] != len(labels)
        or logits.shape[-1] != len(classes)
        or labels.dtype.kind not in "iu"
    ):
        raise ValueError("Cache labels/classes do not match view logits")
    return cache
