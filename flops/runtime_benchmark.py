from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import random
import statistics
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ConvNeXt.inference.bbox_cache import clamp_bbox, load_or_build_bbox_cache
from serving.config import DEFAULT_CONFIG, ServingConfig
from serving.inference import (
    aspect_letterbox,
    create_27view,
    crop_with_boundary_padding,
    image_to_tensor,
    load_model,
    validate_bbox,
)


ImageFile.LOAD_TRUNCATED_IMAGES = True

SUMMARY_COLUMNS = (
    "scope",
    "method",
    "views_generated_per_sample",
    "available_view_pool",
    "model_evaluations_per_sample",
    "mean_time",
    "std_time",
    "time_unit",
    "throughput",
    "throughput_unit",
    "time_ratio_vs_single",
    "additional_time_percent",
    "relative_network_compute_vs_single",
    "profiled_gflops",
    "peak_allocated_mib",
    "accuracy",
    "macro_f1",
)


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    index: int
    image_path: Path
    label: int
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class InferenceMeasurement:
    mode: str
    method: str
    views: int
    sample_index: int
    repeat: int
    image_path: str
    label: int
    prediction: int
    latency_ms: float
    peak_allocated_mib: float | None
    peak_incremental_mib: float | None


@dataclass(frozen=True, slots=True)
class TrainingMeasurement:
    method: str
    repeat: int
    batches: int
    samples: int
    elapsed_seconds: float
    images_per_second: float
    mean_loss: float
    peak_allocated_mib: float | None
    peak_incremental_mib: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure Single-ROI and Multi-ROI inference and training cost, "
            "then write one combined report."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--npy-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("outputs/runtime_benchmark"),
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--test-split", default="test")
    parser.add_argument(
        "--inference-samples",
        type=int,
        default=200,
        help="Valid test cases to measure. Zero uses the entire split.",
    )
    parser.add_argument("--inference-repeats", type=int, default=3)
    parser.add_argument("--inference-warmup", type=int, default=30)
    parser.add_argument(
        "--inference-precision",
        choices=("fp32", "fp16", "bf16"),
        default="fp32",
    )
    parser.add_argument(
        "--profile-flops",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--train-workers", type=int, default=32)
    parser.add_argument("--train-prefetch-factor", type=int, default=2)
    parser.add_argument("--bbox-cache-workers", type=int, default=32)
    parser.add_argument("--train-warmup-batches", type=int, default=10)
    parser.add_argument(
        "--train-measured-batches",
        type=int,
        default=0,
        help="Batches per repeat. Zero measures one complete epoch.",
    )
    parser.add_argument("--train-repeats", type=int, default=3)
    parser.add_argument("--train-log-every", type=int, default=25)
    parser.add_argument(
        "--train-precision",
        choices=("fp32", "fp16", "bf16"),
        default="bf16",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    args = parser.parse_args()

    if args.skip_inference and args.skip_training:
        parser.error("inference and training cannot both be skipped")
    if args.inference_samples < 0:
        parser.error("--inference-samples must be zero or greater")
    if args.inference_repeats <= 0 or args.train_repeats <= 0:
        parser.error("repeat counts must be greater than zero")
    if args.inference_warmup < 0 or args.train_warmup_batches < 0:
        parser.error("warm-up counts must be zero or greater")
    if args.train_measured_batches < 0 or args.train_log_every < 0:
        parser.error("measured batches and log interval must be zero or greater")
    if args.train_batch_size <= 0 or args.bbox_cache_workers <= 0:
        parser.error("batch size and bbox cache workers must be greater than zero")
    if args.train_workers < 0 or args.train_prefetch_factor <= 0:
        parser.error("invalid DataLoader worker/prefetch configuration")
    return args


def configure_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger("roi_runtime_benchmark")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "benchmark.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def find_json_for_image(image_path: Path) -> Path | None:
    candidates = (
        image_path.with_suffix(".json"),
        image_path.with_suffix(".JSON"),
        image_path.with_name(image_path.name + ".json"),
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def load_split_arrays(npy_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    paths_file = npy_dir / f"{split}_paths.npy"
    labels_file = npy_dir / f"{split}_labels.npy"
    if not paths_file.is_file() or not labels_file.is_file():
        raise FileNotFoundError(
            f"Missing {split}_paths.npy or {split}_labels.npy in {npy_dir}"
        )
    paths = np.load(paths_file, allow_pickle=False).astype(str)
    labels = np.load(labels_file, allow_pickle=False).astype(np.int64)
    if len(paths) != len(labels):
        raise ValueError(f"path/label mismatch: {len(paths)} != {len(labels)}")
    return paths, labels


def load_bboxes(
    paths: np.ndarray,
    npy_dir: Path,
    split: str,
    workers: int,
) -> list[tuple[int, int, int, int] | None]:
    return load_or_build_bbox_cache(
        paths=paths,
        cache_path=npy_dir / f"{split}_bboxes_cache_v1.npz",
        find_json_for_image=find_json_for_image,
        workers=workers,
        split=split,
    )


def open_rgb_image(path: str | Path) -> Image.Image:
    with Image.open(path) as source:
        source.load()
        return source.convert("RGB")


def resolve_device(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def resolve_precision(precision: str, device: torch.device) -> torch.dtype | None:
    if precision == "fp32" or device.type != "cuda":
        return None
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The selected CUDA device does not support BF16")
        return torch.bfloat16
    return torch.float16


def autocast_context(device: torch.device, dtype: torch.dtype | None):
    if device.type == "cuda" and dtype is not None:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def move_tensor(
    tensor: torch.Tensor,
    device: torch.device,
    channels_last: bool,
) -> torch.Tensor:
    tensor = tensor.to(device, non_blocking=device.type == "cuda")
    if channels_last and device.type == "cuda":
        tensor = tensor.contiguous(memory_format=torch.channels_last)
    return tensor


def system_metadata(device: torch.device) -> dict[str, object]:
    metadata: dict[str, object] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "device": str(device),
        "cuda_runtime": torch.version.cuda,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        metadata.update(
            {
                "gpu_name": torch.cuda.get_device_name(device),
                "gpu_total_memory_mib": properties.total_memory / (1024.0**2),
            }
        )
    return metadata


def create_single_view(
    image: Image.Image,
    bbox: Sequence[float],
    config: ServingConfig,
) -> Image.Image:
    x1, y1, x2, y2 = validate_bbox(image, bbox)
    crop = crop_with_boundary_padding(
        image=image,
        center_x=(x1 + x2) / 2.0,
        center_y=(y1 + y2) / 2.0,
        crop_width=max(1, int(round(x2 - x1))),
        crop_height=max(1, int(round(y2 - y1))),
        fill=config.boundary_fill,
    )
    return aspect_letterbox([crop], config)[0]


def create_random_training_view(
    image: Image.Image,
    bbox: Sequence[float],
    config: ServingConfig,
) -> Image.Image:
    x1, y1, x2, y2 = validate_bbox(image, bbox)
    bbox_width = x2 - x1
    bbox_height = y2 - y1
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    view_index = random.randrange(config.num_views)
    scale_index = view_index // len(config.offset_directions)
    offset_index = view_index % len(config.offset_directions)
    scale = config.scale_factors[scale_index]
    direction_x, direction_y = config.offset_directions[offset_index]
    crop_width = max(1, int(round(scale * bbox_width)))
    crop_height = max(1, int(round(scale * bbox_height)))
    shift_x = (
        direction_x * random.uniform(0.0, config.shift_ratio)
        if direction_x
        else 0.0
    )
    shift_y = (
        direction_y * random.uniform(0.0, config.shift_ratio)
        if direction_y
        else 0.0
    )
    crop = crop_with_boundary_padding(
        image=image,
        center_x=center_x + shift_x * crop_width,
        center_y=center_y + shift_y * crop_height,
        crop_width=crop_width,
        crop_height=crop_height,
        fill=config.boundary_fill,
    )
    return aspect_letterbox([crop], config)[0]


def prepare_single_tensor(
    image: Image.Image,
    bbox: Sequence[float],
    config: ServingConfig,
) -> torch.Tensor:
    return image_to_tensor([create_single_view(image, bbox, config)], config)


def prepare_multi_tensor(
    image: Image.Image,
    bbox: Sequence[float],
    config: ServingConfig,
) -> torch.Tensor:
    views = create_27view(image, bbox, config)
    return image_to_tensor(aspect_letterbox(views, config), config)


def run_inference_forward(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    amp_dtype: torch.dtype | None,
) -> int:
    device = tensor.device
    with torch.inference_mode(), autocast_context(device, amp_dtype):
        logits = model(tensor)
        fused_logits = logits.float().mean(dim=0)
        return int(F.softmax(fused_logits, dim=0).argmax().item())


def measure_operation(
    operation: Callable[[], int],
    device: torch.device,
) -> tuple[float, float | None, float | None, int]:
    synchronize(device)
    baseline = None
    if device.type == "cuda":
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter_ns()
    prediction = operation()
    synchronize(device)
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    if device.type == "cuda":
        peak_bytes = torch.cuda.max_memory_allocated(device)
        peak_mib = peak_bytes / (1024.0**2)
        incremental_mib = max(0, peak_bytes - int(baseline)) / (1024.0**2)
    else:
        peak_mib = None
        incremental_mib = None
    return elapsed_ms, peak_mib, incremental_mib, prediction


def profile_flops(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    amp_dtype: torch.dtype | None,
    device: torch.device,
) -> float | None:
    try:
        from torch.profiler import ProfilerActivity, profile

        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        synchronize(device)
        with profile(activities=activities, with_flops=True) as profiler:
            run_inference_forward(model, tensor, amp_dtype)
        synchronize(device)
        total = sum(int(event.flops or 0) for event in profiler.key_averages())
        return total / 1_000_000_000.0 if total > 0 else None
    except Exception:
        return None


def load_inference_samples(
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[list[BenchmarkSample], int]:
    paths, labels = load_split_arrays(args.npy_dir, args.test_split)
    bboxes = load_bboxes(
        paths,
        args.npy_dir,
        args.test_split,
        args.bbox_cache_workers,
    )
    indices = list(range(len(paths)))
    random.Random(args.seed).shuffle(indices)
    target = len(indices) if args.inference_samples == 0 else min(
        args.inference_samples,
        len(indices),
    )
    samples: list[BenchmarkSample] = []
    skipped = 0
    for index in indices:
        try:
            image = open_rgb_image(paths[index])
            bbox = clamp_bbox(bboxes[index], image.width, image.height)
            if bbox is None:
                raise ValueError("missing or invalid bbox")
        except (OSError, ValueError):
            skipped += 1
            continue
        samples.append(
            BenchmarkSample(
                index=index,
                image_path=Path(paths[index]),
                label=int(labels[index]),
                bbox=bbox,
            )
        )
        if len(samples) >= target:
            break
    if not samples:
        raise RuntimeError("No valid image/bbox pairs were found for inference")
    logger.info(
        "Inference cases: selected=%d split_size=%d invalid_skipped=%d",
        len(samples),
        len(paths),
        skipped,
    )
    return samples, len(paths)


def summarize_inference(
    raw: list[InferenceMeasurement],
    mode: str,
    method: str,
) -> dict[str, object]:
    selected = [row for row in raw if row.mode == mode and row.method == method]
    latencies = [row.latency_ms for row in selected]
    first_repeat = [row for row in selected if row.repeat == 0]
    peaks = [row.peak_allocated_mib for row in selected if row.peak_allocated_mib is not None]
    return {
        "mode": mode,
        "method": method,
        "views": selected[0].views,
        "mean_ms": statistics.fmean(latencies),
        "std_ms": statistics.pstdev(latencies) if len(latencies) > 1 else 0.0,
        "median_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "throughput_cases_per_s": 1000.0 / statistics.fmean(latencies),
        "peak_allocated_mib": max(peaks) if peaks else None,
        "accuracy": float(
            accuracy_score(
                [row.label for row in first_repeat],
                [row.prediction for row in first_repeat],
            )
        ),
        "macro_f1": float(
            f1_score(
                [row.label for row in first_repeat],
                [row.prediction for row in first_repeat],
                average="macro",
                zero_division=0,
            )
        ),
    }


def benchmark_inference(
    args: argparse.Namespace,
    config: ServingConfig,
    logger: logging.Logger,
) -> tuple[list[InferenceMeasurement], list[dict[str, object]], dict[str, object]]:
    samples, split_size = load_inference_samples(args, logger)
    model = load_model(config)
    device = next(model.parameters()).device
    amp_dtype = resolve_precision(args.inference_precision, device)

    first = samples[0]
    image = open_rgb_image(first.image_path)
    single_cpu = prepare_single_tensor(image, first.bbox, config)
    multi_cpu = prepare_multi_tensor(image, first.bbox, config)
    single_gpu = move_tensor(single_cpu, device, config.use_channels_last)
    multi_gpu = move_tensor(multi_cpu, device, config.use_channels_last)
    logger.info("Inference warm-up: %d iterations per shape", args.inference_warmup)
    for _ in range(args.inference_warmup):
        run_inference_forward(model, single_gpu, amp_dtype)
        run_inference_forward(model, multi_gpu, amp_dtype)
    synchronize(device)

    flops = {"single_roi_gflops": None, "multi_roi_gflops": None}
    if args.profile_flops:
        flops = {
            "single_roi_gflops": profile_flops(model, single_gpu, amp_dtype, device),
            "multi_roi_gflops": profile_flops(model, multi_gpu, amp_dtype, device),
        }
        logger.info("Inference profiled FLOPs: %s", flops)
    del single_cpu, multi_cpu, single_gpu, multi_gpu, image
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    raw: list[InferenceMeasurement] = []

    def record(
        sample: BenchmarkSample,
        repeat: int,
        mode: str,
        method: str,
        views: int,
        measurement: tuple[float, float | None, float | None, int],
    ) -> None:
        elapsed, peak, incremental, prediction = measurement
        raw.append(
            InferenceMeasurement(
                mode=mode,
                method=method,
                views=views,
                sample_index=sample.index,
                repeat=repeat,
                image_path=str(sample.image_path),
                label=sample.label,
                prediction=prediction,
                latency_ms=elapsed,
                peak_allocated_mib=peak,
                peak_incremental_mib=incremental,
            )
        )

    for case_number, sample in enumerate(samples, start=1):
        try:
            image = open_rgb_image(sample.image_path)
        except OSError as exc:
            logger.warning("Skipping unreadable image %s: %s", sample.image_path, exc)
            continue
        single_cpu = prepare_single_tensor(image, sample.bbox, config)
        multi_cpu = prepare_multi_tensor(image, sample.bbox, config)

        single_gpu = move_tensor(single_cpu, device, config.use_channels_last)
        multi_gpu = move_tensor(multi_cpu, device, config.use_channels_last)
        for repeat in range(args.inference_repeats):
            forward_operations = (
                (
                    "single_roi",
                    1,
                    lambda: run_inference_forward(model, single_gpu, amp_dtype),
                ),
                (
                    "multi_roi",
                    config.num_views,
                    lambda: run_inference_forward(model, multi_gpu, amp_dtype),
                ),
            )
            if (case_number + repeat) % 2:
                forward_operations = tuple(reversed(forward_operations))
            for method, views, operation in forward_operations:
                record(
                    sample,
                    repeat,
                    "forward_only",
                    method,
                    views,
                    measure_operation(operation, device),
                )
        del single_gpu, multi_gpu

        for repeat in range(args.inference_repeats):
            end_to_end_operations = (
                (
                    "single_roi",
                    1,
                    lambda: run_inference_forward(
                        model,
                        move_tensor(
                            prepare_single_tensor(image, sample.bbox, config),
                            device,
                            config.use_channels_last,
                        ),
                        amp_dtype,
                    ),
                ),
                (
                    "multi_roi",
                    config.num_views,
                    lambda: run_inference_forward(
                        model,
                        move_tensor(
                            prepare_multi_tensor(image, sample.bbox, config),
                            device,
                            config.use_channels_last,
                        ),
                        amp_dtype,
                    ),
                ),
            )
            if (case_number + repeat) % 2:
                end_to_end_operations = tuple(reversed(end_to_end_operations))
            for method, views, operation in end_to_end_operations:
                record(
                    sample,
                    repeat,
                    "end_to_end",
                    method,
                    views,
                    measure_operation(operation, device),
                )
        del single_cpu, multi_cpu, image
        if case_number % 10 == 0 or case_number == len(samples):
            logger.info("Inference progress: %d/%d", case_number, len(samples))

    summaries = [
        summarize_inference(raw, mode, method)
        for mode in ("forward_only", "end_to_end")
        for method in ("single_roi", "multi_roi")
    ]
    lookup = {(row["mode"], row["method"]): row for row in summaries}
    for mode in ("forward_only", "end_to_end"):
        single_ms = float(lookup[(mode, "single_roi")]["mean_ms"])
        for method in ("single_roi", "multi_roi"):
            row = lookup[(mode, method)]
            row["time_ratio_vs_single"] = float(row["mean_ms"]) / single_ms

    metadata = {
        "split": args.test_split,
        "split_size": split_size,
        "cases": len(samples),
        "repeats": args.inference_repeats,
        "warmup": args.inference_warmup,
        "precision": args.inference_precision,
        "measurement_order": "alternating single_roi and multi_roi",
        "profiled_gflops": flops,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    del model
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return raw, summaries, metadata


class TrainingDataset(Dataset):
    def __init__(
        self,
        paths: np.ndarray,
        labels: np.ndarray,
        bboxes: list[tuple[int, int, int, int] | None],
        method: str,
        transform: transforms.Compose,
        config: ServingConfig,
    ) -> None:
        self.paths = paths
        self.labels = labels
        self.bboxes = bboxes
        self.method = method
        self.transform = transform
        self.config = config

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        label = int(self.labels[index])
        try:
            image = open_rgb_image(self.paths[index])
            bbox = clamp_bbox(self.bboxes[index], image.width, image.height)
            if bbox is None:
                raise ValueError("missing or invalid bbox")
            if self.method == "single_roi":
                image = create_single_view(image, bbox, self.config)
            else:
                image = create_random_training_view(image, bbox, self.config)
        except (OSError, ValueError):
            image = Image.new(
                "RGB",
                (self.config.image_size, self.config.image_size),
                color=0,
            )
        return self.transform(image), label


def build_training_transform(config: ServingConfig) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.1, 0.1, 0.05, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(config.image_mean, config.image_std),
        ]
    )


def build_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = 1.0 / np.sqrt(counts)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_training_loader(
    dataset: Dataset,
    args: argparse.Namespace,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    kwargs: dict[str, object] = {
        "dataset": dataset,
        "batch_size": args.train_batch_size,
        "shuffle": True,
        "num_workers": args.train_workers,
        "pin_memory": True,
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    if args.train_workers > 0:
        kwargs.update(
            persistent_workers=True,
            prefetch_factor=args.train_prefetch_factor,
        )
    return DataLoader(**kwargs)


def training_step(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    channels_last: bool,
) -> tuple[float, int]:
    images = move_tensor(images, device, channels_last)
    labels = labels.to(device, non_blocking=device.type == "cuda")
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(device, amp_dtype):
        logits = model(images)
        loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
    return float(loss.detach().item()), int(labels.size(0))


def benchmark_training_method(
    method: str,
    args: argparse.Namespace,
    config: ServingConfig,
    paths: np.ndarray,
    labels: np.ndarray,
    bboxes: list[tuple[int, int, int, int] | None],
    logger: logging.Logger,
) -> list[TrainingMeasurement]:
    seed_everything(args.seed)
    model = load_model(config)
    device = next(model.parameters()).device
    amp_dtype = resolve_precision(args.train_precision, device)
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.train()

    dataset = TrainingDataset(
        paths=paths,
        labels=labels,
        bboxes=bboxes,
        method=method,
        transform=build_training_transform(config),
        config=config,
    )
    loader = build_training_loader(dataset, args)
    criterion = torch.nn.CrossEntropyLoss(
        weight=build_class_weights(labels, config.num_classes).to(device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    if args.train_warmup_batches:
        logger.info(
            "%s training warm-up: %d batches",
            method,
            args.train_warmup_batches,
        )
        iterator = iter(loader)
        for _ in range(args.train_warmup_batches):
            try:
                images, batch_labels = next(iterator)
            except StopIteration:
                break
            training_step(
                model,
                images,
                batch_labels,
                criterion,
                optimizer,
                device,
                amp_dtype,
                config.use_channels_last,
            )
        del iterator
        synchronize(device)

    measurements: list[TrainingMeasurement] = []
    for repeat in range(args.train_repeats):
        synchronize(device)
        baseline = None
        if device.type == "cuda":
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        batches = 0
        samples = 0
        weighted_loss = 0.0
        for images, batch_labels in loader:
            loss, batch_size = training_step(
                model,
                images,
                batch_labels,
                criterion,
                optimizer,
                device,
                amp_dtype,
                config.use_channels_last,
            )
            batches += 1
            samples += batch_size
            weighted_loss += loss * batch_size
            if args.train_log_every and batches % args.train_log_every == 0:
                logger.info(
                    "%s repeat=%d progress: batches=%d samples=%d",
                    method,
                    repeat,
                    batches,
                    samples,
                )
            if args.train_measured_batches and batches >= args.train_measured_batches:
                break
        synchronize(device)
        elapsed = time.perf_counter() - started
        if device.type == "cuda":
            peak_bytes = torch.cuda.max_memory_allocated(device)
            peak_mib = peak_bytes / (1024.0**2)
            incremental_mib = max(0, peak_bytes - int(baseline)) / (1024.0**2)
        else:
            peak_mib = None
            incremental_mib = None
        measurement = TrainingMeasurement(
            method=method,
            repeat=repeat,
            batches=batches,
            samples=samples,
            elapsed_seconds=elapsed,
            images_per_second=samples / elapsed,
            mean_loss=weighted_loss / samples,
            peak_allocated_mib=peak_mib,
            peak_incremental_mib=incremental_mib,
        )
        measurements.append(measurement)
        logger.info(
            "%s repeat=%d complete: batches=%d samples=%d time=%.3fs "
            "throughput=%.2f images/s peak=%.1f MiB",
            method,
            repeat,
            batches,
            samples,
            elapsed,
            measurement.images_per_second,
            peak_mib or 0.0,
        )

    del loader, dataset, criterion, optimizer, model
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return measurements


def summarize_training(
    raw: list[TrainingMeasurement],
    method: str,
) -> dict[str, object]:
    selected = [row for row in raw if row.method == method]
    times = [row.elapsed_seconds for row in selected]
    throughputs = [row.images_per_second for row in selected]
    peaks = [row.peak_allocated_mib for row in selected if row.peak_allocated_mib is not None]
    return {
        "method": method,
        "views_generated_per_sample": 1,
        "available_view_pool": 1 if method == "single_roi" else 27,
        "model_forward_backward_per_sample": 1,
        "batches_per_repeat": selected[0].batches,
        "samples_per_repeat": selected[0].samples,
        "mean_seconds": statistics.fmean(times),
        "std_seconds": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "mean_images_per_second": statistics.fmean(throughputs),
        "std_images_per_second": (
            statistics.pstdev(throughputs) if len(throughputs) > 1 else 0.0
        ),
        "peak_allocated_mib": max(peaks) if peaks else None,
    }


def benchmark_training(
    args: argparse.Namespace,
    config: ServingConfig,
    logger: logging.Logger,
) -> tuple[list[TrainingMeasurement], list[dict[str, object]], dict[str, object]]:
    paths, labels = load_split_arrays(args.npy_dir, args.train_split)
    bboxes = load_bboxes(
        paths,
        args.npy_dir,
        args.train_split,
        args.bbox_cache_workers,
    )
    logger.info(
        "Training benchmark: split=%s samples=%d batch=%d workers=%d "
        "measured_batches=%d precision=%s",
        args.train_split,
        len(paths),
        args.train_batch_size,
        args.train_workers,
        args.train_measured_batches,
        args.train_precision,
    )
    raw: list[TrainingMeasurement] = []
    for method in ("single_roi", "random_1_of_27"):
        raw.extend(
            benchmark_training_method(
                method,
                args,
                config,
                paths,
                labels,
                bboxes,
                logger,
            )
        )
    summaries = [
        summarize_training(raw, method)
        for method in ("single_roi", "random_1_of_27")
    ]
    single_time = float(summaries[0]["mean_seconds"])
    for row in summaries:
        row["time_ratio_vs_single"] = float(row["mean_seconds"]) / single_time
    metadata = {
        "split": args.train_split,
        "samples": len(paths),
        "batch_size": args.train_batch_size,
        "workers": args.train_workers,
        "prefetch_factor": args.train_prefetch_factor,
        "warmup_batches": args.train_warmup_batches,
        "measured_batches": args.train_measured_batches,
        "repeats": args.train_repeats,
        "precision": args.train_precision,
        "loss": "weighted_cross_entropy_inverse_sqrt",
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "fully_unfrozen": True,
    }
    return raw, summaries, metadata


def build_summary_rows(
    inference: list[dict[str, object]],
    training: list[dict[str, object]],
    inference_metadata: dict[str, object],
    args: argparse.Namespace,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    flops = inference_metadata.get("profiled_gflops", {})
    single_flops = flops.get("single_roi_gflops") if flops else None
    for result in inference:
        method = str(result["method"])
        method_flops = flops.get(f"{method}_gflops") if flops else None
        if method_flops is not None and single_flops:
            compute_ratio = float(method_flops) / float(single_flops)
        else:
            compute_ratio = 1.0 if method == "single_roi" else 27.0
        ratio = float(result["time_ratio_vs_single"])
        rows.append(
            {
                "scope": f"inference_{result['mode']}",
                "method": method,
                "views_generated_per_sample": int(result["views"]),
                "available_view_pool": int(result["views"]),
                "model_evaluations_per_sample": int(result["views"]),
                "mean_time": float(result["mean_ms"]),
                "std_time": float(result["std_ms"]),
                "time_unit": "ms/case",
                "throughput": float(result["throughput_cases_per_s"]),
                "throughput_unit": "cases/s",
                "time_ratio_vs_single": ratio,
                "additional_time_percent": (ratio - 1.0) * 100.0,
                "relative_network_compute_vs_single": compute_ratio,
                "profiled_gflops": method_flops,
                "peak_allocated_mib": result["peak_allocated_mib"],
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
            }
        )

    training_scope = (
        "training_epoch" if args.train_measured_batches == 0 else "training_batches"
    )
    training_unit = (
        "s/epoch"
        if args.train_measured_batches == 0
        else f"s/{args.train_measured_batches} batches"
    )
    for result in training:
        ratio = float(result["time_ratio_vs_single"])
        rows.append(
            {
                "scope": training_scope,
                "method": result["method"],
                "views_generated_per_sample": result["views_generated_per_sample"],
                "available_view_pool": result["available_view_pool"],
                "model_evaluations_per_sample": result[
                    "model_forward_backward_per_sample"
                ],
                "mean_time": result["mean_seconds"],
                "std_time": result["std_seconds"],
                "time_unit": training_unit,
                "throughput": result["mean_images_per_second"],
                "throughput_unit": "images/s",
                "time_ratio_vs_single": ratio,
                "additional_time_percent": (ratio - 1.0) * 100.0,
                "relative_network_compute_vs_single": 1.0,
                "profiled_gflops": None,
                "peak_allocated_mib": result["peak_allocated_mib"],
                "accuracy": None,
                "macro_f1": None,
            }
        )
    return rows


def format_number(value: object, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "# Single-ROI vs Multi-ROI Runtime Summary",
        "",
        "| Scope | Method | Generated views | View pool | Model evaluations | Mean time | Ratio | Compute ratio | Peak GPU MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {scope} | {method} | {views} | {pool} | {evaluations} | "
            "{time} {unit} | {ratio}x | {compute}x | {peak} |".format(
                scope=row["scope"],
                method=row["method"],
                views=row["views_generated_per_sample"],
                pool=row["available_view_pool"],
                evaluations=row["model_evaluations_per_sample"],
                time=format_number(row["mean_time"]),
                unit=row["time_unit"],
                ratio=format_number(row["time_ratio_vs_single"], 2),
                compute=format_number(row["relative_network_compute_vs_single"], 2),
                peak=format_number(row["peak_allocated_mib"], 1),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dataclass_csv(path: Path, rows: list[object]) -> None:
    if not rows:
        return
    dictionaries = [asdict(row) for row in rows]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(dictionaries[0].keys()))
        writer.writeheader()
        writer.writerows(dictionaries)


def main() -> None:
    args = parse_args()
    run_name = args.run_name or datetime.now().strftime("runtime_%Y%m%d_%H%M%S")
    output_dir = args.out_root / run_name
    logger = configure_logging(output_dir)
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = resolve_device(args.device)
    config = replace(
        DEFAULT_CONFIG,
        checkpoint_path=args.checkpoint,
        device=str(device),
        forward_batch_size=DEFAULT_CONFIG.num_views,
    )
    logger.info("Output directory: %s", output_dir)
    logger.info("Checkpoint: %s", args.checkpoint)
    logger.info("NPY directory: %s", args.npy_dir)
    logger.info("System: %s", json.dumps(system_metadata(device), ensure_ascii=False))

    inference_raw: list[InferenceMeasurement] = []
    inference_summaries: list[dict[str, object]] = []
    inference_metadata: dict[str, object] = {}
    if not args.skip_inference:
        inference_config = replace(
            config,
            use_amp=args.inference_precision != "fp32",
        )
        inference_raw, inference_summaries, inference_metadata = benchmark_inference(
            args,
            inference_config,
            logger,
        )

    training_raw: list[TrainingMeasurement] = []
    training_summaries: list[dict[str, object]] = []
    training_metadata: dict[str, object] = {}
    if not args.skip_training:
        training_config = replace(
            config,
            use_amp=args.train_precision != "fp32",
        )
        training_raw, training_summaries, training_metadata = benchmark_training(
            args,
            training_config,
            logger,
        )

    summary_rows = build_summary_rows(
        inference_summaries,
        training_summaries,
        inference_metadata,
        args,
    )
    write_dataclass_csv(output_dir / "inference_raw.csv", inference_raw)
    write_dataclass_csv(output_dir / "training_raw.csv", training_raw)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)
    write_markdown(output_dir / "summary.md", summary_rows)

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "system": system_metadata(device),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "model": {
            "name": config.model_name,
            "image_size": config.image_size,
            "num_views": config.num_views,
            "scale_factors": config.scale_factors,
            "shift_ratio": config.shift_ratio,
        },
        "training_design": {
            "single_roi": "One fixed scale-1.0 center view per sample.",
            "random_1_of_27": (
                "One randomly selected scale/offset view per sample; only that "
                "view is generated and used for one forward/backward pass."
            ),
            "proposed_relative_network_compute_vs_single": 1,
            "naive_full_27_relative_network_compute": 27,
        },
        "inference": inference_metadata,
        "training": training_metadata,
        "results": summary_rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Benchmark completed: %s", output_dir)
    for row in summary_rows:
        logger.info(
            "%s/%s | mean=%s %s ratio=%.2fx compute=%.2fx peak=%s MiB",
            row["scope"],
            row["method"],
            format_number(row["mean_time"]),
            row["time_unit"],
            row["time_ratio_vs_single"],
            row["relative_network_compute_vs_single"],
            format_number(row["peak_allocated_mib"], 1),
        )


if __name__ == "__main__":
    main()
