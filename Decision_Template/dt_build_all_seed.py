"""Build Decision Templates for multiple seeds with one 27-view data pass."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from timm import create_model
from timm.data import resolve_data_config
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

try:
    from . import dt_build_27view as single_build
except ImportError:
    import Decision_Template.dt_build_27view as single_build


@dataclass(frozen=True)
class SeedJob:
    seed: int
    run_name: str
    checkpoint: Path
    output_dir: Path
    dt_path: Path
    cache_path: Path
    report_path: Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build seed 0/10/20 Decision Templates while generating each 27-view sample once."
    )
    parser.add_argument(
        "--checkpoint_root",
        default="/root/project/dataset/result/multi_roi/aspect_letterbox",
        help="Contains wce, wce_seed10, and wce_seed20 checkpoint directories.",
    )
    parser.add_argument(
        "--output_root",
        default="/root/project/dataset/result/decision_template/aspect_letterbox",
    )
    parser.add_argument(
        "--npy_dir",
        default="/root/project/dataset/npy_path/consensus/sqrt/modify_same_as_orig",
    )
    parser.add_argument("--loss", default="wce", choices=("ce", "wce", "focal"))
    parser.add_argument("--seeds", default="0,10,20")
    parser.add_argument("--best_name", default="best_val_macro_f1.pth")
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model_name", default="convnextv2_tiny.fcmae_ft_in22k_in1k")
    parser.add_argument("--drop_path", type=float, default=0.2)
    parser.add_argument("--num_classes", type=int, default=7)
    parser.add_argument("--pad_fill", type=int, default=0)
    parser.add_argument("--min_side_threshold", type=int, default=20)
    parser.add_argument("--small_scale", type=float, default=0.8)
    parser.add_argument("--base_scale", type=float, default=1.0)
    parser.add_argument("--large_scale", type=float, default=1.2)
    parser.add_argument("--shift_ratio", type=float, default=0.15)
    parser.add_argument(
        "--crop_mode",
        default="aspect_letterbox",
        choices=("square_context", "aspect_letterbox", "roi_resize"),
    )
    parser.add_argument("--reuse_cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_cache", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def parse_seeds(raw: str):
    seeds = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds are not allowed: {seeds}")
    return seeds


def run_name(loss: str, seed: int):
    return loss if seed == 0 else f"{loss}_seed{seed}"


def build_jobs(args):
    checkpoint_root = Path(args.checkpoint_root)
    output_root = Path(args.output_root)
    jobs = []
    for seed in parse_seeds(args.seeds):
        name = run_name(args.loss, seed)
        checkpoint = checkpoint_root / name / args.best_name
        output_dir = output_root / name
        jobs.append(
            SeedJob(
                seed=seed,
                run_name=name,
                checkpoint=checkpoint,
                output_dir=output_dir,
                dt_path=output_dir / "dt_27view.npy",
                cache_path=output_dir / f"{args.split}_view_probs.npz",
                report_path=output_dir / "dt_27view.report.json",
            )
        )
    return jobs


def metadata_args(args, job: SeedJob):
    return SimpleNamespace(**vars(args), ckpt_path=str(job.checkpoint), seed=job.seed)


def load_model(args, job: SeedJob, device, num_classes: int):
    if not job.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {job.checkpoint}")
    model = create_model(
        args.model_name,
        pretrained=False,
        num_classes=num_classes,
        drop_path_rate=args.drop_path,
    )
    checkpoint = torch.load(job.checkpoint, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(single_build.strip_module_prefix(checkpoint), strict=True)
    model.to(device)
    model.eval()
    return model


def save_result(args, job, metadata, labels, probabilities, input_count, dropped_count, cache_used, classes):
    job.output_dir.mkdir(parents=True, exist_ok=True)
    dt, class_counts = single_build.aggregate_templates(labels, probabilities, len(classes))
    np.save(job.dt_path, dt.numpy())
    report = {
        "multi_seed_build": True,
        "seed": job.seed,
        "run_name": job.run_name,
        "ckpt_path": str(job.checkpoint),
        "npy_dir": args.npy_dir,
        "split": args.split,
        "save_dt_path": str(job.dt_path),
        "cache_path": str(job.cache_path),
        "cache_used": cache_used,
        "num_classes": len(classes),
        "classes": classes,
        "dt_shape": list(dt.shape),
        "input_row_count": input_count,
        "kept_row_count": len(labels),
        "dropped_row_count": dropped_count,
        "class_counts": {classes[index]: int(class_counts[index]) for index in range(len(classes))},
        "view_config": {
            "min_side_threshold": args.min_side_threshold,
            "small_scale": args.small_scale,
            "base_scale": args.base_scale,
            "large_scale": args.large_scale,
            "shift_ratio": args.shift_ratio,
            "pad_fill": args.pad_fill,
            "crop_mode": args.crop_mode,
        },
        "cache_metadata": metadata,
    }
    job.report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] seed={job.seed}: {job.dt_path}")


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    npy_dir = Path(args.npy_dir)
    classes = single_build.load_classes(npy_dir, args.num_classes)
    num_classes = len(classes)
    all_rows = single_build.load_split_rows(npy_dir, args.split)
    jobs = build_jobs(args)

    results = {}
    missing_jobs = []
    metadata_by_seed = {}
    for job in jobs:
        metadata = single_build.cache_metadata(metadata_args(args, job), num_classes)
        metadata_by_seed[job.seed] = metadata
        cached = (
            single_build.load_probability_cache(job.cache_path, metadata, num_classes)
            if args.reuse_cache
            else None
        )
        if cached is None:
            missing_jobs.append(job)
        else:
            labels, probabilities = cached
            results[job.seed] = (labels, probabilities, True)
            print(f"[CACHE] seed={job.seed}: {job.cache_path}")

    dropped_count = 0
    if missing_jobs:
        view_cfg = single_build.View27Config(
            min_side_threshold=args.min_side_threshold,
            small_scale=args.small_scale,
            base_scale=args.base_scale,
            large_scale=args.large_scale,
            shift_ratio=args.shift_ratio,
            pad_fill=args.pad_fill,
            crop_mode=args.crop_mode,
        )
        rows, dropped_count = single_build.build_valid_rows(all_rows, view_cfg)
        expected_labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
        expected_paths = np.asarray([row["sample_id"] for row in rows], dtype=str)

        models = {
            job.seed: load_model(args, job, device, num_classes)
            for job in missing_jobs
        }
        first_model = models[missing_jobs[0].seed]
        data_config = resolve_data_config({}, model=first_model)
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(data_config["mean"], data_config["std"]),
            ]
        )
        dataset = single_build.Views27Dataset(rows, transform, args.img_size, view_cfg)
        loader_kwargs = {
            "batch_size": args.batch_size,
            "shuffle": False,
            "num_workers": args.num_workers,
            "pin_memory": device.type == "cuda",
        }
        if args.num_workers > 0:
            loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
        loader = DataLoader(dataset, **loader_kwargs)

        probability_arrays = {
            job.seed: np.empty((len(rows), 27, num_classes), dtype=np.float32)
            for job in missing_jobs
        }
        cursor = 0
        with torch.inference_mode():
            for views, labels, _sample_ids in tqdm(loader, desc="Build all seed DTs"):
                batch_size, num_views, channels, height, width = views.shape
                next_cursor = cursor + batch_size
                batch_labels = labels.numpy().astype(np.int64, copy=False)
                if not np.array_equal(batch_labels, expected_labels[cursor:next_cursor]):
                    raise RuntimeError("DataLoader label order changed unexpectedly")
                flat_views = views.view(batch_size * num_views, channels, height, width).to(
                    device, non_blocking=True
                )
                for job in missing_jobs:
                    logits = models[job.seed](flat_views)
                    probabilities = torch.softmax(logits, dim=1).view(
                        batch_size, num_views, num_classes
                    )
                    probability_arrays[job.seed][cursor:next_cursor] = (
                        probabilities.cpu().to(torch.float32).numpy()
                    )
                cursor = next_cursor

        if cursor != len(rows):
            raise RuntimeError(f"Processed {cursor} rows, expected {len(rows)}")

        for job in missing_jobs:
            probabilities = probability_arrays[job.seed]
            results[job.seed] = (expected_labels, probabilities, False)
            if args.save_cache:
                job.output_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    job.cache_path,
                    paths=expected_paths,
                    labels=expected_labels,
                    view_probs=probabilities,
                    metadata=np.asarray(json.dumps(metadata_by_seed[job.seed], sort_keys=True)),
                )
                print(f"[CACHE] Saved seed={job.seed}: {job.cache_path}")

    for job in jobs:
        labels, probabilities, cache_used = results[job.seed]
        job_dropped_count = len(all_rows) - len(labels) if cache_used else dropped_count
        save_result(
            args,
            job,
            metadata_by_seed[job.seed],
            labels,
            probabilities,
            len(all_rows),
            job_dropped_count,
            cache_used,
            classes,
        )

    print(f"[DONE] Built {len(jobs)} Decision Templates with one shared data pass.")


if __name__ == "__main__":
    main()
