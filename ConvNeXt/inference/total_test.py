"""Run one 27-view inference pass and derive every fusion result from its logits.

This replaces separate single/logit/probability/majority-vote inference scripts.
For multi-view mode the script stores logits with shape [N, 27, num_classes],
so individual view predictions remain available without repeating GPU forwards.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageOps
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from timm import create_model
from timm.data import resolve_data_config
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    from .bbox_cache import clamp_bbox, load_or_build_bbox_cache
    from .roi_crops import DEFAULT_LETTERBOX_FILL, ROI_CROP_METHODS
    from .ConvNeXt_inference import (
        extract_roi_box,
        find_json_for_image,
        normalize_rows,
        plot_cm,
        strip_module_prefix,
    )
except ImportError:
    from ConvNeXt.inference.bbox_cache import clamp_bbox, load_or_build_bbox_cache
    from ConvNeXt.inference.roi_crops import DEFAULT_LETTERBOX_FILL, ROI_CROP_METHODS
    from ConvNeXt.inference.ConvNeXt_inference import (
        extract_roi_box,
        find_json_for_image,
        normalize_rows,
        plot_cm,
        strip_module_prefix,
    )


ImageFile.LOAD_TRUNCATED_IMAGES = True

SCALE_FACTORS = (0.8, 1.0, 1.2)
OFFSET_DIRECTIONS = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0), (0, 0), (1, 0),
    (-1, 1), (0, 1), (1, 1),
)
CENTER_VIEW_INDEX = 13  # scale=1.0, offset=(0, 0)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("boolean value expected: true/false")


def crop_with_padding(image, center_x, center_y, crop_w, crop_h, fill):
    crop_w = max(1, int(crop_w))
    crop_h = max(1, int(crop_h))
    left = int(round(center_x - crop_w / 2.0))
    top = int(round(center_y - crop_h / 2.0))
    right = left + crop_w
    bottom = top + crop_h

    cropped = image.crop((
        max(0, left), max(0, top), min(image.width, right), min(image.height, bottom)
    ))
    border = (
        max(0, -left), max(0, -top),
        max(0, right - image.width), max(0, bottom - image.height),
    )
    return ImageOps.expand(cropped, border=border, fill=fill) if any(border) else cropped


def resize_crop(image, crop_method, image_size):
    if crop_method == "aspect_letterbox":
        width, height = image.size
        scale = image_size / float(max(width, height))
        resized = image.resize(
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            resample=Image.BICUBIC,
        )
        canvas = Image.new("RGB", (image_size, image_size), DEFAULT_LETTERBOX_FILL)
        canvas.paste(resized, ((image_size - resized.width) // 2, (image_size - resized.height) // 2))
        return canvas
    return image.resize((image_size, image_size), resample=Image.BICUBIC)


def build_views(image, bbox, crop_method, image_size, shift_ratio, pad_fill):
    """Return fixed 3-scale x 3x3-offset views in the training view order."""
    if bbox is None:
        base = resize_crop(image, crop_method, image_size)
        return [base.copy() for _ in range(27)]

    x1, y1, x2, y2 = bbox
    bbox_w, bbox_h = float(x2 - x1), float(y2 - y1)
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    views = []

    for scale in SCALE_FACTORS:
        if crop_method == "square_context":
            crop_w = crop_h = max(1, int(round(scale * max(bbox_w, bbox_h))))
        else:
            crop_w = max(1, int(round(scale * bbox_w)))
            crop_h = max(1, int(round(scale * bbox_h)))

        for direction_x, direction_y in OFFSET_DIRECTIONS:
            crop = crop_with_padding(
                image,
                center_x + direction_x * shift_ratio * crop_w,
                center_y + direction_y * shift_ratio * crop_h,
                crop_w,
                crop_h,
                pad_fill,
            )
            views.append(resize_crop(crop, crop_method, image_size))
    return views


class Fixed27ViewDataset(Dataset):
    def __init__(self, npy_dir, split, crop_method, transform, image_size, shift_ratio,
                 cache_bbox, bbox_cache_workers, pad_fill, view_mode):
        self.npy_dir = Path(npy_dir)
        self.paths = np.load(self.npy_dir / f"{split}_paths.npy", allow_pickle=False)
        self.labels = np.load(self.npy_dir / f"{split}_labels.npy", allow_pickle=False).astype(np.int64)
        if len(self.paths) != len(self.labels):
            raise ValueError("paths/labels length mismatch")
        self.crop_method = crop_method
        self.transform = transform
        self.image_size = image_size
        self.shift_ratio = shift_ratio
        self.pad_fill = pad_fill
        self.view_mode = view_mode
        self.raw_bboxes = None

        if cache_bbox:
            cache_path = self.npy_dir / f"{split}_bboxes_cache_v1.npz"
            self.raw_bboxes = load_or_build_bbox_cache(
                paths=[str(path) for path in self.paths],
                cache_path=cache_path,
                find_json_for_image=find_json_for_image,
                workers=bbox_cache_workers,
                split=split,
            )
            print(f"[{split.upper()}] Cached bbox: {sum(box is not None for box in self.raw_bboxes)}/{len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = str(self.paths[index])
        try:
            with Image.open(path) as raw_image:
                image = raw_image.convert("RGB")
            bbox = (
                clamp_bbox(self.raw_bboxes[index], image.width, image.height)
                if self.raw_bboxes is not None
                else None
            )
            if self.raw_bboxes is None:
                bbox = extract_roi_box(find_json_for_image(Path(path)), image.width, image.height)
            views = build_views(
                image, bbox, self.crop_method, self.image_size, self.shift_ratio, self.pad_fill
            )
            if self.view_mode == "single":
                views = [views[CENTER_VIEW_INDEX]]
        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
            fallback = Image.new("RGB", (self.image_size, self.image_size))
            views = [fallback.copy() for _ in range(1 if self.view_mode == "single" else 27)]

        return torch.stack([self.transform(view) for view in views]), self.labels[index], index


def forward_views(model, views, device, forward_batch):
    batch_size, num_views, channels, height, width = views.shape
    flat_views = views.reshape(batch_size * num_views, channels, height, width)
    parts = []
    for chunk in flat_views.split(forward_batch):
        with torch.inference_mode():
            parts.append(model(chunk.to(device, non_blocking=True)).cpu())
    return torch.cat(parts).reshape(batch_size, num_views, -1).numpy()


def majority_vote(view_logits, num_classes):
    view_predictions = view_logits.argmax(axis=2)
    votes = np.zeros((view_predictions.shape[0], num_classes), dtype=np.int16)
    for class_index in range(num_classes):
        votes[:, class_index] = (view_predictions == class_index).sum(axis=1)
    return votes.argmax(axis=1)


def save_metrics(out_dir, method, y_true, y_pred, classes):
    num_classes = len(classes)
    accuracy = float((y_true == y_pred).mean())
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=list(range(num_classes)), target_names=classes,
        output_dict=True, zero_division=0,
    )
    report_text = classification_report(
        y_true, y_pred, labels=list(range(num_classes)), target_names=classes,
        digits=4, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_norm = normalize_rows(cm)
    method_dir = output_dir_for_method(out_dir, method)
    method_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "method": method,
        "num_samples": int(len(y_true)),
        "accuracy": accuracy,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "classification_report": report_dict,
    }
    (method_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (method_dir / "report.txt").write_text(report_text, encoding="utf-8")
    np.save(method_dir / "cm_raw.npy", cm)
    np.save(method_dir / "cm_row_norm.npy", cm_norm)
    plot_cm(cm, classes, method_dir / "cm_raw.png", f"{method}: Confusion Matrix (Raw)")
    plot_cm(cm_norm, classes, method_dir / "cm_row_norm.png", f"{method}: Confusion Matrix (Row-Normalized)")
    return metrics


def save_prediction_csv(out_dir, method, paths, y_true, y_pred, scores, classes):
    path = output_dir_for_method(out_dir, method) / "predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "true_index", "true_class", "pred_index", "pred_class", *classes])
        for sample_path, label, prediction, score in zip(paths, y_true, y_pred, scores):
            writer.writerow([sample_path, int(label), classes[label], int(prediction), classes[prediction], *score.tolist()])


def output_dir_for_method(checkpoint_dir, method):
    """Keep the single-view result beside its checkpoint; nest fusion-only results."""
    subdirectories = {
        "single": None,
        "logit_avg": "logit_avg",
        "prob_avg": "probs_avg",
        "majority_vote": "mv",
    }
    subdirectory = subdirectories[method]
    return checkpoint_dir if subdirectory is None else checkpoint_dir / subdirectory


def load_cached_view_logits(out_dir, npy_dir, split, num_classes, expected_views):
    """Reuse a previous forward pass only when it matches the current test split."""
    cache_path = out_dir / "view_logits.npz"
    if not cache_path.exists():
        return None

    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            paths = cache["paths"]
            labels = cache["labels"].astype(np.int64, copy=False)
            view_logits = cache["view_logits"].astype(np.float32, copy=False)
        expected_paths = np.load(Path(npy_dir) / f"{split}_paths.npy", allow_pickle=False)
        expected_labels = np.load(Path(npy_dir) / f"{split}_labels.npy", allow_pickle=False).astype(np.int64)
    except (KeyError, OSError, ValueError) as exc:
        print(f"[CACHE] Ignoring unreadable view logits: {exc}")
        return None

    valid_shape = view_logits.shape == (len(expected_labels), expected_views, num_classes)
    valid_data = (
        np.array_equal(labels, expected_labels)
        and np.array_equal(paths.astype(str), expected_paths.astype(str))
    )
    if not valid_shape or not valid_data:
        print("[CACHE] Existing view logits do not match this split; recomputing.")
        return None
    return paths, labels, view_logits


def run_one(args):
    ckpt, npy_dir, out_dir = Path(args.ckpt), Path(args.npy_dir), Path(args.out_dir)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    if not npy_dir.exists():
        raise FileNotFoundError(f"NPY directory not found: {npy_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = json.loads((npy_dir / "classes.json").read_text(encoding="utf-8")).get("classes", [])
    if not classes:
        raise ValueError("classes.json has no classes")
    num_classes = len(classes)
    expected_views = 1 if args.view_mode == "single" else 27
    cached = (
        load_cached_view_logits(out_dir, npy_dir, args.split, num_classes, expected_views)
        if args.reuse_cached_logits
        else None
    )
    if cached is not None:
        paths, y_true, view_logits = cached
        print(f"[CACHE] Reusing {out_dir / 'view_logits.npz'}; no model forward is needed.")
    else:
        device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
        model = create_model(
            args.model_name,
            pretrained=False,
            num_classes=num_classes,
            drop_path_rate=args.drop_path,
        ).to(device)
        state = strip_module_prefix(torch.load(ckpt, map_location="cpu"))
        model.load_state_dict(state, strict=True)
        model.eval()
        data_config = resolve_data_config({}, model=model)
        transform = transforms.Compose([
            transforms.Resize((args.imgsz, args.imgsz)), transforms.ToTensor(),
            transforms.Normalize(data_config["mean"], data_config["std"]),
        ])

        dataset = Fixed27ViewDataset(
            npy_dir, args.split, args.roi_crop_method, transform, args.imgsz, args.shift_ratio,
            args.cache_bbox, args.bbox_cache_workers, args.pad_fill, args.view_mode,
        )
        loader = DataLoader(
            dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers,
            pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
        )

        print(f"[INFO] device={device}, samples={len(dataset)}, batch={args.batch}, forward_batch={args.forward_batch}")
        logits_parts = []
        with torch.inference_mode():
            for batch_index, (views, _, _) in enumerate(loader, start=1):
                logits_parts.append(forward_views(model, views, device, args.forward_batch))
                if batch_index % 25 == 0 or batch_index == len(loader):
                    print(f"[INFO] processed {min(batch_index * args.batch, len(dataset))}/{len(dataset)} samples")

        view_logits = np.concatenate(logits_parts, axis=0).astype(np.float32, copy=False)
        y_true = dataset.labels
        paths = np.asarray([str(path) for path in dataset.paths])
        if args.save_view_logits:
            np.savez_compressed(out_dir / "view_logits.npz", paths=paths, labels=y_true, view_logits=view_logits)

    probabilities = F.softmax(torch.from_numpy(view_logits), dim=2).numpy()
    if args.view_mode == "single":
        outputs = {
            "single": (view_logits[:, 0].argmax(axis=1), probabilities[:, 0]),
        }
    else:
        logits_avg = view_logits.mean(axis=1)
        probability_avg = probabilities.mean(axis=1)
        outputs = {
            "single": (
                view_logits[:, CENTER_VIEW_INDEX].argmax(axis=1),
                probabilities[:, CENTER_VIEW_INDEX],
            ),
            "logit_avg": (
                logits_avg.argmax(axis=1),
                F.softmax(torch.from_numpy(logits_avg), dim=1).numpy(),
            ),
            "prob_avg": (probability_avg.argmax(axis=1), probability_avg),
            "majority_vote": (majority_vote(view_logits, num_classes), probabilities.mean(axis=1)),
        }

    all_metrics = {}
    for method, (y_pred, scores) in outputs.items():
        all_metrics[method] = save_metrics(out_dir, method, y_true, y_pred, classes)
        save_prediction_csv(out_dir, method, paths, y_true, y_pred, scores, classes)
        print(f"[{method}] Accuracy={all_metrics[method]['accuracy']:.4f}, Macro F1={all_metrics[method]['macro_f1']:.4f}")

    (out_dir / "run_config.json").write_text(json.dumps({
        **vars(args), "center_view_index": CENTER_VIEW_INDEX if args.view_mode == "multi" else 0,
        "scale_factors": SCALE_FACTORS, "offset_directions": OFFSET_DIRECTIONS,
        "num_views": 27, "classes": classes,
    }, indent=2), encoding="utf-8")
    (out_dir / "fusion_summary.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_dir}")


def parse_batch_args():
    parser = argparse.ArgumentParser(
        description="Evaluate all required checkpoints without repeated fusion forwards."
    )
    parser.add_argument("--result_root", default="/root/project/dataset/result")
    parser.add_argument(
        "--npy_dir",
        default="/root/project/dataset/npy_path/consensus/sqrt/modify_same_as_orig",
    )
    parser.add_argument("--best_name", default="best_val_macro_f1.pth")
    parser.add_argument("--batch", default=16, type=int)
    parser.add_argument("--forward_batch", default=128, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shift_ratio", default=0.15, type=float)
    parser.add_argument("--multi_loss", default="wce", choices=("ce", "wce", "focal"))
    parser.add_argument(
        "--single_loss",
        default="wce",
        choices=("ce", "wce", "focal", "all"),
        help="Single-ROI loss line to evaluate; defaults to WCE with the Multi-ROI run.",
    )
    parser.add_argument("--skip_single", action="store_true")
    parser.add_argument("--skip_missing", action="store_true")
    parser.add_argument("--force", action="store_true", help="Re-run checkpoints with complete saved inference.")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def run_dir_name(loss, seed):
    return loss if seed == 0 else f"{loss}_seed{seed}"


def build_jobs(args):
    result_root = Path(args.result_root)
    jobs = []

    # Discover every available single-view checkpoint. Its result stays next to it.
    if not args.skip_single:
        single_root = result_root / "single_roi"
        for checkpoint in sorted(single_root.rglob(args.best_name)) if single_root.exists() else []:
            relative = checkpoint.relative_to(single_root)
            crop_method = relative.parts[0]
            run_dir = checkpoint.parent.name
            loss = run_dir.split("_seed", maxsplit=1)[0]
            if args.single_loss != "all" and loss != args.single_loss:
                continue
            seed = 0 if run_dir == loss else int(run_dir.rsplit("_seed", maxsplit=1)[1])
            jobs.append(("single", crop_method, loss, seed, checkpoint, checkpoint.parent))

    # Discover the requested multi-view loss line (WCE now, CE after its training).
    multi_root = result_root / "multi_roi"
    valid_run_dirs = {run_dir_name(args.multi_loss, seed) for seed in (0, 10, 20)}
    for checkpoint in sorted(multi_root.rglob(args.best_name)) if multi_root.exists() else []:
        relative = checkpoint.relative_to(multi_root)
        crop_method = relative.parts[0]
        run_dir = checkpoint.parent.name
        if crop_method not in ROI_CROP_METHODS or run_dir not in valid_run_dirs:
            continue
        seed = 0 if run_dir == args.multi_loss else int(run_dir.rsplit("_seed", maxsplit=1)[1])
        jobs.append(("multi", crop_method, args.multi_loss, seed, checkpoint, checkpoint.parent))
    return jobs


def make_job_args(batch_args, crop_method, checkpoint, output_dir, view_mode):
    return SimpleNamespace(
        ckpt=str(checkpoint),
        npy_dir=batch_args.npy_dir,
        out_dir=str(output_dir),
        split="test",
        view_mode=view_mode,
        roi_crop_method=crop_method,
        model_name="convnextv2_tiny.fcmae_ft_in22k_in1k",
        drop_path=0.2,
        imgsz=224,
        batch=batch_args.batch,
        forward_batch=batch_args.forward_batch,
        workers=batch_args.workers,
        device=batch_args.device,
        shift_ratio=batch_args.shift_ratio,
        pad_fill=0,
        cache_bbox=True,
        bbox_cache_workers=16,
        save_view_logits=True,
        reuse_cached_logits=not batch_args.force,
    )


def inference_complete(output_dir, view_mode):
    required = [
        output_dir / "fusion_summary.json",
        output_dir / "view_logits.npz",
        output_dir / "metrics.json",
        output_dir / "predictions.csv",
    ]
    if view_mode == "multi":
        for subdirectory in ("logit_avg", "probs_avg", "mv"):
            required.extend([
                output_dir / subdirectory / "metrics.json",
                output_dir / subdirectory / "predictions.csv",
            ])
    return all(path.exists() for path in required)


def main():
    args = parse_batch_args()
    jobs = build_jobs(args)
    print(f"[INFO] Scheduled model evaluations: {len(jobs)}")

    for index, (kind, crop_method, loss, seed, checkpoint, output_dir) in enumerate(jobs, start=1):
        print(
            f"\n[{index}/{len(jobs)}] {kind} | crop={crop_method} | "
            f"loss={loss} | seed={seed}\ncheckpoint: {checkpoint}"
        )
        if not checkpoint.exists():
            message = f"[MISSING] {checkpoint}"
            if args.skip_missing:
                print(message + " (skipped)")
                continue
            raise FileNotFoundError(message)
        view_mode = "single" if kind == "single" else "multi"
        if not args.force and inference_complete(output_dir, view_mode):
            print(f"[SKIP] Complete existing inference: {output_dir}")
            continue
        if args.dry_run:
            print(f"[DRY RUN] output: {output_dir}")
            continue

        run_one(make_job_args(
            args,
            crop_method,
            checkpoint,
            output_dir,
            view_mode,
        ))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n[DONE] Total test completed.")


if __name__ == "__main__":
    main()
