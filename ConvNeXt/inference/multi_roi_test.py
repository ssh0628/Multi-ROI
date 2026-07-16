from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from timm import create_model
from timm.data import resolve_data_config
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

try:
    from .views27 import View27Config, generate_27_views, resize_view
except ImportError:
    from views27 import View27Config, generate_27_views, resize_view


ImageFile.LOAD_TRUNCATED_IMAGES = True
DEFAULT_CROP_MODE = "aspect_letterbox"
SCALE_NAMES = ("small", "medium", "large")
OFFSET_NAMES = ("ul", "u", "ur", "l", "c", "r", "dl", "d", "dr")


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("boolean value expected: true/false")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate 27-view Decision Template classification.")
    ap.add_argument("--ckpt_path", type=str, default="/root/project/dataset/result/multi_roi/aspect_letterbox/wce/best_val_macro_f1.pth")
    ap.add_argument("--dt_path", type=str, default="/root/project/dataset/result/decision_template/aspect_letterbox/wce/dt_27view.npy")
    ap.add_argument(
        "--view_logits_npz",
        type=str,
        default=None,
        help=(
            "Optional cache path. Defaults to <DT directory>/<split>_view_logits.npz. "
            "An existing total_test view_logits.npz can also be supplied."
        ),
    )
    ap.add_argument("--reuse_view_logits", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save_view_logits", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--npy_dir", type=str, default="/root/project/dataset/npy_path/consensus/sqrt/modify_same_as_orig")
    ap.add_argument("--split", type=str, default="test", choices=["val", "test"])
    ap.add_argument("--out_dir", type=str, default="/root/project/dataset/result/decision_template/aspect_letterbox/wce")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model_name", type=str, default="convnextv2_tiny.fcmae_ft_in22k_in1k")
    ap.add_argument("--drop_path", type=float, default=0.2)
    ap.add_argument("--num_classes", type=int, default=7)
    ap.add_argument(
        "--aggregation",
        type=str,
        default="dt",
        choices=["dt", "logit_mean", "prob_mean", "majority_vote"],
        help=(
            "dt: Decision Template matching, "
            "logit_mean: mean raw logits over selected views, "
            "prob_mean: mean softmax probabilities over selected views, "
            "majority_vote: per-view argmax voting over selected views"
        ),
    )
    ap.add_argument("--metric", type=str, default="n", choices=["s2", "n", "s1", "s3", "i1", "i2", "i3"])
    ap.add_argument("--pad_fill", type=int, default=0)
    ap.add_argument("--min_side_threshold", type=int, default=20)
    ap.add_argument("--small_scale", type=float, default=0.8)
    ap.add_argument("--base_scale", type=float, default=1.0)
    ap.add_argument("--large_scale", type=float, default=1.2)
    ap.add_argument("--shift_ratio", type=float, default=0.15)
    ap.add_argument(
        "--crop_mode",
        type=str,
        default=DEFAULT_CROP_MODE,
        choices=["square_context", "aspect_letterbox", "roi_resize"],
    )
    ap.add_argument("--view_mode", type=str, default="all", choices=["all", "by_name", "by_index"])
    ap.add_argument("--ext_scales", type=str, default="small, medium, large")
    ap.add_argument("--offsets", type=str, default="c")
    ap.add_argument("--view_indices", type=str, default=None)
    ap.add_argument("--print_view_indices", type=str2bool, default=False)
    ap.add_argument("--debug_view_shapes", type=str2bool, default=True, help="Print selected view indices and first-batch DP/DT shapes for subset debugging.")
    ap.add_argument("--use_weighted", type=str2bool, default=False, help="Use weighted view aggregation instead of uniform aggregation.")
    ap.add_argument("--weight_search", type=str, default="none", choices=["none", "grid"], help="Weight search mode. Use grid on val only, then reuse saved weights for test.")
    ap.add_argument("--weight_grid_step", type=float, default=0.1, help="Grid step for weight search. Coarse values like 0.1 or 0.2 are recommended.")
    ap.add_argument("--weight_in", type=str, default=None, help="Path to load view weights from. Use this when evaluating with saved weights.")
    ap.add_argument("--weight_out", type=str, default=None, help="Path to save searched view weights to. Use this after grid search on val.")
    return ap.parse_args()


def parse_csv_list(raw: str | None) -> list[str]:
    if raw is None:
        return []
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def view_index_to_components(idx: int) -> tuple[str, str]:
    if idx < 0 or idx >= 27:
        raise ValueError(f"view index must be in [0, 26], got {idx}")
    return SCALE_NAMES[idx // 9], OFFSET_NAMES[idx % 9]


def make_view_indices(view_mode: str, ext_scales: str | None, offsets: str | None, view_indices: str | None):
    if view_mode == "all":
        return list(range(27))

    if view_mode == "by_index":
        items = parse_csv_list(view_indices)
        if not items:
            raise ValueError("--view_indices is required when --view_mode=by_index")
        indices = sorted({int(x) for x in items})
        invalid = [idx for idx in indices if idx < 0 or idx >= 27]
        if invalid:
            raise ValueError(f"view indices must be in [0, 26], got {invalid}")
        return indices

    if view_mode == "by_name":
        scale_items = parse_csv_list(ext_scales)
        offset_items = parse_csv_list(offsets)
        if not scale_items or scale_items == ["all"]:
            scale_items = list(SCALE_NAMES)
        if not offset_items or offset_items == ["all"]:
            offset_items = list(OFFSET_NAMES)

        scale_to_idx = {name: idx for idx, name in enumerate(SCALE_NAMES)}
        offset_to_idx = {name: idx for idx, name in enumerate(OFFSET_NAMES)}
        unknown_scales = [name for name in scale_items if name not in scale_to_idx]
        unknown_offsets = [name for name in offset_items if name not in offset_to_idx]
        if unknown_scales:
            raise ValueError(f"unknown ext_scales: {unknown_scales}")
        if unknown_offsets:
            raise ValueError(f"unknown offsets: {unknown_offsets}")

        return sorted({
            scale_to_idx[scale_name] * 9 + offset_to_idx[offset_name]
            for scale_name in scale_items
            for offset_name in offset_items
        })

    raise ValueError(f"Unsupported view_mode: {view_mode}")


def log_selected_views(view_indices: list[int], print_table: bool):
    print(f"Selected views: {len(view_indices)}/27")
    print(f"view_indices: {view_indices}")
    scale_counts = {name: 0 for name in SCALE_NAMES}
    for idx in view_indices:
        scale_name, _offset_name = view_index_to_components(idx)
        scale_counts[scale_name] += 1
    print(f"scale_counts: {scale_counts}")
    print(f"small_used: {scale_counts['small'] > 0}")
    if print_table:
        for idx in view_indices:
            scale_name, offset_name = view_index_to_components(idx)
            print(f"  {idx:02d}: {scale_name},{offset_name}")


def find_json_for_image(img_path: Path) -> Path | None:
    candidates = [
        img_path.with_suffix(".json"),
        img_path.with_suffix(".JSON"),
        img_path.with_name(img_path.name + ".json"),
        img_path.with_name(img_path.name + ".JSON"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def extract_roi_box(json_path: Path | None, img_w: int, img_h: int):
    if not json_path or not json_path.exists():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        labeling_info = data.get("labelingInfo")
        if not isinstance(labeling_info, list):
            return None
        for item in labeling_info:
            box_obj = item.get("box")
            if not isinstance(box_obj, dict):
                continue
            locations = box_obj.get("location")
            if not isinstance(locations, list) or not locations:
                continue
            loc = locations[0]
            x = int(loc.get("x"))
            y = int(loc.get("y"))
            w = int(loc.get("width"))
            h = int(loc.get("height"))
            if w <= 0 or h <= 0:
                continue
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)
            if x2 > x1 and y2 > y1:
                return (float(x1), float(y1), float(x2), float(y2))
    except Exception:
        return None
    return None


def strip_module_prefix(state_dict: dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def load_split_rows(npy_dir: Path, split: str):
    paths_file = npy_dir / f"{split}_paths.npy"
    labels_file = npy_dir / f"{split}_labels.npy"
    if not paths_file.exists() or not labels_file.exists():
        raise FileNotFoundError(f"Missing: {paths_file} or {labels_file}")

    paths = np.load(paths_file, allow_pickle=False)
    labels = np.load(labels_file, allow_pickle=False).astype(np.int64)
    if len(paths) != len(labels):
        raise ValueError(f"paths/labels length mismatch: {len(paths)} vs {len(labels)}")

    rows = []
    for p, y in zip(paths, labels):
        image_path = Path(p.item() if isinstance(p, np.generic) else str(p))
        rows.append(
            {
                "sample_id": image_path.as_posix(),
                "image_path": image_path,
                "json_path": find_json_for_image(image_path),
                "label": int(y),
            }
        )
    return rows


def load_classes(npy_dir: Path, default_num_classes: int):
    classes_path = npy_dir / "classes.json"
    if not classes_path.exists():
        return [f"A{i+1}" for i in range(default_num_classes)]
    meta = json.loads(classes_path.read_text(encoding="utf-8"))
    classes = meta.get("classes", [])
    if not classes:
        raise ValueError("classes.json exists but 'classes' is empty")
    return classes


class Views27Dataset(Dataset):
    def __init__(self, rows, transform, img_size: int, view_cfg: View27Config):
        self.rows = rows
        self.transform = transform
        self.img_size = int(img_size)
        self.view_cfg = view_cfg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        try:
            with Image.open(row["image_path"]) as img:
                img = img.convert("RGB")
                bbox = extract_roi_box(row["json_path"], img.width, img.height)
                if bbox is None:
                    raise ValueError("bbox_missing")
                views = generate_27_views(img, bbox, self.view_cfg)
                if len(views) != 27:
                    raise ValueError("invalid_view_count")
                views = [
                    self.transform(resize_view(v, self.img_size, self.view_cfg))
                    for v in views
                ]
        except Exception as exc:
            raise RuntimeError(f"Failed sample: {row['image_path']} ({exc})")
        return torch.stack(views, dim=0), int(row["label"]), row["sample_id"]


def build_valid_rows(rows, view_cfg: View27Config):
    kept = []
    dropped = 0
    for row in tqdm(rows, desc="Filter valid 27-view rows"):
        try:
            with Image.open(row["image_path"]) as img:
                img = img.convert("RGB")
                bbox = extract_roi_box(row["json_path"], img.width, img.height)
                if bbox is None:
                    dropped += 1
                    continue
                views = generate_27_views(img, bbox, view_cfg)
                if len(views) != 27:
                    dropped += 1
                    continue
        except Exception:
            dropped += 1
            continue
        kept.append(row)
    return kept, dropped


def compute_per_view_scores(dp: torch.Tensor, dt: torch.Tensor, metric: str) -> torch.Tensor:
    # dp: [B, V, C], dt: [C, V, C], return: [B, C, V]
    dt_b = dt.unsqueeze(0)
    dp_b = dp.unsqueeze(1)

    if metric == "s2":
        return 1.0 - torch.mean(torch.abs(dt_b - dp_b), dim=3)
    if metric == "n":
        return 1.0 - torch.mean((dt_b - dp_b).pow(2), dim=3)
    if metric == "s1":
        numer = torch.sum(torch.minimum(dt_b, dp_b), dim=3)
        denom = torch.sum(torch.maximum(dt_b, dp_b), dim=3).clamp_min(1e-12)
        return numer / denom
    if metric == "s3":
        term = torch.maximum(torch.minimum(dt_b, 1.0 - dp_b), torch.minimum(1.0 - dt_b, dp_b))
        return 1.0 - torch.mean(term, dim=3)
    if metric == "i1":
        numer = torch.sum(torch.minimum(dt_b, dp_b), dim=3)
        denom = torch.sum(dt_b, dim=3).clamp_min(1e-12)
        return numer / denom
    if metric == "i2":
        return 1.0 - torch.mean(torch.maximum(torch.zeros_like(dt_b), dt_b - dp_b), dim=3)
    if metric == "i3":
        return torch.mean(torch.maximum(1.0 - dt_b, dp_b), dim=3)
    raise ValueError(f"Unsupported metric: {metric}")


def view_logits_cache_metadata(args: argparse.Namespace, num_classes: int) -> dict:
    checkpoint = Path(args.ckpt_path)
    checkpoint_stat = checkpoint.stat()
    npy_dir = Path(args.npy_dir)
    paths_stat = (npy_dir / f"{args.split}_paths.npy").stat()
    labels_stat = (npy_dir / f"{args.split}_labels.npy").stat()
    return {
        "ckpt_path": str(checkpoint.resolve()),
        "ckpt_size": checkpoint_stat.st_size,
        "ckpt_mtime_ns": checkpoint_stat.st_mtime_ns,
        "npy_dir": str(npy_dir.resolve()),
        "paths_size": paths_stat.st_size,
        "paths_mtime_ns": paths_stat.st_mtime_ns,
        "labels_size": labels_stat.st_size,
        "labels_mtime_ns": labels_stat.st_mtime_ns,
        "split": args.split,
        "model_name": args.model_name,
        "num_classes": num_classes,
        "img_size": args.img_size,
        "min_side_threshold": args.min_side_threshold,
        "small_scale": args.small_scale,
        "base_scale": args.base_scale,
        "large_scale": args.large_scale,
        "shift_ratio": args.shift_ratio,
        "pad_fill": args.pad_fill,
        "crop_mode": args.crop_mode,
    }


def load_view_logits_cache(
    cache_path: Path,
    npy_dir: Path,
    split: str,
    num_classes: int,
    expected_metadata: dict,
):
    if not cache_path.exists():
        raise FileNotFoundError(f"view logits cache not found: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as cache:
        paths = cache["paths"].astype(str)
        labels = cache["labels"].astype(np.int64, copy=False)
        view_logits = cache["view_logits"].astype(np.float32, copy=False)
        saved_metadata = (
            json.loads(str(cache["metadata"].item()))
            if "metadata" in cache.files
            else None
        )

    if len(paths) != len(labels):
        raise ValueError(f"view logits paths/labels length mismatch: {len(paths)} vs {len(labels)}")
    expected_shape = (len(labels), 27, num_classes)
    if view_logits.shape != expected_shape:
        raise ValueError(f"view_logits shape mismatch: expected {expected_shape}, got {view_logits.shape}")

    if saved_metadata is not None:
        if saved_metadata != expected_metadata:
            raise ValueError("view logits cache metadata does not match the current evaluation settings")
        return paths, labels, view_logits

    expected_paths = np.load(npy_dir / f"{split}_paths.npy", allow_pickle=False).astype(str)
    expected_labels = np.load(npy_dir / f"{split}_labels.npy", allow_pickle=False).astype(np.int64)
    if not np.array_equal(paths, expected_paths):
        raise ValueError("view_logits paths do not match the requested NPY split")
    if not np.array_equal(labels, expected_labels):
        raise ValueError("view_logits labels do not match the requested NPY split")
    return paths, labels, view_logits


def validate_total_test_config(cache_path: Path, args: argparse.Namespace):
    config_path = cache_path.parent / "run_config.json"
    if not config_path.exists():
        print(f"[WARN] No run_config.json beside {cache_path}; paths, labels, and shape were validated only.")
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        "split": args.split,
        "view_mode": "multi",
        "roi_crop_method": args.crop_mode,
        "imgsz": args.img_size,
        "shift_ratio": args.shift_ratio,
        "pad_fill": args.pad_fill,
        "model_name": args.model_name,
        "num_views": 27,
    }
    mismatches = {
        key: {"expected": value, "cached": config.get(key)}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise ValueError(f"view_logits run_config mismatch: {mismatches}")
    cached_scales = config.get("scale_factors")
    expected_scales = [args.small_scale, args.base_scale, args.large_scale]
    if cached_scales is not None and list(cached_scales) != expected_scales:
        raise ValueError(
            f"view_logits scale_factors mismatch: expected {expected_scales}, cached {cached_scales}"
        )
    cached_checkpoint = config.get("ckpt")
    if cached_checkpoint and Path(cached_checkpoint).resolve() != Path(args.ckpt_path).resolve():
        raise ValueError(
            f"view_logits checkpoint mismatch: expected {args.ckpt_path}, cached {cached_checkpoint}"
        )


def scores_from_logits(
    logits: torch.Tensor,
    args: argparse.Namespace,
    dt: torch.Tensor | None,
    view_indices: list[int],
    num_classes: int,
    print_debug: bool,
):
    if logits.ndim != 3 or logits.shape[1:] != (27, num_classes):
        raise ValueError(f"Expected logits [B, 27, {num_classes}], got {tuple(logits.shape)}")
    if args.aggregation == "dt":
        probs = torch.softmax(logits, dim=2).cpu().to(torch.float32)
        selected_probs = probs[:, view_indices, :]
        if print_debug:
            print(f"[DEBUG] cached/raw logits shape: {tuple(logits.shape)}")
            print(f"[DEBUG] DP/probs shape after subset: {tuple(selected_probs.shape)}")
            print(f"[DEBUG] DT shape after subset: {tuple(dt.shape)}")
        return compute_per_view_scores(selected_probs, dt, args.metric)
    if args.aggregation == "logit_mean":
        selected_logits = logits[:, view_indices, :].cpu().to(torch.float32)
        if print_debug:
            print(f"[DEBUG] logits shape after subset: {tuple(selected_logits.shape)}")
        return selected_logits.permute(0, 2, 1).contiguous()
    if args.aggregation == "prob_mean":
        selected_probs = torch.softmax(logits[:, view_indices, :], dim=2).cpu().to(torch.float32)
        if print_debug:
            print(f"[DEBUG] probs shape after subset: {tuple(selected_probs.shape)}")
        return selected_probs.permute(0, 2, 1).contiguous()

    selected_logits = logits[:, view_indices, :].cpu().to(torch.float32)
    per_view_preds = selected_logits.argmax(dim=2)
    vote_counts = torch.zeros((logits.shape[0], num_classes), dtype=torch.float32)
    vote_counts.scatter_add_(1, per_view_preds, torch.ones_like(per_view_preds, dtype=torch.float32))
    return vote_counts.unsqueeze(2) / float(len(view_indices))


def compute_metric_scores(dp: torch.Tensor, dt: torch.Tensor, metric: str, weights: torch.Tensor | None = None) -> torch.Tensor:
    per_view_scores = compute_per_view_scores(dp, dt, metric)
    if weights is None:
        return per_view_scores.mean(dim=2)
    weights = weights.to(per_view_scores.device, dtype=per_view_scores.dtype)
    if weights.ndim != 1 or weights.numel() != per_view_scores.shape[2]:
        raise ValueError(f"weights shape mismatch: expected [{per_view_scores.shape[2]}], got {tuple(weights.shape)}")
    weights = weights / weights.sum().clamp_min(1e-12)
    return torch.sum(per_view_scores * weights.view(1, 1, -1), dim=2)


def iter_simplex_grid(n_weights: int, step: float):
    if n_weights <= 0:
        raise ValueError("n_weights must be positive")
    if step <= 0 or step > 1:
        raise ValueError("--weight_grid_step must be in (0, 1]")
    units_float = 1.0 / step
    units = int(round(units_float))
    if abs(units_float - units) > 1e-8:
        raise ValueError("--weight_grid_step must divide 1.0 exactly, e.g. 0.1, 0.2, 0.25")

    values = [0] * n_weights

    def rec(pos: int, remaining: int):
        if pos == n_weights - 1:
            values[pos] = remaining
            yield torch.tensor([v / units for v in values], dtype=torch.float32)
            return
        for v in range(remaining + 1):
            values[pos] = v
            yield from rec(pos + 1, remaining - v)

    yield from rec(0, units)


def load_weights(path: str, view_indices: list[int]) -> torch.Tensor:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        weights = data.get("weights")
        saved_indices = data.get("view_indices")
        if saved_indices is not None and [int(x) for x in saved_indices] != list(view_indices):
            raise ValueError(f"weight_in view_indices mismatch: saved={saved_indices}, current={view_indices}")
    else:
        weights = data
    if weights is None:
        raise ValueError(f"No 'weights' found in {path}")
    weights = torch.tensor([float(x) for x in weights], dtype=torch.float32)
    if weights.numel() != len(view_indices):
        raise ValueError(f"weight count mismatch: expected {len(view_indices)}, got {weights.numel()}")
    if torch.any(weights < 0):
        raise ValueError("weights must be non-negative")
    return weights / weights.sum().clamp_min(1e-12)


def save_weights(path: str, weights: torch.Tensor, view_indices: list[int], args: argparse.Namespace, best_accuracy: float):
    payload = {
        "weights": [float(x) for x in weights.tolist()],
        "view_indices": view_indices,
        "view_components": [
            {"index": int(idx), "scale": view_index_to_components(idx)[0], "offset": view_index_to_components(idx)[1]}
            for idx in view_indices
        ],
        "metric": args.metric,
        "view_mode": args.view_mode,
        "ext_scales": args.ext_scales,
        "offsets": args.offsets,
        "weight_grid_step": args.weight_grid_step,
        "best_accuracy": float(best_accuracy),
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def search_grid_weights(per_view_scores: torch.Tensor, labels: torch.Tensor, step: float) -> tuple[torch.Tensor, float]:
    n_views = per_view_scores.shape[2]
    if n_views >= 12:
        print(f"[WARN] Grid search over {n_views} views can be very slow.")
    best_weights = None
    best_acc = -1.0
    checked = 0
    for weights in tqdm(iter_simplex_grid(n_views, step), desc="Grid search weights"):
        scores = torch.sum(per_view_scores * weights.view(1, 1, -1), dim=2)
        preds = scores.argmax(dim=1)
        acc = float((preds == labels).float().mean().item())
        checked += 1
        if acc > best_acc:
            best_acc = acc
            best_weights = weights.clone()
    print(f"[INFO] Checked weight combinations: {checked}")
    if best_weights is None:
        raise RuntimeError("weight grid search produced no candidates")
    return best_weights, best_acc


def normalize_rows(cm: np.ndarray):
    denom = cm.sum(axis=1, keepdims=True).astype(np.float32)
    denom[denom == 0] = 1.0
    return cm.astype(np.float32) / denom


def plot_cm(cm, classes, save_path: Path, title: str):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.xticks(range(len(classes)), classes, rotation=45, ha="right")
    plt.yticks(range(len(classes)), classes)

    is_float = np.issubdtype(cm.dtype, np.floating)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            s = f"{v:.2f}" if is_float else str(v)
            plt.text(j, i, s, ha="center", va="center", fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    npy_dir = Path(args.npy_dir)
    classes = load_classes(npy_dir, args.num_classes)
    num_classes = len(classes)
    view_indices = make_view_indices(args.view_mode, args.ext_scales, args.offsets, args.view_indices)
    log_selected_views(view_indices, args.print_view_indices)
    if args.weight_search == "grid" and args.split != "val":
        raise ValueError("--weight_search=grid must be run on --split val")
    if args.use_weighted and args.weight_search == "none" and not args.weight_in:
        raise ValueError("--weight_in is required when --use_weighted true and --weight_search none")
    if args.aggregation in ("logit_mean", "prob_mean", "majority_vote") and (
        args.use_weighted or args.weight_search != "none" or args.weight_in or args.weight_out
    ):
        raise ValueError("Weighted DT options can only be used with --aggregation dt")

    dt = None
    if args.aggregation == "dt":
        dt_np = np.load(args.dt_path)
        print(f"[INFO] Loaded DT shape: {dt_np.shape}")
        if dt_np.shape != (num_classes, 27, num_classes):
            raise ValueError(
                f"DT shape mismatch: expected {(num_classes, 27, num_classes)}, got {tuple(dt_np.shape)}"
            )
        dt_np = dt_np[:, view_indices, :]
        print(f"[INFO] Selected DT shape: {dt_np.shape}")
        dt = torch.from_numpy(dt_np).to(torch.float32)
    elif args.aggregation == "logit_mean":
        print("[INFO] Aggregation: mean raw logits over selected views")
    elif args.aggregation == "prob_mean":
        print("[INFO] Aggregation: mean softmax probabilities over selected views")
    else:
        print("[INFO] Aggregation: majority vote over selected per-view predictions")

    y_true = []
    sample_id_rows = []
    per_view_score_batches = []
    printed_debug_shapes = False
    input_row_count = len(load_split_rows(npy_dir, args.split))
    explicit_cache_path = args.view_logits_npz is not None
    view_logits_cache_path = (
        Path(args.view_logits_npz)
        if explicit_cache_path
        else Path(args.dt_path).parent / f"{args.split}_view_logits.npz"
    )
    cache_metadata = view_logits_cache_metadata(args, num_classes)
    cached_logits = None
    if args.reuse_view_logits and view_logits_cache_path.exists():
        try:
            if explicit_cache_path:
                validate_total_test_config(view_logits_cache_path, args)
            cached_logits = load_view_logits_cache(
                view_logits_cache_path,
                npy_dir,
                args.split,
                num_classes,
                cache_metadata,
            )
        except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
            if explicit_cache_path:
                raise
            print(f"[CACHE] Ignoring invalid automatic cache: {exc}")

    cache_used = cached_logits is not None
    if cache_used:
        paths, labels_np, view_logits = cached_logits
        print(
            f"[CACHE] Reusing {view_logits_cache_path}; "
            "filtering, model loading, and forward pass are skipped."
        )
        for start in range(0, len(labels_np), args.batch_size):
            logits = torch.from_numpy(view_logits[start:start + args.batch_size])
            per_view_score_batches.append(
                scores_from_logits(
                    logits,
                    args,
                    dt,
                    view_indices,
                    num_classes,
                    args.debug_view_shapes and not printed_debug_shapes,
                )
            )
            printed_debug_shapes = True
        y_true = labels_np.tolist()
        sample_id_rows = paths.tolist()
        kept_row_count = len(labels_np)
        dropped_count = input_row_count - kept_row_count
        inference_source = "view_logits_npz"
    else:
        rows = load_split_rows(npy_dir, args.split)
        view_cfg = View27Config(
            min_side_threshold=args.min_side_threshold,
            small_scale=args.small_scale,
            base_scale=args.base_scale,
            large_scale=args.large_scale,
            shift_ratio=args.shift_ratio,
            pad_fill=args.pad_fill,
            crop_mode=args.crop_mode,
        )
        rows, dropped_count = build_valid_rows(rows, view_cfg)
        kept_row_count = len(rows)
        inference_source = "model_forward"

        model = create_model(
            args.model_name,
            pretrained=False,
            num_classes=num_classes,
            drop_path_rate=args.drop_path,
        )
        ckpt = torch.load(args.ckpt_path, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        model.load_state_dict(strip_module_prefix(ckpt), strict=True)
        model.to(device)
        model.eval()

        data_config = resolve_data_config({}, model=model)
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(data_config["mean"], data_config["std"]),
            ]
        )
        dataset = Views27Dataset(rows, transform, args.img_size, view_cfg)
        loader_kwargs = {
            "batch_size": args.batch_size,
            "shuffle": False,
            "num_workers": args.num_workers,
            "pin_memory": torch.cuda.is_available(),
        }
        if args.num_workers > 0:
            loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
        loader = DataLoader(dataset, **loader_kwargs)

        view_logit_batches = []
        with torch.inference_mode():
            for views, labels, sample_ids in tqdm(loader, desc="Eval DT"):
                bsz, n_views, c_in, h, w = views.shape
                if args.debug_view_shapes and not printed_debug_shapes:
                    print(f"[DEBUG] raw views tensor shape: {tuple(views.shape)}")
                    print(f"[DEBUG] raw num_views_generated: {n_views}")
                    print(f"[DEBUG] used_view_indices: {view_indices}")
                    print(f"[DEBUG] num_views_used: {len(view_indices)}")
                flat_views = views.view(bsz * n_views, c_in, h, w).to(device, non_blocking=True)
                logits = model(flat_views).view(bsz, n_views, num_classes).cpu().to(torch.float32)
                if args.save_view_logits:
                    view_logit_batches.append(logits.numpy())
                per_view_score_batches.append(
                    scores_from_logits(
                        logits,
                        args,
                        dt,
                        view_indices,
                        num_classes,
                        args.debug_view_shapes and not printed_debug_shapes,
                    )
                )
                printed_debug_shapes = True
                y_true.extend(labels.tolist())
                sample_id_rows.extend(sample_ids)

        if args.save_view_logits:
            view_logits_cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                view_logits_cache_path,
                paths=np.asarray(sample_id_rows, dtype=str),
                labels=np.asarray(y_true, dtype=np.int64),
                view_logits=np.concatenate(view_logit_batches, axis=0),
                metadata=np.asarray(json.dumps(cache_metadata, sort_keys=True)),
            )
            print(f"[CACHE] Saved raw 27-view logits: {view_logits_cache_path}")

    all_per_view_scores = torch.cat(per_view_score_batches, dim=0)
    labels_tensor = torch.tensor(y_true, dtype=torch.long)
    weights = None
    weight_search_best_accuracy = None
    if args.use_weighted:
        if args.weight_search == "grid":
            weights, weight_search_best_accuracy = search_grid_weights(
                all_per_view_scores,
                labels_tensor,
                args.weight_grid_step,
            )
            print(f"[INFO] Best grid accuracy: {weight_search_best_accuracy:.6f}")
            print(f"[INFO] Best weights: {[round(float(x), 6) for x in weights.tolist()]}")
            if args.weight_out:
                save_weights(args.weight_out, weights, view_indices, args, weight_search_best_accuracy)
                print(f"[INFO] Saved weights: {args.weight_out}")
        else:
            weights = load_weights(args.weight_in, view_indices)
            print(f"[INFO] Loaded weights: {args.weight_in}")
            print(f"[INFO] Weights: {[round(float(x), 6) for x in weights.tolist()]}")

    if args.aggregation == "majority_vote":
        scores = all_per_view_scores.squeeze(2)
    else:
        scores = (
            torch.sum(all_per_view_scores * weights.view(1, 1, -1), dim=2)
            if weights is not None
            else all_per_view_scores.mean(dim=2)
        )
    preds = scores.argmax(dim=1)
    y_pred = preds.tolist()

    score_rows = []
    for sid, true_idx, pred_idx, cls_scores in zip(sample_id_rows, y_true, y_pred, scores.tolist()):
        score_rows.append(
            {
                "sample_id": sid,
                "true_idx": int(true_idx),
                "pred_idx": int(pred_idx),
                "true_class": classes[int(true_idx)],
                "pred_class": classes[int(pred_idx)],
                "scores": {classes[i]: float(cls_scores[i]) for i in range(num_classes)},
            }
        )

    acc = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_row = normalize_rows(cm)

    report_json = {
        "ckpt_path": args.ckpt_path,
        "aggregation": args.aggregation,
        "dt_path": args.dt_path if args.aggregation == "dt" else None,
        "view_logits_npz": str(view_logits_cache_path),
        "view_logits_cache_used": cache_used,
        "inference_source": inference_source,
        "npy_dir": str(npy_dir),
        "split": args.split,
        "device": str(device),
        "num_classes": num_classes,
        "classes": classes,
        "view_count": len(view_indices),
        "source_view_count": 27,
        "view_mode": args.view_mode,
        "selected_view_indices": view_indices,
        "debug_view_shapes": args.debug_view_shapes,
        "metric": args.metric if args.aggregation == "dt" else None,
        "use_weighted": args.use_weighted,
        "weight_search": args.weight_search,
        "weight_grid_step": args.weight_grid_step,
        "weight_in": args.weight_in,
        "weight_out": args.weight_out,
        "weights": [float(x) for x in weights.tolist()] if weights is not None else None,
        "weight_search_best_accuracy": weight_search_best_accuracy,
        "input_row_count": input_row_count,
        "kept_row_count": kept_row_count,
        "dropped_row_count": dropped_count,
        "accuracy": acc,
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalized": cm_row.tolist(),
        "classification_report": report_text,
        "view_config": {
            "min_side_threshold": args.min_side_threshold,
            "small_scale": args.small_scale,
            "base_scale": args.base_scale,
            "large_scale": args.large_scale,
            "shift_ratio": args.shift_ratio,
            "pad_fill": args.pad_fill,
            "crop_mode": args.crop_mode,
        },
    }
    if args.aggregation == "dt":
        output_prefix = "dt_eval_27views"
    elif args.aggregation == "logit_mean":
        output_prefix = "logit_mean_eval_27views"
    elif args.aggregation == "prob_mean":
        output_prefix = "prob_mean_eval_27views"
    else:
        output_prefix = "majority_vote_eval_27views"
    (out_dir / f"{output_prefix}_report.json").write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / f"{output_prefix}_report.txt").write_text(report_text + "\n", encoding="utf-8")

    with (out_dir / f"{output_prefix}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["sample_id", "true_idx", "pred_idx", "true_class", "pred_class"] + [f"score_{cls}" for cls in classes]
        writer.writerow(header)
        for row in score_rows:
            writer.writerow(
                [row["sample_id"], row["true_idx"], row["pred_idx"], row["true_class"], row["pred_class"]]
                + [row["scores"][cls] for cls in classes]
            )

    plot_cm(
        cm,
        classes,
        out_dir / f"{output_prefix}_cm_raw.png",
        f"{args.aggregation} Confusion Matrix (Raw)",
    )
    plot_cm(
        cm_row,
        classes,
        out_dir / f"{output_prefix}_cm_row_norm.png",
        f"{args.aggregation} Confusion Matrix (Row-Normalized)",
    )

    print(f"Aggregation: {args.aggregation}")
    print(f"Accuracy: {acc:.6f}")
    print(f"Macro P:  {precision:.6f}")
    print(f"Macro R:  {recall:.6f}")
    print(f"Macro F1: {f1:.6f}")
    print()
    print(report_text)


if __name__ == "__main__":
    main()
