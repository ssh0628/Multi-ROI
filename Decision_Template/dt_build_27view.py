from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build 27-view Decision Templates from a single classification model.")
    ap.add_argument("--ckpt_path", type=str, default="/root/project/dataset/result/aspect_letterbox/wce_seed20/best_val_macro_f1.pth")
    ap.add_argument("--npy_dir", type=str, default="/root/project/dataset/npy_path/consensus/sqrt/modify_same_as_orig")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val"])
    ap.add_argument("--save_dt_path", type=str, default="/root/project/dataset/result/decision_template/aspect_letterbox/wce_seed20/dt_27view.npy")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=20)
    ap.add_argument("--model_name", type=str, default="convnextv2_tiny.fcmae_ft_in22k_in1k")
    ap.add_argument("--drop_path", type=float, default=0.2)
    ap.add_argument("--num_classes", type=int, default=7)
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
    ap.add_argument("--cache_path", type=str, default=None, help="Defaults to <DT directory>/<split>_view_probs.npz")
    ap.add_argument("--reuse_cache", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save_cache", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out_report_path", type=str, default=None)
    return ap.parse_args()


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
                bbox = extract_roi_box(row["json_path"], img.width, img.height)
                if bbox is None:
                    dropped += 1
                    continue
                x1, y1, x2, y2 = bbox
                if min(x2 - x1, y2 - y1) < view_cfg.min_side_threshold:
                    dropped += 1
                    continue
        except Exception:
            dropped += 1
            continue
        kept.append(row)
    return kept, dropped


def cache_metadata(args, num_classes: int) -> dict:
    checkpoint = Path(args.ckpt_path)
    checkpoint_stat = checkpoint.stat()
    npy_dir = Path(args.npy_dir)
    paths_stat = (npy_dir / f"{args.split}_paths.npy").stat()
    labels_stat = (npy_dir / f"{args.split}_labels.npy").stat()
    return {
        "ckpt_path": str(checkpoint.resolve()),
        "ckpt_size": checkpoint_stat.st_size,
        "ckpt_mtime_ns": checkpoint_stat.st_mtime_ns,
        "npy_dir": str(Path(args.npy_dir).resolve()),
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


def load_probability_cache(cache_path: Path, metadata: dict, num_classes: int):
    if not cache_path.exists():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            paths = cache["paths"].astype(str)
            labels = cache["labels"].astype(np.int64, copy=False)
            view_probs = cache["view_probs"].astype(np.float32, copy=False)
            saved_metadata = json.loads(str(cache["metadata"].item()))
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"[CACHE] Ignoring unreadable probability cache: {exc}")
        return None

    if saved_metadata != metadata:
        print("[CACHE] Metadata changed; recomputing train probabilities.")
        return None
    expected_shape = (len(labels), 27, num_classes)
    if view_probs.shape != expected_shape or len(paths) != len(labels):
        print(f"[CACHE] Invalid cache arrays: paths={len(paths)}, labels={len(labels)}, probs={view_probs.shape}")
        return None
    return labels, view_probs


def aggregate_templates(labels: np.ndarray, view_probs: np.ndarray, num_classes: int):
    labels_tensor = torch.from_numpy(labels.astype(np.int64, copy=False))
    probabilities = torch.from_numpy(view_probs).to(torch.float64)
    class_sums = torch.zeros((num_classes, 27, num_classes), dtype=torch.float64)
    class_sums.index_add_(0, labels_tensor, probabilities)
    class_counts = torch.bincount(labels_tensor, minlength=num_classes)
    dt = torch.zeros_like(class_sums)
    nonempty = class_counts > 0
    dt[nonempty] = class_sums[nonempty] / class_counts[nonempty].view(-1, 1, 1)
    return dt, class_counts


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    npy_dir = Path(args.npy_dir)
    save_dt_path = Path(args.save_dt_path)
    save_dt_path.parent.mkdir(parents=True, exist_ok=True)
    out_report_path = Path(args.out_report_path) if args.out_report_path else save_dt_path.with_suffix(".report.json")
    cache_path = Path(args.cache_path) if args.cache_path else save_dt_path.with_name(f"{args.split}_view_probs.npz")
    output_paths = [save_dt_path.resolve(), out_report_path.resolve(), cache_path.resolve()]
    if len(set(output_paths)) != len(output_paths):
        raise ValueError("save_dt_path, out_report_path, and cache_path must be different files")

    classes = load_classes(npy_dir, args.num_classes)
    num_classes = len(classes)

    all_rows = load_split_rows(npy_dir, args.split)
    view_cfg = View27Config(
        min_side_threshold=args.min_side_threshold,
        small_scale=args.small_scale,
        base_scale=args.base_scale,
        large_scale=args.large_scale,
        shift_ratio=args.shift_ratio,
        pad_fill=args.pad_fill,
        crop_mode=args.crop_mode,
    )
    metadata = cache_metadata(args, num_classes)
    cached = load_probability_cache(cache_path, metadata, num_classes) if args.reuse_cache else None
    cache_used = cached is not None

    if cache_used:
        labels_np, view_probs = cached
        kept_row_count = len(labels_np)
        dropped_count = len(all_rows) - kept_row_count
        print(f"[CACHE] Reusing {cache_path}; no model forward is needed.")
    else:
        rows, dropped_count = build_valid_rows(all_rows, view_cfg)
        kept_row_count = len(rows)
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

        probability_parts = []
        label_parts = []
        with torch.inference_mode():
            for views, labels, _sample_ids in tqdm(loader, desc="Build DT"):
                bsz, n_views, c_in, h, w = views.shape
                flat_views = views.view(bsz * n_views, c_in, h, w).to(device, non_blocking=True)
                logits = model(flat_views)
                probs = torch.softmax(logits, dim=1).view(bsz, n_views, num_classes)
                probability_parts.append(probs.cpu().to(torch.float32).numpy())
                label_parts.append(labels.cpu().to(torch.int64).numpy())

        view_probs = np.concatenate(probability_parts, axis=0)
        labels_np = np.concatenate(label_parts, axis=0)
        if args.save_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                paths=np.asarray([row["sample_id"] for row in rows], dtype=str),
                labels=labels_np,
                view_probs=view_probs,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
            print(f"[CACHE] Saved train probabilities to {cache_path}")

    dt, class_counts = aggregate_templates(labels_np, view_probs, num_classes)

    print(f"[INFO] DT shape: {tuple(dt.shape)}")
    np.save(save_dt_path, dt.numpy())
    report = {
        "ckpt_path": args.ckpt_path,
        "npy_dir": str(npy_dir),
        "split": args.split,
        "save_dt_path": str(save_dt_path),
        "cache_path": str(cache_path),
        "cache_used": cache_used,
        "device": str(device),
        "num_classes": num_classes,
        "classes": classes,
        "view_count": 27,
        "dt_shape": list(dt.shape),
        "input_row_count": len(all_rows),
        "kept_row_count": kept_row_count,
        "dropped_row_count": dropped_count,
        "class_counts": {classes[i]: int(class_counts[i].item()) for i in range(num_classes)},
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
    out_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved DT to {save_dt_path}")
    print(f"[OK] Wrote {out_report_path}")


if __name__ == "__main__":
    main()
