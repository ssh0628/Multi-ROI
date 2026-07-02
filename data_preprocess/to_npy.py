# data_preprocess/to_npy.py
"""
Build plain ConvNeXt-friendly NPY caches from either:
  1) flat class folders:
       dataset_root/
         A1/
         A2/
         ...
  2) pre-split folders:
       dataset_root/
         train/A1/
         val/A1/
         test/A1/

Default behavior is plain path/label cache generation without sqrt sampling.
The output format matches the training scripts in this repository:
  - train_paths.npy / train_labels.npy
  - val_paths.npy / val_labels.npy
  - test_paths.npy / test_labels.npy
  - classes.json
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        return iterable


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
SPLIT_NAMES = ("train", "val", "test")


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
    ap = argparse.ArgumentParser(
        description="Build plain NPY caches for ConvNeXt from flat class folders or existing split folders."
    )
    ap.add_argument(
        "--dataset_root",
        default="/root/project/dataset/original",
        type=str,
        help="Dataset root. Supports either flat class folders or train/val/test/class layout.",
    )
    ap.add_argument(
        "--out_dir",
        default="/root/project/dataset/cache_npy",
        type=str,
        help="Output directory for ConvNeXt *_paths.npy / *_labels.npy files.",
    )
    ap.add_argument(
        "--classes",
        default="A1,A2,A3,A4,A5,A6,A7",
        type=str,
        help="Comma-separated class names. If empty, auto-detect from dataset_root.",
    )
    ap.add_argument(
        "--splits",
        default="train,val,test",
        type=str,
        help="Comma-separated split names to generate or read.",
    )
    ap.add_argument(
        "--split_ratios",
        default="7,1.5,1.5",
        type=str,
        help="Comma-separated split ratios. Used only for flat class folders.",
    )
    ap.add_argument(
        "--use_existing_split",
        type=str2bool,
        default=True,
        help=(
            "true: read existing dataset_root/{train,val,test}/{class} folders. "
            "false: split flat dataset_root/{class} folders using --split_ratios. "
            "If omitted, layout is auto-detected."
        ),
    )
    ap.add_argument(
        "--seed",
        default=0,
        type=int,
        help="Random seed used when generating train/val/test from flat class folders.",
    )
    ap.add_argument(
        "--mode",
        type=str,
        default="paths",
        choices=["paths", "images"],
        help="paths: save paths+labels. images: also save resized image memmaps.",
    )
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--dtype", type=str, default="uint8", choices=["uint8", "float32"])
    return ap.parse_args()


def list_images(root: Path) -> list[Path]:
    return [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix in IMG_EXTS and not p.name.startswith(".nfs")
    ]


def process_image(img_path: Path, img_size: int):
    with Image.open(img_path) as img:
        img = img.convert("RGB")
        if img.size != (img_size, img_size):
            img = img.resize((img_size, img_size), resample=Image.BICUBIC)
        return np.asarray(img)


def parse_csv_list(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_split_config(args: argparse.Namespace) -> tuple[list[str], list[float]]:
    splits = parse_csv_list(args.splits)
    ratios = [float(x.strip()) for x in args.split_ratios.split(",") if x.strip()]
    if len(splits) != len(ratios):
        raise ValueError(
            f"--splits and --split_ratios length mismatch: {len(splits)} vs {len(ratios)}"
        )
    if any(r <= 0 for r in ratios):
        raise ValueError(f"--split_ratios must be positive: {ratios}")
    return splits, ratios


def split_counts(n: int, ratios: list[float]) -> list[int]:
    total = sum(ratios)
    raw = [n * r / total for r in ratios]
    base = [int(np.floor(x)) for x in raw]
    remain = n - sum(base)
    frac_order = sorted(
        range(len(ratios)),
        key=lambda i: (raw[i] - base[i], -i),
        reverse=True,
    )
    for i in range(remain):
        base[frac_order[i % len(frac_order)]] += 1
    return base


def detect_layout(dataset_root: Path, use_existing_split: bool | None) -> str:
    if use_existing_split is True:
        return "split"
    if use_existing_split is False:
        return "flat"
    if (dataset_root / "train").is_dir():
        return "split"
    return "flat"


def detect_classes(dataset_root: Path, layout: str) -> list[str]:
    if layout == "split":
        train_dir = dataset_root / "train"
        return sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    return sorted([d.name for d in dataset_root.iterdir() if d.is_dir()])


def resolve_classes(dataset_root: Path, layout: str, raw_classes: str) -> list[str]:
    if raw_classes.strip():
        return parse_csv_list(raw_classes)
    return detect_classes(dataset_root, layout)


def build_split_map_from_flat(
    dataset_root: Path,
    classes: list[str],
    split_names: list[str],
    split_ratios: list[float],
    seed: int,
) -> dict[str, dict[str, list[str]]]:
    random.seed(seed)
    split_map = {split: {cls: [] for cls in classes} for split in split_names}

    for cls in tqdm(classes, desc="Scan classes"):
        cls_dir = dataset_root / cls
        if not cls_dir.exists():
            print(f"[WARN] Missing class folder: {cls_dir}")
            continue

        paths = [str(p) for p in sorted(list_images(cls_dir))]
        random.shuffle(paths)
        counts = split_counts(len(paths), split_ratios)

        start = 0
        for split, count in zip(split_names, counts):
            end = start + count
            split_map[split][cls] = paths[start:end]
            start = end
    return split_map


def build_split_map_from_existing(
    dataset_root: Path,
    classes: list[str],
    split_names: list[str],
) -> dict[str, dict[str, list[str]]]:
    split_map = {split: {cls: [] for cls in classes} for split in split_names}

    for split in split_names:
        split_dir = dataset_root / split
        if not split_dir.exists():
            print(f"[WARN] Missing split folder: {split_dir}")
            continue

        for cls in tqdm(classes, desc=f"Scan {split}"):
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                continue
            split_map[split][cls] = [str(p) for p in sorted(list_images(cls_dir))]
    return split_map


def save_paths_cache(
    out_dir: Path,
    split_map: dict[str, dict[str, list[str]]],
    classes: list[str],
) -> dict[str, dict[str, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    class2idx = {c: i for i, c in enumerate(classes)}
    (out_dir / "classes.json").write_text(
        json.dumps({"classes": classes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    split_counts_by_class: dict[str, dict[str, int]] = {}

    for split, per_class in split_map.items():
        paths: list[str] = []
        labels: list[int] = []
        split_counts_by_class[split] = {}

        for cls in tqdm(classes, desc=f"Build {split}"):
            cls_paths = per_class.get(cls, [])
            split_counts_by_class[split][cls] = len(cls_paths)
            paths.extend(cls_paths)
            labels.extend([class2idx[cls]] * len(cls_paths))

        paths_np = np.array(paths, dtype=np.str_)
        labels_np = np.array(labels, dtype=np.int64)
        np.save(out_dir / f"{split}_paths.npy", paths_np)
        np.save(out_dir / f"{split}_labels.npy", labels_np)
        print(f"[OK] {split}: saved {len(paths_np)} samples -> {out_dir}")

    return split_counts_by_class


def save_images_cache(
    out_dir: Path,
    split_map: dict[str, dict[str, list[str]]],
    classes: list[str],
    img_size: int,
    dtype: str,
):
    np_dtype = np.uint8 if dtype == "uint8" else np.float32

    for split, per_class in split_map.items():
        candidates: list[tuple[Path, int]] = []
        for cls_idx, cls in enumerate(classes):
            for p in per_class.get(cls, []):
                candidates.append((Path(p), cls_idx))

        if not candidates:
            print(f"[WARN] {split}: no images found")
            continue

        valid_items: list[tuple[Path, int]] = []
        stats = {"total": len(candidates), "valid": 0, "dropped": 0, "errors": []}

        print(f"[{split}] Pass 1: validating {len(candidates)} samples...")
        for img_path, label in tqdm(candidates, desc=f"Validate {split}"):
            try:
                _ = process_image(img_path, img_size)
                valid_items.append((img_path, label))
                stats["valid"] += 1
            except Exception as e:
                stats["dropped"] += 1
                if len(stats["errors"]) < 10:
                    stats["errors"].append(f"{img_path.name}: {e}")

        if not valid_items:
            print(f"[ERR] {split}: no valid images after validation")
            continue

        print(f"[{split}] Pass 2: writing {len(valid_items)} samples...")
        dat_path = out_dir / f"{split}_images.dat"
        x_mem = np.memmap(
            dat_path,
            mode="w+",
            dtype=np_dtype,
            shape=(len(valid_items), img_size, img_size, 3),
        )
        y = np.zeros((len(valid_items),), dtype=np.int64)
        paths = np.empty((len(valid_items),), dtype=np.str_)

        for i, (img_path, label) in enumerate(tqdm(valid_items, desc=f"Write {split}")):
            arr = process_image(img_path, img_size)
            if np_dtype == np.float32:
                arr = arr.astype(np.float32) / 255.0
            else:
                arr = arr.astype(np.uint8)
            x_mem[i] = arr
            y[i] = label
            paths[i] = str(img_path)

        x_mem.flush()
        np.save(out_dir / f"{split}_labels.npy", y)
        np.save(out_dir / f"{split}_paths.npy", paths)

        meta = {
            "split": split,
            "shape": [int(len(valid_items)), int(img_size), int(img_size), 3],
            "dtype": dtype,
            "count": int(len(valid_items)),
            "stats": stats,
            "data_file": f"{split}_images.dat",
            "labels_file": f"{split}_labels.npy",
            "paths_file": f"{split}_paths.npy",
        }
        (out_dir / f"{split}_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[OK] {split}: image cache saved")


def write_reports(
    out_dir: Path,
    dataset_root: Path,
    layout: str,
    classes: list[str],
    split_names: list[str],
    split_ratios: list[float],
    seed: int,
    split_counts_by_class: dict[str, dict[str, int]],
    use_existing_split: bool | None,
):
    summary = {
        "dataset_root": str(dataset_root),
        "out_dir": str(out_dir),
        "layout": layout,
        "use_existing_split": use_existing_split,
        "classes": classes,
        "splits": split_names,
        "split_ratios": split_ratios,
        "seed": seed,
        "counts_by_split": split_counts_by_class,
        "totals_by_split": {
            split: int(sum(split_counts_by_class.get(split, {}).values()))
            for split in split_names
        },
    }
    (out_dir / "split_config.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "Plain NPY Build",
        "",
        f"dataset_root: {dataset_root}",
        f"out_dir: {out_dir}",
        f"layout: {layout}",
        f"use_existing_split: {use_existing_split}",
        f"classes: {', '.join(classes)}",
        f"splits: {', '.join(split_names)}",
        f"split_ratios: {', '.join(str(x) for x in split_ratios)}",
        f"seed: {seed}",
        "",
        "[Split Summary]",
    ]
    for split in split_names:
        lines.append(f"{split}: {summary['totals_by_split'][split]}")
        for cls in classes:
            lines.append(f"  {cls}: {split_counts_by_class.get(split, {}).get(cls, 0)}")

    (out_dir / "split_config.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {(out_dir / 'split_config.json')}")
    print(f"[OK] Wrote {(out_dir / 'split_config.txt')}")


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    split_names, split_ratios = parse_split_config(args)

    if not dataset_root.exists():
        print(f"[ERR] Dataset root not found: {dataset_root}")
        sys.exit(1)

    layout = detect_layout(dataset_root, args.use_existing_split)
    classes = resolve_classes(dataset_root, layout, args.classes)
    if not classes:
        print("[ERR] No classes found.")
        sys.exit(1)

    print(f"[Info] dataset_root={dataset_root}")
    print(f"[Info] out_dir={out_dir}")
    print(f"[Info] layout={layout}")
    print(f"[Info] use_existing_split={args.use_existing_split}")
    print(f"[Info] classes={classes}")
    print(f"[Info] splits={split_names}")
    print(f"[Info] split_ratios={split_ratios}")
    print(f"[Info] seed={args.seed}")

    if layout == "flat":
        split_map = build_split_map_from_flat(
            dataset_root=dataset_root,
            classes=classes,
            split_names=split_names,
            split_ratios=split_ratios,
            seed=args.seed,
        )
    else:
        split_map = build_split_map_from_existing(
            dataset_root=dataset_root,
            classes=classes,
            split_names=split_names,
        )

    split_counts_by_class = save_paths_cache(out_dir, split_map, classes)
    write_reports(
        out_dir=out_dir,
        dataset_root=dataset_root,
        layout=layout,
        classes=classes,
        split_names=split_names,
        split_ratios=split_ratios,
        seed=args.seed,
        split_counts_by_class=split_counts_by_class,
        use_existing_split=args.use_existing_split,
    )

    if args.mode == "images":
        save_images_cache(
            out_dir=out_dir,
            split_map=split_map,
            classes=classes,
            img_size=args.imgsz,
            dtype=args.dtype,
        )


if __name__ == "__main__":
    main()