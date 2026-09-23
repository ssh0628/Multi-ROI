"""Build path/label NPY caches from flat or pre-split class folders."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm


IMG_EXTS = {".jpg", ".jpeg", ".png"}
DEFAULT_CLASSES = "A1,A2,A3,A4,A5,A6,A7"


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("boolean value expected: true/false")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build train/val/test path and label NPY files from flat class "
            "folders or an existing split."
        )
    )
    parser.add_argument(
        "--dataset_root",
        required=True,
        help=(
            "Dataset root containing either {class}/... or "
            "{split}/{class}/... folders."
        ),
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Output directory for NPY files and build reports.",
    )
    parser.add_argument(
        "--classes",
        default=DEFAULT_CLASSES,
        help="Comma-separated class names. Pass an empty string to auto-detect.",
    )
    parser.add_argument(
        "--splits",
        default="train,val,test",
        help="Comma-separated split names.",
    )
    parser.add_argument(
        "--split_ratios",
        default="7,1.5,1.5",
        help="Ratios used only when splitting a flat dataset.",
    )
    parser.add_argument(
        "--use_existing_split",
        type=str2bool,
        default=None,
        help=(
            "true: read {split}/{class}; false: split flat {class} folders; "
            "omitted: auto-detect from dataset_root."
        ),
    )
    parser.add_argument(
        "--use_sqrt",
        type=str2bool,
        default=True,
        help=(
            "true: apply sqrt-based class downsampling inside every split; "
            "false: keep all samples."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used for flat splitting and sqrt sampling.",
    )
    return parser.parse_args()


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_configuration(args: argparse.Namespace) -> tuple[list[str], list[float]]:
    splits = parse_csv(args.splits)
    ratios = [float(item) for item in parse_csv(args.split_ratios)]
    if not splits:
        raise ValueError("--splits must contain at least one split")
    if len(set(splits)) != len(splits):
        raise ValueError(f"--splits contains duplicates: {splits}")
    if len(splits) != len(ratios):
        raise ValueError(
            f"--splits and --split_ratios length mismatch: "
            f"{len(splits)} vs {len(ratios)}"
        )
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError(f"--split_ratios must be positive: {ratios}")
    return splits, ratios


def list_images(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        str(path)
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMG_EXTS
        and not path.name.startswith(".nfs")
    )


def detect_layout(dataset_root: Path, use_existing_split: bool | None) -> str:
    if use_existing_split is not None:
        return "split" if use_existing_split else "flat"
    return "split" if (dataset_root / "train").is_dir() else "flat"


def detect_classes(
    dataset_root: Path,
    layout: str,
    split_names: list[str],
) -> list[str]:
    if layout == "flat":
        class_root = dataset_root
    else:
        class_root = next(
            (
                dataset_root / split
                for split in split_names
                if (dataset_root / split).is_dir()
            ),
            None,
        )
        if class_root is None:
            return []
    return sorted(path.name for path in class_root.iterdir() if path.is_dir())


def resolve_classes(
    dataset_root: Path,
    layout: str,
    split_names: list[str],
    raw_classes: str,
) -> list[str]:
    return (
        parse_csv(raw_classes)
        if raw_classes.strip()
        else detect_classes(dataset_root, layout, split_names)
    )


def calculate_split_counts(sample_count: int, ratios: list[float]) -> list[int]:
    ratio_sum = sum(ratios)
    exact = [sample_count * ratio / ratio_sum for ratio in ratios]
    counts = [int(np.floor(value)) for value in exact]
    remainder = sample_count - sum(counts)
    remainder_order = sorted(
        range(len(ratios)),
        key=lambda index: (exact[index] - counts[index], -index),
        reverse=True,
    )
    for index in remainder_order[:remainder]:
        counts[index] += 1
    return counts


def build_split_map(
    dataset_root: Path,
    layout: str,
    classes: list[str],
    split_names: list[str],
    split_ratios: list[float],
    seed: int,
) -> dict[str, dict[str, list[str]]]:
    split_map = {
        split: {class_name: [] for class_name in classes}
        for split in split_names
    }

    if layout == "split":
        for split in split_names:
            for class_name in tqdm(classes, desc=f"Scan {split}"):
                split_map[split][class_name] = list_images(
                    dataset_root / split / class_name
                )
        return split_map

    rng = random.Random(seed)
    for class_name in tqdm(classes, desc="Split classes"):
        paths = list_images(dataset_root / class_name)
        rng.shuffle(paths)
        counts = calculate_split_counts(len(paths), split_ratios)
        start = 0
        for split, count in zip(split_names, counts):
            split_map[split][class_name] = paths[start : start + count]
            start += count
    return split_map


def calculate_sqrt_targets(counts: dict[str, int]) -> dict[str, int]:
    nonzero_counts = [count for count in counts.values() if count > 0]
    if not nonzero_counts:
        return {class_name: 0 for class_name in counts}

    minimum_count = min(nonzero_counts)
    return {
        class_name: (
            min(int(np.floor(np.sqrt(count * minimum_count))), count)
            if count > 0
            else 0
        )
        for class_name, count in counts.items()
    }


def sample_split_map(
    split_map: dict[str, dict[str, list[str]]],
    classes: list[str],
    use_sqrt: bool,
    seed: int,
) -> tuple[
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, int]],
    dict[str, dict[str, int]],
]:
    rng = random.Random(seed)
    sampled_map: dict[str, dict[str, list[str]]] = {}
    counts_before: dict[str, dict[str, int]] = {}
    targets_by_split: dict[str, dict[str, int]] = {}

    for split, per_class in split_map.items():
        counts = {
            class_name: len(per_class[class_name]) for class_name in classes
        }
        targets = calculate_sqrt_targets(counts) if use_sqrt else counts.copy()
        counts_before[split] = counts
        targets_by_split[split] = targets
        sampled_map[split] = {}

        for class_name in classes:
            paths = per_class[class_name]
            target = targets[class_name]
            selected = (
                paths if target == len(paths) else rng.sample(paths, target)
            )
            sampled_map[split][class_name] = sorted(selected)

    return sampled_map, counts_before, targets_by_split


def save_npy_files(
    out_dir: Path,
    split_map: dict[str, dict[str, list[str]]],
    classes: list[str],
) -> dict[str, dict[str, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classes.json").write_text(
        json.dumps({"classes": classes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    class_to_index = {class_name: index for index, class_name in enumerate(classes)}
    saved_counts: dict[str, dict[str, int]] = {}

    for split, per_class in split_map.items():
        paths: list[str] = []
        label_parts: list[np.ndarray] = []
        saved_counts[split] = {}

        for class_name in classes:
            class_paths = per_class[class_name]
            saved_counts[split][class_name] = len(class_paths)
            paths.extend(class_paths)
            label_parts.append(
                np.full(
                    len(class_paths),
                    class_to_index[class_name],
                    dtype=np.int64,
                )
            )

        labels = (
            np.concatenate(label_parts)
            if label_parts
            else np.empty(0, dtype=np.int64)
        )
        paths_array = np.asarray(paths, dtype=np.str_)
        if len(paths_array) != len(labels):
            raise RuntimeError(
                f"{split}: path/label length mismatch "
                f"({len(paths_array)} != {len(labels)})"
            )

        np.save(out_dir / f"{split}_paths.npy", paths_array)
        np.save(out_dir / f"{split}_labels.npy", labels)
        print(f"[OK] {split}: saved {len(labels)} samples")

    return saved_counts


def write_reports(
    out_dir: Path,
    dataset_root: Path,
    layout: str,
    classes: list[str],
    split_names: list[str],
    split_ratios: list[float],
    seed: int,
    use_sqrt: bool,
    counts_before: dict[str, dict[str, int]],
    targets_by_split: dict[str, dict[str, int]],
    saved_counts: dict[str, dict[str, int]],
) -> None:
    summary = {
        "dataset_root": str(dataset_root),
        "out_dir": str(out_dir),
        "layout": layout,
        "use_existing_split": layout == "split",
        "use_sqrt": use_sqrt,
        "classes": classes,
        "splits": split_names,
        "split_ratios": split_ratios,
        "seed": seed,
        "counts_before_sampling": counts_before,
        "targets": targets_by_split,
        "counts_by_split": saved_counts,
        "totals_by_split": {
            split: int(sum(saved_counts[split].values()))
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
        f"use_existing_split: {layout == 'split'}",
        f"use_sqrt: {use_sqrt}",
        f"classes: {', '.join(classes)}",
        f"splits: {', '.join(split_names)}",
        f"split_ratios: {', '.join(str(ratio) for ratio in split_ratios)}",
        f"seed: {seed}",
        "",
        "[Split Summary]",
    ]
    for split in split_names:
        lines.append(f"{split}:")
        lines.append(f"  saved_total: {summary['totals_by_split'][split]}")
        lines.append("  counts_before_sampling:")
        for class_name in classes:
            lines.append(f"    {class_name}: {counts_before[split][class_name]}")
        lines.append("  targets:")
        for class_name in classes:
            lines.append(f"    {class_name}: {targets_by_split[split][class_name]}")

    (out_dir / "split_config.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Reports saved to {out_dir}")


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)

    if not dataset_root.is_dir():
        print(f"[ERR] Dataset root not found: {dataset_root}")
        sys.exit(1)

    split_names, split_ratios = parse_configuration(args)
    layout = detect_layout(dataset_root, args.use_existing_split)
    classes = resolve_classes(
        dataset_root,
        layout,
        split_names,
        args.classes,
    )
    if not classes:
        print("[ERR] No classes found.")
        sys.exit(1)

    print(f"[INFO] dataset_root={dataset_root}")
    print(f"[INFO] out_dir={out_dir}")
    print(f"[INFO] layout={layout}")
    print(f"[INFO] classes={classes}")
    print(f"[INFO] splits={split_names}")
    print(f"[INFO] use_sqrt={args.use_sqrt}")
    print(f"[INFO] seed={args.seed}")

    split_map = build_split_map(
        dataset_root=dataset_root,
        layout=layout,
        classes=classes,
        split_names=split_names,
        split_ratios=split_ratios,
        seed=args.seed,
    )
    sampled_map, counts_before, targets_by_split = sample_split_map(
        split_map=split_map,
        classes=classes,
        use_sqrt=args.use_sqrt,
        seed=args.seed,
    )
    saved_counts = save_npy_files(out_dir, sampled_map, classes)
    write_reports(
        out_dir=out_dir,
        dataset_root=dataset_root,
        layout=layout,
        classes=classes,
        split_names=split_names,
        split_ratios=split_ratios,
        seed=args.seed,
        use_sqrt=args.use_sqrt,
        counts_before=counts_before,
        targets_by_split=targets_by_split,
        saved_counts=saved_counts,
    )


if __name__ == "__main__":
    main()
