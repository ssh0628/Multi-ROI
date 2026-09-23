import argparse
import json
import random
import re
from pathlib import Path

import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
ID_RE = re.compile(r"(\d+)(?!.*\d)")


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
        description="Build paired NPY caches using only samples that share the same class and sample_id in original and modified datasets."
    )
    ap.add_argument("--orig_root", required=True, type=str)
    ap.add_argument("--mod_root", required=True, type=str)
    ap.add_argument("--out_orig_dir", required=True, type=str)
    ap.add_argument("--out_mod_dir", required=True, type=str)
    ap.add_argument("--classes", default="A1,A2,A3,A4,A5,A6,A7", type=str)
    ap.add_argument("--splits", default="train,val,test", type=str)
    ap.add_argument("--split_ratios", default="7,1.5,1.5", type=str)
    ap.add_argument(
        "--use_existing_split",
        type=str2bool,
        default=False,
        help=(
            "true: match pairs inside existing {train,val,test}/{class} folders. "
            "false: match flat {class} folders and generate splits with --split_ratios. "
            "If omitted, layout is auto-detected from both roots."
        ),
    )
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument(
        "--match_key",
        default="stem",
        choices=["stem", "sample_id"],
        help="How to match original and modified samples within the same class. 'stem' uses the full filename stem, 'sample_id' uses trailing digits only.",
    )
    ap.add_argument(
        "--use_sqrt",
        default=False,
        type=str2bool,
        help="If True, apply sqrt sampling inside each split after building common same-class IDs.",
    )
    ap.add_argument(
        "--total",
        default=0,
        type=int,
        help="Optional total samples per split when use_sqrt=True. 0 means sqrt by min class.",
    )
    ap.add_argument(
        "--use_iou_filter",
        default=False,
        type=str2bool,
        help="If True, keep only same-class/same-key pairs whose original/modified bbox IoU is at least --iou_threshold.",
    )
    ap.add_argument(
        "--iou_threshold",
        default=0.5,
        type=float,
        help="Minimum bbox IoU required when --use_iou_filter true.",
    )
    return ap.parse_args()


def extract_sample_id(path: Path) -> str:
    m = ID_RE.search(path.stem)
    if not m:
        raise ValueError(f"Could not extract sample_id from: {path}")
    return m.group(1)


def extract_match_key(path: Path, match_key: str) -> str:
    if match_key == "stem":
        return path.stem
    if match_key == "sample_id":
        return extract_sample_id(path)
    raise ValueError(f"Unsupported match_key: {match_key}")


def list_images(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix in IMG_EXTS]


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


def extract_bbox_from_json(json_path: Path | None) -> tuple[float, float, float, float] | None:
    if json_path is None or not json_path.exists():
        return None

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    for info_item in data.get("labelingInfo", []):
        box = info_item.get("box") if isinstance(info_item, dict) else None
        if not box:
            continue
        locations = box.get("location") or []
        if not locations:
            continue
        loc = locations[0]
        try:
            x = float(loc.get("x"))
            y = float(loc.get("y"))
            w = float(loc.get("width"))
            h = float(loc.get("height"))
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        return (x, y, x + w, y + h)

    return None


def bbox_iou(
    box_a: tuple[float, float, float, float] | None,
    box_b: tuple[float, float, float, float] | None,
) -> float | None:
    if box_a is None or box_b is None:
        return None

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return None
    return inter_area / union


def is_class_or_suffix_dir(path: Path, cls: str) -> bool:
    return re.match(rf"^{re.escape(cls)}(?:$|[_\-.].+)$", path.name) is not None


def list_class_images(dataset_root: Path, cls: str) -> list[Path]:
    cls_dir = dataset_root / cls
    if not cls_dir.exists():
        return []

    direct_files = [p for p in cls_dir.iterdir() if p.is_file() and p.suffix in IMG_EXTS]
    nested_class_dirs = [
        p
        for p in cls_dir.iterdir()
        if p.is_dir() and is_class_or_suffix_dir(p, cls)
    ]

    if not nested_class_dirs:
        return sorted(list_images(cls_dir))

    paths = list(direct_files)
    for nested_dir in sorted(nested_class_dirs):
        paths.extend(list_images(nested_dir))
    return sorted(set(paths))


def normalize_optional_bool(value):
    if value is None or isinstance(value, bool):
        return value
    return str2bool(value)


def detect_layout(orig_root: Path, mod_root: Path, use_existing_split: bool | str | None) -> str:
    use_existing_split = normalize_optional_bool(use_existing_split)
    if use_existing_split is True:
        return "split"
    if use_existing_split is False:
        return "flat"
    if (orig_root / "train").is_dir() and (mod_root / "train").is_dir():
        return "split"
    return "flat"


def parse_split_config(args: argparse.Namespace):
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    ratios = [float(x.strip()) for x in args.split_ratios.split(",") if x.strip()]
    if len(splits) != len(ratios):
        raise ValueError(f"--splits and --split_ratios length mismatch: {len(splits)} vs {len(ratios)}")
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


def sqrt_targets(counts: dict[str, int], total_override: int = 0) -> dict[str, int]:
    if not counts:
        return {}
    nonzero_counts = [v for v in counts.values() if v > 0]
    if not nonzero_counts:
        return {k: 0 for k in counts}

    min_n = min(nonzero_counts)
    sqrt_scores = {k: np.sqrt(v) for k, v in counts.items()}

    if total_override and total_override > 0:
        total_sqrt = sum(sqrt_scores.values())
        if total_sqrt == 0:
            targets = {k: 0 for k in counts}
        else:
            targets = {
                k: int(np.floor(sqrt_scores[k] / total_sqrt * total_override))
                for k in counts
            }
        for k, n in counts.items():
            if n > 0 and targets[k] == 0:
                targets[k] = 1
    else:
        targets = {
            k: int(np.floor(np.sqrt(counts[k] * min_n))) if counts[k] > 0 else 0
            for k in counts
        }

    return {k: min(targets[k], counts[k]) for k in counts}


def build_class_id_map(dataset_root: Path, classes: list[str], match_key: str) -> dict[str, dict[str, str]]:
    class_id_map: dict[str, dict[str, str]] = {cls: {} for cls in classes}

    for cls in classes:
        collisions = set()
        for path in list_class_images(dataset_root, cls):
            key = extract_match_key(path, match_key)
            if key in class_id_map[cls]:
                collisions.add(key)
                continue
            class_id_map[cls][key] = str(path)

        for key in collisions:
            class_id_map[cls].pop(key, None)

    return class_id_map


def build_common_pairs(
    orig_root: Path,
    mod_root: Path,
    classes: list[str],
    match_key: str,
    use_iou_filter: bool,
    iou_threshold: float,
) -> dict[str, list[tuple[str, str, str]]]:
    orig_map = build_class_id_map(orig_root, classes, match_key)
    mod_map = build_class_id_map(mod_root, classes, match_key)

    pairs: dict[str, list[tuple[str, str, str]]] = {cls: [] for cls in classes}
    iou_stats = {
        "candidates": 0,
        "kept": 0,
        "missing_bbox": 0,
        "low_iou": 0,
    }
    for cls in classes:
        common_keys = sorted(set(orig_map[cls]) & set(mod_map[cls]))
        for key in common_keys:
            iou_stats["candidates"] += 1
            if use_iou_filter:
                orig_path = Path(orig_map[cls][key])
                mod_path = Path(mod_map[cls][key])
                orig_bbox = extract_bbox_from_json(find_json_for_image(orig_path))
                mod_bbox = extract_bbox_from_json(find_json_for_image(mod_path))
                iou = bbox_iou(orig_bbox, mod_bbox)
                if iou is None:
                    iou_stats["missing_bbox"] += 1
                    continue
                if iou < iou_threshold:
                    iou_stats["low_iou"] += 1
                    continue
            iou_stats["kept"] += 1
            pairs[cls].append((key, orig_map[cls][key], mod_map[cls][key]))

    if use_iou_filter:
        print(
            "[INFO] IoU filter: "
            f"threshold={iou_threshold:.4f}, "
            f"candidates={iou_stats['candidates']}, "
            f"kept={iou_stats['kept']}, "
            f"missing_bbox={iou_stats['missing_bbox']}, "
            f"low_iou={iou_stats['low_iou']}"
        )
    return pairs


def build_common_pairs_by_split(
    orig_root: Path,
    mod_root: Path,
    classes: list[str],
    split_names: list[str],
    match_key: str,
    use_iou_filter: bool,
    iou_threshold: float,
) -> dict[str, dict[str, list[tuple[str, str, str]]]]:
    split_map = {split: {cls: [] for cls in classes} for split in split_names}
    for split in split_names:
        orig_split_root = orig_root / split
        mod_split_root = mod_root / split
        if not orig_split_root.exists():
            print(f"[WARN] Missing original split folder: {orig_split_root}")
            continue
        if not mod_split_root.exists():
            print(f"[WARN] Missing modified split folder: {mod_split_root}")
            continue
        split_map[split] = build_common_pairs(
            orig_root=orig_split_root,
            mod_root=mod_split_root,
            classes=classes,
            match_key=match_key,
            use_iou_filter=use_iou_filter,
            iou_threshold=iou_threshold,
        )
    return split_map


def build_per_class_splits(
    common_pairs: dict[str, list[tuple[str, str, str]]],
    classes: list[str],
    split_names: list[str],
    split_ratios: list[float],
) -> dict[str, dict[str, list[tuple[str, str, str]]]]:
    split_map = {split: {cls: [] for cls in classes} for split in split_names}

    for cls in classes:
        items = list(common_pairs[cls])
        random.shuffle(items)
        counts = split_counts(len(items), split_ratios)
        start = 0
        for split, count in zip(split_names, counts):
            end = start + count
            split_map[split][cls] = items[start:end]
            start = end
    return split_map


def save_split(
    split: str,
    per_class_items: dict[str, list[tuple[str, str, str]]],
    classes: list[str],
    out_orig_dir: Path,
    out_mod_dir: Path,
    use_sqrt: bool,
    total_override: int,
):
    counts = {cls: len(per_class_items[cls]) for cls in classes}
    targets = sqrt_targets(counts, total_override=total_override) if use_sqrt else counts.copy()

    orig_paths = []
    mod_paths = []
    labels = []
    sampled_ids = {}

    for cls_idx, cls in enumerate(classes):
        items = list(per_class_items[cls])
        k = targets.get(cls, 0)
        if k <= 0:
            sampled_ids[cls] = []
            continue
        chosen = items if k >= len(items) else random.sample(items, k)
        chosen = sorted(chosen, key=lambda x: x[0])
        sampled_ids[cls] = [sample_key for sample_key, _, _ in chosen]
        for _, orig_path, mod_path in chosen:
            orig_paths.append(orig_path)
            mod_paths.append(mod_path)
            labels.append(cls_idx)

    orig_paths = np.array(orig_paths, dtype=np.str_)
    mod_paths = np.array(mod_paths, dtype=np.str_)
    labels = np.array(labels, dtype=np.int64)

    np.save(out_orig_dir / f"{split}_paths.npy", orig_paths)
    np.save(out_orig_dir / f"{split}_labels.npy", labels)
    np.save(out_mod_dir / f"{split}_paths.npy", mod_paths)
    np.save(out_mod_dir / f"{split}_labels.npy", labels)

    meta = {
        "split": split,
        "counts_before_sampling": counts,
        "targets": targets,
        "saved": int(len(labels)),
        "sampled_ids": sampled_ids,
        "use_sqrt": bool(use_sqrt),
        "total_override": int(total_override),
    }
    (out_orig_dir / f"{split}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_mod_dir / f"{split}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] {split}: saved {len(labels)} paired samples")


def write_text_report(summary: dict, out_path: Path):
    lines = [
        "Same Stem / Same Class Paired NPY Build",
        "",
        f"orig_root: {summary['orig_root']}",
        f"mod_root: {summary['mod_root']}",
        f"out_orig_dir: {summary['out_orig_dir']}",
        f"out_mod_dir: {summary['out_mod_dir']}",
        f"match_key: {summary['match_key']}",
        f"use_sqrt: {summary['use_sqrt']}",
        f"total_override: {summary['total_override']}",
        f"use_iou_filter: {summary['use_iou_filter']}",
        f"iou_threshold: {summary['iou_threshold']}",
        "",
        "[Common Counts By Class]",
    ]
    for cls, count in summary["common_counts_by_class"].items():
        lines.append(f"{cls}: {count}")

    lines.extend(
        [
            "",
            f"total_common: {summary['total_common']}",
            "",
            "[Split Summary]",
        ]
    )
    for split, item in summary["splits_summary"].items():
        lines.append(f"{split}:")
        lines.append(f"  saved_total: {item['saved_total']}")
        lines.append("  counts_before_sampling:")
        for cls, count in item["counts_before_sampling"].items():
            lines.append(f"    {cls}: {count}")
        lines.append("  targets:")
        for cls, count in item["targets"].items():
            lines.append(f"    {cls}: {count}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    random.seed(args.seed)

    if not args.orig_root:
        raise RuntimeError("--orig_root is required")
    if not args.mod_root:
        raise RuntimeError("--mod_root is required")
    if not args.out_orig_dir:
        raise RuntimeError("--out_orig_dir is required")
    if not args.out_mod_dir:
        raise RuntimeError("--out_mod_dir is required")
    if args.iou_threshold < 0.0 or args.iou_threshold > 1.0:
        raise ValueError(f"--iou_threshold must be in [0, 1]: {args.iou_threshold}")

    orig_root = Path(args.orig_root)
    mod_root = Path(args.mod_root)
    out_orig_dir = Path(args.out_orig_dir)
    out_mod_dir = Path(args.out_mod_dir)
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    split_names, split_ratios = parse_split_config(args)
    layout = detect_layout(orig_root, mod_root, args.use_existing_split)

    print(f"[INFO] orig_root: {orig_root}")
    print(f"[INFO] mod_root: {mod_root}")
    print(f"[INFO] use_existing_split: {args.use_existing_split!r} ({type(args.use_existing_split).__name__})")
    print(f"[INFO] layout: {layout}")
    print(f"[INFO] use_iou_filter: {args.use_iou_filter}")
    print(f"[INFO] iou_threshold: {args.iou_threshold}")

    if not orig_root.exists():
        raise RuntimeError(f"Original root not found: {orig_root}")
    if not mod_root.exists():
        raise RuntimeError(f"Modified root not found: {mod_root}")

    out_orig_dir.mkdir(parents=True, exist_ok=True)
    out_mod_dir.mkdir(parents=True, exist_ok=True)

    classes_payload = json.dumps({"classes": classes}, ensure_ascii=False, indent=2)
    (out_orig_dir / "classes.json").write_text(classes_payload, encoding="utf-8")
    (out_mod_dir / "classes.json").write_text(classes_payload, encoding="utf-8")

    split_config = {
        "seed": args.seed,
        "classes": classes,
        "splits": split_names,
        "split_ratios": split_ratios,
        "layout": layout,
        "use_existing_split": args.use_existing_split,
        "match_key": args.match_key,
        "use_sqrt": bool(args.use_sqrt),
        "total_override": int(args.total),
        "use_iou_filter": bool(args.use_iou_filter),
        "iou_threshold": float(args.iou_threshold),
    }
    (out_orig_dir / "split_config.json").write_text(json.dumps(split_config, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_mod_dir / "split_config.json").write_text(json.dumps(split_config, ensure_ascii=False, indent=2), encoding="utf-8")

    if layout == "split":
        split_map = build_common_pairs_by_split(
            orig_root=orig_root,
            mod_root=mod_root,
            classes=classes,
            split_names=split_names,
            match_key=args.match_key,
            use_iou_filter=args.use_iou_filter,
            iou_threshold=args.iou_threshold,
        )
        common_counts = {
            cls: int(sum(len(split_map[split][cls]) for split in split_names))
            for cls in classes
        }
    else:
        common_pairs = build_common_pairs(
            orig_root,
            mod_root,
            classes,
            args.match_key,
            use_iou_filter=args.use_iou_filter,
            iou_threshold=args.iou_threshold,
        )
        split_map = build_per_class_splits(common_pairs, classes, split_names, split_ratios)
        common_counts = {cls: len(common_pairs[cls]) for cls in classes}

    summary = {
        "common_counts": common_counts,
        "total_common": int(sum(common_counts.values())),
        "layout": layout,
        "use_existing_split": args.use_existing_split,
        "match_key": args.match_key,
        "use_iou_filter": bool(args.use_iou_filter),
        "iou_threshold": float(args.iou_threshold),
    }
    (out_orig_dir / "common_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_mod_dir / "common_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    final_summary = {
        "orig_root": str(orig_root),
        "mod_root": str(mod_root),
        "out_orig_dir": str(out_orig_dir),
        "out_mod_dir": str(out_mod_dir),
        "classes": classes,
        "seed": args.seed,
        "layout": layout,
        "use_existing_split": args.use_existing_split,
        "splits": split_names,
        "split_ratios": split_ratios,
        "match_key": args.match_key,
        "use_sqrt": bool(args.use_sqrt),
        "total_override": int(args.total),
        "use_iou_filter": bool(args.use_iou_filter),
        "iou_threshold": float(args.iou_threshold),
        "common_counts_by_class": common_counts,
        "total_common": int(sum(common_counts.values())),
        "splits_summary": {},
    }

    for split in split_names:
        before_counts = {cls: len(split_map[split][cls]) for cls in classes}
        targets = sqrt_targets(before_counts, total_override=args.total) if args.use_sqrt else before_counts.copy()
        save_split(
            split=split,
            per_class_items=split_map[split],
            classes=classes,
            out_orig_dir=out_orig_dir,
            out_mod_dir=out_mod_dir,
            use_sqrt=args.use_sqrt,
            total_override=args.total,
        )
        final_summary["splits_summary"][split] = {
            "counts_before_sampling": before_counts,
            "targets": targets,
            "saved_total": int(sum(targets.values())),
        }

    (out_orig_dir / "final_summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_mod_dir / "final_summary.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_text_report(final_summary, out_orig_dir / "final_summary.txt")
    write_text_report(final_summary, out_mod_dir / "final_summary.txt")


if __name__ == "__main__":
    main()
