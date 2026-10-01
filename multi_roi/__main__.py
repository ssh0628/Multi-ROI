"""Run the core algorithm without an API server."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .views import CROP_METHODS, ROIConfig


def _roi_options(parser: argparse.ArgumentParser, from_checkpoint: bool = False) -> None:
    parser.add_argument(
        "--crop-method",
        choices=CROP_METHODS,
        default=None if from_checkpoint else "aspect_letterbox",
    )
    parser.add_argument("--image-size", type=int, default=None if from_checkpoint else 224)
    parser.add_argument("--shift-ratio", type=float, default=None if from_checkpoint else 0.15)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-ROI augmentation and decision fusion")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train with single or random Multi-ROI augmentation")
    train.add_argument("--train-manifest", type=Path, required=True)
    train.add_argument("--val-manifest", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--mode", choices=("single", "multi"), default="multi")
    train.add_argument("--loss", choices=("ce", "wce"), default="wce")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--patience", type=int, default=10)
    train.add_argument("--freeze-epochs", type=int, default=5)
    train.add_argument("--lr-head", type=float, default=1e-3)
    train.add_argument("--lr-backbone", type=float, default=3e-5)
    train.add_argument("--min-lr", type=float, default=1e-6)
    train.add_argument("--weight-decay", type=float, default=0.1)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--workers", type=int, default=32)
    train.add_argument("--device", default="auto")
    train.add_argument("--no-pretrained", action="store_true")
    _roi_options(train)

    predict = commands.add_parser(
        "predict", help="Classify one image and keep reusable view logits"
    )
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--bbox", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument(
        "--num-classes", type=int, help="Class count for legacy checkpoints without metadata"
    )
    predict.add_argument("--classes", nargs="+", help="Class names in checkpoint output order")
    predict.add_argument("--output", type=Path, default=Path("outputs/prediction"))
    predict.add_argument("--mode", choices=("single", "multi"), default="multi")
    predict.add_argument("--forward-batch", type=int, default=27)
    predict.add_argument("--device", default="auto")
    predict.add_argument("--overwrite", action="store_true")
    _roi_options(predict, from_checkpoint=True)

    evaluate = commands.add_parser(
        "evaluate", help="Evaluate all fusion methods in one inference pass"
    )
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--mode", choices=("single", "multi"), default="multi")
    evaluate.add_argument("--forward-batch", type=int, default=27)
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Reuse logits only when checkpoint/data/ROI settings match",
    )
    evaluate.add_argument(
        "--overwrite", action="store_true", help="Replace existing outputs and regenerate logits"
    )
    _roi_options(evaluate, from_checkpoint=True)

    fuse = commands.add_parser("fuse", help="Recompute fusion metrics from cached logits")
    fuse.add_argument("--cache", type=Path, required=True)
    fuse.add_argument("--output", type=Path, required=True)
    fuse.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _config(args: argparse.Namespace) -> ROIConfig:
    return ROIConfig(
        image_size=args.image_size, crop_method=args.crop_method, shift_ratio=args.shift_ratio
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _roi_overrides(args: argparse.Namespace) -> dict:
    return {
        name: getattr(args, name)
        for name in ("crop_method", "image_size", "shift_ratio")
        if getattr(args, name) is not None
    }


def _prepare_output(args: argparse.Namespace) -> None:
    if (
        args.output.exists()
        and any(args.output.iterdir())
        and not getattr(args, "overwrite", False)
    ):
        raise FileExistsError(
            f"Output already exists: {args.output}; use a new directory or --overwrite"
        )
    args.output.mkdir(parents=True, exist_ok=True)


def run_train(args: argparse.Namespace) -> None:
    from .data import ROIDataset, load_manifest
    from .model import build_model
    from .training import TrainConfig, fit, seed_everything

    classes, train_samples = load_manifest(args.train_manifest)
    val_classes, val_samples = load_manifest(args.val_manifest)
    if classes != val_classes:
        raise ValueError("train and validation class order must match")
    config = TrainConfig(**{name: getattr(args, name) for name in TrainConfig.__dataclass_fields__})
    seed_everything(config.seed)
    roi = _config(args)
    model = build_model(len(classes), pretrained=not args.no_pretrained)
    summary = fit(
        model,
        ROIDataset(train_samples, roi, training=True, mode=args.mode),
        ROIDataset(val_samples, roi),
        classes,
        args.output,
        config,
    )
    print(json.dumps(summary, indent=2))


def run_predict(args: argparse.Namespace) -> None:
    import numpy as np

    from .fusion import FUSION_METHODS
    from .inference import MultiROIPredictor

    _prepare_output(args)
    predictor = MultiROIPredictor.from_checkpoint(
        args.checkpoint,
        classes=getattr(args, "classes", None),
        num_classes=args.num_classes,
        roi_overrides=_roi_overrides(args),
        device=args.device,
        forward_batch=args.forward_batch,
    )
    logits = predictor.view_logits(args.image, args.bbox, args.mode)
    np.savez_compressed(args.output / "view_logits.npz", view_logits=logits.numpy())
    results = {method: predictor.fuse(logits, method) for method in FUSION_METHODS}
    payload = {
        "roi": asdict(predictor.config),
        "num_views": logits.shape[0],
        "classes": predictor.classes,
        "device": str(predictor.device),
        "results": results,
    }
    _write_json(args.output / "prediction.json", payload)
    print(json.dumps(payload, indent=2))


def write_fusion_metrics(logits, labels, classes: tuple[str, ...], output: Path) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    from .fusion import FUSION_METHODS, predict_class

    if logits.ndim != 3 or logits.shape[0] != len(labels) or logits.shape[-1] != len(classes):
        raise ValueError("cache must contain [samples, views, classes] logits and matching labels")
    if (
        len(labels) == 0
        or len(set(classes)) != len(classes)
        or any(int(v) < 0 or int(v) >= len(classes) for v in labels)
    ):
        raise ValueError("labels must be nonempty valid class indices")
    results = {}
    for method in FUSION_METHODS:
        predictions = predict_class(logits, method).numpy()
        report = classification_report(
            labels,
            predictions,
            labels=list(range(len(classes))),
            target_names=list(classes),
            zero_division=0,
            output_dict=True,
        )
        results[method] = {
            "accuracy": float(accuracy_score(labels, predictions)),
            "macro_f1": report["macro avg"]["f1-score"],
            "classification_report": report,
            "confusion_matrix": confusion_matrix(
                labels, predictions, labels=list(range(len(classes)))
            ).tolist(),
        }
    _write_json(output / "metrics.json", results)
    for method, result in results.items():
        print(f"{method}: accuracy={result['accuracy']:.6f}, macro_f1={result['macro_f1']:.6f}")
    return results


def run_evaluate(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from tqdm import tqdm

    from .cache import cache_fingerprint, load_view_cache
    from .data import load_manifest
    from .inference import MultiROIPredictor, checkpoint_settings
    from .model import build_model

    classes, samples = load_manifest(args.manifest)
    roi, classes = checkpoint_settings(
        args.checkpoint, classes=classes, roi_overrides=_roi_overrides(args)
    )
    fingerprint = cache_fingerprint(args.checkpoint, args.manifest, samples, roi, args.mode)
    cache_path = args.output / "view_logits.npz"
    if (
        getattr(args, "reuse_cache", False)
        and not getattr(args, "overwrite", False)
        and cache_path.is_file()
    ):
        cache = load_view_cache(cache_path, fingerprint)
        expected_views = roi.num_views if args.mode == "multi" else 1
        if (
            cache["view_logits"].shape != (len(samples), expected_views, len(classes))
            or tuple(cache["classes"].tolist()) != classes
            or not np.array_equal(cache["labels"], [sample.label for sample in samples])
        ):
            raise ValueError("Cache rows/classes do not match the current manifest")
        print(f"Reusing validated view logits: {cache_path}", flush=True)
        write_fusion_metrics(
            torch.from_numpy(cache["view_logits"]),
            cache["labels"],
            tuple(cache["classes"].tolist()),
            args.output,
        )
        return
    _prepare_output(args)
    print(
        f"Loading checkpoint: {args.checkpoint} | samples={len(samples)} | mode={args.mode}",
        flush=True,
    )
    predictor = MultiROIPredictor(
        build_model(len(classes), checkpoint=args.checkpoint),
        classes,
        roi,
        args.device,
        args.forward_batch,
    )
    all_logits = []
    for sample in tqdm(samples, desc="Inference"):
        all_logits.append(predictor.view_logits(sample.image_path, sample.bbox, args.mode))
    logits = torch.stack(all_logits)
    labels = np.asarray([sample.label for sample in samples], dtype=np.int64)
    np.savez_compressed(
        cache_path,
        view_logits=logits.numpy(),
        labels=labels,
        classes=np.asarray(classes),
        paths=np.asarray([str(sample.image_path) for sample in samples]),
        fingerprint=np.asarray(fingerprint),
    )
    _write_json(
        args.output / "config.json",
        {
            "roi": asdict(roi),
            "mode": args.mode,
            "manifest": str(args.manifest.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "forward_batch": args.forward_batch,
            "device": str(predictor.device),
            "fingerprint": fingerprint,
        },
    )
    write_fusion_metrics(logits, labels, classes, args.output)


def run_fuse(args: argparse.Namespace) -> None:
    import torch

    from .cache import load_view_cache

    cache = load_view_cache(args.cache)
    _prepare_output(args)
    write_fusion_metrics(
        torch.from_numpy(cache["view_logits"]),
        cache["labels"],
        tuple(cache["classes"].tolist()),
        args.output,
    )


def main() -> None:
    args = parse_args()
    try:
        {"train": run_train, "predict": run_predict, "evaluate": run_evaluate, "fuse": run_fuse}[
            args.command
        ](args)
    except (TypeError, ValueError, OSError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()
