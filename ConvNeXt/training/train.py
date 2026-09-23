"""Command-line entry point for Single-ROI and Multi-ROI training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import ModuleType

from ConvNeXt.inference.roi_crops import ROI_CROP_METHODS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the ConvNeXt V2 canine skin lesion classifier."
    )
    parser.add_argument("--mode", choices=("single", "multi"), required=True)
    parser.add_argument("--npy-dir", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    parser.add_argument(
        "--crop-method",
        choices=ROI_CROP_METHODS,
        default="aspect_letterbox",
    )
    parser.add_argument("--loss", choices=("ce", "wce", "focal"), default="wce")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--freeze-epochs", type=int, default=5)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--shift-ratio", type=float, default=0.15)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the selected checkpoint on test after training.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.npy_dir.is_dir():
        raise FileNotFoundError(f"NPY directory not found: {args.npy_dir}")
    for split in ("train", "val"):
        for suffix in ("paths", "labels"):
            path = args.npy_dir / f"{split}_{suffix}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"Required cache not found: {path}")
    if args.batch_size <= 0 or args.workers <= 0:
        raise ValueError("--batch-size and --workers must be positive")
    if args.epochs <= 0 or args.patience <= 0 or args.freeze_epochs < 0:
        raise ValueError("epoch and patience settings are invalid")
    if args.freeze_epochs >= args.epochs:
        raise ValueError("--freeze-epochs must be smaller than --epochs")
    if not 0.0 <= args.shift_ratio <= 1.0:
        raise ValueError("--shift-ratio must be between 0 and 1")


def load_trainer(mode: str) -> ModuleType:
    if mode == "single":
        from . import single_roi as trainer
    else:
        from . import multi_roi as trainer
    return trainer


def configure_trainer(trainer: ModuleType, args: argparse.Namespace) -> None:
    trainer.NPY_DIR = str(args.npy_dir)
    trainer.SAVE_DIR = str(args.save_dir)
    trainer.LOG_PATH = str(args.save_dir / "train_log.csv")
    trainer.ROI_CROP_METHOD = args.crop_method
    trainer.LOSS_NAME = args.loss
    trainer.RANDOM_SEED = args.seed
    trainer.BATCH_SIZE = args.batch_size
    trainer.NUM_WORKERS = args.workers
    trainer.PREFETCH_FACTOR = args.prefetch_factor
    trainer.PERSISTENT_WORKERS = args.workers > 0
    trainer.NUM_EPOCHS = args.epochs
    trainer.PATIENCE = args.patience
    trainer.FREEZE_EPOCH = args.freeze_epochs
    trainer.LR_HEAD = args.lr_head
    trainer.LR_FULL = args.lr_backbone
    trainer.WEIGHT_DECAY = args.weight_decay
    trainer.EVALUATE_TEST = args.evaluate_test
    if args.mode == "multi":
        trainer.SHIFT_RATIO = args.shift_ratio


def write_launch_config(args: argparse.Namespace) -> None:
    args.save_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (args.save_dir / "launch_config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    validate_args(args)
    write_launch_config(args)
    trainer = load_trainer(args.mode)
    configure_trainer(trainer, args)
    trainer.main()


if __name__ == "__main__":
    main()
