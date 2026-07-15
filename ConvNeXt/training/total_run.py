"""Sequentially train all CE Multi-ROI models needed for the final comparison."""

from __future__ import annotations

import argparse
import gc
import inspect
import os
from pathlib import Path
from types import SimpleNamespace


CROP_METHODS = ("roi_resize", "aspect_letterbox", "square_context")
SEEDS = (0, 10, 20)


def parse_args():
    parser = argparse.ArgumentParser(description="Train CE Multi-ROI models for every crop method and seed.")
    parser.add_argument(
        "--npy_dir",
        default="/root/project/dataset/npy_path/consensus/sqrt/modify_same_as_orig",
    )
    parser.add_argument("--result_root", default="/root/project/dataset/result/multi_roi")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


def run_dir_name(seed):
    return "ce" if seed == 0 else f"ce_seed{seed}"


def load_trainer():
    try:
        from . import ConvNeXt_27view as trainer
    except ImportError:
        import ConvNeXt_27view as trainer
    return trainer


def main():
    args = parse_args()
    jobs = [
        (crop_method, seed, Path(args.result_root) / crop_method / run_dir_name(seed))
        for crop_method in CROP_METHODS
        for seed in SEEDS
    ]
    print(f"[INFO] Scheduled CE Multi-ROI trainings: {len(jobs)}")

    for index, (crop_method, seed, save_dir) in enumerate(jobs, start=1):
        best_checkpoint = save_dir / "best_val_macro_f1.pth"
        print(
            f"\n[{index}/{len(jobs)}] crop={crop_method} | loss=ce | seed={seed}\n"
            f"save_dir: {save_dir}"
        )
        if args.skip_existing and best_checkpoint.exists():
            print(f"[SKIP] Existing checkpoint: {best_checkpoint}")
            continue

        if args.dry_run:
            print(
                "[DRY RUN] "
                f"NPY_DIR={args.npy_dir}, SAVE_DIR={save_dir}, "
                f"ROI_CROP_METHOD={crop_method}, LOSS_NAME=ce, RANDOM_SEED={seed}"
            )
            continue

        trainer = load_trainer()
        # This works with the original hard-coded trainer as well as the
        # argparse-enabled version: both read these module globals at runtime.
        trainer.NPY_DIR = args.npy_dir
        trainer.SAVE_DIR = str(save_dir)
        trainer.LOG_PATH = os.path.join(trainer.SAVE_DIR, "train_log.csv")
        trainer.ROI_CROP_METHOD = crop_method
        trainer.LOSS_NAME = "ce"
        trainer.RANDOM_SEED = seed

        main_parameters = inspect.signature(trainer.main).parameters
        if main_parameters:
            trainer.main(SimpleNamespace(
                npy_dir=args.npy_dir,
                save_dir=str(save_dir),
                crop_method=crop_method,
                loss="ce",
                seed=seed,
                evaluate_test=False,
            ))
        else:
            trainer.main()

        gc.collect()
        if trainer.torch.cuda.is_available():
            trainer.torch.cuda.empty_cache()

    print("\n[DONE] Total CE Multi-ROI training completed.")


if __name__ == "__main__":
    main()
