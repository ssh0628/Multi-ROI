"""Sequentially train all CE Multi-ROI models needed for the final comparison."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


CROP_METHODS = ("roi_resize", "aspect_letterbox", "square_context")
SEEDS = (0, 10, 20)


def parse_args():
    parser = argparse.ArgumentParser(description="Train CE Multi-ROI models for every crop method and seed.")
    parser.add_argument(
        "--npy_dir",
        default="/root/project/dataset/npy_path/consensus/sqrt/modify_same_as_orig",
    )
    parser.add_argument("--result_root", default="/root/project/result/multi_roi")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


def run_dir_name(seed):
    return "ce" if seed == 0 else f"ce_seed{seed}"


def main():
    args = parse_args()
    trainer = Path(__file__).with_name("ConvNeXt_27view.py")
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

        command = [
            sys.executable,
            "-u",
            str(trainer),
            "--npy_dir", args.npy_dir,
            "--save_dir", str(save_dir),
            "--crop_method", crop_method,
            "--loss", "ce",
            "--seed", str(seed),
        ]
        if args.dry_run:
            print("[DRY RUN] " + " ".join(command))
            continue
        subprocess.run(command, check=True)

    print("\n[DONE] Total CE Multi-ROI training completed.")


if __name__ == "__main__":
    main()
