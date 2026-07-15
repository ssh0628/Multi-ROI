from __future__ import annotations

import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from timm import create_model
from timm.data import resolve_data_config
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

for project_root in Path(__file__).resolve().parents:
    if (project_root / "ConvNeXt" / "training" / "ConvNeXt2.py").is_file():
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        break
else:
    raise ImportError("Could not locate ConvNeXt/training/ConvNeXt2.py")

from ConvNeXt.training import ConvNeXt2 as baseline
from ConvNeXt.training.bbox_cache import clamp_bbox, load_or_build_bbox_cache
from ConvNeXt.training.roi_crops import (
    DEFAULT_LETTERBOX_FILL,
    ROI_CROP_METHODS,
    apply_roi_crop,
)


# Keep these training settings identical to ConvNeXt2.py for a controlled comparison.
IMG_SIZE = baseline.IMG_SIZE
NPY_DIR = "/root/project/dataset/npy_path/consensus/sqrt/modify_same_as_orig"
SAVE_DIR = "/root/project/dataset/result/decision_template/offset_expert"
LOG_PATH = os.path.join(SAVE_DIR, "train_log.csv")

NUM_CLASSES = baseline.NUM_CLASSES
BATCH_SIZE = 128
NUM_EPOCHS = baseline.NUM_EPOCHS
RANDOM_SEED = 0
PATIENCE = baseline.PATIENCE
FREEZE_EPOCH = baseline.FREEZE_EPOCH
NUM_WORKERS = 32
PREFETCH_FACTOR = 2
PERSISTENT_WORKERS = baseline.PERSISTENT_WORKERS
USE_CHANNELS_LAST = baseline.USE_CHANNELS_LAST
USE_COMPILE = baseline.USE_COMPILE

WEIGHT_DECAY = baseline.WEIGHT_DECAY
LR_HEAD = baseline.LR_HEAD
LR_FULL = baseline.LR_FULL
PRETRAINED = baseline.PRETRAINED
MODEL_NAME = baseline.MODEL_NAME
DROP_PATH_RATE = baseline.DROP_PATH_RATE

LOSS_NAME = "wce"
ALPHA_MODE = baseline.ALPHA_MODE
ALPHA_NORMALIZE = baseline.ALPHA_NORMALIZE

# The baseline run must use the same method. Only the train ROI view changes.
ROI_CROP_METHOD = "aspect_letterbox"  # "roi_resize", "aspect_letterbox", "square_context"
PAD_FILL = 0

# The offset expert uses the original scale and eight shifted directions. View
# 13 is reserved for the existing original-view expert.
SCALE_NAMES = ("small", "medium", "large")
SCALE_FACTORS = (0.8, 1.0, 1.2)
OFFSET_NAMES = ("ul", "u", "ur", "l", "c", "r", "dl", "d", "dr")
OFFSET_DIRECTIONS = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (0, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)
SHIFT_RATIO = 0.15
CACHE_BBOX_IN_MEMORY = True
BBOX_CACHE_WORKERS = 32
EXPERT_NAME = "offset"
TRAIN_VIEW_INDICES = (9, 10, 11, 12, 14, 15, 16, 17)
EVAL_VIEW_INDICES = TRAIN_VIEW_INDICES


def crop_with_padding(
    image: Image.Image,
    center_x: float,
    center_y: float,
    crop_w: int,
    crop_h: int,
    fill: int,
) -> Image.Image:
    crop_w = max(1, int(crop_w))
    crop_h = max(1, int(crop_h))
    left = int(round(center_x - crop_w / 2.0))
    top = int(round(center_y - crop_h / 2.0))
    right = left + crop_w
    bottom = top + crop_h

    cropped = image.crop(
        (
            max(0, left),
            max(0, top),
            min(image.width, right),
            min(image.height, bottom),
        )
    )
    border = (
        max(0, -left),
        max(0, -top),
        max(0, right - image.width),
        max(0, bottom - image.height),
    )
    if any(border):
        cropped = ImageOps.expand(cropped, border=border, fill=fill)
    return cropped


def resize_letterbox(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    scale = size / float(max(width, height))
    resized_w = max(1, int(round(width * scale)))
    resized_h = max(1, int(round(height * scale)))
    resized = image.resize((resized_w, resized_h), resample=Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), DEFAULT_LETTERBOX_FILL)
    canvas.paste(resized, ((size - resized_w) // 2, (size - resized_h) // 2))
    return canvas


def resize_crop(image: Image.Image) -> Image.Image:
    if ROI_CROP_METHOD == "aspect_letterbox":
        return resize_letterbox(image, IMG_SIZE)
    return image.resize((IMG_SIZE, IMG_SIZE), resample=Image.BICUBIC)


def generate_random_27view(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
) -> tuple[Image.Image, int, float, float]:
    view_idx = random.choice(TRAIN_VIEW_INDICES)
    return generate_view(image, bbox, view_idx, randomize_shift=True)


def generate_view(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    view_idx: int,
    randomize_shift: bool,
) -> tuple[Image.Image, int, float, float]:
    x1, y1, x2, y2 = bbox
    bbox_w = float(x2 - x1)
    bbox_h = float(y2 - y1)
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    scale_idx = view_idx // 9
    offset_idx = view_idx % 9
    scale_factor = SCALE_FACTORS[scale_idx]

    if ROI_CROP_METHOD == "square_context":
        side = max(1, int(round(scale_factor * max(bbox_w, bbox_h))))
        crop_w = side
        crop_h = side
    else:
        crop_w = max(1, int(round(scale_factor * bbox_w)))
        crop_h = max(1, int(round(scale_factor * bbox_h)))

    direction_x, direction_y = OFFSET_DIRECTIONS[offset_idx]
    shift_magnitude_x = (
        random.uniform(0.0, SHIFT_RATIO) if randomize_shift else SHIFT_RATIO
    )
    shift_magnitude_y = (
        random.uniform(0.0, SHIFT_RATIO) if randomize_shift else SHIFT_RATIO
    )
    shift_x_ratio = (
        direction_x * shift_magnitude_x if direction_x else 0.0
    )
    shift_y_ratio = (
        direction_y * shift_magnitude_y if direction_y else 0.0
    )
    crop = crop_with_padding(
        image=image,
        center_x=center_x + shift_x_ratio * crop_w,
        center_y=center_y + shift_y_ratio * crop_h,
        crop_w=crop_w,
        crop_h=crop_h,
        fill=PAD_FILL,
    )
    return resize_crop(crop), view_idx, shift_x_ratio, shift_y_ratio


def generate_fixed_medium_center(
    image: Image.Image,
    bbox: tuple[int, int, int, int] | None,
) -> Image.Image:
    return apply_roi_crop(
        image=image,
        roi_box=bbox,
        roi_mode="roi",
        crop_method=ROI_CROP_METHOD,
        is_train=False,
        output_size=IMG_SIZE,
        drop_min_side=baseline.DROP_MIN_SIDE,
        ext_ratio=baseline.EXT_RATIO,
        offset_ratio=baseline.OFFSET_RATIO,
        pad_fill=PAD_FILL,
    )


class Controlled27ViewDataset(Dataset):
    def __init__(self, npy_dir: str, split: str, transform=None):
        self.npy_dir = Path(npy_dir)
        self.split = split
        self.is_train = split == "train"
        self.transform = transform

        paths_file = self.npy_dir / f"{split}_paths.npy"
        labels_file = self.npy_dir / f"{split}_labels.npy"
        if not paths_file.exists() or not labels_file.exists():
            raise RuntimeError(f"[ERR] Missing NPY files for split '{split}' in {npy_dir}")

        self.paths = np.load(paths_file, allow_pickle=True)
        self.labels = np.load(labels_file, allow_pickle=True).astype(np.int64)
        if len(self.paths) != len(self.labels):
            raise ValueError(f"paths/labels mismatch: {len(self.paths)} vs {len(self.labels)}")
        print(f"[{split.upper()}] Loaded {len(self.paths)} samples.")

        self.raw_bboxes = None
        if CACHE_BBOX_IN_MEMORY:
            cache_path = self.npy_dir / f"{split}_bboxes_cache_v1.npz"
            self.raw_bboxes = load_or_build_bbox_cache(
                paths=self.paths,
                cache_path=cache_path,
                find_json_for_image=baseline.find_json_for_image,
                workers=BBOX_CACHE_WORKERS,
                split=split,
            )
            cached_count = sum(bbox is not None for bbox in self.raw_bboxes)
            print(
                f"[{split.upper()}] Cached bbox: "
                f"{cached_count}/{len(self.raw_bboxes)}"
            )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = str(self.paths[idx])
        label = int(self.labels[idx])
        view_idx = 13
        shift_x_ratio = 0.0
        shift_y_ratio = 0.0

        try:
            with Image.open(path) as raw_image:
                image = raw_image.convert("RGB")
            if self.raw_bboxes is not None:
                bbox = clamp_bbox(self.raw_bboxes[idx], image.width, image.height)
            else:
                bbox = baseline.extract_roi_box(
                    baseline.find_json_for_image(Path(path)),
                    image.width,
                    image.height,
                )
            if self.is_train and bbox is not None:
                image, view_idx, shift_x_ratio, shift_y_ratio = generate_random_27view(
                    image,
                    bbox,
                )
            elif bbox is not None:
                view_idx = EVAL_VIEW_INDICES[idx % len(EVAL_VIEW_INDICES)]
                image, view_idx, shift_x_ratio, shift_y_ratio = generate_view(
                    image,
                    bbox,
                    view_idx,
                    randomize_shift=False,
                )
            else:
                image = generate_fixed_medium_center(image, bbox)
        except Exception as exc:
            print(f"Error loading {path}: {exc}")
            image = Image.new("RGB", (IMG_SIZE, IMG_SIZE))

        if self.transform:
            image = self.transform(image)
        return image, label, idx, view_idx, shift_x_ratio, shift_y_ratio


def build_transforms(model):
    data_config = resolve_data_config({}, model=model)
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.1, 0.1, 0.05, 0.02),
            transforms.ToTensor(),
            transforms.Normalize(data_config["mean"], data_config["std"]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(data_config["mean"], data_config["std"]),
        ]
    )
    return train_transform, eval_transform


def save_config() -> None:
    config = {
        "comparison_baseline": "ConvNeXt/ConvNeXt2.py",
        "controlled_difference": "offset-only expert views",
        "npy_dir": NPY_DIR,
        "save_dir": SAVE_DIR,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": NUM_EPOCHS,
        "freeze_epoch": FREEZE_EPOCH,
        "lr_head": LR_HEAD,
        "lr_full": LR_FULL,
        "weight_decay": WEIGHT_DECAY,
        "model_name": MODEL_NAME,
        "pretrained": PRETRAINED,
        "drop_path_rate": DROP_PATH_RATE,
        "loss_name": LOSS_NAME,
        "class_weight_mode": ALPHA_MODE,
        "class_weight_normalize": ALPHA_NORMALIZE,
        "roi_crop_method": ROI_CROP_METHOD,
        "train_scales": dict(zip(SCALE_NAMES, SCALE_FACTORS)),
        "train_offsets": list(OFFSET_NAMES),
        "train_shift_ratio": SHIFT_RATIO,
        "expert_name": EXPERT_NAME,
        "train_view_indices": list(TRAIN_VIEW_INDICES),
        "eval_view_indices": list(EVAL_VIEW_INDICES),
        "cache_bbox_in_memory": CACHE_BBOX_IN_MEMORY,
        "bbox_cache_workers": BBOX_CACHE_WORKERS,
        "dataloader_workers": NUM_WORKERS,
        "prefetch_factor": PREFETCH_FACTOR,
        "train_view_sampling": "random original-scale offset view",
        "validation_view": "deterministic cycle over offset expert views at shift 0.15",
        "test_view": "deterministic cycle over offset expert views (diagnostic only)",
    }
    Path(SAVE_DIR, "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    if ROI_CROP_METHOD not in ROI_CROP_METHODS:
        raise ValueError(f"Unsupported ROI_CROP_METHOD: {ROI_CROP_METHOD}")
    if LOSS_NAME not in {"ce", "wce", "focal"}:
        raise ValueError(f"Unsupported LOSS_NAME: {LOSS_NAME}")

    os.makedirs(SAVE_DIR, exist_ok=True)
    save_config()
    baseline.seed_everything(RANDOM_SEED)
    device, amp_device, amp_dtype = baseline.setup_runtime()
    print("Device:", device)
    print(f"AMP Config: device={amp_device}, dtype={amp_dtype}")
    print(f"[Info] Reading Data from: {NPY_DIR}")
    print(f"[Info] ROI_CROP_METHOD={ROI_CROP_METHOD}, LOSS_NAME={LOSS_NAME}")
    print(f"[Info] EXPERT_NAME={EXPERT_NAME}")
    print(f"[Info] Train views={list(TRAIN_VIEW_INDICES)} (random shift up to {SHIFT_RATIO})")
    print(f"[Info] Val/Test views={list(EVAL_VIEW_INDICES)} (fixed shift {SHIFT_RATIO})")

    num_classes = baseline.load_num_classes(NPY_DIR, NUM_CLASSES)
    model = create_model(
        MODEL_NAME,
        pretrained=PRETRAINED,
        num_classes=num_classes,
        drop_path_rate=DROP_PATH_RATE,
    )
    baseline.freeze_backbone(model)

    train_transform, eval_transform = build_transforms(model)
    train_dataset = Controlled27ViewDataset(NPY_DIR, "train", transform=train_transform)
    val_dataset = Controlled27ViewDataset(NPY_DIR, "val", transform=eval_transform)

    if USE_CHANNELS_LAST:
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    if USE_COMPILE and device.type == "cuda":
        model = torch.compile(model)

    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
        "prefetch_factor": PREFETCH_FACTOR,
        "persistent_workers": PERSISTENT_WORKERS,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    criterion = baseline.build_criterion(
        LOSS_NAME,
        train_dataset.labels,
        num_classes,
        device,
    )
    optimizer = optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=LR_HEAD,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    with open(LOG_PATH, "w", newline="") as file:
        csv.writer(file).writerow(
            ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_macro_f1"]
        )

    best_val_acc = -1.0
    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        print(f"\n===== Epoch {epoch + 1}/{NUM_EPOCHS} =====")
        if epoch == FREEZE_EPOCH:
            print(">>> Unfreezing backbone")
            for parameter in model.parameters():
                parameter.requires_grad = True
            optimizer = optim.AdamW(
                model.parameters(),
                lr=LR_FULL,
                weight_decay=WEIGHT_DECAY,
            )
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=NUM_EPOCHS - epoch,
                eta_min=1e-6,
            )

        model.train()
        total = 0
        correct = 0
        loss_sum = 0.0
        for images, labels, _indices, _views, _shift_x, _shift_y in tqdm(
            train_loader,
            desc="Train",
        ):
            if USE_CHANNELS_LAST:
                images = images.to(
                    device,
                    non_blocking=True,
                    memory_format=torch.channels_last,
                )
            else:
                images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
                logits = model(images)
                loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()
            batch_size = labels.size(0)
            loss_sum += float(loss.item()) * batch_size
            correct += int((logits.argmax(1) == labels).sum().item())
            total += batch_size

        train_loss = loss_sum / total
        train_acc = correct / total
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        val_loss_sum = 0.0
        val_targets = []
        val_predictions = []
        with torch.no_grad():
            for images, labels, _indices, _views, _shift_x, _shift_y in tqdm(
                val_loader,
                desc="Val",
            ):
                if USE_CHANNELS_LAST:
                    images = images.to(
                        device,
                        non_blocking=True,
                        memory_format=torch.channels_last,
                    )
                else:
                    images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
                    logits = model(images)
                    loss = criterion(logits, labels)
                predictions = logits.argmax(1)
                batch_size = labels.size(0)
                val_loss_sum += float(loss.item()) * batch_size
                correct += int((predictions == labels).sum().item())
                total += batch_size
                val_targets.extend(labels.detach().cpu().tolist())
                val_predictions.extend(predictions.detach().cpu().tolist())

        val_loss = val_loss_sum / total
        val_acc = correct / total
        val_macro_f1 = f1_score(
            val_targets,
            val_predictions,
            average="macro",
            zero_division=0,
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        print(
            f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:.4f} "
            f"ValLoss={val_loss:.4f} ValAcc={val_acc:.4f} "
            f"ValMacroF1={val_macro_f1:.4f} LR={learning_rate:.2e}"
        )
        with open(LOG_PATH, "a", newline="") as file:
            csv.writer(file).writerow(
                [epoch + 1, learning_rate, train_loss, train_acc, val_loss, val_acc, val_macro_f1]
            )

        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "last.pth"))
        improved = False
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_val_acc.pth"))
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))
            print(f"New Best Validation Accuracy: {best_val_acc:.4f}")
            improved = True
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_val_macro_f1.pth"))
            print(f"New Best Validation Macro F1: {best_val_macro_f1:.4f}")
            improved = True
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_val_loss.pth"))
            print(f"New Best Validation Loss: {best_val_loss:.4f}")
            improved = True

        if improved:
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early Stopping triggered at Epoch {epoch + 1}")
                break

    best_test_path = os.path.join(SAVE_DIR, "best_val_macro_f1.pth")
    print(f"\n[Test] Loading best Macro F1 model from {best_test_path}")
    model.load_state_dict(torch.load(best_test_path, map_location="cpu"))
    model.to(device)
    model.eval()

    test_dataset = Controlled27ViewDataset(NPY_DIR, "test", transform=eval_transform)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    test_targets = []
    test_predictions = []
    with torch.no_grad():
        for images, labels, _indices, _views, _shift_x, _shift_y in tqdm(
            test_loader,
            desc="Test",
        ):
            if USE_CHANNELS_LAST:
                images = images.to(
                    device,
                    non_blocking=True,
                    memory_format=torch.channels_last,
                )
            else:
                images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
                predictions = model(images).argmax(1)
            test_targets.extend(labels.detach().cpu().tolist())
            test_predictions.extend(predictions.detach().cpu().tolist())

    test_acc = float(np.mean(np.asarray(test_targets) == np.asarray(test_predictions)))
    test_macro_f1 = f1_score(
        test_targets,
        test_predictions,
        average="macro",
        zero_division=0,
    )
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro F1: {test_macro_f1:.4f}")


if __name__ == "__main__":
    main()
