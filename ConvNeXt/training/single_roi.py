# ConvNeXt.py
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageFile
from sklearn.metrics import f1_score
from timm import create_model
from timm.data import resolve_data_config
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

try:
    from ..inference.bbox_cache import clamp_bbox, load_or_build_bbox_cache
    from ..inference.roi_crops import ROI_CROP_METHODS, apply_roi_crop
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from ConvNeXt.inference.bbox_cache import clamp_bbox, load_or_build_bbox_cache
    from ConvNeXt.inference.roi_crops import ROI_CROP_METHODS, apply_roi_crop


IMG_SIZE = 224
NPY_DIR = ""
SAVE_DIR = "outputs/single_roi"
LOG_PATH = os.path.join(SAVE_DIR, "train_log.csv")

NUM_CLASSES = 7
BATCH_SIZE = 128
NUM_EPOCHS = 200
RANDOM_SEED = 0
PATIENCE = 10
FREEZE_EPOCH = 5
NUM_WORKERS = 32
PREFETCH_FACTOR = 2
PERSISTENT_WORKERS = True
USE_CHANNELS_LAST = True
USE_COMPILE = False
EVALUATE_TEST = False

WEIGHT_DECAY = 0.1
LR_HEAD = 1e-3
LR_FULL = 3e-5
PRETRAINED = True
MODEL_NAME = "convnextv2_tiny.fcmae_ft_in22k_in1k"
DROP_PATH_RATE = 0.2

LOSS_NAME = "ce"  # "ce", "wce", "focal"
ROI_MODE = "roi"  # "full", "roi", "extended", "offset"
ROI_CROP_METHOD = "roi_resize"  # "roi_resize", "aspect_letterbox", "square_context"

DROP_MIN_SIDE = 20
EXT_RATIO = 1.5
OFFSET_RATIO = 0.1

FOCAL_GAMMA = 1.0
FOCAL_REDUCTION = "mean"
USE_AUTO_ALPHA = True
ALPHA_MODE = "inv_sqrt"  # "inv", "inv_sqrt"
ALPHA_NORMALIZE = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
CACHE_BBOX_IN_MEMORY = True
BBOX_CACHE_WORKERS = 32


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_runtime():
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    amp_dtype = torch.float16
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    return device, amp_device, amp_dtype


def find_json_for_image(img_path: Path) -> Path | None:
    c1 = img_path.with_suffix(".json")
    if c1.exists():
        return c1
    c2 = img_path.with_suffix(".JSON")
    if c2.exists():
        return c2
    c3 = img_path.with_name(img_path.name + ".json")
    if c3.exists():
        return c3
    return None


def extract_roi_box(json_path: Path, img_w: int, img_h: int):
    if not json_path or not json_path.exists():
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "labelingInfo" not in data:
            return None
        for info_item in data["labelingInfo"]:
            box = info_item.get("box")
            if not box:
                continue
            locs = box.get("location") or []
            if not locs:
                continue
            loc = locs[0]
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
                return (x1, y1, x2, y2)
    except Exception:
        return None
    return None


def apply_roi_mode(img: Image.Image, roi_box, roi_mode: str, is_train: bool) -> Image.Image:
    return apply_roi_crop(
        image=img,
        roi_box=roi_box,
        roi_mode=roi_mode,
        crop_method=ROI_CROP_METHOD,
        is_train=is_train,
        output_size=IMG_SIZE,
        drop_min_side=DROP_MIN_SIDE,
        ext_ratio=EXT_RATIO,
        offset_ratio=OFFSET_RATIO,
    )


def focal_loss(logits, targets, gamma=2.0, alpha=None, reduction="mean"):
    log_probs = torch.nn.functional.log_softmax(logits, dim=1)
    probs = torch.exp(log_probs)
    targets = targets.long()
    pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    loss = -((1.0 - pt) ** gamma) * log_pt

    if alpha is not None:
        alpha_t = torch.tensor(alpha, device=logits.device, dtype=logits.dtype)
        if alpha_t.numel() == 1:
            loss = alpha_t * loss
        else:
            loss = alpha_t.gather(0, targets) * loss

    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def compute_alpha_from_labels(labels: np.ndarray, num_classes: int):
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    if ALPHA_MODE == "inv":
        alpha = 1.0 / counts
    else:
        alpha = 1.0 / np.sqrt(counts)
    if ALPHA_NORMALIZE:
        alpha = alpha / alpha.mean()
    return alpha.tolist()


def build_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    weights = np.asarray(compute_alpha_from_labels(labels, num_classes), dtype=np.float32)
    return torch.tensor(weights, dtype=torch.float32)


class NPYPathDataset(Dataset):
    def __init__(self, npy_dir, split, roi_mode, transform=None):
        super().__init__()
        self.transform = transform
        self.roi_mode = roi_mode
        self.split = split
        self.is_train = split == "train"
        self.npy_dir = Path(npy_dir)

        paths_file = self.npy_dir / f"{split}_paths.npy"
        labels_file = self.npy_dir / f"{split}_labels.npy"
        if not paths_file.exists() or not labels_file.exists():
            raise RuntimeError(f"[ERR] Missing NPY files for split '{split}' in {npy_dir}")

        self.paths = np.load(paths_file, allow_pickle=True)
        self.labels = np.load(labels_file, allow_pickle=True).astype(np.int64)
        print(f"[{split.upper()}] Loaded {len(self.paths)} samples.")

        self.raw_bboxes = None
        if CACHE_BBOX_IN_MEMORY:
            cache_path = self.npy_dir / f"{split}_bboxes_cache_v1.npz"
            self.raw_bboxes = load_or_build_bbox_cache(
                paths=self.paths,
                cache_path=cache_path,
                find_json_for_image=find_json_for_image,
                workers=BBOX_CACHE_WORKERS,
                split=split,
            )
            cached_count = sum(bbox is not None for bbox in self.raw_bboxes)
            print(f"[{split.upper()}] Cached bbox: {cached_count}/{len(self.raw_bboxes)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = str(self.paths[idx])
        label = int(self.labels[idx])
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                if self.raw_bboxes is not None:
                    roi_box = clamp_bbox(self.raw_bboxes[idx], img.width, img.height)
                else:
                    roi_box = extract_roi_box(
                        find_json_for_image(Path(path)),
                        img.width,
                        img.height,
                    )
                img = apply_roi_mode(img, roi_box, self.roi_mode, self.is_train)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))

        if self.transform:
            img = self.transform(img)
        return img, label, idx


def build_criterion(loss_name: str, train_labels: np.ndarray, num_classes: int, device: torch.device):
    if loss_name == "ce":
        print("[INFO] Using CrossEntropyLoss")
        return nn.CrossEntropyLoss()

    if loss_name == "wce":
        class_weights = build_class_weights(train_labels, num_classes).to(device)
        print(f"[INFO] Using Weighted CrossEntropyLoss: {class_weights.detach().cpu().tolist()}")
        return nn.CrossEntropyLoss(weight=class_weights)

    if loss_name == "focal":
        alpha = None
        if USE_AUTO_ALPHA:
            alpha = compute_alpha_from_labels(train_labels, num_classes)
            print(f"[INFO] Using Focal Loss with auto alpha ({ALPHA_MODE})")

        def criterion(logits, targets):
            return focal_loss(
                logits,
                targets,
                gamma=FOCAL_GAMMA,
                alpha=alpha,
                reduction=FOCAL_REDUCTION,
            )

        return criterion

    raise ValueError(f"Unsupported LOSS_NAME: {loss_name}")


def freeze_backbone(model):
    for name, param in model.named_parameters():
        if "head" not in name:
            param.requires_grad = False


def load_num_classes(npy_dir: str, default_num_classes: int) -> int:
    cls_json_path = os.path.join(npy_dir, "classes.json")
    if not os.path.exists(cls_json_path):
        print(f"[WARN] classes.json not found in {npy_dir}. Assuming NUM_CLASSES={default_num_classes}")
        return default_num_classes

    with open(cls_json_path, "r") as f:
        meta = json.load(f)
    classes = meta.get("classes", [])
    if len(classes) != default_num_classes:
        print(f"[WARN] classes.json count ({len(classes)}) != NUM_CLASSES ({default_num_classes})")
        print(f"      Overwriting NUM_CLASSES to {len(classes)}")
        return len(classes)
    print(f"[OK] Verified NUM_CLASSES={default_num_classes}")
    return default_num_classes


def main():
    if ROI_MODE not in {"full", "roi", "extended", "offset"}:
        raise ValueError(f"Unsupported ROI_MODE: {ROI_MODE}")
    if ROI_CROP_METHOD not in ROI_CROP_METHODS:
        raise ValueError(f"Unsupported ROI_CROP_METHOD: {ROI_CROP_METHOD}")
    if LOSS_NAME not in {"ce", "wce", "focal"}:
        raise ValueError(f"Unsupported LOSS_NAME: {LOSS_NAME}")

    os.makedirs(SAVE_DIR, exist_ok=True)
    seed_everything(RANDOM_SEED)
    device, amp_device, amp_dtype = setup_runtime()
    print("Device:", device)
    print(f"AMP Config: device={amp_device}, dtype={amp_dtype}")
    print(f"[Info] Reading Data from: {NPY_DIR}")
    print(f"[Info] ROI_MODE={ROI_MODE}, ROI_CROP_METHOD={ROI_CROP_METHOD}, LOSS_NAME={LOSS_NAME}")

    num_classes = load_num_classes(NPY_DIR, NUM_CLASSES)

    model = create_model(
        MODEL_NAME,
        pretrained=PRETRAINED,
        num_classes=num_classes,
        drop_path_rate=DROP_PATH_RATE,
    )
    freeze_backbone(model)

    data_config = resolve_data_config({}, model=model)
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.1, 0.1, 0.05, 0.02),
        transforms.ToTensor(),
        transforms.Normalize(data_config["mean"], data_config["std"]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(data_config["mean"], data_config["std"]),
    ])

    train_dataset = NPYPathDataset(NPY_DIR, "train", roi_mode=ROI_MODE, transform=train_transform)
    val_dataset = NPYPathDataset(NPY_DIR, "val", roi_mode=ROI_MODE, transform=eval_transform)

    if USE_CHANNELS_LAST:
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    if USE_COMPILE and device.type == "cuda":
        model = torch.compile(model)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=PERSISTENT_WORKERS,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=PERSISTENT_WORKERS,
    )
    criterion = build_criterion(LOSS_NAME, train_dataset.labels, num_classes, device)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR_HEAD,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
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
            for p in model.parameters():
                p.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=LR_FULL, weight_decay=WEIGHT_DECAY)
            scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - epoch, eta_min=1e-6)

        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y, idx in tqdm(train_loader, desc="Train"):
            if USE_CHANNELS_LAST:
                x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            else:
                x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
                out = model(x)
                loss = criterion(out, y)

            loss.backward()
            optimizer.step()

            bs = y.size(0)
            loss_sum += loss.item() * bs
            correct += (out.argmax(1) == y).sum().item()
            total += bs

        train_loss = loss_sum / total
        train_acc = correct / total
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        val_loss_sum = 0.0
        val_targets = []
        val_predictions = []
        with torch.no_grad():
            for x, y, idx in tqdm(val_loader, desc="Val"):
                if USE_CHANNELS_LAST:
                    x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
                else:
                    x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
                    out = model(x)
                    loss = criterion(out, y)
                    pred = out.argmax(1)

                bs = y.size(0)
                val_loss_sum += loss.item() * bs
                correct += (pred == y).sum().item()
                total += bs
                val_targets.extend(y.detach().cpu().tolist())
                val_predictions.extend(pred.detach().cpu().tolist())

        val_acc = correct / total
        val_loss = val_loss_sum / total
        val_macro_f1 = f1_score(val_targets, val_predictions, average="macro", zero_division=0)
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"TrainLoss={train_loss:.4f} TrainAcc={train_acc:.4f} "
            f"ValLoss={val_loss:.4f} ValAcc={val_acc:.4f} "
            f"ValMacroF1={val_macro_f1:.4f} LR={lr:.2e}"
        )

        with open(LOG_PATH, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch + 1, lr, train_loss, train_acc, val_loss, val_acc, val_macro_f1]
            )

        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "last.pth"))
        improved = False

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_val_acc.pth"))
            # Keep the legacy checkpoint name for existing inference commands.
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

    if not EVALUATE_TEST:
        print("[DONE] Training finished. Test evaluation was not requested.")
        return

    best_test_path = os.path.join(SAVE_DIR, "best_val_macro_f1.pth")
    print(f"\n[Test] Loading best Macro F1 model from {best_test_path}")
    model.load_state_dict(
        torch.load(best_test_path, map_location="cpu", weights_only=True)
    )
    model.to(device)
    model.eval()

    test_dataset = NPYPathDataset(NPY_DIR, "test", roi_mode=ROI_MODE, transform=eval_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR,
        persistent_workers=PERSISTENT_WORKERS,
    )

    correct, total = 0, 0
    with torch.no_grad():
        for x, y, idx in tqdm(test_loader, desc="Test"):
            if USE_CHANNELS_LAST:
                x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            else:
                x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=amp_device, dtype=amp_dtype):
                pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    print(f"Test Accuracy: {correct / total:.4f}")


if __name__ == "__main__":
    main()
