# inference/ConvNeXt_inference.py
import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from timm import create_model
from timm.data import resolve_data_config
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    from .roi_crops import ROI_CROP_METHODS, apply_roi_crop
    from .bbox_cache import clamp_bbox, load_or_build_bbox_cache
except ImportError:
    from ConvNeXt.inference.roi_crops import ROI_CROP_METHODS, apply_roi_crop
    from ConvNeXt.inference.bbox_cache import clamp_bbox, load_or_build_bbox_cache


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_SIZE = 224
DROP_MIN_SIDE = 20
EXT_RATIO = 1.5
OFFSET_RATIO = 0.1


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("boolean value expected: true/false")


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
    c4 = img_path.with_name(img_path.name + ".JSON")
    if c4.exists():
        return c4
    return None


def extract_roi_box(json_path: Path | None, img_w: int, img_h: int):
    if not json_path or not json_path.exists():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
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


def apply_roi_mode(
    img: Image.Image,
    roi_box,
    roi_mode: str,
    crop_method: str,
    output_size: int,
) -> Image.Image:
    return apply_roi_crop(
        image=img,
        roi_box=roi_box,
        roi_mode=roi_mode,
        crop_method=crop_method,
        is_train=False,
        output_size=output_size,
        drop_min_side=DROP_MIN_SIDE,
        ext_ratio=EXT_RATIO,
        offset_ratio=OFFSET_RATIO,
    )


class NPYPathDataset(Dataset):
    def __init__(
        self,
        npy_dir: Path,
        split: str,
        roi_mode: str,
        roi_crop_method: str,
        transform=None,
        fallback_size: int = 224,
        cache_bbox: bool = True,
        bbox_cache_workers: int = 16,
    ):
        self.npy_dir = Path(npy_dir)
        self.transform = transform
        self.roi_mode = roi_mode
        self.roi_crop_method = roi_crop_method
        self.fallback_size = int(fallback_size)
        self.raw_bboxes = None

        paths_file = self.npy_dir / f"{split}_paths.npy"
        labels_file = self.npy_dir / f"{split}_labels.npy"
        if not paths_file.exists() or not labels_file.exists():
            raise FileNotFoundError(f"Missing: {paths_file} or {labels_file}")

        self.paths = np.load(paths_file, allow_pickle=False)
        self.labels = np.load(labels_file, allow_pickle=False).astype(np.int64)
        if len(self.paths) != len(self.labels):
            raise ValueError(f"paths/labels length mismatch: {len(self.paths)} vs {len(self.labels)}")

        if cache_bbox:
            cache_path = self.npy_dir / f"{split}_bboxes_cache_v1.npz"
            self.raw_bboxes = load_or_build_bbox_cache(
                paths=[str(p.item() if isinstance(p, np.generic) else p) for p in self.paths],
                cache_path=cache_path,
                find_json_for_image=find_json_for_image,
                workers=bbox_cache_workers,
                split=split,
            )
            cached_count = sum(bbox is not None for bbox in self.raw_bboxes)
            print(f"[{split.upper()}] Cached bbox: {cached_count}/{len(self.raw_bboxes)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        path = p.item() if isinstance(p, np.generic) else str(p)
        y = int(self.labels[idx])

        try:
            with Image.open(path) as raw_img:
                img = raw_img.convert("RGB")
            if self.raw_bboxes is not None:
                roi_box = clamp_bbox(self.raw_bboxes[idx], img.width, img.height)
            else:
                roi_box = extract_roi_box(find_json_for_image(Path(path)), img.width, img.height)
            img = apply_roi_mode(
                img,
                roi_box,
                self.roi_mode,
                self.roi_crop_method,
                self.fallback_size,
            )
        except Exception:
            img = Image.new("RGB", (self.fallback_size, self.fallback_size))

        if self.transform:
            img = self.transform(img)
        return img, y


def normalize_rows(cm: np.ndarray):
    denom = cm.sum(axis=1, keepdims=True).astype(np.float32)
    denom[denom == 0] = 1.0
    return cm.astype(np.float32) / denom


def plot_cm(cm, classes, save_path: Path, title: str):
    plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Pred")
    plt.ylabel("True")
    plt.xticks(range(len(classes)), classes, rotation=45, ha="right")
    plt.yticks(range(len(classes)), classes)

    is_float = np.issubdtype(cm.dtype, np.floating)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            s = f"{v:.2f}" if is_float else str(v)
            plt.text(j, i, s, ha="center", va="center", fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def strip_module_prefix(state_dict: dict):
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/project/result/train/27view/roi_resize/focal/best_val_macro_f1.pth", type=str)
    ap.add_argument("--npy_dir", default="/root/project/dataset/npy_path/consensus/modify_same_as_orig", type=str)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--model_name", default="convnextv2_tiny.fcmae_ft_in22k_in1k", type=str)
    ap.add_argument("--drop_path", default=0.2, type=float)
    ap.add_argument("--imgsz", default=224, type=int)
    ap.add_argument("--batch", default=16, type=int)
    ap.add_argument("--workers", default=4, type=int)
    ap.add_argument("--cache_bbox", default=True, type=str2bool)
    ap.add_argument("--bbox_cache_workers", default=16, type=int)
    ap.add_argument("--device", default="cuda:0", type=str)
    ap.add_argument("--out_dir", default="/root/project/dataset/result/single_train_single_test/roi_resize/focal", type=str)
    ap.add_argument("--roi_mode", default="roi", choices=["full", "roi", "extended", "offset"])
    ap.add_argument(
        "--roi_crop_method",
        default="roi_resize",
        choices=ROI_CROP_METHODS,
        help="ROI output method: direct resize, aspect-ratio letterbox, or square context crop",
    )
    ap.add_argument("--seed", default=0, type=int)
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    ckpt = Path(args.ckpt)
    npy_dir = Path(args.npy_dir)
    out_dir = Path(args.out_dir)

    assert ckpt.exists(), f"ckpt not found: {ckpt}"
    assert npy_dir.exists(), f"npy_dir not found: {npy_dir}"

    out_dir.mkdir(parents=True, exist_ok=True)

    classes_path = npy_dir / "classes.json"
    if not classes_path.exists():
        raise FileNotFoundError(f"classes.json not found in {npy_dir}")
    meta = json.loads(classes_path.read_text(encoding="utf-8"))
    classes = meta.get("classes", [])
    if not classes:
        raise ValueError("classes.json exists but 'classes' is empty")

    num_classes = len(classes)
    device = torch.device(args.device) if args.device.startswith("cuda") and torch.cuda.is_available() else torch.device("cpu")

    print(f"[INFO] device={device}")
    print(f"[INFO] num_classes={num_classes}, classes={classes}")
    print(f"[INFO] evaluating split='{args.split}' from {npy_dir}")
    print(f"[INFO] ckpt={ckpt}")
    print(f"[INFO] roi_mode={args.roi_mode}")
    print(f"[INFO] roi_crop_method={args.roi_crop_method}")

    model = create_model(
        args.model_name,
        pretrained=False,
        num_classes=num_classes,
        drop_path_rate=args.drop_path,
    ).to(device)

    state = torch.load(str(ckpt), map_location="cpu")
    state = strip_module_prefix(state)
    model.load_state_dict(state, strict=True)
    model.eval()

    data_config = resolve_data_config({}, model=model)
    tfm = transforms.Compose([
        transforms.Resize((args.imgsz, args.imgsz)),
        transforms.ToTensor(),
        transforms.Normalize(data_config["mean"], data_config["std"]),
    ])

    ds = NPYPathDataset(
        npy_dir,
        args.split,
        roi_mode=args.roi_mode,
        roi_crop_method=args.roi_crop_method,
        transform=tfm,
        fallback_size=args.imgsz,
        cache_bbox=args.cache_bbox,
        bbox_cache_workers=args.bbox_cache_workers,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            out = model(x)
            pred = out.argmax(1).detach().cpu().numpy()
            y_true.append(y.numpy())
            y_pred.append(pred)

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    acc = float((y_true == y_pred).mean())
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report = classification_report(
        y_true, y_pred, target_names=classes, digits=4, zero_division=0
    )

    print(f"[TEST] Accuracy={acc:.4f} (N={len(y_true)})")
    print(f"[TEST] Macro P={macro_p:.4f}, R={macro_r:.4f}, F1={macro_f1:.4f}")
    print("\n[Classification Report]")
    print(report)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_norm = normalize_rows(cm)

    (out_dir / "eval_args.json").write_text(
        json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "test_results.txt").write_text(
        f"Accuracy: {acc:.6f}\n"
        f"Macro P:  {macro_p:.6f}\n"
        f"Macro R:  {macro_r:.6f}\n"
        f"Macro F1: {macro_f1:.6f}\n\n"
        f"{report}",
        encoding="utf-8",
    )
    (out_dir / "classes.json").write_text(
        json.dumps({"classes": classes}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.save(out_dir / "cm_raw.npy", cm)
    np.save(out_dir / "cm_row_norm.npy", cm_norm)
    plot_cm(cm, classes, out_dir / "cm_raw.png", "Confusion Matrix (Raw)")
    plot_cm(cm_norm, classes, out_dir / "cm_row_norm.png", "Confusion Matrix (Row-Normalized)")

    print(f"[SAVED] Results saved to {out_dir}")


if __name__ == "__main__":
    main()
