"""One shared training loop for Single-ROI and one-view Multi-ROI augmentation."""

from __future__ import annotations

import csv
import json
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ROIDataset


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 200
    patience: int = 10
    freeze_epochs: int = 5
    lr_head: float = 1e-3
    lr_backbone: float = 3e-5
    min_lr: float = 1e-6
    weight_decay: float = 0.1
    batch_size: int = 128
    workers: int = 32
    loss: str = "wce"
    seed: int = 0
    device: str = "cuda:0"

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.patience <= 0 or not 0 <= self.freeze_epochs < self.epochs:
            raise ValueError("epochs, patience, or freeze_epochs are invalid")
        if self.batch_size <= 0 or self.workers < 0:
            raise ValueError("batch_size must be positive and workers must be nonnegative")
        if self.loss not in ("ce", "wce"):
            raise ValueError("loss must be ce or wce")
        rates = (self.lr_head, self.lr_backbone, self.min_lr, self.weight_decay)
        if not all(np.isfinite(v) for v in rates):
            raise ValueError("learning rates and weight decay must be finite")
        if self.min_lr < 0 or self.min_lr > min(self.lr_head, self.lr_backbone):
            raise ValueError("min_lr must be between zero and both initial learning rates")
        if min(self.lr_head, self.lr_backbone) <= 0 or self.weight_decay < 0:
            raise ValueError("learning rates must be positive and weight_decay nonnegative")


DEFAULT_TRAIN_CONFIG = TrainConfig()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def inverse_sqrt_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    if counts.numel() != num_classes or (counts == 0).any():
        raise ValueError("WCE requires at least one training sample from every class")
    weights = counts.rsqrt()
    return weights / weights.mean()


def freeze_backbone(model: torch.nn.Module) -> None:
    """Freeze the feature extractor and train the complete ConvNeXt head."""
    head = getattr(model, "head", None)
    if head is None:
        raise ValueError("model must expose a classifier head module")
    model.requires_grad_(False)
    head.requires_grad_(True)


def _metrics(matrix: torch.Tensor) -> tuple[float, float]:
    matrix = matrix.double()
    tp = matrix.diagonal()
    denominator = matrix.sum(dim=0) + matrix.sum(dim=1)
    f1 = torch.where(denominator > 0, 2 * tp / denominator.clamp_min(1), 0)
    return float((tp.sum() / matrix.sum()).item()), float(f1.mean().item())


def _run_epoch(model, loader, criterion, device, num_classes, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    matrix = torch.zeros((num_classes, num_classes), device=device, dtype=torch.int64)
    loss_sum = torch.zeros((), device=device)
    total = 0
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc="Train" if training else "Validation"):
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            if device.type == "cuda":
                images = images.contiguous(memory_format=torch.channels_last)
            if training:
                optimizer.zero_grad(set_to_none=True)
            context = (
                torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
            )
            with context:
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.detach().float() * labels.numel()
            bins = labels * num_classes + logits.detach().argmax(dim=1)
            matrix += torch.bincount(bins, minlength=matrix.numel()).reshape(matrix.shape)
            total += labels.numel()
    accuracy, macro_f1 = _metrics(matrix)
    return {"loss": float((loss_sum / total).item()), "accuracy": accuracy, "macro_f1": macro_f1}


def fit(
    model: torch.nn.Module,
    train_data: ROIDataset,
    val_data: ROIDataset,
    classes: tuple[str, ...],
    output_dir: str | Path,
    config: TrainConfig = DEFAULT_TRAIN_CONFIG,
) -> dict[str, float | int]:
    """Select a checkpoint and stop using validation Macro F1 only."""
    if len(train_data) == 0 or len(val_data) == 0:
        raise ValueError("train and validation datasets must be nonempty")
    if not train_data.training or val_data.training:
        raise ValueError("train must enable augmentation and validation must disable it")
    if train_data.roi != val_data.roi:
        raise ValueError("train and validation must use the same ROI configuration")
    train_paths = {s.image_path for s in train_data.samples}
    if train_paths.intersection(s.image_path for s in val_data.samples):
        raise ValueError("train and validation contain overlapping image paths")
    output_dir = Path(output_dir)
    if output_dir.is_dir() and any(output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {output_dir}")
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select --device cpu")
    seed_everything(config.seed)
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    if config.freeze_epochs:
        freeze_backbone(model)
    else:
        model.requires_grad_(True)

    weights = None
    if config.loss == "wce":
        weights = inverse_sqrt_weights([s.label for s in train_data.samples], len(classes)).to(
            device
        )
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported()
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": config.workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    if config.workers:
        loader_options.update(prefetch_factor=2, persistent_workers=True)
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, **loader_options)
    lr = config.lr_head if config.freeze_epochs else config.lr_backbone
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)

    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "training": asdict(config),
        "roi": asdict(train_data.roi),
        "mode": train_data.mode,
        "classes": classes,
    }
    (output_dir / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    best_score, best_epoch, stalled = -1.0, 0, 0
    columns = (
        "epoch",
        "lr",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
    )
    with (output_dir / "train_log.csv").open("w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(columns)
        for epoch in range(config.epochs):
            if config.freeze_epochs and epoch == config.freeze_epochs:
                model.requires_grad_(True)
                optimizer = AdamW(
                    model.parameters(), lr=config.lr_backbone, weight_decay=config.weight_decay
                )
                scheduler = CosineAnnealingLR(
                    optimizer, T_max=config.epochs - epoch, eta_min=config.min_lr
                )
                stalled = 0
            used_lr = optimizer.param_groups[0]["lr"]
            train = _run_epoch(
                model, train_loader, criterion, device, len(classes), optimizer, scaler
            )
            val = _run_epoch(model, val_loader, criterion, device, len(classes))
            scheduler.step()
            writer.writerow(
                (
                    epoch + 1,
                    used_lr,
                    train["loss"],
                    train["accuracy"],
                    val["loss"],
                    val["accuracy"],
                    val["macro_f1"],
                )
            )
            log_file.flush()
            print(
                f"Epoch {epoch + 1}: val_acc={val['accuracy']:.4f} val_macro_f1={val['macro_f1']:.4f}",
                flush=True,
            )
            improved = val["macro_f1"] > best_score
            if improved:
                best_score, best_epoch, stalled = val["macro_f1"], epoch + 1, 0
                torch.save(model.state_dict(), output_dir / "best_val_macro_f1.pth")
            else:
                stalled += 1
            torch.save(model.state_dict(), output_dir / "last.pth")
            if epoch >= config.freeze_epochs and stalled >= config.patience:
                break
    summary = {"best_epoch": best_epoch, "best_val_macro_f1": best_score, "epochs_run": epoch + 1}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
