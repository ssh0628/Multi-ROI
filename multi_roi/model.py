"""ConvNeXt V2 construction and plain state-dict checkpoint loading."""

from pathlib import Path

import torch
from timm import create_model

MODEL_NAME = "convnextv2_tiny.fcmae_ft_in22k_in1k"
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def build_model(
    num_classes: int = 7,
    pretrained: bool = True,
    checkpoint: str | Path | None = None,
    drop_path_rate: float = 0.2,
) -> torch.nn.Module:
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    model = create_model(
        MODEL_NAME,
        pretrained=pretrained and checkpoint is None,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
    )
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
    return model
