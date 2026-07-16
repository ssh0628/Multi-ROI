from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


SERVING_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class ServingConfig:
    checkpoint_path: Path = SERVING_DIR / "ckpt" / "best_val_macro_f1.pth"
    model_name: str = "convnextv2_tiny.fcmae_ft_in22k_in1k"
    class_names: tuple[str, ...] = ("A1", "A2", "A3", "A4", "A5", "A6", "A7")
    image_size: int = 224
    drop_path_rate: float = 0.2

    scale_factors: tuple[float, ...] = (0.8, 1.0, 1.2)
    offset_directions: tuple[tuple[int, int], ...] = (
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
    shift_ratio: float = 0.15
    boundary_fill: int | tuple[int, int, int] = 0
    letterbox_fill: tuple[int, int, int] = (124, 116, 104)

    image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    device: str = "cuda:0"
    forward_batch_size: int = 27
    use_amp: bool = False
    use_channels_last: bool = True

    max_upload_bytes: int = 20 * 1024 * 1024
    max_image_pixels: int = 40_000_000

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_views(self) -> int:
        return len(self.scale_factors) * len(self.offset_directions)


DEFAULT_CONFIG = ServingConfig()
