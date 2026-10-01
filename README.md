# Multi-ROI Decision Fusion

**반려견 피부 병변 분류를 위한 ROI augmentation과 단일 분류기 기반 decision fusion.**

- 문제: 사용자가 지정한 ROI의 위치·크기 변화와 resize 과정의 종횡비 왜곡
- 접근: 3개 scale × 9개 offset으로 관점을 구성하고, Aspect Letterbox로 형태를 보존
- 학습: 샘플마다 ROI **하나만** 선택하여 추가적인 27회 forward 없이 augmentation 적용
- 추론: 같은 분류기로 27개 ROI를 batch 처리하고 logit을 평균
- 기록된 최종 성능: **Macro F1 81.58 ± 0.17%, Accuracy 80.09 ± 0.19%**
- 공개 범위: ROI 생성, 학습, 추론, fusion, 재사용 가능한 logit cache와 테스트

> 연구용 진단 보조 프로토타입입니다. 수의사의 진단을 대체하지 않으며, 임상적
> 유효성이나 스마트폰에서의 실행 성능을 검증한 모델은 아닙니다.

## Algorithm

![Multi-ROI decision fusion pipeline](figure/flow_chart.png)

```text
Image + ROI (x1, y1, x2, y2)
    -> scale / offset view generation
    -> crop with boundary padding
    -> Aspect Letterbox (224 x 224)
    -> shared ConvNeXt V2 Tiny
    -> view logits [27, 7]
    -> Logit Average -> Softmax -> predicted class
```

### ROI generation

- Scale: `{0.8, 1.0, 1.2}`
- Offset directions: 3 × 3 grid, including the center
- Maximum shift ratio: `0.15`, relative to the **scaled crop dimensions**
- View order: scale-major, then row-major; the original center view is index `13`
- Training: choose a scale/direction uniformly, then sample each nonzero directional
  offset magnitude within `[0, 0.15]`. This is **not** uniform sampling over the entire
  2D offset square; zero-direction axes remain centered.
- Inference: use fixed offsets `{-0.15, 0, +0.15}` on each axis for all 27 views
- Image-boundary padding: RGB `(0, 0, 0)`; letterbox padding: RGB `(124, 116, 104)`
- A missing bounding box selects the full image; invalid or empty boxes raise an error

For scaled crop size `(w_s, h_s)` and original ROI center `(c_x, c_y)`:

```text
new_center = (c_x + offset_x * w_s, c_y + offset_y * h_s)
```

Three crop methods share this geometry:

| Method | Processing |
|---|---|
| `roi_resize` | Resize a rectangular ROI directly to the model input size |
| `aspect_letterbox` | Preserve aspect ratio, resize, and center-pad |
| `square_context` | Use a square crop with side length max(ROI width, ROI height) |

### Decision fusion

All methods reuse the same `[samples, views, classes]` logits; fusion does not repeat
image decoding, crop generation, or model inference.

| Method | Class scores |
|---|---|
| Logit Average | `softmax(mean(logits, view_axis))` |
| Probability Average | `mean(softmax(logits), view_axis)` |
| Majority Vote | Fraction of views voting for each class |

Majority-vote ties are resolved by mean probability among the tied classes, then by
the smallest class index for an exact tie. Single-view mode generates only one crop.

## Research Results

These are **previously recorded experiments**, not GPU experiments rerun during the
repository refactor. The public implementation consolidates the algorithm and removes
application-specific paths, duplicated scripts, and silent image-error fallbacks.

### Dataset and setup

- Task: seven-class canine skin lesion classification
- Classes: A1 구진·플라크, A2 비듬·각질·상피성 잔고리, A3 태선화·과다색소침착,
  A4 농포·여드름, A5 미란·궤양, A6 결절·종괴, A7 정상
- Paired dataset: match filename stem **within the same class** across Original/Modify
- Common samples before downsampling: `103,101`; split ratio: `70 / 15 / 15`
- Fixed square-root downsampled subset: **not** an online sampler resampled each epoch
- Reported configuration: Modify paired subset + Aspect Letterbox + WCE + Logit Average

| Split | A1 | A2 | A3 | A4 | A5 | A6 | A7 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 6,366 | 6,589 | 6,482 | 2,462 | 2,400 | 3,706 | 4,656 | 32,661 |
| Validation | 1,365 | 1,412 | 1,390 | 528 | 515 | 794 | 998 | 7,002 |
| Test | 1,363 | 1,411 | 1,388 | 527 | 514 | 794 | 997 | 6,994 |

| Setting | Value |
|---|---|
| Backbone | ConvNeXt V2 Tiny, `convnextv2_tiny.fcmae_ft_in22k_in1k` |
| Pretrained weights | Enabled |
| Input | 224 × 224, ImageNet mean/std normalization |
| Loss | Weighted CE, inverse square-root training class frequency |
| Optimizer / scheduler | AdamW / Cosine Annealing |
| Weight decay / drop path | 0.1 / 0.2 |
| Batch size / workers | 128 / 32 |
| Maximum epochs / patience | 200 / 10 |
| Epochs 1–5 | Freeze backbone; head LR `1e-3` |
| Epochs 6+ | Full fine-tuning; LR `3e-5` toward `1e-6` |
| Checkpoint | Best validation Macro F1 |
| Model initialization seeds | 0, 10, 20; the data split is held fixed |

### Three-seed performance

| Seed | Accuracy (%) | Macro F1 (%) |
|---:|---:|---:|
| 0 | 80.21 | 81.77 |
| 10 | 80.24 | 81.60 |
| 20 | 79.83 | 81.36 |
| **Mean ± Std** | **80.09 ± 0.19** | **81.58 ± 0.17** |

| Class | F1 Mean ± Std (%) |
|---|---:|
| A1 | 75.73 ± 0.62 |
| A2 | 75.85 ± 0.23 |
| A3 | 75.20 ± 0.26 |
| A4 | 76.23 ± 1.24 |
| A5 | 90.66 ± 0.23 |
| A6 | 89.79 ± 0.18 |
| A7 | 87.56 ± 0.41 |

- Standard deviations use the population convention (`ddof=0`) across three seeds
- Class-level values are F1 scores; Macro F1 is their unweighted mean
- These runs measure seed variation on the same test subset, not external validation
- Crop/loss/fusion configurations were explored on the test set; the selected result
  should not be treated as an unbiased final holdout estimate

### Computational cost

Recorded benchmark on **NVIDIA H100 NVL**; training used BF16 with batch/workers
`128/32`, and inference used FP32. Multi-ROI inference batches views of one image.

| Stage | Method | Model forward FLOPs / sample | Measured time |
|---|---|---:|---:|
| Training | Single-ROI | 8.93 GFLOPs | 71.35 s/epoch |
| Training | Multi-ROI, one sampled view | 8.93 GFLOPs | 73.78 s/epoch |
| Inference | Single-ROI | 8.93 GFLOPs | 44.12 ms/image |
| Inference | Multi-ROI, 27 views | 241.08 GFLOPs | 200.04 ms/image |

- Training forward cost is unchanged; measured epoch time increased about **1.03×**
- Inference forward FLOPs increase **27×**, while measured latency increases **4.53×**
- Forward FLOPs do **not** include backward propagation, optimizer updates, or preprocessing
- Inference timing includes crop generation, letterbox, tensor conversion, device transfer,
  forward, and logit averaging; model loading and JPEG decoding are excluded
- These measurements are environment-specific and do not represent mobile latency

## Repository

```text
multi_roi/
    views.py        # ROI geometry, padding, three crop methods
    model.py        # ConvNeXt V2 and state-dict checkpoint loading
    data.py         # JSON manifests and ROI dataset
    training.py     # shared Single/Multi-ROI training loop
    inference.py    # tensor conversion and batched view inference
    fusion.py       # three decision-fusion methods
    __main__.py     # train / predict / evaluate / fuse CLI
tests/              # geometry, fusion, cache, and two-stage training tests
```

The previous application, server code, and experiment scripts are preserved locally
under `API/`, which is ignored by Git. Images, datasets, checkpoints, and generated
reports are not included. This repository does not redistribute trained weights.

## Usage

Requires Python 3.11+ and dependencies in `pyproject.toml`. With uv:

```bash
uv sync --locked
uv run python -m multi_roi --help
```

### Data manifests

Prepare separate train/validation/test JSON manifests with identical class order.
Relative image paths resolve beside the manifest; `bbox` uses pixel **xyxy**, not xywh.

```json
{
  "classes": ["A1", "A2", "A3", "A4", "A5", "A6", "A7"],
  "samples": [
    {"image": "images/example.jpg", "label": "A1", "bbox": [40, 30, 140, 110]}
  ]
}
```

Split by animal/source image before exporting manifests. The training loop rejects
identical image-path overlap, but cannot detect different paths from the same animal
or duplicate content. Downsampling, if used, must be performed before manifest export.

### Train

```bash
uv run python -m multi_roi train \
  --train-manifest data/train.json --val-manifest data/val.json \
  --mode multi --crop-method aspect_letterbox --loss wce --seed 0 \
  --output runs/letterbox_wce_seed0
```

- Use `--mode single` for the Single-ROI baseline; CE is available as `--loss ce`
- Repeat with `--seed 10` and `--seed 20` in distinct output directories
- Saves configuration, epoch CSV, best validation Macro F1 checkpoint, last checkpoint,
  and a run summary; existing nonempty training output directories are rejected
- Early stopping in the public implementation monitors validation Macro F1 **only**
- CPU smoke runs: add `--device cpu --workers 0 --batch-size 2`
- Model selection uses validation data; reserve test data for final reporting

### Predict or evaluate

```bash
uv run python -m multi_roi predict \
  --image image.jpg --bbox 40 30 140 110 \
  --checkpoint runs/letterbox_wce_seed0/best_val_macro_f1.pth \
  --output outputs/prediction

uv run python -m multi_roi evaluate \
  --manifest data/test.json \
  --checkpoint runs/letterbox_wce_seed0/best_val_macro_f1.pth \
  --mode multi --output outputs/test_seed0

uv run python -m multi_roi fuse \
  --cache outputs/test_seed0/view_logits.npz \
  --output outputs/refused_seed0
```

- `predict`: raw `[views, classes]` logits and per-method class indices/scores
- `evaluate`: labeled `[samples, views, classes]` cache, class reports, confusion
  matrices, Accuracy, and Macro F1 for all three fusion methods
- `fuse`: reevaluate a labeled cache **without loading images or a model**
- `--forward-batch 27` processes one image's 27 views together; lower it to limit VRAM
- Match the checkpoint's crop method, input size, normalization, and class order
- CUDA is the default; add `--device cpu` to prediction/evaluation on a CPU machine

### Tests

```bash
uv run python -m unittest discover -s tests -v
```

Tests cover ROI boundaries, letterbox padding, seeded augmentation, view ordering,
fusion formulas/ties, chunked inference, cache reuse, split overlap, and a small
CPU training run with freeze/unfreeze and checkpoint loading.
