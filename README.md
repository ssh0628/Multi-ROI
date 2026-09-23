# Multi-ROI Decision Fusion

사용자가 지정한 ROI의 위치·크기 변화에 강건한 반려견 피부질환 분류 연구 구현체입니다.

> 본 프로젝트는 원격진단 **보조** 목적의 연구 프로토타입이며, 수의사의 진단을
> 대체하는 의료기기가 아닙니다.

## 1. 프로젝트 요약

- 대상: 반려견 피부질환 7-class 이미지 분류
- Backbone: ConvNeXt V2 Tiny
- 핵심 문제
  - 사용자마다 달라지는 ROI 위치와 크기
  - ROI resize 과정의 형태 왜곡
  - 클래스 불균형
  - 유사 병변 간 분류 혼동
- 핵심 방법
  - 3개 scale과 9개 offset을 조합한 27-view Multi-ROI
  - Aspect Letterbox를 통한 종횡비 보존
  - 학습 시 27개 후보 중 1개 view를 무작위 선택
  - 추론 시 27개 view의 logit을 평균하여 최종 분류
- 최종 설정
  - Aspect Letterbox
  - Weighted Cross Entropy
  - 27-view training
  - 27-view inference
  - Logit Average
- 최종 3-seed 성능
  - Accuracy: **80.09 +/- 0.19%**
  - Macro F1: **81.58 +/- 0.17%**

## 2. 클래스 구성

| Class | 병변 |
|---|---|
| A1 | 구진·플라크 |
| A2 | 비듬·각질·상피성 잔고리 |
| A3 | 태선화·과다색소침착 |
| A4 | 농포·여드름 |
| A5 | 미란·궤양 |
| A6 | 결절·종괴 |
| A7 | 정상 |

## 3. Multi-ROI 구성

- Scale: `0.8`, `1.0`, `1.2`
- Offset: 좌상·상·우상·좌·중앙·우·좌하·하·우하
- Offset ratio: `0.15`
- 전체 view 수: `3 scales x 9 offsets = 27 views`
- 입력 크기: `224 x 224`

```text
Input image + user ROI
    -> 3-scale / 9-offset ROI generation
    -> Aspect Letterbox
    -> shared ConvNeXt V2 Tiny
    -> logits [27, 7]
    -> Logit Average
    -> Softmax
    -> final class
```

### 학습

- 각 샘플에서 27개 ROI를 모두 forward하지 않음
- 27개 후보 중 1개 view를 무작위 선택
- Single-ROI와 동일하게 샘플당 1회 model forward
- ROI scale·offset 변화는 입력 augmentation으로 사용

### 추론

- 한 샘플에서 고정된 27개 ROI 생성
- 27개 view를 batch로 묶어 동일 분류기에 입력
- 하나의 `[sample, view, class]` logit cache에서 다음 결과를 모두 계산
  - Single center view
  - Logit Average
  - Probability Average
  - Majority Vote
- fusion 방식마다 model inference를 반복하지 않음

## 4. 데이터 구성

- Original과 Modify 데이터에 모두 존재하는 샘플 사용
- 동일 class 내부에서 동일 filename stem을 갖는 샘플만 pairing
- Pairing 후 공통 샘플: `103,101`
- Split: `70 / 15 / 15`
- 클래스 불균형 완화를 위해 deterministic sqrt downsampling 적용
  - 이 구현은 epoch마다 샘플을 다시 뽑는 online sampler가 아님
  - seed로 고정된 subset을 생성하여 모든 모델이 동일 split을 사용

| Split | A1 | A2 | A3 | A4 | A5 | A6 | A7 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 6,366 | 6,589 | 6,482 | 2,462 | 2,400 | 3,706 | 4,656 | 32,661 |
| Validation | 1,365 | 1,412 | 1,390 | 528 | 515 | 794 | 998 | 7,002 |
| Test | 1,363 | 1,411 | 1,388 | 527 | 514 | 794 | 997 | 6,994 |
| Total | 9,094 | 9,412 | 9,260 | 3,517 | 3,429 | 5,294 | 6,651 | 46,657 |

데이터 라이선스 및 배포 조건으로 인해 원본 이미지와 생성된 NPY cache는 저장소에
포함하지 않습니다.

## 5. 학습 설정

| Item | Setting |
|---|---|
| Model | ConvNeXt V2 Tiny |
| Pretrained | ImageNet-22K pretraining, ImageNet-1K fine-tuning |
| Loss | WCE, inverse square-root class frequency |
| Optimizer | AdamW |
| Scheduler | Cosine Annealing |
| Input size | 224 x 224 |
| Batch size | 128 |
| DataLoader workers | 32 |
| Weight decay | 0.1 |
| Drop path rate | 0.2 |
| Maximum epochs | 200 |
| Early-stopping patience | 10 |
| Epoch 1-5 | Backbone freeze, LR `1e-3` |
| Epoch 6+ | Full fine-tuning, LR `3e-5 -> 1e-6` |
| Checkpoint selection | Best validation Macro F1 |
| Seeds | 0, 10, 20 |

## 6. 비교 실험

### Crop method

- ROI Resize
  - ROI를 고정 해상도로 직접 resize
  - 종횡비 변화 가능
- Aspect Letterbox
  - 종횡비를 유지하며 resize
  - 빈 영역은 padding 처리
- Square Context
  - ROI 중심의 정사각형 영역 사용
  - 병변 주변 문맥 포함

### Loss

- Cross Entropy
- Weighted Cross Entropy
- Focal Loss

### Training / inference

- Single-view train / Single-view test
- Single-view train / 27-view test
- 27-view train / Single-view test
- 27-view train / 27-view test

### Fusion

- Logit Average
- Probability Average
- Majority Vote
- Decision Template

## 7. 최종 실험 결과

### Seed별 성능

최종 조건: **Aspect Letterbox + WCE + 27-view + Logit Average**

| Seed | Accuracy | Macro F1 |
|---:|---:|---:|
| 0 | 80.21% | 81.77% |
| 10 | 80.24% | 81.60% |
| 20 | 79.83% | 81.36% |
| **Mean +/- Std** | **80.09 +/- 0.19%** | **81.58 +/- 0.17%** |

- Single-ROI 기준선 대비 Macro F1 약 **+2.35%p**
- 세 seed의 표준편차가 작아 초기화 변화에 대해 비교적 안정적
- Accuracy보다 Macro F1이 높은 이유
  - sqrt downsampling으로 다수 클래스 비중 완화
  - A5·A6·A7에서 높은 class-wise F1 기록

### 클래스별 F1

| Class | F1 Mean +/- Std |
|---|---:|
| A1 | 75.73 +/- 0.62% |
| A2 | 75.85 +/- 0.23% |
| A3 | 75.20 +/- 0.26% |
| A4 | 76.23 +/- 1.24% |
| A5 | 90.66 +/- 0.23% |
| A6 | 89.69 +/- 0.18% |
| A7 | 87.56 +/- 0.41% |

### 결과 해석

- A5·A6·A7
  - 87-91% 수준의 F1
  - 상대적으로 구분되는 형태와 문맥을 안정적으로 학습
- A1·A2·A3
  - 약 75% 수준의 F1
  - 서로 유사한 표면 질감과 색소 변화로 혼동 발생
- A4
  - 평균 F1은 76.23%
  - 표준편차가 1.24%로 가장 큼
  - 작은 병변 크기와 국소 특징에 상대적으로 민감

## 8. 3-Expert Decision Template 추가 실험

단일 분류기의 27개 view만 사용할 때 classifier diversity가 부족하다는 한계를
확인하기 위해 다음 세 분류기를 별도로 학습했습니다.

- Original expert: scale 1.0 + center offset
- Scale expert: scale 0.8 / 1.2 + center offset
- Offset expert: scale 1.0 + center를 제외한 8개 offset

Seed 0 결과:

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Original expert | 78.54% | 80.13% |
| Scale expert | 79.15% | 80.64% |
| Offset expert | 79.04% | 80.44% |
| Majority Vote | 80.01% | 81.48% |
| Probability Mean | 80.37% | 81.81% |
| Decision Template | 80.41% | 81.87% |
| **Logit Mean** | **80.44%** | **81.92%** |

결론:

- 독립 expert를 사용하면 개별 분류기보다 fusion 성능이 향상됨
- Decision Template과 Logit Mean의 차이는 약 `0.06%p`
- 세 분류기 학습·저장·서빙 비용 대비 추가 향상은 제한적
- 최종 시스템은 하나의 분류기를 공유하는 27-view Logit Average 채택
- 3-expert 코드는 추가 실험으로 분리하여 `experiment_folder/`에 보관

## 9. 계산량 및 실행 시간

측정 환경:

- GPU: NVIDIA H100 NVL
- 동일 ConvNeXt V2 Tiny checkpoint
- 동일 precision 및 batch 조건
- 모델 로딩 시간 제외
- CUDA warm-up 및 synchronization 적용

| Stage | Method | Forward FLOPs/sample | 실행 시간 |
|---|---|---:|---:|
| Train | Single-ROI | 8.93 GFLOPs | 71.35 s/epoch |
| Train | Multi-ROI | 8.93 GFLOPs | 73.78 s/epoch |
| Inference | Single-ROI | 8.93 GFLOPs | 44.12 ms/sample |
| Inference | Multi-ROI | 241.08 GFLOPs | 200.04 ms/sample |

- 학습
  - 두 방식 모두 샘플당 1개 ROI만 forward
  - Forward FLOPs 동일
  - Multi-ROI 학습 시간은 약 `1.03x`
  - 차이는 ROI 생성 및 전처리 비용에서 발생
- 추론
  - 이론적 연산량은 27개 view로 인해 `27x`
  - 실제 latency는 약 `4.53x`
  - 27개 view를 batch로 병렬 처리하여 FLOPs 증가율보다 latency 증가율이 작음
- 모델 parameter 수
  - Single-ROI와 Multi-ROI가 동일한 분류기를 공유하므로 동일

## 10. 저장소 구조

```text
ConvNeXt/
  training/
    train.py             # 통합 학습 CLI
    single_roi.py        # Single-ROI 학습
    multi_roi.py         # Multi-ROI 학습
  inference/
    evaluate_single.py   # Single-ROI 평가
    evaluate_fusion.py   # 27-view 및 fusion 평가
    bbox_cache.py        # bbox cache
    roi_crops.py         # crop methods
    views27.py           # 27-view 생성
data_preprocess/
  to_npy.py              # 일반 NPY split/cache 생성
  same_id_same_class_to_npy.py
serving/
  config.py
  inference.py
  main.py
flops/
  runtime_benchmark.py
tests/
  test_pipeline.py
experiment_folder/       # 로컬 실험 기록, Git 제외
```

## 11. 설치

Python 3.11 이상을 권장합니다.

```bash
uv sync
```

## 12. 데이터 전처리

### 일반 데이터셋

```bash
uv run python -m data_preprocess.to_npy \
  --dataset_root /path/to/dataset \
  --out_dir /path/to/cache \
  --use_sqrt true \
  --seed 0
```

### Original / Modify paired dataset

```bash
uv run python -m data_preprocess.same_id_same_class_to_npy \
  --orig_root /path/to/original \
  --mod_root /path/to/modified \
  --out_orig_dir /path/to/cache/original_same_as_modified \
  --out_mod_dir /path/to/cache/modified_same_as_original \
  --match_key stem \
  --use_sqrt true \
  --seed 0
```

## 13. 학습

### Single-ROI

```bash
uv run python -m ConvNeXt.training.train \
  --mode single \
  --npy-dir /path/to/cache \
  --save-dir outputs/single_roi/aspect_letterbox/wce_seed0 \
  --crop-method aspect_letterbox \
  --loss wce \
  --seed 0
```

### Multi-ROI

```bash
uv run python -m ConvNeXt.training.train \
  --mode multi \
  --npy-dir /path/to/cache \
  --save-dir outputs/multi_roi/aspect_letterbox/wce_seed0 \
  --crop-method aspect_letterbox \
  --loss wce \
  --shift-ratio 0.15 \
  --seed 0
```

- 기본 학습은 validation까지만 수행
- 최종 설정 확정 후에만 `--evaluate-test` 사용
- `launch_config.json`, epoch log, last checkpoint, validation best checkpoint 저장

## 14. 평가

### Single-ROI

```bash
uv run python -m ConvNeXt.inference.evaluate_single \
  --ckpt /path/to/best_val_macro_f1.pth \
  --npy_dir /path/to/cache \
  --out_dir outputs/evaluation/single \
  --roi_crop_method aspect_letterbox
```

### Multi-ROI fusion

```bash
uv run python -m ConvNeXt.inference.evaluate_fusion \
  --result_root /path/to/results \
  --npy_dir /path/to/cache \
  --multi_loss wce \
  --skip_single
```

## 15. API 서빙

선택된 checkpoint를 다음 경로에 배치합니다.

```text
serving/ckpt/best_val_macro_f1.pth
```

서버 실행:

```bash
uv run python -m serving.main
```

API:

- `GET /health`
  - 모델 로딩 및 device 상태 확인
- `POST /predict`
  - 입력: image, `x1`, `y1`, `x2`, `y2`
  - 출력: 예측 class, confidence, class별 probability

## 16. 연산량 벤치마크

```bash
uv run python flops/runtime_benchmark.py \
  --checkpoint /path/to/best_val_macro_f1.pth \
  --npy-dir /path/to/cache
```

저장 결과:

- `summary.csv`
- `summary.json`
- `summary.md`
- `inference_raw.csv`
- `training_raw.csv`
- `benchmark.log`

## 17. 테스트

```bash
uv run python -m unittest discover -s tests -v
```

검증 항목:

- bbox clipping
- 27-view 생성
- Aspect Letterbox 출력 크기
- image-to-tensor 변환
- Logit Average 및 최종 class 결정
- sqrt target 계산

## 18. 한계

- 학습 데이터가 특정 촬영 환경과 라벨 체계에 의존
- A1·A2·A3처럼 형태가 유사한 병변 사이의 혼동 존재
- A4는 작은 ROI와 국소 특징에 민감하며 seed 편차가 상대적으로 큼
- 27-view 추론은 Single-ROI보다 약 4.53배의 latency 요구
- 실제 모바일 기기에서의 latency는 별도로 측정하지 않음
- 임상 적용 전 외부 데이터셋 및 실제 사용자 촬영 환경 검증 필요
