# Experiment Records

- 기존 실험 기록; 공개 코드 정리 이후 GPU 재학습·재측정하지 않음
- 최종 조건: **Modify paired sqrt subset + Aspect Letterbox + WCE + Logit Average**
- 모델 초기화 seed `0 / 10 / 20`; 데이터 분할은 고정
- 표준편차: population standard deviation, `ddof=0`

## Dataset

- Original / Modify 양쪽에서 **동일 클래스 내부의 동일 filename stem**만 선별
- 공통 샘플 `103,101` → `70 / 15 / 15` 분할 → 고정 sqrt downsampling
- Online sampler가 아니며 epoch마다 subset을 재추출하지 않음

| Split | A1 | A2 | A3 | A4 | A5 | A6 | A7 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 6,366 | 6,589 | 6,482 | 2,462 | 2,400 | 3,706 | 4,656 | 32,661 |
| Validation | 1,365 | 1,412 | 1,390 | 528 | 515 | 794 | 998 | 7,002 |
| Test | 1,363 | 1,411 | 1,388 | 527 | 514 | 794 | 997 | 6,994 |

| Class | Label |
|---|---|
| A1 | 구진·플라크 |
| A2 | 비듬·각질·상피성 잔고리 |
| A3 | 태선화·과다색소침착 |
| A4 | 농포·여드름 |
| A5 | 미란·궤양 |
| A6 | 결절·종괴 |
| A7 | 정상 |

## Training

| Item | Setting |
|---|---|
| Backbone | ConvNeXt V2 Tiny · `convnextv2_tiny.fcmae_ft_in22k_in1k` |
| Pretrained | Enabled |
| Input | 224 × 224 · ImageNet mean/std normalization |
| Loss | Weighted CE · inverse square-root class frequency |
| Optimizer / scheduler | AdamW / Cosine Annealing |
| Weight decay / drop path | 0.1 / 0.2 |
| Batch size / workers | 128 / 32 |
| Maximum epochs / patience | 200 / 10 |
| Epochs 1–5 | Backbone freeze · head LR `1e-3` |
| Epochs 6+ | Full fine-tuning · LR `3e-5` toward `1e-6` |
| Checkpoint selection | Best validation Macro F1 |

## Metrics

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

- Class별 값은 해당 클래스 F1; Macro F1은 클래스 F1의 비가중 평균
- 동일 test subset의 seed 변동성 평가이며 외부 검증이 아님
- Crop/loss/fusion을 test에서 탐색했으므로 선택된 결과에 selection bias가 있음

## Runtime

| Stage | Method | Model forward FLOPs / sample | Time |
|---|---|---:|---:|
| Train | Single-ROI | 8.93 GFLOPs | 71.35 s/epoch |
| Train | Multi-ROI, one sampled view | 8.93 GFLOPs | 73.78 s/epoch |
| Inference | Single-ROI | 8.93 GFLOPs | 44.12 ms/image |
| Inference | Multi-ROI, 27 views | 241.08 GFLOPs | 200.04 ms/image |

- GPU: NVIDIA H100 NVL
- Training: BF16, batch/workers `128/32`; inference: FP32
- 학습 forward 비용 동일; inference forward FLOPs **27×**, 측정 지연 **4.53×**
- Forward FLOPs에는 backward·optimizer·전처리 미포함
- 추론 시간에는 crop·letterbox·tensor 변환·device 전송·forward·logit 평균 포함
- JPEG decoding·모델 로딩 제외; 모바일 실행 시간으로 해석하지 않음
