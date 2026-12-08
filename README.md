# Multi-ROI Decision Fusion

[![Research Portfolio](https://img.shields.io/badge/Research%20Portfolio-0369A1?style=for-the-badge&logo=readthedocs&logoColor=white)](docs/SonSeungHyun_multi-roi_research_portfolio.pdf)

**사용자 ROI의 위치·크기 변화를 고려한 반려견 피부 병변 분류 연구**

- **문제:** ROI 지정 오차, resize에 따른 형태 왜곡, 클래스 불균형
- **방법:** Multi-ROI augmentation + Aspect Letterbox + 단일 classifier의 decision fusion
- **결과:** Macro F1 **81.58 ± 0.17%**, Accuracy **80.09 ± 0.19%** · 3 seeds
- **구현:** 학습 CLI, 재사용 가능한 inference 모듈, logit cache

[세부 실험 기록](docs/experiments.md) · [실행 가이드](docs/usage.md)

## 1. 제안 방법

![Multi-ROI 처리 흐름](figure/flow_chart.png)

| 단계 | 처리 | Input views / sample |
|---|---|---:|
| Train | scale·offset을 무작위 선택한 ROI 하나로 학습 | **1** |
| Inference | 고정된 27개 ROI를 같은 classifier로 batch inference | **27** |
| Fusion | Logit Average / Probability Average / Majority Vote | 추가 forward 없음 |

- **Backbone:** ConvNeXt V2 Tiny · pretrained
- **Views:** 3 scales `{0.8, 1.0, 1.2}` × 9 offset directions
- **Offset:** scale 적용 후 crop 크기 기준 최대 `0.15`; inference는 각 축 `{-0.15, 0, +0.15}`
- **입력:** `224 × 224` · **최종 설정:** Aspect Letterbox + WCE + Logit Average

### Crop Method 비교

<table>
  <tr><th>원본</th><th>ROI Resize</th><th>Aspect Letterbox</th><th>Square Context</th></tr>
  <tr>
    <td><img src="figure/original_image.jpg" width="180" alt="원본 피부 병변 영상"></td>
    <td><img src="figure/roi_crop.jpg" width="180" alt="ROI 직접 resize 예시"></td>
    <td><img src="figure/letterbox_crop.jpg" width="180" alt="종횡비 보존 및 padding 예시"></td>
    <td><img src="figure/context_crop.jpg" width="180" alt="주변 context를 포함한 crop 예시"></td>
  </tr>
  <tr><td>입력 영상</td><td>직접 resize</td><td>종횡비 보존</td><td>주변 context 포함</td></tr>
</table>

### Scale / Offset

<table>
  <tr><th>Scale</th><th>Offset</th></tr>
  <tr>
    <td><img src="figure/extend_image.png" width="280" alt="원본 ROI와 확대·축소 ROI"></td>
    <td><img src="figure/offset_image.png" width="280" alt="원본 ROI와 중심 이동 방향"></td>
  </tr>
</table>

- **녹색:** 원본 ROI · **빨간 점선:** scale 변경 · **파란색:** offset 이동
- 변화 설명용 시각화; 실제 비율은 위 설정 사용
- 학습은 방향 선택 후 0이 아닌 축의 offset 크기를 `[0, 0.15]`에서 추출; 전체 2D 영역의 uniform sampling은 아님

## 2. 실험 결과

- **Dataset:** Original / Modify에서 class·filename stem이 일치하는 paired subset
- **Split:** Train `32,661` / Validation `7,002` / Test `6,994`
- **불균형 대응:** 고정 sqrt downsampling + inverse-square-root class weight를 적용한 WCE
- **조건:** 동일 test split, 모델 초기화 seed `0 / 10 / 20`

| 최종 설정 | Accuracy (%) | Macro F1 (%) |
|---|---:|---:|
| Aspect Letterbox + WCE + 27-view + Logit Average | **80.09 ± 0.19** | **81.58 ± 0.17** |

### 계산 비용

| 단계 | Single-ROI | Multi-ROI |
|---|---:|---:|
| Train forward FLOPs / sample | 8.93 GFLOPs | **8.93 GFLOPs** |
| Train time / epoch | 71.35 s | 73.78 s · **1.03×** |
| Inference forward FLOPs / sample | 8.93 GFLOPs | 241.08 GFLOPs |
| Inference time / image | 44.12 ms | 200.04 ms · **4.53×** |

- H100 NVL 측정 · 학습 BF16 / 추론 FP32
- Forward FLOPs: backward·optimizer step·전처리 제외
- 추론 시간: 전처리·전송·forward·fusion 포함; JPEG decoding·모델 로딩 제외
- 기존 실험 기록; 리팩토링 후 GPU 재측정 수치가 아님 · 표준편차 `ddof=0`
- test에서 설정을 탐색한 결과이며 독립 holdout·external validation 결과는 아님

## 3. 실행 방법

```bash
uv sync --locked
uv run multi-roi --help
```

**모델 한 번 로딩 → 여러 이미지에 반복 사용**

```python
from multi_roi.inference import MultiROIPredictor

predictor = MultiROIPredictor.from_checkpoint("runs/model/best_val_macro_f1.pth")
result = predictor.predict("image.jpg", bbox=(40, 30, 140, 110))
print(result["class_name"], result["score"])
```

- checkpoint 옆 `config.json`에서 ROI 설정·class order 자동 로딩
- `device="auto"`: CUDA 사용 가능 시 GPU, 아니면 CPU
- `bbox`: pixel 좌표 `xyxy`; 생략하면 전체 이미지
- `score`: fusion 결과이며 임상 calibration을 거친 진단 확률이 아님
- **CLI:** `train` / `predict` / `evaluate` / `fuse`
- **Cache 재사용:** `evaluate --reuse-cache` · **덮어쓰기:** `--overwrite`로 명시
- 가중치 미배포; 학습된 checkpoint 필요 · [학습·추론 예시](docs/usage.md)

## 4. 저장소 구조

```text
multi_roi/
  views.py         # ROI 생성, padding, 3개 crop method
  model.py         # 모델·checkpoint·device
  data.py          # JSON manifest, ROI Dataset
  training.py      # Single/Multi-ROI 공통 학습
  inference.py     # 재사용 가능한 MultiROIPredictor
  fusion.py        # 3개 decision fusion
  cache.py         # logit cache·입력 일치 검증
  __main__.py      # CLI
figure/            # 알고리즘·crop 시각화
docs/              # 실행 가이드·실험 기록
tests/             # ROI·fusion·cache·학습·추론 검증
```

- `API/`: 기존 서비스·실험 구현 로컬 보존; Git 제외
- 전체 데이터셋·가중치·생성 결과 제외; README용 예시 이미지만 포함
- **테스트:** `uv run python -m unittest discover -s tests -v`
- 연구용 진단 **보조** 프로토타입; 임상 검증·모바일 실행 성능은 별도 검증 필요
