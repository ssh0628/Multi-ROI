# 사용 가이드

## 설치

```bash
uv sync --locked
uv run multi-roi --help
```

- Python 3.11+
- `multi-roi`와 `python -m multi_roi`는 동일한 CLI
- `--device auto`: CUDA 우선, 없으면 CPU · GPU 지정 예시: `--device cuda:0`
- checkpoint는 plain PyTorch state dict; `weights_only=True`, strict loading 사용

## 입력 형식

```json
{
  "classes": ["A1", "A2", "A3", "A4", "A5", "A6", "A7"],
  "samples": [
    {"image": "images/example.jpg", "label": "A1", "bbox": [40, 30, 140, 110]}
  ]
}
```

- 이미지 경로: manifest 기준 상대 경로 또는 절대 경로
- `label`: class name 또는 class order에 대응하는 0-based 정수
- `bbox`: pixel 좌표 `xyxy`; 생략 시 전체 이미지
- train / validation / test의 class order를 동일하게 유지
- 원본 이미지·개체 단위로 split을 먼저 고정하고 manifest 생성
- 동일 이미지 경로 중복을 검사; 같은 개체·내용 중복은 별도 점검 필요
- downsampling은 manifest 생성 전에 수행; 공개 학습 루프가 subset을 다시 생성하지 않음

## 학습

```bash
uv run multi-roi train \
  --train-manifest data/train.json --val-manifest data/val.json \
  --mode multi --crop-method aspect_letterbox --loss wce --seed 0 \
  --batch-size 128 --workers 32 --output runs/letterbox_wce_seed0
```

- Single-ROI baseline: `--mode single` · CE 비교: `--loss ce`
- 3-seed 실험: `--seed 0 / 10 / 20`, seed별 다른 output 경로 사용
- CPU smoke test: `--device cpu --workers 0 --batch-size 2 --epochs 2 --freeze-epochs 1`
- 사전 학습 가중치 다운로드 생략: `--no-pretrained`
- 저장: `config.json`, `train_log.csv`, `best_val_macro_f1.pth`, `last.pth`, `summary.json`
- checkpoint 선택·early stopping: validation Macro F1만 사용; test 데이터 미사용
- 비어 있지 않은 학습 폴더에서는 종료; 자동 덮어쓰기·resume 미지원

## 재사용 가능한 추론

```python
from multi_roi.inference import MultiROIPredictor

predictor = MultiROIPredictor.from_checkpoint(
    "runs/letterbox_wce_seed0/best_val_macro_f1.pth", device="auto", forward_batch=27,
)
result = predictor.predict("image.jpg", bbox=(40, 30, 140, 110))
```

- 모델을 한 번 로드한 뒤 이미지·요청마다 동일 객체 사용
- `predict`: class name·index·score·전체 class scores·view 수 반환
- `mode="single"`: 1개 ROI만 생성·추론
- `forward_batch`: 한 번에 처리할 ROI 수; VRAM 부족 시 감소
- score: Logit/Probability Average는 확률 형태, Majority Vote는 득표 비율
- score는 임상 calibration을 거친 진단 확률이 아님
- 요청 큐·동시성·업로드 제한은 서비스 계층에서 관리

**추가 forward 없이 fusion 변경:**

```python
logits = predictor.view_logits("image.jpg", bbox=(40, 30, 140, 110))
logit_result = predictor.fuse(logits, "logit_average")
prob_result = predictor.fuse(logits, "probability_average")
vote_result = predictor.fuse(logits, "majority_vote")
```

- `view_logits`: raw `[views, classes]` FP32 CPU tensor 반환
- `fuse`: logit 재사용; 이미지 처리·모델 forward 없음

### Checkpoint 설정

- 새 checkpoint: 같은 폴더의 `config.json`에서 ROI 설정·class order 자동 복원
- 기존 checkpoint: `img_size`, `roi_crop_method`, `train_scales`, `train_shift_ratio` 지원
- class metadata가 없으면 직접 class order 지정:

```python
predictor = MultiROIPredictor.from_checkpoint(
    "legacy/best_val_macro_f1.pth", classes=("A1", "A2", "A3", "A4", "A5", "A6", "A7"),
)
```

- CLI 옵션: `--classes A1 A2 A3 A4 A5 A6 A7`
- `--num-classes`만 주면 결과 이름은 숫자 문자열; 실제 클래스 순서를 확인해야 함
- class order가 checkpoint metadata와 다르면 오류로 종료
- 의도적 ROI 변경: `roi_overrides={"crop_method": "roi_resize"}` 또는 CLI crop 옵션

## CLI 추론·평가

```bash
uv run multi-roi predict \
  --image image.jpg --bbox 40 30 140 110 \
  --checkpoint runs/letterbox_wce_seed0/best_val_macro_f1.pth \
  --output outputs/prediction

uv run multi-roi evaluate \
  --manifest data/test.json \
  --checkpoint runs/letterbox_wce_seed0/best_val_macro_f1.pth \
  --mode multi --output outputs/test_seed0
```

| 명령 | 저장 결과 |
|---|---|
| `predict` | `prediction.json`, raw logit `view_logits.npz` |
| `evaluate` | label 포함 `view_logits.npz`, `metrics.json`, `config.json` |
| `fuse` | cached logits에서 재계산한 `metrics.json` |

- 지표: Accuracy, Macro F1, class별 Precision/Recall/F1, Confusion Matrix
- 세 fusion은 동일 logits 사용; 추가 추론 없음
- 기존 저장 결과 보호: 새 폴더 사용 또는 `--overwrite` 명시

## Cache 재사용

```bash
uv run multi-roi evaluate \
  --manifest data/test.json \
  --checkpoint runs/letterbox_wce_seed0/best_val_macro_f1.pth \
  --output outputs/test_seed0 --reuse-cache

uv run multi-roi fuse \
  --cache outputs/test_seed0/view_logits.npz --output outputs/fusion_seed0
```

- 일치 검사: checkpoint·manifest hash, 이미지 경로/크기/mtime, ROI·normalization·mode
- 일치하면 이미지 decoding·모델 로딩·추론 생략; 불일치하면 오류
- 재추론: `--overwrite`; cache가 없는 새 폴더에서는 최초 추론 수행
- 이미지 검사는 metadata 기반; 내용만 바꾸고 크기·mtime을 유지한 경우 `--overwrite` 필요
- `fuse`는 지정된 평가 cache를 사용; 원본 데이터·checkpoint 불필요
- `predict` cache에는 label이 없으므로 평가용 `fuse` 입력으로 사용할 수 없음

## ROI 설정·테스트

- 기본 view 순서: scale-major → 3×3 row-major; center view index `13`
- 학습: 방향 선택 후 0이 아닌 축의 offset 크기를 `[0, 0.15]`에서 추출
- 추론: 각 축 `{-0.15, 0, +0.15}`의 고정 offset
- Padding: 이미지 경계 `(0, 0, 0)` / letterbox `(124, 116, 104)`
- 잘못된 bbox·class order·cache shape는 오류; 손상 이미지를 검은 이미지로 대체하지 않음
- Majority Vote 동률: 동률 class의 mean probability, 이후 낮은 class index

```bash
uv run python -m unittest discover -s tests -v
```
