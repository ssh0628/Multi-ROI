# 사용 가이드

## 설치

```bash
uv sync --locked
uv run multi-roi --help
```

- Python 3.11+
- `multi-roi`와 `python -m multi_roi`는 동일한 명령줄 인터페이스
- `--device auto`: CUDA 우선, 없으면 CPU · GPU 지정 예시: `--device cuda:0`
- 체크포인트는 PyTorch 가중치 딕셔너리; `weights_only=True`와 엄격한 키 일치 검사 사용

## 입력 형식

```json
{
  "classes": ["A1", "A2", "A3", "A4", "A5", "A6", "A7"],
  "samples": [
    {"image": "images/example.jpg", "label": "A1", "bbox": [40, 30, 140, 110]}
  ]
}
```

- 이미지 경로: 데이터 목록 파일 기준 상대 경로 또는 절대 경로
- 라벨: 클래스 이름 또는 클래스 순서에 대응하는 0부터 시작하는 정수
- 경계 상자: 픽셀 좌표 `xyxy`; 생략 시 전체 이미지
- 학습 / 검증 / 평가의 클래스 순서를 동일하게 유지
- 원본 이미지·개체 단위로 분할을 먼저 고정하고 데이터 목록 생성
- 동일 이미지 경로 중복을 검사; 같은 개체·내용 중복은 별도 점검 필요
- 다운샘플링은 데이터 목록 생성 전에 수행; 공개 학습 루프가 부분집합을 다시 생성하지 않음

## 학습

```bash
uv run multi-roi train \
  --train-manifest data/train.json --val-manifest data/val.json \
  --mode multi --crop-method aspect_letterbox --loss wce --seed 0 \
  --batch-size 128 --workers 32 --output runs/letterbox_wce_seed0
```

- Single-ROI 기준선: `--mode single` · CE 비교: `--loss ce`
- 3개 시드 실험: `--seed 0 / 10 / 20`, 시드별 다른 저장 경로 사용
- CPU 간단 실행 검사: `--device cpu --workers 0 --batch-size 2 --epochs 2 --freeze-epochs 1`
- 사전 학습 가중치 다운로드 생략: `--no-pretrained`
- 저장: `config.json`, `train_log.csv`, `best_val_macro_f1.pth`, `last.pth`, `summary.json`
- 체크포인트 선택·조기 종료: 검증 Macro F1만 사용; 평가 데이터 미사용
- 비어 있지 않은 학습 폴더에서는 종료; 자동 덮어쓰기·학습 재개 미지원

## 재사용 가능한 추론

```python
from multi_roi.inference import MultiROIPredictor

predictor = MultiROIPredictor.from_checkpoint(
    "runs/letterbox_wce_seed0/best_val_macro_f1.pth", device="auto", forward_batch=27,
)
result = predictor.predict("image.jpg", bbox=(40, 30, 140, 110))
```

- 모델을 한 번 로드한 뒤 이미지·요청마다 동일 객체 사용
- `predict`: 클래스 이름·인덱스·점수·전체 클래스별 점수·관점 수 반환
- `mode="single"`: 1개 ROI만 생성·추론
- `forward_batch`: 한 번에 처리할 ROI 수; VRAM 부족 시 감소
- 점수: 로짓/확률 평균은 확률 형태, 다수결은 득표 비율
- 점수는 임상적으로 보정된 진단 확률이 아님
- 요청 큐·동시성·업로드 제한은 서비스 계층에서 관리

**추가 순전파 없이 융합 방식 변경:**

```python
logits = predictor.view_logits("image.jpg", bbox=(40, 30, 140, 110))
logit_result = predictor.fuse(logits, "logit_average")
prob_result = predictor.fuse(logits, "probability_average")
vote_result = predictor.fuse(logits, "majority_vote")
```

- `view_logits`: 원시 `[views, classes]` FP32 CPU 텐서 반환
- `fuse`: 로짓 재사용; 이미지 처리·모델 순전파 없음

### 체크포인트 설정

- 새 체크포인트: 같은 폴더의 `config.json`에서 ROI 설정·클래스 순서 자동 복원
- 기존 체크포인트: `img_size`, `roi_crop_method`, `train_scales`, `train_shift_ratio` 지원
- 클래스 메타데이터가 없으면 직접 클래스 순서 지정:

```python
predictor = MultiROIPredictor.from_checkpoint(
    "legacy/best_val_macro_f1.pth", classes=("A1", "A2", "A3", "A4", "A5", "A6", "A7"),
)
```

- 명령줄 옵션: `--classes A1 A2 A3 A4 A5 A6 A7`
- `--num-classes`만 주면 결과 이름은 숫자 문자열; 실제 클래스 순서를 확인해야 함
- 클래스 순서가 체크포인트 메타데이터와 다르면 오류로 종료
- 의도적 ROI 변경: `roi_overrides={"crop_method": "roi_resize"}` 또는 명령줄 영역 추출 옵션

## 명령줄 추론·평가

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
| `predict` | `prediction.json`, 원시 로짓 `view_logits.npz` |
| `evaluate` | 라벨 포함 `view_logits.npz`, `metrics.json`, `config.json` |
| `fuse` | 캐시 로짓에서 재계산한 `metrics.json` |

- 지표: 정확도, Macro F1, 클래스별 정밀도/재현율/F1, 혼동 행렬
- 세 융합 방식은 동일 로짓 사용; 추가 추론 없음
- 기존 저장 결과 보호: 새 폴더 사용 또는 `--overwrite` 명시

## 캐시 재사용

```bash
uv run multi-roi evaluate \
  --manifest data/test.json \
  --checkpoint runs/letterbox_wce_seed0/best_val_macro_f1.pth \
  --output outputs/test_seed0 --reuse-cache

uv run multi-roi fuse \
  --cache outputs/test_seed0/view_logits.npz --output outputs/fusion_seed0
```

- 일치 검사: 체크포인트·데이터 목록 해시, 이미지 경로/크기/수정 시각, ROI·정규화·모드
- 일치하면 이미지 디코딩·모델 로딩·추론 생략; 불일치하면 오류
- 재추론: `--overwrite`; 캐시가 없는 새 폴더에서는 최초 추론 수행
- 이미지 검사는 메타데이터 기반; 내용만 바꾸고 크기·수정 시각을 유지한 경우 `--overwrite` 필요
- `fuse`는 지정된 평가 캐시를 사용; 원본 데이터·체크포인트 불필요
- `predict` 캐시에는 라벨이 없으므로 평가용 `fuse` 입력으로 사용할 수 없음

## ROI 설정·테스트

- 기본 관점 순서: 크기 우선 → 3×3 행 우선; 중심 관점 인덱스 `13`
- 학습: 방향 선택 후 0이 아닌 축의 이동 크기를 `[0, 0.15]`에서 추출
- 추론: 각 축 `{-0.15, 0, +0.15}`의 고정 이동
- 패딩 색: 이미지 경계 `(0, 0, 0)` / letterbox `(124, 116, 104)`
- 잘못된 경계 상자·클래스 순서·캐시 형태는 오류; 손상 이미지를 검은 이미지로 대체하지 않음
- 다수결 동률: 동률 클래스의 평균 확률, 이후 낮은 클래스 인덱스

```bash
uv run python -m unittest discover -s tests -v
```
