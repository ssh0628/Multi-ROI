# Multi-ROI Decision Fusion

**사용자 ROI의 위치·크기 변화를 고려한 반려견 피부 병변 분류 연구**

- **문제:** ROI 지정 오차, 크기 조정에 따른 형태 왜곡, 클래스 불균형
- **방법:** Multi-ROI 증강 + Aspect Letterbox + 단일 분류기의 예측 결과 융합
- **결과:** Macro F1 **81.58 ± 0.17%**, 정확도 **80.09 ± 0.19%** · 3개 시드
- **구현:** 명령줄 학습, 반복 호출 가능한 추론 모듈, 로짓 캐시 재사용

[세부 실험 기록](docs/experiments.md) · [실행 가이드](docs/usage.md)

## 1. 제안 방법

![Multi-ROI 처리 흐름](figure/flow_chart.png)

| 단계 | 처리 | 모델 입력 수 / 샘플 |
|---|---|---:|
| 학습 | 크기·위치를 무작위 선택한 ROI 하나로 학습 | **1** |
| 추론 | 고정된 27개 ROI를 같은 분류기로 배치 추론 | **27** |
| 결과 융합 | 로짓 평균 / 확률 평균 / 다수결 계산 | 추가 순전파 없음 |

- **기본 모델:** ConvNeXt V2 Tiny · 사전 학습 가중치 사용
- **관점 구성:** 3개 크기 `{0.8, 1.0, 1.2}` × 9개 위치 이동 방향
- **위치 이동:** 크기 조정된 추출 영역 대비 최대 `0.15`; 추론은 각 축 `{-0.15, 0, +0.15}`
- **입력:** `224 × 224` · **최종 설정:** Aspect Letterbox + WCE + Logit Average

### 영역 추출 방식 비교

<table>
  <tr><th>원본</th><th>ROI Resize</th><th>Aspect Letterbox</th><th>Square Context</th></tr>
  <tr>
    <td><img src="figure/original_image.jpg" width="180" alt="원본 피부 병변 영상"></td>
    <td><img src="figure/roi_crop.jpg" width="180" alt="ROI 직접 크기 조정 예시"></td>
    <td><img src="figure/letterbox_crop.jpg" width="180" alt="종횡비 보존 및 패딩 예시"></td>
    <td><img src="figure/context_crop.jpg" width="180" alt="주변 문맥 포함 영역 추출 예시"></td>
  </tr>
  <tr><td>입력 영상</td><td>직접 크기 조정</td><td>종횡비 보존</td><td>주변 문맥 포함</td></tr>
</table>

### 크기·위치 변화

<table>
  <tr><th>크기 변화</th><th>위치 이동</th></tr>
  <tr>
    <td><img src="figure/extend_image.png" width="280" alt="원본 ROI와 확대·축소 ROI"></td>
    <td><img src="figure/offset_image.png" width="280" alt="원본 ROI와 중심 이동 방향"></td>
  </tr>
</table>

- **녹색:** 원본 ROI · **빨간 점선:** 크기 변경 · **파란색:** 위치 이동
- 변화 설명용 시각화; 실제 비율은 위 설정 사용
- 학습은 방향 선택 후 0이 아닌 축의 이동 크기를 `[0, 0.15]`에서 추출; 전체 2차원 영역의 균등 표본 추출은 아님

## 2. 실험 결과

- **데이터:** Original / Modify에서 클래스·파일명(stem)이 일치하는 공통 부분집합
- **분할:** 학습 `32,661` / 검증 `7,002` / 평가 `6,994`
- **불균형 대응:** 제곱근 기반 고정 다운샘플링 + 클래스 빈도의 제곱근 역수 가중 WCE
- **조건:** 동일 평가 분할, 모델 초기화 시드 `0 / 10 / 20`

| 최종 설정 | 정확도 (%) | Macro F1 (%) |
|---|---:|---:|
| Aspect Letterbox + WCE + 27-view + Logit Average | **80.09 ± 0.19** | **81.58 ± 0.17** |

### 계산 비용

| 단계 | Single-ROI | Multi-ROI |
|---|---:|---:|
| 학습 순전파 FLOPs / 샘플 | 8.93 GFLOPs | **8.93 GFLOPs** |
| 학습 시간 / 에포크 | 71.35 s | 73.78 s · **1.03×** |
| 추론 순전파 FLOPs / 샘플 | 8.93 GFLOPs | 241.08 GFLOPs |
| 추론 시간 / 이미지 | 44.12 ms | 200.04 ms · **4.53×** |

- H100 NVL 측정 · 학습 BF16 / 추론 FP32
- 순전파 FLOPs: 역전파·최적화·전처리 제외
- 추론 시간: 전처리·전송·순전파·결과 융합 포함; JPEG 디코딩·모델 로딩 제외
- 기존 실험 기록; 리팩토링 후 GPU 재측정 수치가 아님 · 표준편차 `ddof=0`
- 평가 데이터에서 설정을 탐색한 결과이며 독립 보류 데이터·외부 일반화 평가가 아님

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

- 체크포인트 옆 `config.json`에서 ROI 설정·클래스 순서 자동 로딩
- `device="auto"`: CUDA 사용 가능 시 GPU, 아니면 CPU
- `bbox`: 픽셀 좌표 `xyxy`; 생략하면 전체 이미지
- `score`: 융합 점수이며 임상적으로 보정된 진단 확률이 아님
- **명령줄 기능:** `train` / `predict` / `evaluate` / `fuse`
- **캐시:** `evaluate --reuse-cache` · **덮어쓰기:** `--overwrite`로 명시
- 가중치 미배포; 학습된 체크포인트 필요 · [학습·추론 예시](docs/usage.md)

## 4. 저장소 구조

```text
multi_roi/
  views.py         # ROI 생성, 패딩, 3개 영역 추출 방식
  model.py         # 모델·체크포인트·실행 장치
  data.py          # JSON 데이터 목록, ROI 데이터셋
  training.py      # Single/Multi-ROI 공통 학습
  inference.py     # 재사용 가능한 MultiROIPredictor
  fusion.py        # 3개 예측 결과 융합 방식
  cache.py         # 로짓 캐시·입력 일치 검증
  __main__.py      # 명령줄 인터페이스
figure/            # 알고리즘·영역 추출 시각화
docs/              # 실행 가이드·실험 기록
tests/             # ROI·융합·캐시·학습·추론 검증
```

- `API/`: 기존 서비스·실험 구현 로컬 보존; Git 제외
- 전체 데이터셋·가중치·생성 결과 제외; README용 예시 이미지만 포함
- **테스트:** `uv run python -m unittest discover -s tests -v`
- 연구용 진단 **보조** 프로토타입; 임상 검증·모바일 실행 성능은 별도 검증 필요
