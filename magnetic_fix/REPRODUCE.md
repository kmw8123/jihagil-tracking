# 실험을 재현하는 순서

## 집계와 모델 확인

저장소 루트에서 첫 명령은 Python 표준 라이브러리로 동작한다. 가중치 구조와 학습 기준, 보정 전후의 동일 표식 수와 오차 이동표, 센서 조합별 분모, 소스 지문을 검증한다. 나머지 검사는 기존 연구용 Python 환경과 Node.js를 사용한다.

```powershell
python -B -S -m magnetic_fix.verify
python -B -m unittest tests.test_magnetic_fix tests.test_inertial_shift tests.test_same_field tests.test_field_source tests.test_timing_guard tests.test_stride_calibration
```

## 원본을 사용할 수 있는 환경

[선행 실행 순서](../path_align/REPRODUCE.md), [실측 사용 범위](../history_rank/METHOD.md), [훈련 자료와 격자](../matched_prior/README.md)를 먼저 확인한다. IPIN 2018·2019·2020·2022·2025 훈련과 개발 기록을 이미 준비한 연구 환경에서 실행했다. 독립 시험을 읽는 단계는 없다. 파일 지문이 달라지면 중단하므로 재생은 별도 캐시와 작업 사본에서 한다. 위치, 시각별 신호, 정답과 건물별 분류기 캐시는 저장소에 올리지 않는다.

- [관성 이동량과 GPS의 영향](../inertial_shift/), [이전 자기장 분류기](../field_source/), [개발용 분류기와 맞춘 선행 화면](../same_field/), [센서 정렬](../timing_guard/), [달리기 거리 및 방향](../stride_calibration/)의 재현 명령은 각 문서에 있다. 아래 절차에서 훈련용 세션 참조는 `same_field.cache session`의 결과를 사용한다.
- `grids`는 훈련 311건의 실측 동선에서 자기장과 관성 변위로 층별 참조를 구성한다. 참조 보행에서 정답 사이를 보완한 위치는 지도에 쓴다. 학습할 때 평가되는 정답과 최종 채점에는 원래의 실측 표식만 쓴다. 각 건물의 격자 점수 모델을 만들 때 그 건물은 학습에서 빠진다. 개발의 모든 수신 조건에서 공통으로 사용하는 보조 채널은 Wi-Fi·BLE를 비운 별도 이동량·층을 필요로 한다.
- `fit`은 65가지 특징, 트리 85개, 최대 잎 10개인 히스토그램 기반 그래디언트 부스팅 분류기를 학습한다. 실측 표식 하나에서 후보별 학습 가중치 합은 1이다. [분류기](weights.json) · [건물별 평가](fit.json)
- `stream`은 각 건물을 제외해 만든 확률을 그 건물 훈련 보행에 적용한다. 개발에서는 전체 훈련으로 학습한 가중치를 쓴다. `train_gate`는 선행 위치와 자기장 후보의 비교 특징 49개, 트리 65개를 사용한 회귀를 학습한다. 후보가 기존 위치에 비해 어느 정도 유리할지 추정한다. [이전 대리 화면 가중치](gate-archive.json) · [세션 단위 가중치](gate-session.json)
- [보정 근거 비교](compare.py)는 현재까지 수신한 자료만 사용해 앞 절반과 전체 보행의 공통 구간을 대조한 뒤 점수를 계산한다. [센서 상태별 분석](availability.py)은 최종 위치를 바꾸지 않는다. GPS 신규 관측 여부는 현재를 포함한 최근 20개 반초로 구분한다.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m magnetic_fix.grids train
python -B -m magnetic_fix.grids dev
python -B -m magnetic_fix.fit
python -B -m magnetic_fix.evaluate
python -B -m magnetic_fix.stream
python -B -m magnetic_fix.train_gate archive
python -B -m magnetic_fix.train_gate session
python -B -m magnetic_fix.compare
python -B -m magnetic_fix.availability
python -B -S -m magnetic_fix.verify
```

[후보의 신뢰도와 이동 규칙](model.py) · [현재 화면과 비교하는 규칙](gate.py) · [실험 결과](README.md)
