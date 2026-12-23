# 수신 조건과 보정 결과 재현

## 원시 센서 없이 확인하기

저장소 루트에서 첫 명령으로 모든 결과의 소스 지문, 표본·오차 분해, 위치 후보 분류, 짝 비교, 층 보존, 102개 회귀 계수를 확인한다. 표준 라이브러리만 사용한다. 두 번째는 연구 환경에서 합성 궤적과 결과 집계를 검사한다.

```powershell
python -B -S -m reception_path.verify
python -B -m unittest tests.test_reception_path
```

## 실측 자료로 다시 실행하기

[이전 재현 환경](../segment_motion/REPRODUCE.md)의 실제 IPIN 측정 자료와 다음 로컬 중간 결과가 필요하다. 데이터, 개별 후보, 좌표, 송신기 식별자와 보행 시각은 공유 저장소에 올리지 않는다.

- [무선 관측 준비](../signal_sequence/prepare.py)의 311개 학습 및 63개 개발 자료, [수신 조건별 화면](../radio_shadow/streams.py), [격자 후보 모델](../route_transfer/train.py)
- [교차 예측 보행](../history_rank/survey.py) 311개와 [최종 화면 대조용 보행](../segment_motion/prepare.py) 63개
- 학습·개발 출발점과 정답 시각의 출처는 [기존 분할](../PROTOCOL.md)을 따른다. 평가용 정답은 예측에 전달하지 않는다. 새 독립 시험 자료가 필요하지 않다.

새 작업 사본에서 실행한다. 프로그램은 기존 결과 파일을 덮어쓰지 않는다. 새 사본의 `reception_path` 아래 `screens.json`, `scores.json`, `misses.json`, `mixture.json`, `effects.json`, `rejoin.json`, `floors.json`은 별도 비교 폴더에 보관하고 시작한다. `reception_path.LOCAL`이 가리키는 외부 `reception-path-01` 폴더도 새 위치에서 시작한다. 전처리한 나머지 폴더는 그대로 둔다. 한 번 만든 교차 예측 및 훈련용 지도는 실험 중 변경하지 않는다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m reception_path.replay
python -B -m reception_path.score
python -B -m reception_path.misses
python -B -m reception_path.fit
python -B -m reception_path.compare
python -B -m reception_path.rejoin
python -B -m reception_path.floors
python -B -S -m reception_path.verify
```

1. 앞단 3개와 후단 3개를 교차한다. 같은 보행에서 모든 시각의 변위와 추정층이 모두 같을 때만 후보를 재사용한다. 건물별 첫 보행에서 미래 무선 신호와 미래 추정치를 잘라 재계산한 15건을 앞부분과 비교한다. 이 검사는 고정한 앞단 이후의 검사다. 이전 연구에서 수집한 센서의 수신 지연까지 검증하지 않는다.
2. 화면을 모두 저장하고 지문을 확인한 뒤 표식과 대조한다. 층이 맞을 때의 후보 위치와 기존 합의 기준을 따로 집계한다. 수신 시점이 없으면 30초 이상 공백으로 분류한다. 정확한 통로 이름이나 표식 사이 반초마다의 정답은 없다.
3. 혼합 모델은 과거 교차 예측 화면에서만 학습한다. 34개 특징에 대해 현재 화면의 점수를 0으로 고정하고 세 후보의 점수는 각각 선형식에서 2를 뺀 값이다. 네 후보의 가중치는 소프트맥스로 정규화한다. 3·5m 적중 경계의 손실과 강한 이상값에서 기울기가 제한된 거리 손실, 계수의 L2 규제를 더한다. 건물을 하나씩 뺀 결과는 시간 평활 전의 표식 시점 예측이다. 개발에서는 보정 속도 제한을 적용한 화면으로 비교한다.
4. [합의 복귀](CONSENSUS.md)는 같은 위치 후보와 과거 이동량만 재사용한다. 각 보정에 대해 개발 보행별 앞 절반을 잘라 재실행한다. 관성 혼합 189개, 합의 복귀 315개를 확인한다. 가중치나 임계값은 결과에 따라 다시 고르지 않는다.

별도의 [수신 입력 대조](../reception_control/REPRODUCE.md)와 [유효 신호 판정](../reception_effect/)은 다른 선행 화면을 사용한다. 모델 사이의 단순 점수 차이는 신호 효과의 크기를 의미하지 않는다.
