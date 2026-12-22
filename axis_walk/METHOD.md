# 다층 위치 추적의 학습과 재현

## 어떤 정보를 쓰나

- 같은 길을 동시에 기록한 두 휴대폰을 묶었다. 1·2·4번 경로의 6개 기록, 314개 표식을 개발에 썼다. 3·5번 경로의 4개 기록, 210개 표식은 이미 살펴본 회귀 시험이다. 새 모델의 개발용 예측은 두 기기를 함께 제외한 경로별 교차 검증으로 만들었다. 선행 실험의 선택과 분석까지 독립된 분할은 아니다.
- [기존 위치 추정](prepare.py)은 이전의 medium 조건을 고정해 재현한다. 위치, 기압 기반 층, GPS와 Wi-Fi, [자기장 후보](../vector_match/), 회전과 걸음 속도를 반초마다 읽는다. 현재 층은 기존 모델이 추론한다. 정답 층을 입력하지 않고 새 필터가 층 값을 변경하지도 않는다.
- [방향 보정](BEARING.md)은 기울기를 고려하고 센서의 자성 편향을 줄인 뒤 훈련 경로에서 공통 각도를 학습한다. 자이로와 보정한 방향, 예측 이동거리를 결합한다. 주머니에 넣을 때는 휴대폰과 신체의 각도 차이가 크게 달라질 수 있어 [별도 실측](../axis_carry/)에서 비교했다.
- [도면 학습](terrain.py)은 층별 평면도에서 벽과의 거리, 주변 선 밀도와 통로 모양 등 21개 특징을 0.5m 간격으로 계산한다. 절대 위치나 층 번호는 학습 특징에서 제외했다. 훈련 궤적에서 보간한 4,647개 위치와 여기서 임의로 3~18m 옮긴 같은 수의 비교 지점으로 부스팅 분류기를 학습했다. 비교 지점도 사람이 걸을 수 있는 곳일 수 있어 결과를 확률 가중치로만 반영한다. 위치 적중률은 실제 표식에서 따로 구했다.

## 실시간 계산

[위치 필터](particles.py)는 1,024개의 후보를 유지한다. 각 후보마다 수평 위치, 진행각, 잔여 회전 오차, 보폭 배율을 계산한다. 방향, 도면의 축과 통로, 이전 추정, GPS, 자기장과 새로 수신한 Wi-Fi로 상대 가중치를 갱신한다. 일부 후보에 무게가 몰리면 가중치에 비례해 다시 뽑는다. 두 복도 중간에 위치를 찍지 않도록 밀도가 높은 세 구역을 따로 유지한다.

층 변경 시에는 도면에 표시한 층간 연결부 근처에 후보를 추가한다. 최근 20초에 보고 오차 30m 미만인 GPS가 있으면 중앙값 부근에 가중치를 준다. 없으면 최근 약 24초의 기압 극값 시점에 추정했던 위치를 기준으로 삼는다. 기압 변화 중에는 평면 이동량을 줄인다. 계단과 엘리베이터의 종류별 정답을 입력하지 않는다.

[화면 처리](combine.py)는 최대 표시 이동을 반초에 1.5m로 제한하고 갑작스러운 반전을 억제한다. 기존 위치 유지, 가장 유력한 후보 선택, 두 가지 혼합 비율과 [학습한 혼합 비율](preference.py)을 비교했다. 학습 예제 942개는 314곳을 세 조건에서 반복한 것이다. [선택 규칙](decision.py)은 세 기본 수신 조건 모두에서 5m 적중 수를 유지하고 90백분위 오차가 기존의 1.1배에 1m를 더한 값 이하인 방법 중 5m 적중 합, 3m 적중 합, 급반전 감소 순으로 비교한다. 개발에서 가장 유력한 후보를 따르는 cloud가 선택됐다. 개발의 5m 적중 수는 전부 수신 128 → 149곳, 30초 간격 104 → 131곳, 차단 74 → 94곳이었다.

## 실행 순서

공유된 코드와 집계만으로 결과를 검산할 수 있다.

```powershell
python -B -S -m axis_walk.verify
python -B -m unittest tests.test_axis_walk tests.test_axis_bearing tests.test_axis_carry
```

전체 재현에는 [기존 실험 입력](../vector_match/METHOD.md)과 로컬 센서 및 지도 캐시가 필요하다. 출력을 보존한 뒤 새 작업 사본에서 실행한다. old는 방향 보정을 이전 방식으로, flat은 도면 분류기 가중치만 끈 비교다. flat에도 도면 축과 층간 연결부는 남는다.

```powershell
python -B -m axis_walk.prepare development
python -B -m axis_walk.prepare regression
python -B -m axis_walk.bearing
python -B -m axis_walk.terrain
foreach ($kind in 'angle','old','flat') { python -B -m axis_walk.compute development $kind }
python -B -m axis_walk.preference
python -B -m axis_walk.evaluate development
python -B -m axis_walk.decision
foreach ($kind in 'angle','old','flat') { python -B -m axis_walk.compute regression $kind }
python -B -m axis_walk.evaluate regression
python -B -m axis_walk.audit
python -B -S -m axis_walk.verify
```

[순차 처리](live.py)와 [실행 시간 대조](audit.py)는 기존 센서 전처리와 직전 모델의 시점별 출력을 먼저 준비한다. 따라서 실행 시간은 추가 계산의 PC 측정치다.
