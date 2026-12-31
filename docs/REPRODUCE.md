# 지하길 기준 성능 재현

[첫 설치](../README.md) 후 저장소 루트에서 실행한다. Python 3.12 x64, 고정한 NumPy·SciPy·scikit-learn 버전, Windows의 Visual Studio 2022 C++ 데스크톱 도구로 검사했다. 전체 3D 추론에만 C++17이 필요하다. TensorFlow는 관성 신경망의 재학습에만 쓴다. 출력 폴더가 이미 있으면 새 이름을 준다. 아래 명령들은 서버, API 키, 개인 휴대폰 파일, 별도 앱 저장소를 요구하지 않는다.

## 1. 가중치를 고정하고 다시 추론하기

~~~sh
python datasets.py verify
python check.py --native
python evaluate.py --jobs 3 --out runs/reproduced
~~~

첫 줄은 [해시 목록](../benchmarks/SHA256SUMS)에 등록된 입력, 모델, 설정을 확인한다. 둘째 줄은 단위 시험, 데이터 변환, 소규모 합성 학습과 원본 추적기 회귀 시험을 실행한다. 셋째 줄은 다음 세 결과를 독립적으로 계산한다. 병렬 평가 중 메모리가 부족하면 `--jobs 1`로 바꾼다. 그래프가 큰 역에서는 한동안 출력이 없다. `runs/reproduced/result.json`이 생성되었는지 확인한다.

| 결과에서 찾을 값 | 기준값 | 의미 |
|---|---:|---|
| stations.total.current / n | 294,797 / 711,300 | 세 역 모의 보행에서 층·구역·통로 및 전후 3m |
| field.population.axis_hits / n | 242 / 801 | IPIN 실측의 기준점 사이 방향에서 전후 3m |
| pilot.metrics.ridge_1.0_1.0.hits / n | 96 / 105 | 국내 휴대폰 기록의 겹치는 10초 창에서 거리 차이 3m |

- **지도**는 각 역의 그래프를 생성하고 289개 경로마다 네 번, 시계·관성·수신 위치·기압·출발 층·걸음 수를 복원한다. 이전 추적기와 두 모듈을 결합한 추적기를 모두 실행한다. 각 시점의 정점 번호를 보존한 출력과 비교한다. 점수만 같아도 정점 하나가 다르면 오류가 난다. 모의 센서에 정답 위치를 그대로 넣지 않는다. 각 궤적의 실제 시설과 목적지는 추정기 입력에서 제외한다.
- **해외**는 사전에 계산한 관성 이동과 실측 특징을 바탕으로 보정·후보 선택·집단 보폭 부분을 다시 실행한다. 가공한 센서에서 관성 이동까지 다시 계산하려면 [해외 실측 재현](FIELD_REPRO.md)의 `--recompute-motion`을 사용한다.
- **국내**는 경로 정보가 빠진 통계로 거리 보정 계수를 다시 구한다. 이 실험의 정답은 휴대폰 AR 상대 궤적을 이용한 약한 기준이다. 원본 6건에서 추출한 부분을 [국내 실험](PILOT.md)에 설명했다.

### 컴파일러 없이 하나씩 확인하기

~~~sh
python evaluate.py --suite stations --mode rescore --out runs/scored
python evaluate.py --suite field --out runs/field
python evaluate.py --suite pilot --out runs/pilot
python -m viewer --open
~~~

`rescore`는 저장된 추정 위치와 정답으로 채점만 재현한다. 변경한 추정기의 효과를 확인할 때는 [팀 실험 절차](TEAM.md)의 `candidate`로 전환한다. 뷰어에서 정답과 모델을 겹치거나 나란히 놓고 오차가 커진 시점으로 이동할 수 있다.

## 2. 기준 모델의 주요 학습 단계를 다시 실행하기

~~~sh
python train.py --jobs 3 --out runs/fit
python evaluate.py --jobs 3 --trained runs/fit --out runs/refitted
python compare.py runs/reproduced runs/refitted --out runs/paired
~~~

학습 시 평가 점수로 설정을 고르지 않는다. `runs/fit/stations/result.json`에서 각 역의 gait_max_diff와 tree_max_diff가 0이면 배포 배열과 같다. `field/model`은 재학습한 이동 회귀·순위·집단 보폭 모델이다. `pilot/fit.json`은 검증 자료로 결정한 거리 보정 계수다. 평가 명령은 이 경로의 파일들을 읽는다. `compare.py`는 두 번의 지도 평가에서 같은 입력의 일치·개선·악화를 시점별로 비교한다.

- 지도 실험에서 학습하는 부분은 리듬 기반 거리와 수신 채택 모델이다. 과거 단계에서 선택한 보정 강도, 감쇠 시간, 초기 후보 추적기의 파라미터는 버전을 고정했다. [엔진 계산 순서](ENGINE.md)와 [학습 규격](MAP.md)을 참고한다.
- 해외 실측의 활동 분류기·신호 필터 등은 저장된 가중치로 실행한다. 모든 선행 보조 모델의 과거 학습과 하이퍼파라미터 탐색을 되풀이하지 않는다.
- 재현과 새 모델 개발을 분리한다. 신경망 구조나 채점 조건이 바뀐 실험은 위 기준값을 덮어쓰지 않고 별도 폴더에 쓴다.

## 3. CNN-GRU 자체를 다시 학습하기

~~~sh
python -m pip install -r requirements-train.txt
python train.py --suite imu --out runs/imu
~~~

[학습 입력](../benchmarks/imu)은 IPIN 2018·2022·2025 원본 183건에서 만든 1,790구간이다. 연도별로 압축한 입력과 정규화 통계에서 96,082행을 다시 조립한다. 구간의 중복이 있어 독립 보행 수로 세지 않는다. 15회차까지 학습하고 배포 배열과의 최대 차이를 `runs/imu/result.json`에 남긴다. Windows 기준 재현 시 0이었다. 다른 CPU나 라이브러리에서는 부동소수점 계산 순서가 달라질 수 있다.

[원본 IPIN 설명](IPIN.md)에 있는 실제 ZIP에서 변환을 반복할 때만 다음 명령으로 대체한다.

~~~sh
python datasets.py ipin --set imu --out ../ipin-archives
python train.py --suite imu --archives ../ipin-archives --out runs/imu-from-source
~~~

관성 모델을 바꿔도 이미 생성한 과거 지도 오차 비율이나 휴대폰 집계값은 그대로다. 새 가중치를 원시 센서에 적용할 때는 [해외 재변환](FIELD_REPRO.md)과 [자체 수집 재생](PILOT.md)의 가중치 옵션으로 새 입력을 생성한다.

## 4. 결과를 해석하는 기준

지하길의 목표는 처음 방문하는 각 역에서 같은 층·통로에 있으면서 전후 오차가 3m 이내인 시점이 95% 이상인 것이다. 수평 3m·5m, 층 오류, 이동 시설 판단, 이탈과 복구를 따로 본다. 여기서 사용한 3개 실험의 분모와 정답은 다르다. 합쳐서 한 개의 정확도를 만들 수 없다. 공개된 시험 자료는 여러 차례 확인했으므로 개선을 검토하는 회귀 자료다. 새로운 역의 일반화 성능은 모델과 기준을 고정한 뒤 건물이 분리된 새 실측으로 확인한다.
