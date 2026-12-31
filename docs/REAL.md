# 해외 실측용 위치 후보 선택과 보폭 보정

해외 건물에서 이전 추적기가 만든 **수평 궤적과 센서 특징**을 받아 0.5초마다 현재 위치를 고른다. 가속도에서 찾은 걸음과 학습한 보폭으로 진행 거리도 고친다. 실측 801지점에서 전후 3m 적중 수가 가장 많았던 두 구성 중 추가 사용자 적응이 필요 없는 집단 보폭 모델을 선택했다.

| 해외 실내 보행 32회 · 801지점 | 전후 3m | 수평 3m | 수평 5m |
|---|---:|---:|---:|
| 위치 후보 선택만 사용 | 237 (29.59%) | 82 | 176 |
| 집단 보폭 보정 추가 | 242 (30.21%) | 86 | 171 |

전후 적중은 9곳이 개선되고 4곳이 나빠져 5곳 늘었다. 수평 5m 적중은 5곳 줄었다. 전후를 맞힌 242곳 중 100곳에서 좌우 오차가 5m를 넘었다. 목적지나 지하철 지도, 층, 실제 통로는 이 평가에 들어가지 않았다. 기존 연구에서 여러 번 확인한 보행이므로 회귀 점검용으로 사용한다.

## 실행하기

저장소 루트에서 다음 명령을 실행한다. [공개 실측 자료](../benchmarks/field/README.md)를 가공한 학습·검증·시험 파일이 들어 있어, 추론과 후보 선택·보폭 재학습에는 추가 다운로드가 필요 없다. [원본 IPIN ZIP에서 다시 만드는 절차와 결과 비교](FIELD_REPRO.md)도 제공한다. 출력 폴더는 새 경로를 지정한다.

```bash
python -m pip install -r requirements.txt
python -m real.benchmark --out runs/field
python -m real.benchmark --out runs/field-refit --train
```

각 폴더의 `result.json`에서 `splits.test.overall.population.axis_hits`를 읽는다. 기존 모델과 재학습 모델은 모두 242/801을 기록했다. 새 가설을 비교할 때는 `--validation-only`를 붙인다.

### 입력 형식을 가상 기록으로 먼저 익히려면

선택적으로 가상의 다섯 건물을 만들고, 기존 가중치로 한 번 추론한 뒤 세 건물에서 재학습한다. 이어 별도 건물에서 검증하고 마지막 건물에서 채점한다.

```bash
python -m real.demo real_demo
python -m real.workflow predict real_demo/test/fake4/walk.npz real_demo/example.npz
python -m real.workflow train real_demo real_demo/model
python -m real.workflow score real_demo --model real_demo/model
python -m real.workflow score real_demo
```

마지막 두 명령은 각각 재학습 가중치와 기존 가중치를 사용한다. 데모 결과는 설치와 입출력 확인에만 쓴다. [데모 생성기](../real/demo.py)에서 파일을 만드는 전체 예시를 확인할 수 있다.

개인 실측 데이터는 동기화 폴더와 Git 저장소 밖에 둔다. 아래에서 `DATA_ROOT`와 `MODEL_OUT`은 별도 로컬 경로로 바꾼다. 학습하면 검증 결과를 바로 출력한다. 검증 결과로 설정을 결정한 뒤 시험 분할을 연다. 같은 시험을 반복해 설정을 고른 자료는 개발용으로 분류한다.

```bash
python -m real.workflow train DATA_ROOT MODEL_OUT
python -m real.workflow score DATA_ROOT --model MODEL_OUT
python -m real.workflow predict INPUT.npz OUT.npz --model MODEL_OUT
```

## 학습용 데이터 만들기

[원본 변환기](../real/import_ipin.py)는 IPIN 형식만 읽는다. [센서 전처리](../real/odometry.py), [상대 위치 수용](../real/phone.py), [속력·지연·위치 보정](../real/upstream.py)이 아래의 특징을 생성한다. 개인 휴대폰 ZIP은 별도 형식이므로 그대로 이 변환기에 넣지 않는다. 2 Hz 거리만 있는 경우 절대 방향이나 위치를 만들어 넣지 않는다.

1. 건물을 먼저 나눈다. 같은 건물의 모든 단말기, 보행자, 역방향 보행, 재처리본은 같은 분할에 둔다. 건물에 고정된 익명 ID를 사용한다. 파일 이름은 개인이나 촬영 일자와 무관한 일련번호로 둔다.
2. 시작 시각을 0초, 수평 시작 위치를 원점으로 정한다. 미터 단위 동쪽 위치를 실수부, 북쪽을 허수부로 놓아 `east_m + 1j * north_m`로 표현한다. 시각별로 그때까지 수신한 관측만 사용한다. 표식 시각, 정답 위치, AR 궤적으로 입력을 고치면 안 된다.
3. 한 보행의 입력은 `train/A/001.npz`, 기준점은 `train/A/001.labels.npz`처럼 별도 파일로 쓴다. 같은 방식으로 `val/B`와 `test/C`를 만든다. 모든 파일은 NumPy 숫자 배열로 저장한다. 학습에는 유효한 자료가 있는 건물이 최소 세 곳, 검증·시험에는 각각 한 곳 이상 필요하다. 한 건물을 빼고 다른 두 곳 이상에서 이동 회귀 계수를 학습하기 때문이다.
4. 실측 기준점이 있는 기록만 학습·채점에 쓴다. 파일 전체의 누적 경로 오차를 확인하려면 출발 이후 위치가 독립적으로 측량된 기록이 필요하다. 입력만 있으면 `predict`로 바로 추론할 수 있다.

### 입력 NPZ의 필드

`N`은 첫 원점을 포함한 반초 시점 수, `M`은 수용한 위치 신호 수다. 모든 수치는 유한해야 한다. 위치 신호가 없는 경우에도 길이가 0인 배열을 넣는다.

| 필드 | 형태 | 값 |
|---|---|---|
| `t` | N | 0, 0.5, 1, … 초 |
| `start_s`, `accel` | 스칼라, K×4 | 가속도 시간축의 시작 시각과 시간순 [시각 초, ax, ay, az]. 중력 포함 m/s². 별도 전달 시각이 있다면 관측을 실제로 쓸 수 있는 시각에 놓는다. |
| `peaks` | N×3 | `start_s`, `accel` 대신 쓸 수 있는 반초별 발디딤 후보 수, 필터 신호 RMS, 유효 표본 비율. 둘 중 한 형태만 넣는다. |
| `p`, `raw` | 각각 복소수 N | 관성 누적 위치. `raw`는 초기 추정, `p`는 이동량 보정 후 위치다. |
| `stage6`, `stage7`, `forward`, `margin` | 각각 복소수 N | 원 관성과 수신 위치의 결합, 보정한 관성과 수신 위치의 결합, 진행 방향 보정 후보, 보수적 보정 후보 |
| `index`, `z`, `acc` | 각각 M | 1 이상 N 미만의 증가하는 수신 시점 인덱스, 복소수 수평 위치, 보고 오차 m. 여기서 `acc`는 위치 정확도다. |
| `local`, `phase`, `spin` | 각각 N | 반초 중앙 자이로 누적각 rad, 절대 방향과 자이로의 상대 위상 복소수, 반초 회전량 rad |
| `mlp`, `cnn`, `yaw` | 각각 N | 두 관성 모델의 수평 속력 m/s, CNN-GRU 방향 보정각 rad |
| `ok`, `gyro` | 각각 bool N | 해당 시점에 유효한 관성 이동 추정이 있는지, 자이로를 쓰는지 |
| `context` | N×4 | 걷기, 계단 오름, 계단 내림, 정지 순서의 활동 분류 점수 |
| `baro`, `delay` | 각각 N | 기압을 환산한 최근 3초 상대 높이 변화 m, 이전 추정기의 수신 신뢰도 특징 |

원 연구 저장소를 가진 경우 `stage9_risk/overnight/field2/source.py`의 `from_motion`이 이 특징을 만든다. [입력 필드 목록](../real/model.py)의 `TICK + FIX`만 남기고 `stage10_path/field/source.py`가 읽은 원시 가속도와 시작 시각을 더한다. 각 기록의 입력과 정답은 아래처럼 따로 저장할 수 있다.

```python
from pathlib import Path
import numpy as np
from real.model import TICK, FIX

def save_walk(folder, name, features, accel, start_s, time_s, xy):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name}.npz").open("xb") as f:
        np.savez_compressed(f, **{k: features[k] for k in TICK + FIX},
                            accel=accel, start_s=start_s)
    with (folder / f"{name}.labels.npz").open("xb") as f:
        np.savez_compressed(f, time_s=time_s, xy=xy)
```

정답 파일의 `time_s`와 `xy`는 길이가 같은 1차원 배열이다. 출발점을 빼고 실제 표식 통과 시각을 오름차순 초로, 수평 위치를 복소수 미터로 쓴다. 위치가 측량된 시점만 사용한다. 훈련 표식은 서로 다른 관성 시점에 대응해야 한다. 추론 출력은 `time_s`, `base`, `population` 세 배열이다. 마지막 둘이 각각 보폭 보정 전후의 수평 위치다.

## 모델과 학습

- [후보 생성](../real/kinematic.py)에서 관성 방향, 위치 신호, 속력, 지연을 달리한 궤적 57개를 구성한다. [이동 보정](../real/motion.py)이 학습한 이동 회귀 후보 15개와 반복되는 4·8방향 후보 12개를 더한다.
- [후보 순위 모델](../real/rank.py)은 후보별 특징 104개를 정규화한 뒤 56개와 28개의 은닉 유닛에 SiLU를 적용한다. 출력 9개는 3m·5m 적중, 개선과 악화, 거리 변화, 후보 사이 순위 등을 추정한다. 학습은 시드 6092, 20회 반복, 배치 48, 드롭아웃 0.12다. [선택기](../real/model.py)는 개선 기대와 오보정 위험을 비교해 한 후보를 고른다.
- [보폭 모델](../real/stride.py)은 50Hz 가속도 크기에 0.75~3.7Hz 대역 통과 필터를 적용해 발디딤 후보를 찾는다. 기준점 사이의 직선 이동량을 이용해 6개 계수를 학습한다. 직진성이 높고 3~75초 동안 걸음 후보가 5개 이상인 구간을 쓴다. 학습 건물별 최소 10개 유효 구간이 필요하다. 보폭과 관성 거리 차이를 이동 방향으로 누적해 18초의 감쇠 시간과 0.35의 보정 강도를 적용한다. 표시 위치 변화는 반초에 1.5m까지 허용한다.
- [재학습](../real/fit.py)은 건물 하나씩을 빼고 이동 회귀 계수를 계산한 뒤 제외했던 건물의 순위 학습 특징을 만든다. 최종 이동 회귀와 집단 보폭은 전체 훈련 건물에서 학습한다. 이전 단계의 특징 추정기와 보정 강도는 고정한다. 기본 계수는 [집단 보폭](../real/population.json)과 [후보 선택 가중치](../real/axis_rank.npz)에 있다.

## 결과를 읽는 법

[채점](../real/metrics.py)은 각 기준점 시각에 수신이 끝난 가장 최근 출력을 쓴다. 0.5초 이상 오래된 출력과 누락은 실패다. 이전 기준점에서 현재 기준점으로 향하는 직선에 누적 위치 오차를 투영한 값이 전후 오차다. 두 기준점 간격이 1m 미만인 14점은 방향 미확정으로 실패 처리했다. 꺾인 길에서 이 방향은 통로 방향과 다를 수 있다. `axis_hits`는 이 투영 오차가 3m 이내인 수, `horizontal3`와 `horizontal5`는 수평 거리 기준 적중 수다.

기존 연구는 IPIN 2016·2018·2022·2025년 4개 건물 189회, 출발 후 기준점 2,636개로 학습했다. 보폭에는 그중 1,807구간을 썼다. 검증은 IPIN 2019·2024년 2개 건물 13회 191점, 회귀 시험은 CAR·UJITI·UJIUB·UEX 4개 건물 32회 801점이다. 기존 보행의 특징과 가속도로 배포 코드를 다시 학습했을 때 모든 가중치 배열과 보폭 계수가 저장본과 일치했다. 32회 재생에서도 기존 후보 선택기 좌표와 0.0000001m 허용 범위 내에서 일치했다. 이 결과는 같은 연구 자료로 구현을 검증한 수치다.
