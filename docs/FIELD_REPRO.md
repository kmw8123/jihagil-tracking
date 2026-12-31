# 해외 실내 실측 242/801을 재현하는 법

이 실험은 출발 지점을 아는 사람이 다른 건물에서 걸을 때, 마지막으로 수신한 정보만으로 수평 위치를 얼마나 정확히 따라가는지 측정한다. **시험 32회에서 출발 후 기준점 801개 중 242개가 전후 3m 이내였다.** 한국 지하철의 층, 통로, 시설을 맞혔는지는 여기에서 측정하지 않았다. 이미 분석한 자료라 회귀 시험으로 사용한다.

## 처음 실행할 때

Python 3.12에서 저장소 루트를 작업 폴더로 사용한다. `runs` 아래 결과 폴더는 덮어쓰지 않으므로 다시 실행할 때 새로운 이름을 준다.

```bash
python -m pip install -r requirements.txt
python -m unittest real.test_benchmark real.test_real
python -m real.benchmark --out runs/field-baseline
python -m real.benchmark --out runs/field-refit --train
```

첫 명령으로 의존성을 설치한 뒤에는 네트워크나 별도 원본 ZIP이 필요 없다. 재학습한 가중치는 `runs/field-refit/model/`에 저장된다. 두 실행 모두 `result.json`을 남긴다. `splits.test.overall.population`에서 `axis_hits`, `horizontal3`, `horizontal5`를 읽는다. `splits.test.sites`에는 건물별 결과가 있다.

| 분할과 설정 | 전후 3m | 수평 3m | 수평 5m |
|---|---:|---:|---:|
| 검증 · 후보 선택만 | 69/191 | 31/191 | 64/191 |
| 검증 · 집단 보폭 적용 | 69/191 | 31/191 | 61/191 |
| 회귀 시험 · 후보 선택만 | 237/801 | 82/801 | 176/801 |
| 회귀 시험 · 집단 보폭 적용 | 242/801 | 86/801 | 171/801 |

전후는 이전 기준점에서 이번 기준점으로 향하는 직선에 현재 위치 오차를 투영한 값이다. 실제 통로가 휘었거나 층을 이동한 경우 이 직선과 보행 방향이 다를 수 있다. 1m 미만인 기준점 간격 14개는 방향을 확정하지 못해 전후 실패에 포함한다. 누락된 추정과 0.5초 이상 지난 출력도 실패다. 전후가 맞은 242개 중 100개는 좌우 오차가 5m를 넘었다. 보폭 보정으로 전후 적중이 5개 늘었지만 수평 5m 적중은 5개 줄었다.

## 팀원이 개선안을 시험할 때

1. `real/rank.py`의 `CFG`나 `real/stride.py`의 보폭 특징처럼 한 가지씩 변경한다. 학습은 4개 건물에서만 하며, 검증 결과와 실행 시간을 먼저 비교한다.
2. 선택한 설정과 커밋, Python·NumPy 버전, 사용한 데이터의 `manifest.json`을 기록한다. `--validation-only`로 개발하면 시험 파일은 열리지 않는다.
3. 설정이 고정되면 저장한 가중치로 회귀 시험을 실행한다. `axis_gains`와 `axis_losses`는 해당 실행 안에서 보폭을 적용하기 전후의 변화다. 서로 다른 실험을 비교할 때는 각 결과 파일의 동일한 항목끼리 비교한다.

```bash
python -m real.benchmark --train --validation-only --out runs/field-experiment
python -m real.benchmark --model runs/field-experiment/model --out runs/field-evaluation
```

`--train`은 [이동 회귀·후보 선택·집단 보폭](../real/fit.py)을 다시 학습한다. CNN-GRU, 보조 활동 분류기, 속력 보정과 위치 신호 필터는 이 명령에서 고정한다. [CNN-GRU](IPIN.md)를 따로 학습한 경우 아래 원본 변환기에 `--encoder 새가중치.npz`를 준다. 보조 활동 분류기와 신호 필터 등의 훈련 전체를 처음부터 수행하는 기능은 여기에 포함하지 않았다. [원천 자료와 사용한 보조 데이터](../benchmarks/field/README.md)도 함께 확인한다.

[관성 궤적 계산](../real/odometry.py)의 `trajectory`를 바꾸면 `--recompute-motion`으로 저장된 초기 궤적을 무시하고 2Hz 특징부터 다시 계산한다. 기존 훈련 특징은 마지막 기준점 시각에 맞춰 잘라 둬서 전체 센서로 먼저 계산한 궤적과 부동소수점 반올림이 달라질 수 있다. 로컬 비교에서 한 기록의 마지막 두 틱은 약 2.22×10⁻¹⁶m 차이였다. 재학습 가중치는 최대 약 5.32×10⁻⁵ 달라졌고 위 표의 적중 수는 같았다. 속력·신호 신뢰도·지연 보정은 기본 실행에서도 [입력으로부터 계산](../real/upstream.py)한다.

## 원자료로 다시 만들 때

[출처 목록](../benchmarks/field/README.md)의 2016·2017·2018·2019·2021·2022·2024·2025년 IPIN Track 3 기탁본에서 `YYYY_IPIN_Competition_Track03.zip` 파일을 준비한다. 아래 `ARCHIVES`는 여덟 ZIP이 있는 로컬 폴더다. 원본과 개인 기록은 Git 밖에 보관한다.

```bash
python -m real.import_ipin ARCHIVES runs/field-rebuilt
python -m real.benchmark --data runs/field-rebuilt --out runs/field-check --train
```

[변환기](../real/import_ipin.py)는 압축 파일의 SHA-256을 먼저 검증한다. 압축을 풀지 않고 지정된 로그의 필요한 열만 읽는다. [보행별 입력 규격](REAL.md)에 맞춘 파일이 필요하면 `python -m real.benchmark --export --out runs/field-export`를 실행한다. 그 후 `python -m real.workflow score runs/field-export/walks`로도 동일한 회귀 시험을 할 수 있다.

| 용도 | 출처 | 보행 | 출발 이후 기준점 |
|---|---|---:|---:|
| 학습 | 2016 UAH 6회, 2018 22회, 2022 89회, 2025 72회 | 189 | 2,636 |
| 검증 | 2019 9회, 2024 4회 | 13 | 191 |
| 시험 | 2017 CAR 3회, UJITI 2회, UJIUB 4회 및 2021 UEX 23회 | 32 | 801 |

- 2016은 R1·2·4의 S3·4를 사용한다. 나머지 훈련 연도는 공식 훈련 폴더를 읽는다. 2017은 검증 로그 9개를 건물별로 분리했다. 2021은 검증 20회, 공식 평가 3회다. 공식 평가도 첫 기준점은 알고 시작하므로 대회 성적과 직접 비교할 수 없다.
- [센서 변환](../real/odometry.py)은 첫 기준점과 ACCE·GYRO·PRES·AHRS를 받는다. 2017년에 AHRS가 없으면 MAGN을 활용한다. 50Hz 관성 신호를 반초씩 처리해 속력, 회전, 상대 방향, 보행 상태 점수와 발디딤 특징을 구한다. 별도 [수신 처리](../real/phone.py)는 GNSS의 보고 오차와 수신 순서, 급격한 이동을 검사한 뒤 반초마다 수용한 마지막 값만 남긴다. 이후 기준점은 인코더가 받지 않는다.
- 시계는 출발 후 경과 초, 위치는 출발점 중심의 동쪽 m + 북쪽 m × 1j다. 학습·검증 기준점은 이미 지난 가장 가까운 틱에 배치하고 같은 틱은 마지막 표식만 남긴다. 기존 훈련 및 2019 검증 창은 마지막 표식까지다. 시험 보행은 원래의 센서 길이와 기준점 시각을 유지한다.
- [가공 데이터](../benchmarks/field/)의 분할별 `*-sensors.npz`는 전체 보행을 이어 붙였다. `n_t`가 2Hz 시점별 배열 길이, `n_rx`가 수신 배열 길이다. `rx`는 수신 틱 인덱스, `rxz`는 상대 좌표, `rxa`는 보고 오차다. `*-labels.npz`에는 길이 `n_time_s`, 시각 `time_s`, 좌표 `xy`만 있다. 상대 위치라도 개인 이동 기록을 이 폴더에 추가하지 않는다.
- [평가 코드](../real/workflow.py)는 모든 시험 경로의 예측을 마친 뒤 기준점 파일을 열어 채점한다. [무결성 검사](../real/benchmark.py)는 파일 해시, 분할, 보행 수 및 기준점 수를 확인한다. 시험 건물의 정답, 목적지, 지도, 무선 식별자를 입력으로 쓰지 않는다.

## 원본 다운로드 자동화

8개년 ZIP 모두를 받을 때는 저장소 밖 경로를 지정해 `python datasets.py ipin --set field --out ../ipin-archives`를 실행한다. [다운로드 코드](../datasets.py)는 이미 같은 버전의 파일이 있으면 해시만 확인한다. 해시가 다른 파일은 덮어쓰지 않는다. 전처리 변경이 없는 경우 동봉한 입력으로 시작할 수 있다.
