# 재현 절차

Python 3.12.2, NumPy 2.5.1, SciPy 1.17.1, scikit-learn 1.8.0, Pillow 10.3.0으로 실험했다. 손·주머니 모델을 다시 학습할 때에는 TensorFlow 2.21.0도 사용했다. 버전과 수치 라이브러리가 다르면 학습 가중치의 해시가 달라질 수 있다. 개인용 데이터 위치는 저장소 밖을 지정한다.

## 원본 자료 없이 검사

저장소 루트에서 실행한다. 가중치와 시험 고정 파일의 해시, 미래 입력을 바꿔도 이전 예측이 유지되는지, 실측 기준점으로 학습하는 손실의 기울기, 5m 경계와 미확정 처리, 동작·방향 모델의 회귀 검사를 포함한다.

```powershell
python -B -m unittest checks.test_tracking checks.test_guard carry.test_runtime carry_transfer.test_transfer carry_transfer.test_positions heading.test_heading checks.test_gnss
```

## 다층 실내 실험

[데이터 출처와 실험 구조](tracking/README.md)를 먼저 확인한다. 아래 명령은 **별도의 작업 사본**에서 실행한다. 공개 원본을 처음 받을 때 디스크 공간이 필요하다. 학습 결과가 바뀌어도 원래 시험 보고서에 계속 연결하지 않는다. 보관된 시험을 다시 실행하면 재현용이다.

```powershell
$env:JIHAGIL_DATA = 'C:\private\jihagil-research'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
foreach ($year in @('2022','2025')) {
    $env:JIHAGIL_SITE = $year
    python -B -m tracking.source
    python -B -m tracking.train
    python -B -m tracking.validate
    python -B -m tracking.signals
    python -B -m tracking.fusion
    python -B -m tracking.score test
    python -B -m recovery.compare validation
    python -B -m recovery.compare replay
}
```

`JIHAGIL_ARCHIVE`를 쓰는 경우 해당 연도의 정확한 ZIP이어야 한다. 지정하지 않으면 공식 배포본을 개인 캐시에서 찾는다. [기압 미탑재 층 모델](floors/README.md)의 가중치는 저장소에 포함되어 있다. 시험 점수를 열기 전 `tracking.score freeze`로 만들었던 고정 파일이 이미 존재한다. 파일이 달라지면 검사를 중단하므로 원본 사본에서 변경점을 확인한다.

## 별도 건물과 정식 도면

```powershell
$env:JIHAGIL_SITE = '2020'
python -B -m discovery.ipin2020
python -B -m discovery.check
python -B -m geometry.blueprint2020 "$env:JIHAGIL_DATA\2020_IPIN_Competition_Track03.zip" "$env:JIHAGIL_DATA\2020"
python -B -m tracking.train
python -B -m library.elev
python -B -m library.eval signals
python -B -m library.eval validate --blueprint
python -B -m library.eval test
```

도서관은 [학습 자료](discovery/README.md)에서 층별 상대 높이를 강건 회귀로 학습했다. 평균 층고와 학습 층고, 학습 구간과 [공식 도면 바닥](geometry/IPIN2020.md), 기본 추적과 [재탐색](recovery/beam.py)을 검증 경로에서 비교했다. `elev`는 층별 높이 학습, `_plan`은 도면 바닥 후보, `_plus`는 무선 지문 보정을 뜻한다. 시험 전에 `library.eval freeze`로 조합과 파일을 고정했다. 선택 뒤에도 대조군을 함께 측정했다. 시험 점수가 더 높은 대조군으로 주 모델을 바꾸지 않는다.

## 실제 역에 연결하기

[3D 지도 변환](stationmap/README.md), [안드로이드 측정](recorder/README.md), [실측 채점](field_eval/README.md)을 참고한다. 앱 본체와 현장 데이터는 저장소에 없다. 현장 도구는 연구용 초기 설정으로 동작하며 최종 서비스에 배포된 모델이 아니다.
