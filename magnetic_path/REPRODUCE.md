# 자기장 경로 학습과 재현

[모델 계획](PLAN.md) · [화면 안정화](SMOOTH.md) · [대조 지도](CONTROLS.md) · [이동 격자 결합](GRID.md) · [결과](README.md)

## 입력과 분리

- IPIN 2018·2019·2020·2022·2025의 기존 훈련 보행 311건으로 건물별 지도와 후보 선택기를 학습했다. 훈련 보행의 실측 지점은 출발 이후 4,032곳이다. 다섯 건물의 개발 보행 63건은 모델을 적합할 때 쓰지 않았다. 추가 IPIN 2017 개발 보행 9건에는 그곳의 훈련 보행 25건으로 만든 지도와 다섯 건물에서 학습한 무선 포함 회귀기를 썼다.
- 자기장 지도는 건물마다 [세션 4분할](../survey_mix/survey.py)을 사용한다. 질의 보행은 해당 지도의 작성에서 통째로 제외했다. 같은 길을 다른 때 측정한 보행은 포함할 수 있다. 지도 품질 차이를 줄이려고 무선 제외 조건에도 같은 자기장 분할을 적용했다. 기존 선행 위치는 [앞단의 원래 동선·세션 분할](../future_risk/HELD.md)을 유지한다. 건물을 하나씩 빼는 검증은 보정기 선택에 사용했다. 전체 앞단을 다시 학습한 독립 건물 시험은 아니다.
- 기존 추적기에 실제로 기록된 GPS·관성·기압·회전 등과 층별 위치 후보를 사용한다. [기존 연구 조건](../history_rank/METHOD.md)은 한국지능정보사회진흥원(NIA)의 인공지능 학습용 데이터 구축 사업으로 구축된 [AI Hub 71420 실내 측위를 위한 융합데이터셋](https://aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&currMenu=11&dataSetSn=71420&topMenu=)의 두 역에서 학습한 신호 적합도도 이용한다. AI Hub 정지 지점을 보행 정답으로 쓰지 않는다. 새 자기장 후보의 지도는 IPIN 훈련 보행에서만 구성한다.

## 거리별 신호와 학습 방법

1. [기존 측정값](../signal_match/features.py)의 반초 단위 자기장 크기·중력축 투영·수평 크기를 사용한다. [훈련용 경로](../sequence_match/samples.py)는 측정 시각이 있는 양 끝에 이동량을 맞추고 같은 층에서 보간 품질 지표가 2m 이하인 구간으로 제한한다. 보간이 실제 2m 정확도를 뜻하지 않는다. 개발 정답은 보간하지 않는다.
2. [거리별 비교](field.py)는 현재에서 1m씩 거슬러 올라간 12m 또는 6m의 신호를 만든다. 층 변경·결측·2m 초과 반초 이동·시각 공백을 넘지 않고, 최대 24초의 관측만 쓴다. 거리 사이의 측정값은 현재까지 관측한 두 값을 선형 보간한다. 양방향 조회는 이미 끝난 훈련 자료에서만 한다. 실시간 입력을 역순으로 처리하지 않는다.
3. 층과 길이별로 위치·진행 방향·자기장 평균과 구간별 차이를 이용해 최대 28개의 이웃을 찾는다. 전체 구간에서 자기장과 보행 모양의 차이를 다시 계산한다. 현재 위치와 48m 이내이고 서로 2.5m 이상 떨어진 후보를 최대 4개로 줄여 0.2m 초과 변동만 사용한다.
4. [회귀 입력](model.py)은 신호 형태, 추정 이동, 격자 지지와 과거 자기장 후보 일관성 등 92개다. 출발 후 실측 표식에서 현재 또는 1·2초 전의 후보와 기존 좌표에 이후 누적 이동량을 더해 효용 차이를 구한다. 효용은 5m 적중 60%, 3m 적중 20%, 거리 점수 20%다. 각 표식의 전체 후보 가중치 합은 동일하다. 이번 시간 뒤의 이동은 학습 표적을 만들 때만 쓴다.
5. [학습](fit.py)은 경사 부스팅 트리 80개, 트리당 최대 잎 10개, 잎당 최소 75행, L2 계수 5, 학습률 0.07, 시드 714253이다. 두 조건 모두 3,958개 같은 층 표식 중 [무선 포함](fit-research.json) 3,194곳, [제외](fit-phone.json) 3,191곳에서 학습용 후보가 나왔다. 후보 행 24,041개와 27,705개는 서로 다른 보행 수가 아니다. 훈련 내 건물 제외 검증에서 5m 적중은 3,718 → 3,752곳과 1,532 → 1,991곳이었다. 두 모델 모두 예상 이득 0.02를 경계로 선택했다.
6. [실시간 순서 재생](evaluate.py)은 2회 연속 기준을 넘고 직전 후보에 관성 이동량을 더한 위치와 3m 이내에서 일치해야 보정한다. 목표와의 차이를 절반씩 줄이고 반초당 최대 0.85m만 보정한다. 채택하지 않을 때는 잔여량의 65%만 유지한다. 최종 화면은 반초당 1.5m를 넘지 않는다. [상대 한도](steady.py)에서는 보정 시작과 해제 시 모두 기존 이동량의 40%와 0.35m 중 작은 값을 상한으로 쓴다.
7. 모든 개발 보행을 중간의 인접한 2개 시점에서 잘라 앞부분의 선택과 화면이 그대로인지 검사했다. 실측 정답은 전 구간의 화면을 만든 뒤 읽는다. [격자 결합](grid.py)에서는 기존 이동 격자 점수를 재현하고 층·시각·시작점·추정 변위가 같음을 확인했다. 두 방식은 입력 일부를 공유하므로 통계적으로 독립된 추정기가 아니다.

## 실행

[연구 환경](../REPRODUCE.md)과 [기존 보행 캐시](../segment_motion/REPRODUCE.md), [훈련용 선행 화면](../future_risk/REPRODUCE.md), [이동 격자 입력](../moving_grid/README.md)이 필요하다. Python 3.12, NumPy 2.5.1, SciPy 1.17.1, scikit-learn 1.8.0에서 실행했다. 저장소 루트에서 아래 명령을 쓴다. 기존 집계와 다르면 덮어쓰지 않는다.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($mode in 'research','phone') {
  python -B -m magnetic_path.fit $mode
  if ($LASTEXITCODE -ne 0) { throw $mode }
}
foreach ($mode in 'research','phone','external') {
  foreach ($step in 'evaluate','steady','controls','grid') {
    if ($mode -eq 'external' -and $step -eq 'grid') { continue }
    python -B -m "magnetic_path.$step" $mode
    if ($LASTEXITCODE -ne 0) { throw "$step $mode" }
  }
}
```

[무선 포함](weights-research.json)과 [제외](weights-phone.json) 가중치는 수치 트리 형태다. 내보낸 모든 훈련 후보의 예측값을 학습기와 대조했다. 원자료, 위치별 자기장 지도와 시각별 추정 좌표는 저장소에 싣지 않았다. 아래 첫 명령은 실측 파일이나 외부 라이브러리 없이 쓸 수 있다.

```powershell
python -B -S -m magnetic_path.verify
python -B -m unittest tests.test_magnetic_path tests.test_magnetic_path_diag tests.test_magnetic_path_field tests.test_magnetic_carry
```
