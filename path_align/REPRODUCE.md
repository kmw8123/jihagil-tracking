# 통로별 후보의 생성과 학습 재현

[실험 기준](PLAN.md) · [보정 세부 기준](COMPARISON.md) · [현재·과거 후보 구분](../candidate_life/) · [현장 수집 검사](../field_integrity/) · [결과](README.md)

## 원본 없이 확인

저장소 루트에서 실행한다. 첫 명령은 파이썬 표준 라이브러리로 소스 지문, 임곗값 선택, 학습 분할, 나무 구조, 입력과 정답 수, 비교별 손익과 오차 구성을 확인한다. 두 번째 명령과 세 번째 명령은 연구용 파이썬 환경이 필요하다.

```powershell
python -B -S -m path_align.verify
python -B -m unittest tests.test_path_align tests.test_candidate_life tests.test_field_integrity
python -B -m field_integrity.reproduce
```

## 측정 자료에서 재생

[앞 단계 준비](../radio_gate/REPRODUCE.md)와 [입력 자료 설명](../history_rank/METHOD.md)을 따른다. 다섯 건물의 원래 훈련 및 개발 자료, 훈련 질의별 화면, 수신 조건별 선행 화면이 필요하다. IPIN 2017과 독립 시험은 필요하지 않다. 이 실험은 기존 모델의 개발 기록을 다시 사용한다. 결과 파일을 처음 만드는 작업 사본과 비공개 캐시에서 아래를 실행한다. 기존 집계나 캐시가 있는 경우 다른 결과를 덮어쓰지 않으므로 기존 실행을 확인하려면 위의 검증 명령을 사용한다. 상태 배열은 저장소 밖에 두고 공유하지 않는다.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
function Invoke-AlignmentStage([string]$Module,[string[]]$Options) {
    python -B -u -W error::RuntimeWarning -m $Module @Options
    if ($LASTEXITCODE -ne 0) { throw "Failed $Module $Options" }
}
Invoke-AlignmentStage 'candidate_life.audit'
foreach ($mode in 'phone','research') {
    Invoke-AlignmentStage 'path_align.cache' @('train',$mode)
}
Invoke-AlignmentStage 'path_align.fit'
foreach ($mode in 'research','none','sparse','full') {
    Invoke-AlignmentStage 'path_align.cache' @('dev',$mode)
    Invoke-AlignmentStage 'path_align.evaluate' @($mode)
}
Invoke-AlignmentStage 'path_align.decision' @('research')
Invoke-AlignmentStage 'path_align.decision' @('none')
Invoke-AlignmentStage 'path_align.coverage'
foreach ($mode in 'research','none','sparse','full') {
    Invoke-AlignmentStage 'path_align.release' @($mode)
}
Invoke-AlignmentStage 'path_align.verify'
```

## 구현

1. [지도 생성과 정합](aligned.py)은 훈련 표식 사이의 관성 궤적을 양 끝점에 맞춰 보간한 뒤 기존 오차 지표 2m 이내이고 층이 일치하는 구간을 쓴다. 두 반초 위치가 2m보다 멀거나 시간·층·자기장이 끊기면 구간을 분리한다. 최소 길이 4m 이상인 구간을 0.65m 간격으로 다시 뽑고 역방향도 만든다. 미관측 중간점과 역방향은 실측 정답 수에 포함하지 않는다. 이 간격은 지도 탐색을 위한 수치이며 위치 정확도를 뜻하지 않는다.
2. 최근 2.5초 관성 이동 방향, 현재 위치와 자기장으로 같은 층에서 새 후보를 최대 18개 찾는다. 직전 후보는 지도에서 관측한 같은 구간 안에서만 전진한다. 반초 이동 거리에 이전에 남은 거리 편차를 더하고 가장 가까운 간격 수와 양옆 한 칸을 비교한다. 편차가 0.85m 이상인 이동은 제외한다. 한 지점에 여러 방식으로 도착한 후보 중 가장 낮은 비용을 남기고, 물리적으로 같은 곳을 지나도 서로 다른 측정 경로는 구분한다. 현재 표시에서 26m 안쪽의 후보 중 최대 24개를 다음 시점에 넘긴다. 층 변경, 시간 공백, 변위 이상, 자기장 누락, 위치 누락 때는 이력이 초기화된다.
3. [캐시](cache.py)는 훈련 보행을 건물 안에서 네 묶음으로 나누어 본인 보행을 뺀 지도로 재생한다. 같은 길을 다른 때 걸은 기록은 포함될 수 있다. 앞단의 묶음별 저장 순서를 원본 보행 번호에 대응시킨다. 매번 시각·입력 이동량·실측 표식·실측 위치가 같은지 검증한다. 각 훈련 묶음의 첫 보행과 개발 보행 전체에서 전반부만 다시 계산해 같은 후보와 특징이 나오는지 검사한다.
4. [효용 차이 모델](model.py)은 기존 위치와 관성 이동량의 불일치, 자기장 유사도와 누적 거리, 수신 이력, 주변 후보와의 일치도를 포함한 입력 92개를 쓴다. 최대 8개 신호 격자는 1초마다 갱신하고 사이 반초는 관성으로 옮긴다. 표시층과 다른 층의 격자는 사용할 수 없다. 후보가 부족할 때 한 시점이 지나치게 적게 반영되지 않도록 표식과 시차별 가중치를 후보 수로 나눈다. 0·1·2·4초 가중치는 각각 1·0.7·0.45·0.2다.
5. [학습](fit.py)은 90개 회귀 나무에 최대 12개 잎을 사용한다. 각 건물의 훈련 보행을 모두 뺀 회귀기로 얻은 결과로 경계값을 고른다. 앞단 센서 모델을 모두 다시 훈련한 미지 건물 시험은 아니다. 이전에 선택한 경계값을 개발 결과로 다시 선택하지 않는다. 같은 표식에 여러 후보와 시차, 두 수신 조건이 있어 예제 수가 보행 수보다 많다.
6. [재생 및 채점](evaluate.py)은 모든 화면을 정답 없이 생성하고 전반부의 재현 여부를 확인한다. 두 연속 시점의 이득이 경계값을 넘고 위치 후보 간 변화와 관성 이동량의 차이가 3m 이내일 때 보정을 시작한다. 반초마다 추가 보정량은 0.35m와 기존 표시 이동량의 42% 중 작은 값 이하로 바뀐다. 표시 이동량 상한은 초당 3m다. 시각이 맞는 최신 표시만 평가하며 미확정은 실패다. 동일 동선의 왕복을 25개 묶음으로 구분해 4,000회 재표집한다.
7. [측정 시각 검사](coverage.py)는 개발 원본의 가속도계와 자이로 시각만 불러온다. 각 반초의 시작은 제외하고 끝을 포함한다. 나노초로 환산 후 센서마다 서로 다른 시각을 센다. 각 센서에서 18개 이상이라는 조건은 50Hz로 다시 읽는 연구 모델의 입력 점검 기준이다. 센서의 물리적 해상도나 위치 정확도와는 별개다. 이 자료에는 측정·수신 시각이 따로 없어 두 시각을 대조한 결과는 [별도 합성 검사](../field_integrity/)에만 있다.
