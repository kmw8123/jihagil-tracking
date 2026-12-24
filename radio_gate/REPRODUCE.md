# 학습부터 비교 검증까지

[계획](PLAN.md) · [결과](README.md) · [공통 비교 조건](FIXED.md) · [수신 이력](RECEIVER.md) · [자바스크립트 보정](GATE.md)

## 원본 없이 확인

저장소 루트에서 다음을 실행한다. 첫 명령은 표준 라이브러리로 소스 지문, 모델 구조, 훈련 분할, 보정 기준 선택, 평가 집계, 구간별 합계와 두 구현의 결정 비교를 검사한다. 두 번째 명령은 Node.js에서 합성 입력을 재생한다.

```powershell
python -B -S -m radio_gate.verify
node --test radio_gate/receiver.test.mjs radio_gate/gate.test.mjs
```

파이썬 수치 연산 의존성이 있는 환경에서는 모의 장애와 누락 처리도 확인한다.

```powershell
python -B -m unittest tests.test_radio_gate tests.test_radio_gate_receiver tests.test_radio_gate_fixed
```

## 실측 기록으로 다시 실행

[원천과 분할](../history_rank/METHOD.md), [기존 자기장 경로 학습](../magnetic_path/REPRODUCE.md), [수신별 선행 위치](../reception_path/REPRODUCE.md), [고정 위치의 수신 실험](../moving_grid/RECEPTION.md)에 따라 같은 훈련·개발 캐시와 선행 모델을 먼저 준비한다. 이 실험에는 2017년 자료와 독립 시험이 필요 없다. Python 3.12, NumPy, scikit-learn, threadpoolctl 및 Node.js를 사용했다. 학습 라이브러리 버전은 [fit.json](fit.json)에 기록했다.

명령은 생성 집계와 비공개 캐시가 없는 별도 작업 사본에서 실행한다. 기존 집계를 보유한 작업 공간에서는 위 검증 명령을 사용한다. 로컬 압축파일에는 측정 위치가 들어 있으므로 공유하지 않는다. 가중치와 코드는 git으로 관리한다. 저장된 파일 지문에는 압축 파일의 바이트도 포함되므로 별도 환경의 재현 여부는 집계와 모델 출력도 대조한다.

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
function Invoke-RadioGateStage([string]$Module,[string[]]$Options) {
    python -B -u -W error::RuntimeWarning -m "radio_gate.$Module" @Options
    if ($LASTEXITCODE -ne 0) { throw "Failed $Module $Options" }
}
foreach ($view in 'phone','research') {
    Invoke-RadioGateStage 'training' @($view)
}
Invoke-RadioGateStage 'fit'
foreach ($view in 'none','sparse','full','research','common') {
    Invoke-RadioGateStage 'prepare' @($view)
}
Invoke-RadioGateStage 'fixed'
foreach ($view in 'none','sparse','full','research') {
    Invoke-RadioGateStage 'evaluate' @($view)
}
foreach ($view in 'off','sparse','full','dropout') {
    Invoke-RadioGateStage 'evaluate' @($view,'locked')
}
Invoke-RadioGateStage 'interruption'
Invoke-RadioGateStage 'parity'
Invoke-RadioGateStage 'gate_check'
Invoke-RadioGateStage 'verify'
```

## 학습과 실시간 처리

1. [training.py](training.py)에서 IPIN 2018·2019·2020·2022·2025의 훈련 보행 311건을 사용한다. 한 건물 안에서는 네 묶음으로 나눠 질의 보행을 제외하고 자기장 지도를 만든다. 자기장 후보 점수 모델은 해당 건물을 뺀 나머지 건물에서 학습한다. 앞단의 지도와 추적기에는 각 단계의 기존 분할이 적용된다. 전체 파이프라인의 미지 건물 성능은 따로 시험해야 한다.
2. [model.py](model.py)는 같은 층에서 자기장 보정이 기존 위치를 3cm 넘게 바꾸는 훈련 정답 지점을 사용한다. 거리 오차를 d라고 할 때 효용은 0.65 × 5m 적중 + 0.20 × 3m 적중 + 0.15 × exp(−0.5 × (d/4)²)다. 보정 후 효용에서 보정 전 효용을 뺀 값이 교사 신호다. 두 수신 조건에서 각각 3,006개와 1,470개 예제가 나왔다. 같은 보행과 같은 시각의 예제가 겹칠 수 있다.
3. [fit.py](fit.py)는 수신 이력과 1·3·6·12초 동안 관성 이동량, 자기장 후보, 기존 위치와 보정 위치의 일관성을 나타내는 64개 값으로 효용 차이를 예측한다. 최대 잎 10개인 회귀 나무 80개를 순차 학습한다. 같은 건물의 두 수신 조건을 함께 제외해 보정 기준을 고른다. 이득이 0을 넘을 때만 후보를 허용하는 기준이 선택됐다. 마지막 학습은 모든 훈련 건물을 쓴다.
4. [prepare.py](prepare.py)에서 전반부 재생으로 미래 입력이 현재 후보를 바꾸지 않는지 검사한다. [수신 이력](RECEIVER.md)으로 두 자기장 모델의 점수를 가중 평균한다. 공통 비교에서는 무선 제외 후보를 고정한다. [모델](model.py)은 연속 두 점수와 관성 이동의 일관성을 확인하고, 최근 수신이 잦으면 보정을 줄인다. 층이나 시간이 끊기면 보정 이력을 초기화한다. 위치가 없으면 미확정으로 둔다. 반초당 보정량 변화는 35cm와 기존 이동량의 40% 중 작은 값 이내다. 화면의 최종 이동은 초당 3m 이내로 제한한다.
5. [evaluate.py](evaluate.py)는 한 조건의 화면을 모두 계산한 뒤 정답을 읽는다. 출발 후 각 정답 시각에 직전 반초 이내의 최신 위치를 쓰고 누락은 실패로 센다. 같은 동선을 양방향으로 걸은 기록을 묶는다. 25개 동선 묶음에서 복원추출을 4,000회 반복해 같은 지점의 적중률 차이를 계산한다. [interruption.py](interruption.py)는 고정 수신 실험이 끝난 뒤에만 차단 단계별로 대조한다. 단계나 미래 수신 계획은 예측 변수에 포함되지 않는다.
