# 재현과 검증

팀 저장소에는 코드·학습 절차·고정값·가중치 지문·집계만 남긴다. 원시 보행과 송신기별 정보, 지도, 현장별 나무와 개별 예측은 로컬에 둔다. 아래 명령은 저장소 최상위에서 실행한다.

## 자료가 없는 환경

```powershell
python -B -S -m pressure_pair.verify
```

표준 라이브러리로 결과와 의존 파일의 지문, 분할·분모·오류 합계, 짝지은 차이, 이전 자료와의 일치 여부를 검사한다. 이 검사는 실제 측정 기록을 재생하지 않는다.

## 센서 자료와 이전 학습 결과를 보유한 환경

[기존 재현 절차](../REPRODUCE.md) 및 [통로와 수신 실험](../walk_graph/REPRODUCE.md)과 [휴대폰 시각별 재생](../recorder_channels/)에 사용한 로컬 캐시, 원본 IPIN 훈련·개발 자료와 이력이 필요하다. IPIN 2018은 로컬 자료 구조에서 heldout_sources 안의 **validation** 부분만 읽는다. 다른 연도의 validation과 같은 용도다. 원본 POSI 배열은 출발 시각과 위치를 얻고 나중에 채점할 때 사용한다. 새 시험 자료에 접근하지 않는다.

재실행은 별도 실험 사본에서 한다. pressure_pair의 생성 JSON과 로컬 Jihagil/pressure-pair-01은 새 경로로 비워 둔다. 기존 실험 자료는 보존한다. JIHAGIL_DATA는 기존 저장소 밖 센서 캐시 상위 경로다. 파일 지문은 텍스트의 줄바꿈을 LF로 통일해 비교한다. joblib은 신뢰할 수 있는 환경에서 직접 학습한 결과를 해시 대조 후 읽는다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python -B -m pressure_pair.replay
python -B -m pressure_pair.display
python -B -m pressure_pair.evaluate
python -B -m pressure_pair.signals
python -B -m pressure_pair.predict
foreach ($mode in 'restored','mag','timed','full') {
    python -B -m pressure_pair.propagate $mode
}
python -B -m pressure_pair.score
foreach ($mode in 'original','masked','full') {
    python -B -m pressure_pair.joint $mode
}
python -B -m pressure_pair.joint_score
python -B -m pressure_pair.posterior
python -B -m pressure_pair.post_score
python -B -m pressure_pair.policy
python -B -m pressure_pair.change
python -B -S -m pressure_pair.verify
python -B -m unittest tests.test_pressure_pair tests.test_pressure_filter tests.test_pressure_policy tests.test_pressure_change
```

## 표와 코드의 대응

- [기압 채널 제거](replay.py)는 원본의 기압 행만 빈 배열로 교체한다. 첫 기압과 이후 수신 모두 결측이고 기압 변화 특징 두 개가 0인지 검사한다. GPS를 포함한 경우와 제외한 경우 각각의 추정 시각이 이전과 같은지 확인한다. 각 건물 첫 보행은 앞부분만 넣어 다시 계산한다.
- [위치 표시](display.py)는 입력에서 훈련용 표식과 무선 패킷을 배제한 뒤 자력계 점수와 움직임을 다시 구한다. [층의 영향 분리](propagate.py)는 가린 기록에서 얻은 이동량을 유지하는지 확인한다. 새 층으로 다시 계산할 때는 각 건물 첫 번째 보행의 원래 층도 같은 코드로 계산해 입자 필터 출력과 대조한다.
- [층 모델](signals.py)은 신호 분류기를 학습한다. [시점별 추론](predict.py)은 보행 시작층만 사용하고 신호 입력을 허용 목록으로 한정한다. 기존 이동량 열은 사용하지 않는다. 63건에서 뒤 절반을 가려도 앞부분 층이 동일한지 검사한다. [확률 누적](posterior.py)도 같은 검사와 점수 비교를 한다.
- [수평과 층의 결합](joint.py)은 [직전 3개 후보 결합](../walk_graph/LIVE.md)의 수신 조건과 시계를 유지한다. [신호 비교](joint_score.py)의 original은 기압 기록을 그대로 사용한 이전 화면이다. masked는 기압 없이 층을 계산하고 수평에만 무선을 쓴다. full은 추가로 층을 무선과 자기장으로 보정한다. [안정성 표](stability.json)의 first는 full이고 filtered는 확률 누적을 적용한 화면이다. 이 표의 motion에서 masked는 첫 보정과의 짝 비교를 위한 기준인 full을 가리킨다. [출발 시점 비교](policy.json)의 masked는 실제 수신 상태의 이전 화면이다.
- [직전 표식 비교](change.py)는 출발 조건으로 선택한 화면을 다시 계산하고 [오차 분해 계획](CHANGE.md)에 따라 채점한다. 직전 정답은 평가에만 쓴다. 표에서 new는 직전과 다른 층, same은 동일 층, known은 알려진 출발점, hit와 miss는 이전 표식에서 같은 층·5m 조건 통과 여부다. age는 마지막 표시층 변경 후 초 단위 구간의 상한이다. none은 아직 표시층을 바꾸지 않았다는 뜻이다.
- 비교는 매번 같은 보행의 표식별 성패를 짝짓는다. 동선별 표식 좌표와 층 순서가 정반대이면 하나로 묶고 4,000회 재표집한다. 동일한 건물과 참가자에 따른 상관관계를 전부 처리하지는 못한다.
