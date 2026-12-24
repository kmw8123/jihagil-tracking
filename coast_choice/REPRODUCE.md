# 재현과 검증

저장소 최상위 폴더에서 실행한다. 집계와 가중치 검사는 파이썬 표준 라이브러리로 가능하다. 파이썬 단위 검사에는 [연구 환경](../REPRODUCE.md)이 필요하다.

```powershell
python -B -S -m coast_choice.verify
python -B -m unittest tests.test_coast_choice tests.test_coast_diagnosis tests.test_coast_results
node --test coast_choice/stream.test.mjs
```

[검사기](verify.py)는 입력 파일의 해시, 트리 연결, 건물별 검증 합계, 경계 선택, 개발 자료에서 기존 성적 재현, 오류 원인의 합계, 동일 동선의 전후 비교, 자바스크립트 처리 결과를 대조한다.

## 훈련과 개발 보행 재생

연구용 원자료에 접근할 수 있는 환경에서 [훈련 화면](../future_risk/REPRODUCE.md)과 [개발 입력](../segment_motion/REPRODUCE.md)을 준비한다. 이번 실행은 Python 3.12와 scikit-learn 1.8.0을 사용했다. [빠른 트리 계산](engine.py)은 해당 버전의 내부 자료형을 사용하므로 다른 버전에서는 [이식용 구현](../future_risk/trees.py)과의 수치 검사를 먼저 통과해야 한다. 파일이 이미 있으면 같은 내용인지 비교하고, 내용이 다르면 덮어쓰지 않는다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m coast_diagnosis.audit
foreach ($mode in 'research','phone') {
  python -B -m coast_choice.fit $mode
  if ($LASTEXITCODE -ne 0) { throw $mode }
}
foreach ($mode in 'research','phone','external') {
  foreach ($step in 'evaluate','parity','stages') {
    python -B -m "coast_choice.$step" $mode
    if ($LASTEXITCODE -ne 0) { throw "$step $mode" }
  }
}
python -B -S -m coast_choice.verify
```

- 훈련에서 모든 후보 행의 이식용 트리 예측과 학습기 출력을 비교했다. 개발 재생에서는 조건별 무작위 특징 256행과 실제 첫 2,048행에서 빠른 계산과 이식용 계산을 대조했다.
- 각 보행을 중간의 인접한 두 시점에서 끊어 총 270회 비교했다. 전체 기록으로 계산한 앞부분의 후보와 표시가 같은지 확인했다. 모든 표시를 고정한 뒤 실측 표식과 비교했다.
- [자바스크립트 대조](parity.py)는 앞단 추정값을 자식 프로세스에 전달해 원래 시각 순으로 처리한다. [무선 포함](parity-research.json)과 [제외](parity-phone.json) 각 56,533틱, [추가 건물](parity-external.json) 14,739틱이다. 후보 선택과 점수가 모두 일치했고, 두 경계에서 화면의 좌표 차이는 최대 3.27×10⁻¹⁴m 미만이었다. 동일한 보행의 재생 횟수이며 독립된 측정 지점 수와 다르다.
- [실시간 모듈](STREAM.md)은 센서 입력 처리가 끝난 뒤의 계산을 구현한다. 실제 단말에서의 지연이나 배터리 사용량은 이번 검사에서 측정하지 않았다. 보행별 정답, 신호 식별자, 이동 경로는 저장소에 싣지 않는다.
