# 위험 예측과 행동 학습 재현

## 결과와 가중치 검사

저장소 루트에서 실행한다. 첫 명령에는 실측 파일과 외부 패키지가 필요 없다. 두 번째 명령에는 [연구 환경](../REPRODUCE.md)이 필요하다.

```powershell
python -B -S -m future_risk.verify
python -B -m unittest tests.test_future_risk tests.test_future_held tests.test_future_action tests.test_lookahead_audit
```

검사 항목에는 소스 지문, 트리 연결, 보행과 표식 수, 기존 점수 재현, 경고·실패·회복 합계, 미래 입력 변경 시 예측 불변, 층 전환과 화면 속도, 행동 학습과 실행의 이동량 일치가 있다. 훈련 단계에서는 [무선 포함](parity-research.json)과 [무선 제외](parity-phone.json) 모델을 각각 다시 학습했다. NumPy로 내보낸 트리의 결과와 scikit-learn 예측 176,579개를 비교했다. 제2 실험은 두 행동의 모든 후보 행을 내보내기 전에 대조했다.

## 원자료에서 다시 학습

[기존 후보 화면](../history_rank/METHOD.md)과 [개발 재생 입력](../segment_motion/REPRODUCE.md), [세션 분리 훈련 자료](../survey_mix/REPRODUCE.md)를 먼저 준비한다. 권한이 있는 로컬 연구 자료를 사용한다. 아래 명령은 파일을 덮어쓰지 않는다. 새 작업 사본에서 `future_risk/`의 생성 JSON만 따로 보관하고 빈 출력 위치에서 시작한다. 로컬 훈련 화면은 저장소 외부의 `future_risk.LOCAL / 'held'`에 새로 생성된다. 원본 보행, 지도, 식별자와 보행별 출력은 공유하지 않는다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m lookahead_audit.audit
foreach ($mode in 'research','phone') {
  python -B -m future_risk.fit $mode
  python -B -m future_risk.parity $mode
}
foreach ($mode in 'research','phone','external') {
  python -B -m future_risk.evaluate $mode
}
python -B -m future_risk.diagnose
python -B -m future_risk.held
foreach ($mode in 'research','phone') {
  python -B -m future_risk.action_fit $mode
}
foreach ($mode in 'research','phone','external') {
  python -B -m future_risk.action_eval $mode
}
python -B -S -m future_risk.verify
```

`research`는 무선 신호를 사용하는 연구 입력, `phone`은 같은 보행에서 Wi-Fi와 BLE 관측을 제외한 대조, `external`은 이전에 개발에 사용한 3개 건물의 입력이다. `phone`도 실제 휴대폰 앱을 새로 실행한 실험은 아니다. 새 독립 시험의 정답은 필요하지 않다.
