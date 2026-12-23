# 검증 및 재현 순서

[기본 실행 환경](../REPRODUCE.md), [기존 이동 격자 실험](../moving_grid/), [원도면 격자](../wall_field/), [지도 진단](../passability/)의 준비 절차를 따른다. 소스와 집계 파일은 UTF-8과 LF로 비교한다. 아래 명령은 저장소 최상위에서 실행한다.

## 원본 자료가 없어도 가능한 확인

```powershell
python -B -S -m walk_graph.verify
node --test walk_graph/mobile.test.mjs
```

첫 검사는 저장소의 파일 해시와 실측 표식 분모·층·거리·짝지은 차이·수신 횟수·이식 결과를 서로 대조한다. 원자료 재생 여부나 다른 환경에서의 측위 성능을 보장할 수 없다. 숫자 가중치는 [앱용 변환 방법](MOBILE.md)으로 직접 사용할 수 있다.

## 연구용 입력과 현장 모형이 있을 때

다음 순서는 기존 연구 캐시를 준비하되 `walk_graph` 자체의 생성 파일은 비어 있는 별도 사본에서만 사용한다. 이 폴더의 JSON 및 NPZ, 사용자별 로컬 `Jihagil/walk-graph-01`의 결과와 색인은 덮어쓰지 않는다. 개발용 실제 자료는 `JIHAGIL_DATA` 환경 변수로 지정한 저장소 외부의 폴더에 둔다. 파일 지문이 바뀌면 새 실험으로 분리한다. 훈련용 joblib은 직접 생성하고 지문이 일치하는 로컬 파일만 연다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m walk_graph.learn
foreach ($mode in 'phone','research','external') {
    python -B -m walk_graph.predict $mode
    python -B -m walk_graph.evaluate $mode
}
foreach ($mode in 'phone','research') {
    python -B -m walk_graph.folds $mode
    python -B -m walk_graph.train $mode
    python -B -m walk_graph.coverage $mode
    python -B -m walk_graph.retrain $mode
}
python -B -m walk_graph.export
foreach ($mode in 'phone','research','external') {
    python -B -m walk_graph.calibrate $mode
    python -B -m walk_graph.ablate $mode
    python -B -m walk_graph.parity $mode
    python -B -m walk_graph.browser_check $mode
}
foreach ($case in 'off','timed','full') {
    python -B -m walk_graph.radio $case
    python -B -m walk_graph.live_check $case
    if ($case -ne 'off') { python -B -m walk_graph.level_check $case }
}
python -B -m walk_graph.diagnose
python -B -m walk_graph.switches
python -B -S -m walk_graph.verify
python -B -m unittest tests.test_walk_graph_filter tests.test_walk_graph_diagnosis tests.test_walk_graph_quality tests.test_walk_graph_portable tests.test_walk_graph_reports tests.test_walk_graph_live tests.test_walk_graph_switches tests.test_passability
```

PC 앱 강남역의 개찰구 연결과 시간 순서 검증은 [역 통로 모듈](../station_passages/)의 절차를 따른다. 실제 지하철 보행의 기준점 채점은 [별도 항목](../field_eval/)으로 구분한다.
