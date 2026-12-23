# 실행과 재검증

## 원자료 없이 결과 점검

저장소 루트에서 실행한다. 첫 명령은 표준 라이브러리만으로 학습·채점 분모, 소스 지문, 가중치, 구간별 합, 대조와 회복·손실의 일치, 역별 모의시험 집계를 확인한다. 두 번째 명령은 [연구 환경](../REPRODUCE.md)을 사용한다.

```powershell
python -B -S -m arc_match.verify
python -B -m unittest tests.test_arc_match tests.test_arc_control tests.test_station_candidates
```

- 방향·거리 정렬, 역방향과 다른 층 제외, 궤적 공백, 교차 지점, 기존 위치 중복, 같은 수의 후보, 미래 표식 변경, 속도와 층 이력 초기화, 3m 포함 경계, 지도의 개찰구·시설 연결을 점검한다.
- [연구 가중치](weights-research.json)와 [무선 제외 가중치](weights-phone.json)는 일반 수치 트리다. 각 파일 안의 plain은 기존 후보만으로 학습했고 arc는 새 후보도 학습했다. [추론 코드](../future_risk/trees.py)는 학습 때 사용한 모든 후보 입력에서 원래 회귀기와 값을 대조했다. 학습 결과의 max_abs를 확인할 수 있다.
- 연구 결과의 후보별 수는 표식 수와 다르다. 같은 참조 지점에서 과거 1·2·4초까지 꺼내 여러 후보를 비교한다. 기회 분석에서 각 시점의 near_count와 paired_count가 같은지 확인한다.

## 실측 훈련과 개발 보행 재생

[보행·동선 분할과 기존 선택기 화면](../future_risk/REPRODUCE.md)을 먼저 준비한다. 개발 입력은 [기존 재생 절차](../segment_motion/REPRODUCE.md)를 사용한다. 연속 보행별 좌표와 신호, 지도 등은 로컬 캐시로만 관리한다. 이 코드는 독립 시험을 읽지 않는다.

재실행용 별도 작업 사본에서 생성 결과를 따로 보관하고 arc_match 폴더에 새 출력을 만들 수 있게 한다. 같은 이름의 결과는 덮어쓰지 않는다. 이전 단계의 결과와 자료는 그대로 둔다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
foreach ($m in 'research','phone') {
    python -B -m arc_match.fit $m
}
foreach ($m in 'research','phone','external') {
    python -B -m arc_match.evaluate $m
    python -B -m arc_match.steady $m
}
```

## 강남역과 동대문역사문화공원역의 지도 검사

실제 PC 앱 파일과 동일 버전의 3D 자산, Node.js가 필요하다. [기초 지도 검사](../station_candidates/)를 수행한 앱이 연구 저장소와 같은 상위 폴더에 있어야 한다. 아래 마지막 명령은 실측 연구와 모의시험 결과를 각각 검증한다.

```powershell
python -B -m station_candidates.audit ../station-guide
python -B -m arc_match.transfer
python -B -S -m arc_match.verify
```

같은 보행을 여러 번 사용한 지도 재생과 IPIN 원래의 보행 채점은 별도 집계다. 국내 지하철의 연속 보행 자료가 들어오면 [현장 채점](../field_eval/) 절차로 평가한다.
