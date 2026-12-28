# 지하길의 시설 통과 보정 연구

> 2026-12-28 연구판. 앱에 배포하지 않았다. 국내 각 역에서 독립적으로 검증한 실측 보행은 아직 0/105역이다. 다음 두 비교는 같은 질문을 풀지만 데이터와 실행 단계가 다르다.

## 후속 연구

- [개찰구 사건별 분석](gate_timing/README.md)과 [입구 방향 전환](gate_turn/README.md), [과거 입구 후보 복원](gate_memory/README.md)을 같은 보행에 적용했다. 거리 오차가 5m 안이어도 구역이 다르면 별도로 실패를 기록한다.
- [승강기까지의 이동량과 방향](lift_distance/README.md)을 지도와 대조해 기존 교란의 접근 거리 실패 39회 중 32회를 복원했다. [실측 승강기 보정 병렬 후보](brake_branch/README.md)는 미국 관성 신호와 앱 지도 조건을 별도로 시험했다.
- [1호선 계단의 첫 발판](transit_contact/README.md)을 실제 앱 엔진으로 다시 검사했다. 개찰구와 층간 시설 사이의 연결 조합이 1,789개에서 1,969개로 늘었다.

- [실측 거리 배율 학습](distance_bias/README.md)에서 검증 5m 적중은 21→23점, 3m 적중은 9→5점이다. 두 역 합성의 [위치 표시 안정화](corridor_display/README.md)는 기존 교란에서 튐을 790→141회로 줄였지만 중앙 보행 적중이 줄었다. 두 변경 모두 배포를 보류했다.
- [승강기 미인식 168회의 원인](lift_residual/README.md)과 [실측 제동 후 거리 복원](brake_return/README.md)을 구분했다. [1호선 102개 역의 개찰구와 층간 시설](transit_graph_audit/README.md)에서 지도상 연결 가능성을 별도로 확인했다.

- **승강기에서 끊긴 위치 복구**는 [130건의 시작점](lift_loss_origin/README.md)을 구분하고, [등록된 입구](lift_reserve/README.md)와 [직전 2초의 접근 이력](lift_history/README.md)으로 다시 계산했다. 이전 두 역 합성 보행에서 승강기 미인식이 226→168회다. 새로 표시된 위치 중 561시점은 여전히 수평 5m를 벗어났다.
- **실측과 지도 합성의 구분**을 위해 [관성 출발·제동](lift_imu_evidence/README.md)은 NIST와 AICOS-HAR에서 별도로 확인했다. 제동 필수 조건은 두 자료에서 각각 14/24와 12/125를 인식했다. 올바른 제동이 잡히면 강한 단서지만 의무 조건으로 쓰지 않는다.
- **강남역 에스컬레이터**는 [촬영 당시 하행 표식 검산](es_inventory/README.md)을 거쳐 [서서 타는 경우와 착지 오차](es_ride/README.md)를 확인했다. 3개 입구를 반복한 합성 시험 결과이며 앱의 현재 운행 상태를 변경하지 않았다.

- **이동 중 위치가 보이는지 검사**해 [계단과 승강기의 전체 애니메이션](vertical_timeline/README.md)을 재구성했다. 새 [승강 중 표시](lift_transit/README.md)는 단발성 기압 변화에는 반응하지 않았지만, 탑승하지 않고 하강에 해당하는 기압 변화만 넣어도 잘못 표시되어 보류했다.

- **등록 방향을 빠짐없이 센 비교**는 [동선과 시설 수](parallel_motion/README.md)를 분리하고 [통로 후보와 모퉁이 보정](corridor_turn/README.md)을 [전수 재생](direction_audit/README.md)했다. 두 역에서 수단을 섞지 않고 개찰 한 번을 거치는 281개 동선, 계단·승강기 46방향이 대상이다. [방향별 표](direction_audit/DIRECTIONS.md)와 [승강기에서 위치를 놓친 단계](lift_bottleneck/README.md)를 함께 확인한다. 중앙 80.68→81.60%, 측면 73.59→76.82%이나 동대문역사문화공원 중앙에서는 하락했다.
- **기압 신호 단절과 계단 착지 지연**을 각각 [짧은 기압 누락](pressure_gap/README.md), [다른 승강기 경로](gap_recheck/README.md), [착지 전 회차](arrival_delay/README.md), [실측 연구의 속도 조건](stair_timing/README.md)에서 시험했다. 한 계단을 반복 통과한 성과를 모든 계단의 결과로 확대하지 않는다. [독립 지하철 자료 조사](transit_sources/README.md)에서는 현재 역별 목표에 사용할 수 있는 새 국내 공개 보행을 찾지 못했다.
- **실측 모델 학습**은 세 건물의 측량 구간 1,606개에서 [이동 오차율을 예측](motion_uncertainty/README.md)하고 [두 보정 단계의 영향](drift_channels/README.md)을 분리했다. 2019 검증은 동층 5m 21→22/83, 2017 개발 회귀는 245→236/607이다. 대규모 오차와 적중률이 엇갈려 채택하지 않았다.

- **두 환승역의 모든 통로를 이용한 새 후보**는 [끊긴 원인](after_stair/README.md)을 따라 [긴 통로 검사](corridor_graph/README.md)를 고치고 [계단·승강기 입구에서 여러 위치를 비교](approach_graph/README.md)했다. 같은 계단 모의 입력에서 6,740→13,260/16,156이지만, [착지 순간](flight_check/README.md)에는 0/36이었다. [기존 중간층 평가](turn_reference/README.md)와 같은 애니메이션으로 다시 채점했다.
- **통로 한쪽을 걷는 반례**에서 [같은 입력 잡음의 손실](lateral_audit/README.md)을 측정하고 [개찰 보류와 전진 거리](path_uncertainty/README.md)를 분리했다. 어느 처리도 직진·측면·개찰을 함께 개선하지 못했다. [강남역의 일반 이동 48회](gangnam_check/README.md)는 앱 이동기 검증으로만 유지한다.
- **기압이 빠졌을 때의 복구**는 [해외 실측의 도착층 근거](level_revisit/README.md)를 점검했다. 실제 도착층에 등록 무선 설비가 없는 15회 모두 다음 층 이동이나 기록 종료 전 복구하지 못했다.

- **실측 보행에서의 기여도**는 [보정을 하나씩 제거](anchor_guard/README.md)해 확인했다. 동층 5m는 2017 개발 표식 239→245/607이지만 오차 90백분위는 악화됐다. [두 번째 GPS로 재확인](repeated_fix/README.md)은 244건, [이전 구간에서 방향 오차 학습](anchor_turn/README.md)은 247건이었다. 방향 보정의 2건 개선은 모두 단층 건물에 있었고 3m는 악화했다. 별도 [국내 공개자료 조사](domestic_walk/README.md)도 진행했다.
- **PC 지도 99역**에서 [방위 가정](bearing/README.md), [후보 소진](depletion/README.md), [승강기 복구](lift_anchor/README.md), [8초 이력](checkpoint/README.md), [짧은 불일치 보류](short_gap/README.md)를 비교했다. [개찰 확인](fare_uncertainty/README.md)을 보수적으로 하면 94역의 다른 합성 동선 181건에서 조기 알림이 5→1건이지만 최종 위치와 시설 순서 성공은 26→20건으로 줄었다.
- **강남·동대문역사문화공원·왕십리**의 [앱 보행기](core_surface/README.md)에서 [연속 변위](core_recovery/README.md), [계단 통과 기억](core_landing/README.md), [평지와 계단 진입](flat_exit/README.md)을 비교했다. 무교란은 5건 모두 최종 위치와 통과 순서가 맞았고 교란은 5건 모두 실패했다. 각각 실제 지도에서 선택한 대표 동선의 합성 재생이다.

- **[계단에 맞춰 진행 방향을 보정](stair_pair/README.md)**하고 [진입을 놓친 이유](stair_recovery/README.md)를 확인했다. 마지막에 [짧은 기압 이력으로 계단을 재검사](stair_memory/README.md)했다. 회차와 도착은 별도로 측정한다.

- **앱에서 걸을 수 있는 99개 역의 대표 동선**을 [실제 이동 엔진](surface_set/README.md)으로 만들었다. 일반 99건과 승강기 우선 95건이다. [격자보다 짧은 이동](residual/README.md)과 [보행면을 따라가는 후보](terrain/README.md)를 실험했으며, [출구 통과 확인](exit_confirm/README.md)을 추가해 오차 없는 관측에서 승강기 조기 알림을 85건에서 0건으로 줄였다. 동선과 센서 입력은 합성이다.
- **추적 중단 원인과 복구**를 분리했다. [처음 모든 후보가 사라진 191건](first_empty/README.md)을 진단한 후 [벽 접촉 처리](contact/README.md)와 [최근 4초 재검사](retrace/README.md)를 시험했다. 첫 교란에서 5m 적중률은 기준 24.37%, 접촉 처리 31.34%, 재검사 35.16%였다. 오판도 늘었다.
- **[다른 경로 193건](next_paths/README.md)**에서 두 방법을 결합하니 동층 5m 적중률은 27.63→43.30%였다. 개찰 직전 정지 반례에서 2건은 오인했고 101건은 마지막 위치 미확정이었다. 같은 지도에서 합성한 개발용 비교다. [소진 사유](next_paths/diagnosis.json)를 재현하니 결합형 미확정 28,083시점 중 26,261시점은 후보가 하나도 남지 않은 상태였다.
- **실측 층 판정**은 [기압 기반 분류기를 추가한 결과](pressure_lead/README.md)와 [신규 공개 자료 조사](walk_search/README.md)를 분리했다. 층을 맞혀도 계단 위치로 잘못 옮기면 전체 5m 적중이 낮아진다. [수평 재배치와 표시층 분리](decouple/README.md)는 기존 수평 위치를 보존했으나 표시층 변화가 늘었다. [여러 표본의 누적 확인](stable_floor/README.md)은 층 변화 횟수를 원래 수준으로 돌렸지만 해외 개발 5m 적중은 239/607 그대로였다.

- **해외 개발 비교**에서 [도면 감점의 손실](factors/README.md)을 분리한 뒤 [보행 변위 보존과 GPS 오차 학습](motion_fix/README.md)을 적용했다. 등록 무선과 계단으로 보정한 이후 [걸은 거리에 따라 GPS 비중을 바꾼 후보](interactions/README.md)까지 적용하면 동층 5m가 146→215→239/607이다. 2017년 개발 자료를 보고 만든 개선이어서 독립 시험으로 다시 사용하지 않는다. 도면의 [계단 기호 진단](ink/README.md)과 [기호 수정 결과](core_fix/README.md)는 2019년 검증 기록에서만 확인했다.
- **국내 앱의 3D 보행면**에서는 [신이문·광운대·청량리의 기존 실패](route_evidence/README.md), [층 표시와 계단참 판정](floor_labels/README.md), [여러 경로 후보 비교](floor_bank/README.md), [짧은 이동의 연속 처리](subcell/README.md)를 분리해 검증했다. 실제 지도에서 합성 보행을 재생한 결과다. [등록 무선 좌표 확보 상황](INFRA.md)은 해외 입력과 다르다.
- [처음 후보가 사라지는 단계](beam_review/README.md)를 기록하고 [기압 이상을 한 번 보류](height_hold/README.md)했다. 같은 3개 동선의 추가 교란 48건에서 최종 통과는 11→18건이었다. 진행 중의 참조 위치 적중은 2,695→3,157/12,160이다.

- 실제 앱 지도와 합성 보행으로 [개찰구 통과와 도착 지점 복구](consensus/README.md), [위치 표시의 지연](early/README.md)을 검증했다.
- 해외 실측의 동일 607개 표식으로 [관측 누락](observability/README.md)과 [수평 위치 후보](support/README.md)를 분석했다. [도착 후 보정](settled/README.md)과 [방향·거리 보정](velocity/README.md)에서 동층 5m가 낮아져 기존 비교 모델을 유지했다. [가속도만 사용하는 실험](accel/README.md)은 층 이동 방향과 누적 층을 따로 측정했다.

- [통로 후보 유지와 별도 건물 검증](branches/README.md)은 768개 후보 중 하나라도 정답 가까이에 남았는지와 실제 화면에서 맞힌 수를 분리해 비교했다. 초기 난수 5개를 모두 보고하며 2017년 개발 건물과 2019년 검증 건물의 점수를 합치지 않는다.

## 무엇을 위치의 근거로 삼는가

사용자가 실제로 걷는 방향·거리와 지도의 출입 가능한 구조를 함께 본다. 앱이 추천한 길은 실제로 걸은 길의 증거가 될 수 없다. 현재 위치에서 갈 수 있는 개찰구 여러 곳을 동시에 평가하고, 잘못된 방향, 벽을 통과한 후보, 유료 영역 전환이 없는 후보를 제외한다. 다른 통로도 가능하면 보정을 보류한다. 압력 변화의 부호와 크기, 실제로 걸은 수평 거리, 출발층의 입구 접근과 도착층의 이어지는 보행이 일치해야 층 이동을 확정한다.

앱 지도의 개찰구는 휴대폰이 물리적으로 태그한 기록을 받지 않는다. 추정한 이동선을 앱의 보행 엔진에서 다시 걸어 본 결과다. 무선 통신이나 결제 시스템과 독립적으로 대조한 통과 증거는 없다. 틀린 변위가 옆 통로와도 맞으면 오판할 수 있다. 이 한계 때문에 선택 경로에 캐릭터를 강제로 붙이지 않는다.

## 건물을 분리한 실측 비교

[건물 분리 기준](../unseen_site/README.md)과 [훈련 설정](../unseen_site/fit.json)을 유지했다. IPIN 2018·2022·2025의 183건으로 학습하고 2019의 9건으로 선택했다. 장소 중복 우려가 있는 2020은 제외했다. 2017의 3개 건물 9건은 이미 여러 번 원인을 분석한 개발 자료다. 이 건물의 훈련 보행과 현지 지문을 쓰지 않는다. 출발점·층, 관측 시각까지의 센서와 사전에 공개된 도면·설비만 제공한다.

- 54개 가속도 특징을 16개 은닉 단위로 처리해 속력을 예측한다. 훈련 건물의 1,790개 동층 구간에서 자이로로 회전한 이동을 합친 뒤 실제 시작·끝 변위와 비교한다. 훈련 기압 변화 302건에서 대표 층고를 얻는다.
- 0.5초마다 방향·보폭이 다른 768개의 위치 가설을 이동시킨다. 평면도와 충돌하면 가중치를 낮춘다. 도면에 등록된 Wi-Fi 또는 BLE 신호가 관측되면 위치 가중치에 반영한다. 국내 역의 원본 3D와 해외 건물의 공개 도면은 서로 다르다.
- [계단 후보](ipin/README.md)는 기압 추정층이 바뀌면 두 층에 걸친 같은 계단 후보 근처에 높은 가중치를 준다. 정답 시설과 통과 시각은 알 수 없다. 인접층 이동 27회를 후보로 인식했다. [사후 진단](ipin/DIAGNOSIS.md)에서 10초 뒤 손실 11곳이 두 전환에 집중됐다. 첫 전환에서는 실제보다 일찍 새 층을 표시했고, 나머지 한 전환에서는 이후 이동 각도 오차가 커졌다.
- [거리별 보정 감소](lifespan.md)는 기본 필터를 따로 보존한다. 마지막 관측 이후 기본 필터가 d m 진행하면 계단 가중치를 1/(1+(0.273d/2.5)²)로 낮춘다. 0.273은 훈련 건물에서 추정한 속도·방향 오차 규모다. 두 추정치의 보간 선분이 벽을 넘을 수 있어 실서비스 적용 전에는 별도 통행성 검사가 필요하다.
- [층 재획득](radio.md)은 기압이 들어온 적이 없을 때 같은 층의 등록 무선 관측을 반복 수신하고, 도면에서 층간 경로로 도달 가능한 시간이 지난 경우에만 해당 층 위치 후보를 살린다. UJIUB에는 등록된 무선 좌표가 한 층에만 있다. 기압 없는 두 보행의 층 일치는 28→51/164로 늘었으나 38개를 새로 맞히고 15개를 새로 틀렸다. 신호가 없는 다른 층까지 이 방법으로 알 수 없다.

| 동일한 607개 정답 지점 | 동층 3m | 동층 5m | 층 일치 | 층 변경 후 첫 5m 적중 | 수평 중앙 오차 |
|---|---:|---:|---:|---:|---:|
| 원래 학습 모델과 공개 도면·설비 | 79 | 123 | 449 | 2/39 | 13.75m |
| 계단 후보 반영 | 79 | 124 | 449 | 1/39 | 14.91m |
| 계단 보정량을 고정한 대조군 | 71 | 111 | 449 | 2/39 | 15.34m |
| 계단 보정 효과를 줄임 | 85 | 131 | 449 | 0/39 | 13.42m |
| 무선으로 층 재획득만 적용 | 83 | 138 | 472 | 2/39 | 11.75m |
| [두 방식 동시 재생](joint.json) | 89 | 146 | 472 | 0/39 | 11.75m |

[동시 재생 코드](joint.py)에서 보정 전후 5m 적중은 20.26%에서 24.05%로 바뀌었다. 26곳을 새로 맞히고 3곳을 잃었다. CAR는 54/222, UJITI는 6/57로 그대로였고 UJIUB만 63→86/328이다. 실패 461개 중 수평만 326, 층만 3, 둘 다 132, 누락 0이다. 가시적 개선이 한 건물에 국한됐고 전환 첫 표식은 더 약해졌다. GPS가 포함된 최종 앱의 새로운 역 실측으로 해석하지 않는다. 9개 기록의 앞부분만 따로 실행해 이후 관측이 앞선 출력에 쓰이지 않았는지 검사했다.

## 105개 앱 3D 지도에서 연속 통과 시험

[변환기](maps/README.md)는 앱과 같은 보행 엔진에서 방향별 시설 접점 3,515개를 확인했다. 이 중 2,345개를 실험 후보로 사용했다. 나머지 1,170개는 층·방향·접근성 등의 근거가 부족해 활성화하지 않았다. 개찰구 640/646, 계단 863/1,870, 에스컬레이터 347/495, 승강기 495/504다. 각각이 개별 설비의 운영 여부나 출구별 경로의 완성 여부를 뜻하지 않는다. 강남은 계단 22방향과 에스컬레이터 44방향을 활성화하지 못했다. 지도에 존재하는 다른 역의 결과로 이를 채우지 않았다.

[검증기](strict_probe.mjs)에서 이동 엔진의 요금 상태가 바뀌는 세부 스텝과 실제 통로 번호를 대조한다. 네 역의 등록 개찰구 축 118개를 재생한 결과 동대문역사문화공원 10, 왕십리 14, 강남 72, 서울 22개가 모두 일치했다. 좁은 공간에서 옆 통로가 후보가 될 수 있으므로 모호하면 번호를 부여하지 않는다.

- [초기 기준](PLAN.md)과 [속도 여유 적용](FOLLOW.md)은 단일 시설 실험이다. 다음 두 버전은 동일한 21,243개 모의 입력으로 비교했다. 3개 역 2,448건과 1호선 102개 역 18,795건이다. 개찰축 4개는 완전한 접근을 재현하지 못했고 무정지 시험 205개는 도착 뒤 걸을 수 있는 직선 구간이 없어 생성하지 못했다. 이 수는 현장 표본 수가 아니다.
- [3차](RECOVERY.md)는 기압 공백 2초 이내의 양 끝을 확인한 후 과거 변화량을 복원한다. 복원된 값만으로 도착을 확정하지 않는다. 도착 직후 2초의 보행을 계단 이동에서 분리해 출구 바닥에서 검사한다.
- [4차](HISTORY.md)는 진행 중 꺾어도 직전 유료 경계의 통과 기록을 잠시 보관한다. 계단 중간에서 돌아오면 원래 높이와 이동이 되돌아왔는지, 그 뒤 기존 층으로 나갈 수 있는지 검사한다. 개별 시설이나 운행 방향은 모르면 미확정이다.
- [연속 이동](chain_scenes.mjs)은 105개 역 전체에서 실제 엔진이 통과시킨 동일층 접근 구간과 중간 통로를 사용한다. 층간 이동 자체는 두 접점 사이의 단순 합성이다. 계단이나 승강기 내부에서 휴대폰을 측정한 정답은 없다. 알고리즘을 중간에 초기화하지 않는다. 개찰구별로 이어지는 다른 시설과 같은 통로 복귀를 구분한 562개 동선에 다섯 조건을 넣었다. 두 조건은 2019 검증 건물의 동층 3개 구간에서 구한 변위와 압력 오차 패턴을 반복 사용했다. 반복 입력이므로 통계적으로 독립적인 다섯 보행으로 볼 수 없다.

### 개찰구 다음에 다른 시설로 이어지는 245개 동선, 1,225개 모의 사례

두 통로의 번호·방향·순서·판정 시각과 최종 유료 상태·동층 5m를 모두 요구한다. 개찰구가 먼저 확정돼야 다음 층간 시설의 유료 구역이 일치한다. 중복·조기·다른 시설 판정과 누락 모두 실패다. 같은 개찰구를 나갔다가 돌아오는 1,585개 사례는 합산하지 않는다.

| 다음 시설 | 시험 수 | 이전 방식 | 3차 | 4차 |
|---|---:|---:|---:|---:|
| 계단 | 290 | 58 | 73 | 179 |
| 에스컬레이터 | 115 | 33 | 43 | 72 |
| 승강기 | 585 | 122 | 174 | 325 |
| 다른 개찰구 | 235 | 14 | 11 | 77 |
| 합계 | 1,225 | 227 | 301 | 653 |

- 3차에서 4차로 첫 개찰구를 맞힌 수는 709→1,097건, 두 번째 시설은 301→654건이다. 4차에서 두 시설을 맞힌 654건 중 1건은 최종 위치를 놓쳤다. 잘못된 시설이나 시각을 확정한 사례는 4→8건으로 늘었다.
- **같은 입력에서 최종 위치만 비교하면 4차가 단순 기준보다 뒤진다.** 변위를 누적하고 압력으로 가장 가까운 대표층을 고른 단순 기준은 동층 3m 750건, 5m 908건이다. 4차는 3m 782건, 5m 800건이다. 5m 실패는 미확정 414건과 동층 수평 오류 11건이다. 3차 700건보다 미확정이 줄었지만 여전히 크다. 단순 기준은 설비를 지나지 않아도 위치를 표시하며 이 합성 환경의 압력·도착 높이가 지도에서 생성되는 이점을 갖는다.
- 두 번째 통과 시점부터 끝까지 0.5초 단위 23,600회 모두 채점하면 동층 5m는 단순 기준 17,326회, 3차 8,313회, 4차 12,535회다. 4차가 단순 기준의 실패를 1,323회 복구했고 기존 적중을 6,114회 잃었다. 미확정 10,863회를 포함한다. 이 수치는 3D 캐릭터 화면의 오차가 아니다.
- 단일 시설 중간 회차의 최종 원래 층·5m 복구는 63→2,682/3,630건이다. 948건은 여전히 미확정이다. 평행 이동 1,467건과 접근 후 후퇴 1,836건의 잘못된 통과는 없었다. 단일 개찰 통과의 오판은 6→8/3,180건으로 증가했다.
- [3차 3개 역](recovery-mobile.json) · [3차 102개 역](recovery-pc.json) · [4차 3개 역](history-mobile.json) · [4차 102개 역](history-pc.json). 각 파일에서 역별 요약과 시설·오차 조건별 집계를 제공한다. mobile은 3개 앱 보행 엔진의 구분 이름이며 실제 휴대폰 검증을 뜻하지 않는다.

### 미확정 414건은 어디서 발생했나

[4차 재현 후 사후 분해](posthoc.json)에서 첫 게이트를 제때 식별하지 못한 경우가 109건, 수평거리 조건 100건, 통행 검사 99건, 방향·속도·위치 적합도 69건, 압력 단절 19건, 경쟁 후보와 통행 조건 복합 7건, 높이 6건, 압력 불안정 3건, 후보 경쟁 2건이었다. 수평거리 조건 100건은 모두 승강기였다. 통행 검사 99건 중 95건은 거리를 18% 과대평가하고 방향이 약 21도 돌아간 합성 조건이었다. [판정 순서와 제한](POSTHOC.md)을 고정하고 1,225건의 이전 출력과 대조했다. 원인 분류에는 도착 시각 및 실제 시설 정보를 사후 사용했으며 어떤 경우에도 이 값을 위치 필터에 입력하지 않는다.

### 승강기 탑승을 다시 해석한 5차 개발 시험

[가설](CABIN.md)은 승강기에 타기 전의 작은 기압 변화가 접근 중 걸음을 객실 안 이동으로 섞는다는 것이다. [같은 1,225건 재생](cabin.json)으로 확인하니, 4차 수평 조건 탈락 100건 중 이 진단에서는 상승·하강 시작점 직전의 보행 표본을 잡을 수 있는 66건을 따로 셌다. 나머지 34건은 이 세부 분류 밖이다. 분류한 사례 중 40건은 모의 객실 보행량이 0인데도 기압 변화 시작점이 탑승 전이었다. 실제 기기의 객실 움직임을 뜻하지 않는다. 이 중 31건에서 정지 직전 기압을 함께 고려했을 때 두 시설과 최종 위치를 모두 맞혔다. 전체 회복과 중복되는 부분 집합이다.

- 개찰구 다음 승강기 동시 성공은 325→375/585, 전체 연속 동시 성공은 653→703/1,225건이다. 새로 맞힌 50건과 기존 성공을 놓친 0건을 함께 집계했다. 잘못된 시설·순서·조기 확정은 8→8건이다.
- 최종 동층 3m는 832/1,225, 동층 5m는 850/1,225, 미확정은 364건이다. 같은 입력의 단순 적분 기준 5m는 908건이다. 두 번째 통과 이후에는 총 23,600시점 중 13,278회 동층 5m에 들었다.
- 모의 승강기에서는 보행이 거의 완전히 멈추는 조건이 유리하다. 서서 타는 에스컬레이터, 휴대폰을 흔드는 행동, 여러 유사 설비가 인접한 경우는 실제 센서로 따로 검증해야 한다. 5차는 연속 이동만 재생했으므로 단일 시설 4차 결과를 5차 성능으로 합치지 않는다.

## 재현 순서

[연구용 평면도와 보행 자료](../heldout_sources/IPIN2017.md)를 사용한다. Jimenez Ruiz, Mendoza-Silva, Seco, Torres-Sospedra의 [IPIN 2017 Track 3 v1.0](https://doi.org/10.5281/zenodo.2823924)에 수기 판독과 통계 처리를 추가했다. 연구 루트에서 실행한다. 같은 위치에 앱 작업본이 있어야 지하길 지도 검사가 가능하다. 외부에는 원본·가중치·개별 궤적·설비 식별자·지도 좌표를 보내지 않는다. 수기 도면 표식 파일 ipin/pixels.json도 로컬 보관한다. 해당 파일과 이전 학습의 로컬 캐시가 없는 환경에서는 전체 IPIN 재생 대신 공개된 코드·요약 결과와 독립 단위검사를 확인할 수 있다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:GOMAXPROCS='1'
python -B -m unittest unseen_site.test_unseen facility_update.test_report facility_update.test_posthoc
node --single-threaded --test --test-concurrency=1 facility_update/maps/maps.test.mjs facility_update/chain_scenes.test.mjs facility_update/strict_probe.test.mjs facility_update/model.test.mjs facility_update/cabin.test.mjs
```

[이전 학습 재현](../unseen_site/README.md) 및 [도면과 이전 결과 잠금](ipin/README.md)이 완료된 로컬 환경에서는 다음을 실행한다. 보고서를 새로 덮어쓰지 않고 기존 지문과 결과를 대조한다. 원본이 바뀌면 새 실험 폴더에서 지문을 다시 고정한다.

```powershell
python -B -m facility_update.calibrate
python -B -m facility_update.lifespan
python -B -m facility_update.radio
python -B -m facility_update.joint
python -B -m unittest facility_update.ipin.test_ipin facility_update.ipin.test_diagnose
node --single-threaded facility_update/prepare.mjs
node --single-threaded facility_update/compare.mjs
node --single-threaded facility_update/compare.mjs --pc
node --single-threaded facility_update/challenge_run.mjs
node --single-threaded facility_update/challenge_run.mjs --pc
node --single-threaded facility_update/history_run.mjs
node --single-threaded facility_update/history_run.mjs --pc
node --single-threaded facility_update/posthoc.mjs
node --single-threaded facility_update/cabin_run.mjs
```

## 연구 결과를 다시 확인하는 방법

연구 저장소에서 아래 검사를 실행한다. 앱 보행 엔진이 있는 환경에서는 처음 네 줄을 포함한다. 앱과 자료가 없는 환경은 해당 네 줄을 생략하면 로컬 지도와의 교차 검사가 제외된다. 센서 모델의 학습과 실측 재생은 각 실험 문서의 별도 절차를 따른다.

```powershell
$env:FACILITY_PROBE_REAL='1'
$env:FACILITY_GAPS_REAL='1'
$env:FACILITY_LANDING_REAL='1'
$env:GOMAXPROCS='1'
node --single-threaded --test --test-concurrency=1 facility_update/maps/maps.test.mjs facility_update/model.test.mjs facility_update/strict_probe.test.mjs facility_update/chain_scenes.test.mjs facility_update/cabin.test.mjs facility_update/consensus/model.test.mjs facility_update/consensus/pause.test.mjs facility_update/consensus/gaps.test.mjs facility_update/consensus/landing.test.mjs facility_update/early/model.test.mjs
python -B -m unittest unseen_site.test_unseen facility_update.ipin.test_ipin facility_update.ipin.test_diagnose facility_update.test_report facility_update.test_posthoc facility_update.settled.test_settled facility_update.settled.test_posthoc facility_update.velocity.test_velocity facility_update.consensus.test_totals facility_update.early.test_report facility_update.observability.test_observe facility_update.accel.test_accel facility_update.support.test_support facility_update.branches.test_branches facility_update.branches.test_radio facility_update.branches.test_validate
```

## 다음 검증의 우선순위

1. 해외 개발 보행에서 동층 5m가 239/607인 방식의 실패 368곳은 수평만 233곳, 층만 21곳, 양쪽 114곳이다. 초기 146/607의 실패 461곳과 구분한다. 앱 지도 99개 역에서는 실제 통과 전에 후보가 소진되는 과정을 검사한다. 출발 방향과 해당 건물의 고정 신호가 없는 구간, 보행 전환 시 휴대폰 방향과 사람의 진행 방향 차이를 분리한다. 특히 보정 후 위치를 다른 통로로 넘기지 않도록 경계 통과 근거를 점검한다.
2. 층 변경 후 첫 표식에서 기압이 있으면 낮은 높이 변화만으로 층을 바꾸지 않고 입구 접근과 통행 가능성이 함께 맞는지 확인한다. 기압이 없으면 가속도 단독 사건으로 층을 바꾸지 않는다. 뒤늦게 도착한 관측으로 이전의 누락을 고쳐 쓰지 않는다.
3. 공개 훈련·검증 건물에서 모델을 확정한 뒤 한 번도 쓰지 않은 별도 건물로 검증한다. 국내 역에 대한 통과 선언에는 앱 좌표에 맞는 별도의 실측 참값이 있어야 한다. 역별 원시 센서 시계와 층·표식 통과 시각이 동기화된 보행 자료가 없으면 미평가로 남긴다. 정적인 신호 자료는 보조 자료로만 사용한다.
