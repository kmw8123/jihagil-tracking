# 역별 독립 측량 평가

**역마다 시험 계획의 출발 이후 모든 통과 지점 중 같은 역, 같은 층, 수평 오차 5m 이내를 모두 만족한 비율을 계산한다.** 기준은 95%이고 3m도 병기한다. 미확정·누락은 실패다. 앱 노드와의 일치율을 현장 성적으로 옮기지 않는다. 이 모듈에는 실제 시험 자료나 역별 성적이 없다.

[전 역 판정](../station_system/project.py)은 [앱에서 추출한 ID 전체](../station_system/stations.json)를 사용한다. 확정한 같은 역 표식의 수평 거리 중앙값·90백분위와 층만, 수평만, 둘 다 잘못된 횟수를 구분한다. 위치가 없는 시점은 거리 통계에서 제외하고 동시 적중의 분모에 유지한다.

[기존 평가기](../field_eval/README.md)는 세 역에서 앱 지도 노드 대응표 또는 외부 측량표를 모델에 연결한다. 새 모듈은 **모델을 실행하지 않는 별도 채점기**다. 모델이 실제 사용자에게 내보낸 화면을 먼저 고정하고, 훈련팀이 받지 않은 외부 측량표 및 독립 관측 기록과 대조한다. 지도와 센서에서 좌표를 다시 추정하는 기능은 없다.

## 실행

Python 표준 라이브러리만 사용한다. 저장소 루트에서 실행한다. 아래 파일명은 예시이며 실제 파일은 동기화 및 버전 관리 대상 밖에 둔다.

```powershell
python -B -m station_trial stations.json
python -B -m station_trial stations.json --plan plan.json --survey survey.json --predictions predictions.json --observations observations.json --review review.json
python -B -m unittest discover -s tests -p test_station_trial.py -v
```

첫 명령은 모든 역이 미측정인 빈 목록을 만든다. 두 번째는 JSON 집계를 표준 출력으로 보낸다. `--review`를 빼면 진단만 가능하다. 종료 코드 0은 집계 성공, 2는 파일 또는 형식 오류다. 목표 달성 여부는 출력 필드로 확인한다. 마지막 명령은 가상 수치만 사용한다. 테스트의 모의 검수표를 현장 검수에 사용하면 안 된다.

```python
from pathlib import Path
from station_trial import digest, evaluate, inventory, parse

def read(name):
    return parse(Path(name + ".json").read_text(encoding="utf-8-sig"))

ids = read("stations")
empty = inventory(ids)
report = evaluate(ids, read("plan"), read("survey"), read("predictions"),
                  read("observations"), review=read("review"))
row = report["per_station"][ids[0]]
```

## 파일과 단위

독립 평가 담당자가 목록과 시험 조건을 미리 등록한다. 각 파일은 UTF-8 JSON이다. 아래 꺾쇠 항목은 실제 값으로 대체한다. 배열은 행마다 객체를 넣는다. 지문은 소문자 64자리 SHA-256이다. JSON **객체**의 지문은 `digest(파싱한_객체)`로 만든다. 키 정렬, 공백 없는 구분자, UTF-8을 사용한다. 숫자 표현과 배열 순서를 바꾸지 않는다. 증빙·모델·센서 파일의 지문은 고정한 원본 또는 사전 합의한 표준화 바이트에서 산출한다.

### 1. 대상 역

`stations.json`은 PC 메뉴의 `id` 문자열 배열이다. 일부 예시는 `["st-0222","st-0205","st-0208","st-1919"]`다. 앱의 `src/domain/stationChoice.ts`는 앱 내부 키 `gangnam`, `ddp`, `wangsimni`, `l1-st-1919`도 별도로 쓴다. 채점은 `st-`와 4자리 숫자로 구성된 메뉴 ID만 쓴다. 전 역 판정에는 실제 PC 전체 목록을 검수한 뒤 넣는다. 일부 역만 제공했을 때의 전체 판정은 그 목록에만 적용된다.

### 2. 시험 주관자 측량표

```text
{"source":"independent_survey","method":"total_station","crs":"WGS84",
 "report_sha256":"<외부 측량 보고서 지문>",
 "points":[{"station":"st-0222","point":"P0","latitude":<북위 도>,"longitude":<동경 도>,
            "floor":<정수 층>,"uncertainty_m":<양수, m>}]}
```

허용된 `method`는 `total_station`, `survey_control`, `surveyed_plan`이다. 각각 독립 측량, 외부 측량 기준점, 실측으로 검증된 외부 도면이다. 출발점과 모든 기준점을 포함한다. 같은 역의 한 지점을 다시 통과하면 같은 점 번호를 쓴다. 층은 현장과 앱의 공인 대응표로 정수화한다. 예컨대 지상 0, B1 −1, B2 −2로 두되 실제 1F와 별도 G가 있다면 구분한다. 수평 거리는 WGS84 타원체 높이 0에서 두 점을 지구 중심 직교좌표로 바꾼 직선거리(m)다. 층은 거리와 따로 비교한다. 측량 불확도는 표시하고 적중 반경에 더하지 않는다.

측량표에 앱 노드 ID, 앱의 x·z, 센서 GPS, 지도에 맞춘 좌표, 보간값 및 모델 출력을 넣지 않는다. 허용하지 않은 출처와 필드는 거부한다. 앱 좌표를 변환할 일이 있다면 앱의 `src/domain/stationGeo.ts`을 평가할 **예측값과 검수용 노드 목록**에만 쓴다. 가상 이동이나 장소를 옮겨 보여주는 시험 모드는 `synthetic`으로 관리한다.

### 3. 비공개 시험 계획과 분할

```text
{"kind":"field","model_sha256":"<고정한 추론 프로그램·가중치·지도 버전 묶음>",
 "survey_sha256":"<digest(survey)>",
 "sessions":[
   {"session":"<별칭>","station":"st-0222","participant":"<참가자 별칭>",
    "device":"<기기 별칭>","route":"<동선 그룹 별칭>","split":"test",
    "signals_sha256":"<원신호 지문>","start":"P0",
    "marks":[{"point":"P1","carry":"hand","motion":"walk","facility":"stairs",
              "stage":"landing","phase":"recovered"}]}
 ]}
```

- `kind`는 `field` 또는 `synthetic`이다. 합성은 절대 달성으로 세지 않는다. 각 별칭과 지점명은 영문·숫자·마침표·밑줄·하이픈 1~96자다. 같은 사람·기기·동선은 묶음 전체에서 동일 별칭을 쓴다. 역순 동선은 같은 그룹으로 둔다. 세션과 센서 지문은 모든 행에서 유일해야 한다. 사람·기기·동선 그룹은 서로 다른 분할에 걸칠 수 없다.
- `train`, `validation` 세션은 `start`, `marks`를 빼고 같은 필드를 쓴다. 이 두 역할은 목록과 중복만 점검한다. `test`의 위치만 채점한다. 세 역할 중 빠진 분할이 있으면 달성 판정을 보류한다. 지문은 시간 원점과 파일명을 바꾼 사본을 분리하지 않도록 [수집 검사](../field_integrity/README.md)와 같이 센서 내용 기준으로 만든다. 임의로 다시 부여한 별칭, 잘라낸 신호, 고의로 누락한 시험은 평가 담당자 대조가 필요하다.
- 계획에는 예상 순서와 조건을 사전에 고정하고 실제 기록 종료 뒤 별도로 센서 지문을 연결한다. 추론팀은 계획의 평가 지점, 향후 동선, 휴대 조건, 정답층, 관측 시각을 받지 않는다. 시험 계획 원문을 공개하지 않고 **지문만** 출력 묶음에 연결한다. 출발점은 추론 초기화에 쓸 수 있고 채점에서 한 번만 제외된다. 회귀 분석에 사용한 시험은 다음 독립 시험으로 재사용하지 않는다.
- `carry`는 hand, pocket, other, `motion`은 walk, run, stop, other다. `facility`는 walk, hall, exit, gate, stairs, escalator, elevator, platform, restroom, other다. 선택 필드 `stage`는 approach, entry, moving, landing, pass(기본)이다. `phase`는 on_route(정상), off_route(이탈), returning(복귀 중), recovered(재합류)다. 실제 발생한 조건이 계획과 맞는지 독립 관측자가 기록하고 확인해야 한다. 미통과 지점은 삭제하지 않고 관측에서 비워 둔다.

### 4. 정답 없이 고정한 추정 화면

```text
{"source":"sealed_output","model_sha256":"<plan과 같은 값>","plan_sha256":"<digest(plan)>",
 "sessions":[{"session":"<시험 세션 별칭>","samples":[
   {"available_ms":<표시 ms>,"sensor_ms":<반영한 마지막 측정 ms>,"status":"confirmed",
    "station":"st-0222","floor":<정수 층>,"latitude":<도>,"longitude":<도>,
    "facility":"stairs","phase":"recovered"},
   {"available_ms":<다음 표시 ms>,"status":"unconfirmed"},
   {"available_ms":<다음 표시 ms>,"status":"no_fix"}
 ]}]}
```

모든 시각은 세션 상대 비음수 정수 밀리초다. `available_ms`는 화면이 실제로 제공된 단말 단조 시각이다. `sensor_ms`는 해당 화면이 반영한 최신 센서의 측정 시각이다. 표시 시각을 측정 시각으로 소급하지 않는다. 시각은 엄격한 오름차순이다. 미래 센서를 사용한 값은 거부한다. 확정 샘플의 `facility`, `phase`는 선택이다. 이 필드를 제출하지 않으면 분류 성능은 미확정이다. 위치 적중과 별도로 기록한다.

### 5. 관측자 통과 시각

```text
{"source":"independent_observer","predictions_sha256":"<digest(predictions)>",
 "sessions":[{"session":"<시험 세션 별칭>",
  "sync":[{"observer_ms":<관측자 시각>,"device_ms":<단말 시각>}, ...],
  "visits":[{"index":0,"observer_ms":<출발 시각>,"point":"P0"},
            {"index":1,"observer_ms":<첫 평가 시각>,"point":"P1"}]}]}
```

출발은 0, 이후는 계획 배열의 1부터 순서다. 방문을 누락해도 뒤의 번호를 당기지 않는다. `point`는 선택이며 제출 시 계획 번호와 일치해야 한다. 예측이 고정되기 전에는 관측 기록을 분리해 두고 나중에 예측 지문을 연결한다.

같은 동기화 사건을 양쪽 장치에서 시작 전·중간·종료 후 최소 세 번 기록한다. 양 끝 시각으로 시계의 오프셋과 속도 차를 선형 보정하고 중간 사건으로 오차를 검사한다. 이 프로토콜은 시계 속도 차 1,000ppm 초과, 중간 잔차 100ms 초과 또는 동기화 범위 밖이면 실패로 둔다. 사람의 반응 지연을 보상하지 못한다. 보정한 통과 시각 이하의 가장 최근 표시만 채택한다. 화면이나 마지막 측정이 501ms보다 오래됐거나 출발 전이면 실패다. 최신 화면이 미확정이면 과거의 확정 화면을 가져오지 않는다.

### 6. 독립 검수표

```text
{"source":"external_review","independent":true,"attestation_sha256":"<검수 증빙 지문>",
 "observations_sha256":"<digest(observations)>","stations_sha256":"<digest(ids)>",
 "app_nodes":[{"station":"st-0222","latitude":<도>,"longitude":<도>}],
 "confirmations":[{"station":"st-0222","point":"P1","reason":"node_match",
                   "evidence_sha256":"<별도 일치 확인 증빙 지문>"}]}
```

검수자는 시험 역별 전체 앱 노드 목록을 외부 측량과 독립적으로 준비한다. 노드나 앱에서 실제 제출한 추정 좌표와 측량값이 정확히 같으면 각각 `node_match`, `prediction_match`를 경고하고 `copied_coordinates`로 달성 판정을 보류한다. 독립 실측으로 같은 값이 나온 근거를 점과 사유별로 검토한 뒤 선택 배열 `confirmations`에 기재하면 보류를 풀 수 있다. 경고 개수는 남는다. 일부러 반올림하거나 다른 값을 부여해 경고를 피하지 않는다.

**지문은 입력 간 일관성을 확인한다.** 독립성, 외부 서류 진위, 시계 동기화 실행 여부, 앱 노드 목록의 완전성, 가공된 복사본이나 숨겨진 미래 입력까지 자동으로 입증할 수는 없다. 평가팀이 원본 증빙과 추론 로그, 시험 명부를 대조하고 고정 지문을 별도로 보관해야 한다. 검수와 증빙이 없으면 수치가 높아도 달성으로 판정하지 않는다.

## 출력 해석

`schema`는 `station_trial.v1`이다. `station_count`는 요청 목록 크기, `stations_met`는 충족 역 수다. `all_stations_met`은 **제공한 목록의 모든 역**이 통과해야 참이다. 실측이 없는 역은 `no_test`와 비율 `null`이다. `per_station[역 ID]`에서 다음 값을 읽는다.

| 필드 | 내용 |
|---|---|
| status, target_met | no_test, blocked, below_target, met 중 하나와 달성 여부 |
| references, sessions, participants | 출발 제외 계획 지점 수, 시험 보행 수, 중복을 뺀 참가자 수 |
| station_hits, floor_hits | 역 일치, 역과 층 일치 개수 |
| horizontal3, horizontal5 | 역·층에 관계없이 거리 조건만 충족한 수 |
| joint3, joint5, joint3_pct, joint5_pct | 역·층·거리 동시 적중 수와 백분율 |
| hold_start_joint5, max_uncertainty_m | 출발점에 계속 고정했을 때의 5m 적중 수와 최대 기준점 불확도 |
| reasons | 측량 누락, 방문 누락, 시계 오류, 예측 없음, 지연, 위치 없음, 미확정, 역 오판, 층 오판, 5m 초과, 적중 중 한 가지씩 |
| groups | carry_motion, facility, facility_stage, phase, transition별 같은 집계. first는 직전 계획 지점과 층이 바뀐 첫 지점 |
| facility_hits, phase_hits | 역과 해당 분류가 함께 맞은 수. *_unknown은 해당 추정이 없는 수 |
| blockers, warnings | 달성 보류 사유와 수치가 같은 고유 측량점의 사유별 개수 |

95%는 반올림 전 정수식 `100 × joint5 ≥ 95 × references`로 판단한다. 별도의 임의 표본 수 조건은 없다. 동일인 반복이나 희소 측정을 독립 반복으로 해석할 수 없으므로 분모·휴대조건·시설·이탈 및 복귀 상황별 누락을 함께 확인한다. 그룹별 표본이 적은 집계도 외부 공유 전에 별도 검토한다.
