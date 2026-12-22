# 기준점·층·시설 통합 채점

이미 생성한 예측을 별도 정답과 대조하는 로컬 연구 도구입니다. 모델을 실행하거나 학습하지 않습니다. [기존 평가 원칙](../PROTOCOL.md)의 같은 층·수평 5m 기준을 보존하면서, 해당 시점의 시설과 방향까지 모두 맞았는지도 계산합니다. 정답과 예측을 시간 보간하지 않습니다.

## 필요한 표

세 파일에 CSV(첫 줄에 열 이름)와 JSONL(한 줄에 한 객체)을 섞어 사용할 수 있습니다. 모든 시각은 한 이동의 녹화 시작 후 **정수 나노초**입니다. 센서 자료에서 초 단위를 사용했다면 먼저 반올림한 `round(seconds * 1e9)`로 변환합니다. 지점 순서와 구간을 확정하고 모델 예측을 저장한 뒤 채점합니다.

| 입력 | 필수 열 |
| --- | --- |
| `--checkpoints` | `trip,t_ns,x_m,y_m,floor` |
| `--intervals` | `trip,start_ns,end_ns,facility,direction` |
| `--predictions` | `trip,t_ns,available_ns,x_m,y_m,floor,facility,direction` |

- `trip`은 한 기록을 가리키는 비식별 문자열입니다. 서로 다른 기록에 같은 ID를 쓰지 않습니다.
- `x_m,y_m`은 모든 표에서 원점·좌표계가 같은 수평 미터 좌표입니다. 지하길 필터에서는 동쪽과 북쪽입니다. 세로 높이 대신 `floor`에 실제 층 ID를 정수로 넣습니다. 서울 역의 G는 0, B1은 -1, 2F는 2입니다.
- 각 이동의 첫 기준점은 알려진 출발점으로 채점에서 제외합니다. 이후 지점을 모두 한 번씩 채점합니다. 재방문한 지점도 별도 시각이면 채점합니다.
- `facility`는 `flat`(평지), `stairs`(계단), `elevator`(엘리베이터), `escalator`(에스컬레이터)입니다. `direction`은 평지의 `level`, 층간 이동의 `up` 또는 `down`입니다. 평지와 수직 구간은 별도 관찰로 기록합니다. 인접 지점의 층 차이로 임의 생성하지 않습니다.
- 각 구간은 **시작 직후부터 종료 시각까지**입니다. 예를 들어 계단 착지 시각의 표식은 방금 끝난 계단 구간에 속합니다. 첫 기준점부터 마지막 기준점까지 평지를 포함해 공백·겹침 없이 적습니다. 연속된 계단 이용 두 번을 별도 사건으로 보려면 정답 표에서도 두 구간으로 나눕니다.
- 예측의 `t_ns`는 추정 대상 시각, `available_ns`는 실제로 그 출력이 사용 가능해진 시각입니다. 최소한 사용한 마지막 센서의 수신 시각과 계산 완료 시각보다 빨라서는 안 됩니다. 양쪽 시각은 이동별로 각각 증가해야 하며 같은 시각에 여러 출력이 있으면 최종 출력 하나를 기록합니다. 과거 궤적을 나중에 수정한 결과는 실시간 평가에 넣지 않습니다.
- 예측의 미확정 항목은 `unknown`, 빈 CSV 칸 또는 JSON의 `null`로 표시합니다. 이전의 유리한 값으로 되돌아가지 않습니다. 이동 전체의 예측이 없어도 그 이동의 모든 지점과 구간은 실패로 남습니다. 정답 누락과 형식 오류는 잘못된 분모가 생기지 않도록 집계 전에 거부합니다.

### 합성 입력 예

`marks.csv`

```csv
trip,t_ns,x_m,y_m,floor
A,0,0,0,0
A,1000000000,1,0,0
A,3000000000,3,0,-1
```

`intervals.csv`

```csv
trip,start_ns,end_ns,facility,direction
A,0,1000000000,flat,level
A,1000000000,3000000000,stairs,down
```

`predictions.csv`

```csv
trip,t_ns,available_ns,x_m,y_m,floor,facility,direction
A,0,50000000,0,0,0,flat,level
A,500000000,550000000,1,0,0,flat,level
A,1000000000,1050000000,1,0,0,stairs,down
A,1500000000,1550000000,2,0,0,stairs,down
A,2000000000,2050000000,2,0,-1,stairs,down
A,2500000000,2550000000,3,0,-1,elevator,down
```

저장소 루트에서 Python 3.10 이상으로 실행합니다.

```powershell
python -B -m joint_eval --checkpoints C:\private\marks.csv --intervals C:\private\intervals.csv --predictions C:\private\predictions.csv --per-trip
```

이 예시에서는 두 채점 지점 모두 3m 이내이고 층이 맞습니다. 마지막 지점에서 시설을 잘못 예측하여 `checkpoints.joint_3m`은 1/2입니다. 계단 구간의 대부분은 맞았으므로 구간 과반 기준에서는 계단 이동이 성공이고 종료 순간 기준에서는 실패입니다.

## 측정 앱 ZIP을 직접 연결하기

[지하길 측정 앱](../recorder/README.md)의 ZIP 하나를 `--checkpoints` 대신 넣을 수 있습니다. `labels.csv`의 정수 시각과 지점 번호를 그대로 사용하고 해당 ID를 위치 표에 연결합니다. `modes.csv`에서 입력한 걷기·계단 등의 상태는 시설 정답으로 자동 변환하지 않습니다. 별도 구간 정답과 예측 파일이 필요합니다.

```powershell
python -B -m joint_eval --recorder C:\private\walk.zip --trip A --points C:\private\points.csv --intervals C:\private\intervals.csv --predictions C:\private\predictions.csv
```

`--points`의 필수 열은 `point_id,x_m,y_m,floor`입니다. 지점 번호는 1~999999이며 표 안에서 유일해야 합니다. 측정 ZIP에 있는 번호를 하나라도 찾을 수 없으면 집계를 중단합니다. 같은 지점을 여러 번 방문한 경우 위치 표에는 한 번만 적습니다.

원본 지하길 앱 폴더와 [현장 평가 JSON](../field_eval/README.md)을 쓰는 경우 다음처럼 실행합니다. 이 옵션에는 기존 지도 변환 환경과 NumPy, SciPy가 필요합니다.

```powershell
python -B -m joint_eval --recorder C:\private\walk.zip --trip A --app C:\project\station-guide --station gangnam --node-map C:\private\nodes.json --intervals C:\private\intervals.csv --predictions C:\private\predictions.csv
```

독립 측량 표는 위의 `--node-map` 대신 `--survey C:\private\survey.json`을 지정합니다. 이 두 방식에서는 [지도 어댑터](../stationmap/README.md)의 원점과 `tracking.train.xy`의 동·북 좌표를 사용합니다. `recorder_map_node`는 앱 지도상 위치와의 일치도입니다. `recorder_survey_wgs84`는 독립 측량 좌표를 제공한 경우에만 실제 현장 비교로 해석합니다.

## 지표 읽기

결과는 표준 출력의 JSON입니다. GPS, 원본 지점, 이동 ID, 예측 좌표, 이동 경로를 저장하거나 전송하지 않습니다. `--per-trip`을 넣으면 기준점 표의 첫 등장 순서대로 익명 번호와 이동별 지표도 제공합니다. 분모가 0인 비율은 `null`입니다.

### 기준점

기준점 시각까지 실제 공개된 마지막 예측 한 개만 봅니다. 추정 대상 시각에서 기준점 시각까지 **501ms 이내**여야 합니다. 기존 0.5초 격자의 1ms 허용 오차를 따릅니다. 추정 지연이 이보다 길면 새로 공개됐더라도 실패입니다.

| `checkpoints` 항목 | 성공 조건 |
| --- | --- |
| `horizontal_3m`, `horizontal_5m` | 평면 유클리드 거리 ≤3m, ≤5m |
| `floor` | 층 ID 일치 |
| `facility`, `direction`, `facility_direction` | 시설, 방향, 두 조건 모두 |
| `position_floor_3m`, `position_floor_5m` | 거리와 층이 모두 일치. 후자가 기존 지하길 5m 지표 |
| `joint_3m`, `joint_5m` | 거리, 층, 시설, 방향을 모두 만족 |
| `no_fresh_output`, `unknown_*` | 지원 시점에 유효한 예측이 없거나 해당 값이 미확정인 지점 수 |

한 값이 미확정이면 그 값을 요구하는 지표는 실패입니다. 예를 들어 층을 모르면 수평 거리만 독립적으로 맞을 수 있습니다. 모든 결합 지표에서 필요한 값 중 하나라도 없으면 그 지점은 실패입니다.

### 시설 구간과 이동 단위

- 각 구간은 한 번씩 셉니다. 긴 구간이나 예측이 잦은 구간에 표가 더 돌아가지 않습니다. 중간에 위치 기준점이 없는 구간도 분모에 들어갑니다.
- 발표된 예측 상태를 다음 발표, 대상 시각에서 501ms 경과, 구간 종료 중 가장 이른 시각까지만 유지합니다. 이 구간에 새 위치를 만들거나 과거로 역적용하지 않습니다.
- `intervals`, `vertical_intervals`, `by_facility`는 전체, 계단·엘리베이터·에스컬레이터만, 시설별 통계입니다. 구간 전체 시간의 **절반 초과**를 맞혀야 해당 항목의 성공입니다. 딱 절반이면 실패입니다. 두 조건을 동시에 맞힌 시간도 별도로 집계합니다. `unknown_majority`는 시설과 방향이 함께 알려진 시간이 절반 이하인 구간 수입니다.
- `at_end_facility_direction`은 마지막 순간의 두 조건을 별도 평가합니다. 종료 순간에만 사용 가능해진 출력은 종료 지표에만 영향을 주고 지나간 구간의 점수를 바꾸지 않습니다.
- `vertical_detection`은 수직 시설을 예측했거나 상승·하강 방향을 표시한 시간이 절반을 넘는지 평가합니다. 계단을 엘리베이터로 분류해도 수직 이동은 감지한 것으로 볼 수 있지만 시설 판정은 실패입니다.
- `flat_false_positives`는 평지에서 수직 이동 신호가 양의 시간 동안 한 번이라도 나온 구간(`any`), 절반 초과 구간(`majority`), 끝에서 감지된 구간(`at_end`), 전체 평지 시간 중 오탐 나노초 비중(`duration_ns`)을 구분합니다. 미확정은 오탐에 포함하지 않으며 평지 정답으로도 인정하지 않습니다.
- `all_intervals_correct_per_trip`은 이동 한 건에 속한 **모든** 구간이 각 판정 기준을 통과해야 성공입니다. 일부 구간의 오분류를 긴 평지 구간으로 가릴 수 없습니다.

## 합성 회귀 검사

```powershell
python -B -m unittest joint_eval.test_metrics -v
```

테스트는 합성 CSV·JSONL·측정 ZIP만 사용합니다. 거리 경계, 공개 지연, 오래된 출력, 전 구간 결측, 시설과 방향의 독립 판정, 짧은 오탐, 구간 과반 동률, 평지 오탐률, 재방문, 잘못된 입력을 점검합니다. 기존 시험 기록을 열거나 결과를 다시 계산하지 않습니다. 예측을 만든 시스템이 미래 입력 또는 정답을 미리 사용했는지까지 채점기가 검증할 수는 없습니다. 실제 시험 전 모델·입력·출력 시계와 기준점·시설 정답을 각각 고정하세요.
